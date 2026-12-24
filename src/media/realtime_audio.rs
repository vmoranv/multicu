//! Persistent Opus codecs connecting bounded PCM queues to negotiated RTP tracks.

use super::{
    audio::{AudioError, AudioQueue, CHANNELS, PcmBlock},
    observation::AudioObservationTap,
};

#[derive(Debug, Default)]
#[repr(align(64))]
struct CachePadded<T>(T);
use bytes::{Bytes, BytesMut};
use opura::{
    celt::{FrameSize, input::InputRate},
    decoder::OpusDecoder,
    encoder::{EncodeOptions, OpusEncoder},
    silk::{decoder::PcmChannels, resampler::OutputRate},
};
use rtc::media::Sample;
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant},
};
use tokio_util::sync::CancellationToken;
use webrtc::media_stream::track_local::{TrackLocal, static_sample::TrackLocalStaticSample};

const FRAME_SAMPLES: usize = 480 * CHANNELS;
const FRAME_DURATION: Duration = Duration::from_millis(10);
const MAX_PACKET_BYTES: usize = 1275;
/// Bounded queue depth between the dedicated audio encode thread and async RTP
/// writer so a brief network stall cannot accumulate unbounded latency.
const ENCODED_BATCH_QUEUE_DEPTH: usize = 4;
/// Idle wait on the dedicated audio encode thread; wakes immediately on push
/// or queue close while keeping cancellation latency bounded.
const AUDIO_POP_TIMEOUT: Duration = Duration::from_millis(100);
/// p50/p95 only need a recent window, and this bounds the drain-boundary
/// memmove that `record` pays once the buffer is full.
const MAX_RECORDED_WRITES: usize = 256;

/// Reusable slab capacity on the async RTP writer side: `BytesMut::split_to`
/// and `freeze()` auto-reclaim once prior `Bytes` handles drop, eliminating
/// per-packet `Vec<u8>` and `Bytes` control-block allocations in steady state.
const RTP_PACKET_SLAB_BYTES: usize = 4096;

struct EncodedAudioBatch {
    captured_at: Instant,
    payload: Vec<u8>,
    packet_lens: Vec<usize>,
}

impl EncodedAudioBatch {
    fn new() -> Self {
        Self {
            captured_at: Instant::now(),
            payload: Vec::with_capacity(512),
            packet_lens: Vec::with_capacity(4),
        }
    }

    fn clear(&mut self) {
        self.payload.clear();
        self.packet_lens.clear();
    }
}

struct AudioSenderThreadGuard {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl AudioSenderThreadGuard {
    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioSenderThreadGuard {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

pub struct OpusPcmEncoder {
    // Boxed so ownership handoffs through `spawn_blocking` move a pointer
    // instead of the 28 KB codec state on every PCM block.
    encoder: Box<OpusEncoder>,
    pending: Vec<i16>,
    scratch_packet: Vec<u8>,
}
impl OpusPcmEncoder {
    pub fn new() -> Result<Self, AudioError> {
        Ok(Self {
            encoder: Box::new(
                OpusEncoder::new(InputRate::Khz48, CHANNELS)
                    .map_err(|error| AudioError::Codec(error.to_string()))?,
            ),
            pending: Vec::with_capacity(FRAME_SAMPLES),
            scratch_packet: Vec::with_capacity(160),
        })
    }
    /// Clear buffered PCM and codec prediction state while retaining allocations.
    pub fn reset(&mut self) -> Result<(), AudioError> {
        self.pending.clear();
        self.encoder
            .reset()
            .map_err(|error| AudioError::Codec(error.to_string()))
    }
    /// Reassemble arbitrary device periods into 10 ms Opus frames.
    /// A discontinuity clears partial PCM and resets prediction state.
    /// Uses the transactional Opus path: every error preserves encoder state.
    pub fn encode(&mut self, block: &PcmBlock) -> Result<Vec<Vec<u8>>, AudioError> {
        let mut packets = Vec::new();
        self.encode_impl(block, &mut packets, false)?;
        Ok(packets)
    }
    /// Same as [`Self::encode`], appending packets to a caller-owned buffer so
    /// the sender can reuse its packet vector across PCM blocks. Uses the
    /// in-place Opus path: on a coding error the encoder state is left
    /// partially updated and the caller must discard/reset the encoder.
    pub fn encode_into(
        &mut self,
        block: &PcmBlock,
        packets: &mut Vec<Vec<u8>>,
    ) -> Result<(), AudioError> {
        self.encode_impl(block, packets, true)
    }
    /// Encode complete 10 ms frames into a flat contiguous payload buffer plus
    /// per-packet lengths, preserving all buffer capacities across blocks.
    pub(crate) fn encode_flat_into(
        &mut self,
        block: &PcmBlock,
        payload: &mut Vec<u8>,
        packet_lens: &mut Vec<usize>,
    ) -> Result<(), AudioError> {
        payload.clear();
        packet_lens.clear();
        if block.discontinuity {
            self.reset()?;
        }
        let samples = block.samples();
        if self.pending.is_empty() && samples.len().is_multiple_of(FRAME_SAMPLES) {
            for frame in samples.as_chunks::<FRAME_SAMPLES>().0 {
                self.encoder
                    .encode_into_in_place(
                        FrameSize::Ms10,
                        frame,
                        160,
                        EncodeOptions::default(),
                        &mut self.scratch_packet,
                    )
                    .map_err(|error| AudioError::Codec(error.to_string()))?;
                payload.extend_from_slice(&self.scratch_packet);
                packet_lens.push(self.scratch_packet.len());
            }
            return Ok(());
        }
        self.pending.extend_from_slice(samples);
        let complete_samples = self.pending.len() / FRAME_SAMPLES * FRAME_SAMPLES;
        if complete_samples == 0 {
            return Ok(());
        }
        for frame in self.pending[..complete_samples]
            .as_chunks::<FRAME_SAMPLES>()
            .0
        {
            self.encoder
                .encode_into_in_place(
                    FrameSize::Ms10,
                    frame,
                    160,
                    EncodeOptions::default(),
                    &mut self.scratch_packet,
                )
                .map_err(|error| AudioError::Codec(error.to_string()))?;
            payload.extend_from_slice(&self.scratch_packet);
            packet_lens.push(self.scratch_packet.len());
        }
        self.pending.drain(..complete_samples);
        Ok(())
    }

    fn encode_impl(
        &mut self,
        block: &PcmBlock,
        packets: &mut Vec<Vec<u8>>,
        in_place: bool,
    ) -> Result<(), AudioError> {
        if block.discontinuity {
            self.reset()?;
        }
        let samples = block.samples();
        if self.pending.is_empty() && samples.len().is_multiple_of(FRAME_SAMPLES) {
            return encode_frames_into(
                &mut self.encoder,
                samples.as_chunks::<FRAME_SAMPLES>().0,
                packets,
                in_place,
            );
        }
        self.pending.extend_from_slice(samples);
        let complete_samples = self.pending.len() / FRAME_SAMPLES * FRAME_SAMPLES;
        if complete_samples == 0 {
            return Ok(());
        }
        encode_frames_into(
            &mut self.encoder,
            self.pending[..complete_samples]
                .as_chunks::<FRAME_SAMPLES>()
                .0,
            packets,
            in_place,
        )?;
        self.pending.drain(..complete_samples);
        Ok(())
    }
}

/// Encode complete 10 ms frames, reusing the caller's packet buffers: each
/// existing packet vector is cleared and refilled instead of a fresh `Vec`
/// being allocated and the encoded slice copied into it.
fn encode_frames_into(
    encoder: &mut OpusEncoder,
    frames: &[[i16; FRAME_SAMPLES]],
    packets: &mut Vec<Vec<u8>>,
    in_place: bool,
) -> Result<(), AudioError> {
    for (index, frame) in frames.iter().enumerate() {
        let encode_packet = |encoder: &mut OpusEncoder, packet: &mut Vec<u8>| {
            let result = if in_place {
                encoder.encode_into_in_place(
                    FrameSize::Ms10,
                    frame,
                    160,
                    EncodeOptions::default(),
                    packet,
                )
            } else {
                encoder.encode_into(
                    FrameSize::Ms10,
                    frame,
                    160,
                    EncodeOptions::default(),
                    packet,
                )
            };
            result.map_err(|error| AudioError::Codec(error.to_string()))
        };
        if let Some(packet) = packets.get_mut(index) {
            encode_packet(encoder, packet)?;
        } else {
            // Growing the outer vector (and its buffer table) is amortized.
            let mut packet = Vec::with_capacity(160);
            encode_packet(encoder, &mut packet)?;
            packets.push(packet);
        }
    }
    // Callers normally drain `packets` after writing; trim any left over from
    // an earlier, longer block so the reused buffers stay valid next time.
    packets.truncate(frames.len());
    Ok(())
}

/// One decoder per remote SSRC. Late/duplicate RTP packets are discarded using
/// wrap-aware sequence arithmetic. Loss resets prediction and marks PCM discontinuity.
pub struct OpusPlaybackReceiver {
    // Boxed so per-packet `spawn_blocking` handoffs move a pointer instead of
    // the 34 KB decoder state.
    decoder: Box<OpusDecoder>,
    queue: Arc<AudioQueue>,
    last_sequence: Option<u16>,
}
impl OpusPlaybackReceiver {
    pub fn new(queue: Arc<AudioQueue>) -> Result<Self, AudioError> {
        Ok(Self {
            decoder: Box::new(Self::decoder()?),
            queue,
            last_sequence: None,
        })
    }
    /// True when `sequence` is a late or duplicate packet relative to the last
    /// accepted sequence (same wrap-aware predicate the decoder uses).
    pub fn is_late_sequence(&self, sequence: u16) -> bool {
        self.last_sequence.is_some_and(|previous| {
            let delta = sequence.wrapping_sub(previous);
            delta == 0 || delta >= 0x8000
        })
    }
    fn decoder() -> Result<OpusDecoder, AudioError> {
        OpusDecoder::new(OutputRate::Khz48, PcmChannels::Stereo)
            .map_err(|error| AudioError::Codec(error.to_string()))
    }
    pub fn push_rtp(
        &mut self,
        sequence: u16,
        payload: &[u8],
        received_at: Instant,
    ) -> Result<bool, AudioError> {
        self.push_rtp_block(sequence, payload, received_at, None)
            .map(|(pushed, _)| pushed)
    }
    /// Decode one RTP packet with a caller-owned recycled PCM buffer (the
    /// buffer returned by the previous call) and push the decoded block into
    /// the playback queue; the returned buffer comes from the queue's spare
    /// pool so the next call can reuse it instead of allocating. The queued
    /// playback blocks are never consumed here — only the playback worker pops
    /// them. Late/duplicate packets are not decoded: the caller's recycled
    /// buffer is returned unchanged so it can be passed on again.
    pub fn push_rtp_block_with_recycled(
        &mut self,
        sequence: u16,
        payload: &[u8],
        received_at: Instant,
        recycled: Option<Vec<i16>>,
    ) -> Result<(bool, Option<Vec<i16>>), AudioError> {
        self.push_rtp_block(sequence, payload, received_at, recycled)
    }
    fn push_rtp_block(
        &mut self,
        sequence: u16,
        payload: &[u8],
        received_at: Instant,
        recycled: Option<Vec<i16>>,
    ) -> Result<(bool, Option<Vec<i16>>), AudioError> {
        if payload.is_empty() || payload.len() > MAX_PACKET_BYTES {
            return Err(AudioError::InvalidPacket);
        }
        let packet = opura::Packet::parse(payload).map_err(|_| AudioError::InvalidPacket)?;
        if packet.duration_samples() > 4800 {
            return Err(AudioError::InvalidPacket);
        }
        let mut discontinuity = false;
        if let Some(previous) = self.last_sequence {
            let delta = sequence.wrapping_sub(previous);
            if delta == 0 || delta >= 0x8000 {
                return Ok((false, recycled));
            }
            if delta != 1 {
                self.decoder.reset();
                discontinuity = true;
            }
        }
        let expected = usize::from(packet.duration_samples()) * CHANNELS;
        // `decode_into_in_place` writes every sample in the returned prefix, and the
        // buffer is truncated to that prefix, so no zero-fill is needed.
        let mut pcm = match recycled {
            Some(buffer) => super::audio::resize_for_overwrite(buffer, expected),
            None => self.queue.acquire_buffer_for_overwrite(expected),
        };
        let count = self
            .decoder
            .decode_into_in_place(payload, &mut pcm)
            .map_err(|error| AudioError::Codec(error.to_string()))?;
        pcm.truncate(count);
        let block = PcmBlock::new(pcm, received_at, discontinuity)?;
        // One lock: push the block and take a recycled buffer for the next
        // decode fill, so a repeated decode never allocates while the queue
        // still owns all blocks waiting for playback.
        let next_recycled = self.queue.push_block_and_take_recycled(block)?;
        self.last_sequence = Some(sequence);
        Ok((true, next_recycled))
    }
}

#[derive(Debug)]
struct RealtimeAudioSenderMetricsInner {
    writes: CachePadded<std::sync::Mutex<VecDeque<RealtimeAudioWriteSample>>>,
    writes_count: CachePadded<AtomicUsize>,
    stale_block_drops: CachePadded<AtomicUsize>,
    stale_packet_drops: CachePadded<AtomicUsize>,
    write_errors: CachePadded<AtomicUsize>,
}

impl Default for RealtimeAudioSenderMetricsInner {
    fn default() -> Self {
        Self {
            writes: CachePadded(std::sync::Mutex::new(VecDeque::with_capacity(
                MAX_RECORDED_WRITES,
            ))),
            writes_count: CachePadded(AtomicUsize::new(0)),
            stale_block_drops: CachePadded(AtomicUsize::new(0)),
            stale_packet_drops: CachePadded(AtomicUsize::new(0)),
            write_errors: CachePadded(AtomicUsize::new(0)),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RealtimeAudioSenderMetrics {
    inner: Arc<RealtimeAudioSenderMetricsInner>,
}

#[derive(Clone, Debug, Default)]
pub struct RealtimeAudioSenderMetricsSnapshot {
    pub writes: Vec<RealtimeAudioWriteSample>,
    pub stale_block_drops: u64,
    pub stale_packet_drops: u64,
    pub write_errors: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealtimeAudioWriteSample {
    pub captured_to_write_age_ns: u64,
    pub write_duration_ns: u64,
}

impl RealtimeAudioSenderMetrics {
    pub fn snapshot(&self) -> RealtimeAudioSenderMetricsSnapshot {
        let writes = {
            let guard = self
                .inner
                .writes
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut out = Vec::with_capacity(guard.len());
            let (s1, s2) = guard.as_slices();
            out.extend_from_slice(s1);
            out.extend_from_slice(s2);
            out
        };
        RealtimeAudioSenderMetricsSnapshot {
            writes,
            stale_block_drops: self.inner.stale_block_drops.0.load(Ordering::Acquire) as u64,
            stale_packet_drops: self.inner.stale_packet_drops.0.load(Ordering::Acquire) as u64,
            write_errors: self.inner.write_errors.0.load(Ordering::Acquire) as u64,
        }
    }

    /// Number of successful RTP sample writes recorded so far.
    pub fn writes_count(&self) -> usize {
        self.inner.writes_count.0.load(Ordering::Acquire)
    }

    /// Return stale block, stale packet, and write error counts without copying samples.
    pub fn drop_counts(&self) -> (usize, usize, usize) {
        (
            self.inner.stale_block_drops.0.load(Ordering::Acquire),
            self.inner.stale_packet_drops.0.load(Ordering::Acquire),
            self.inner.write_errors.0.load(Ordering::Acquire),
        )
    }

    #[cfg(test)]
    pub(crate) fn record_for_test(&self, age_ns: u64, duration_ns: u64) {
        self.record(RealtimeAudioWriteSample {
            captured_to_write_age_ns: age_ns,
            write_duration_ns: duration_ns,
        });
    }

    fn record(&self, sample: RealtimeAudioWriteSample) {
        let mut writes = self
            .inner
            .writes
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if writes.len() == MAX_RECORDED_WRITES {
            writes.pop_front();
        }
        writes.push_back(sample);
        drop(writes);
        self.inner.writes_count.0.fetch_add(1, Ordering::Release);
    }

    fn record_stale_block_drop(&self) {
        self.inner
            .stale_block_drops
            .0
            .fetch_add(1, Ordering::Release);
    }

    fn record_stale_packet_drop(&self) {
        self.inner
            .stale_packet_drops
            .0
            .fetch_add(1, Ordering::Release);
    }

    fn record_write_error(&self) {
        self.inner.write_errors.0.fetch_add(1, Ordering::Release);
    }
}

pub struct RealtimeAudioSender {
    queue: Arc<AudioQueue>,
    track: Arc<TrackLocalStaticSample>,
    ssrc: u32,
    payload_type: u8,
    maximum_age: Duration,
    encoder: Option<OpusPcmEncoder>,
    metrics: Option<RealtimeAudioSenderMetrics>,
    audio_tap: Option<Arc<AudioObservationTap>>,
}
impl RealtimeAudioSender {
    pub fn new(
        queue: Arc<AudioQueue>,
        track: Arc<TrackLocalStaticSample>,
        ssrc: u32,
        payload_type: u8,
        maximum_age: Duration,
    ) -> Result<Self, AudioError> {
        if !(96..=127).contains(&payload_type) || maximum_age.is_zero() {
            return Err(AudioError::InvalidPacket);
        }
        Ok(Self {
            queue,
            track,
            ssrc,
            payload_type,
            maximum_age,
            encoder: Some(OpusPcmEncoder::new()?),
            metrics: None,
            audio_tap: None,
        })
    }

    /// Attach optional per-packet measurements. Leave unset on production paths
    /// that do not need timing samples.
    pub fn with_metrics(mut self, metrics: RealtimeAudioSenderMetrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Tap captured PCM into the model audio observation buffer.
    pub fn with_audio_tap(mut self, tap: Arc<AudioObservationTap>) -> Self {
        self.audio_tap = Some(tap);
        self
    }
    /// Blocking capture waits and Opus encoding run on a dedicated named OS
    /// thread (`multicu-audio-sender`) so OpenH264 bursts on Tokio's blocking
    /// pool cannot preempt 10 ms real-time audio. Queues remain bounded and
    /// cancellation stops and joins the worker cleanly.
    pub async fn run(mut self, cancellation: CancellationToken) -> Result<(), AudioError> {
        if !self
            .track
            .track()
            .await
            .ssrcs()
            .any(|ssrc| ssrc == self.ssrc)
        {
            return Err(AudioError::Device(format!(
                "audio track has no binding for SSRC {}",
                self.ssrc
            )));
        }
        let mut encoder = self.encoder.take().expect("owned audio encoder");
        let queue = Arc::clone(&self.queue);
        let maximum_age = self.maximum_age;
        let worker_cancellation = cancellation.clone();
        let metrics = self.metrics.clone();
        let audio_tap = self.audio_tap.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        // Declare `guard` BEFORE `encoded_rx` so reverse drop order on future
        // abort/panic ALWAYS drops `encoded_rx` first (unblocking any
        // `encoded_tx.blocking_send(...)`) before `guard` joins the worker.
        let mut guard = AudioSenderThreadGuard { stop, join: None };
        let reset_encoder = Arc::new(AtomicBool::new(false));
        let worker_reset = Arc::clone(&reset_encoder);
        let (encoded_tx, mut encoded_rx) = tokio::sync::mpsc::channel::<
            Result<EncodedAudioBatch, AudioError>,
        >(ENCODED_BATCH_QUEUE_DEPTH);
        let (recycle_tx, recycle_rx) =
            std_mpsc::sync_channel::<EncodedAudioBatch>(ENCODED_BATCH_QUEUE_DEPTH);
        let worker_recycle_tx = recycle_tx.clone();

        let handle = std::thread::Builder::new()
            .name("multicu-audio-sender".into())
            .spawn(move || {
                let mut finished_pcm: Option<Vec<i16>> = None;
                while !worker_stop.load(Ordering::Acquire) && !worker_cancellation.is_cancelled() {
                    if worker_reset.swap(false, Ordering::AcqRel)
                        && let Err(error) = encoder.reset()
                    {
                        let _ = encoded_tx.blocking_send(Err(error));
                        return;
                    }
                    if let Some(buf) = finished_pcm.take() {
                        queue.recycle_buffer(buf);
                    }
                    let Some(block) = queue.pop(AUDIO_POP_TIMEOUT) else {
                        if queue.is_closed() {
                            return;
                        }
                        continue;
                    };
                    if worker_stop.load(Ordering::Acquire) || worker_cancellation.is_cancelled() {
                        queue.recycle_buffer(block.into_samples());
                        return;
                    }
                    if block.captured_at.elapsed() > maximum_age {
                        if let Some(metrics) = &metrics {
                            metrics.record_stale_block_drop();
                        }
                        finished_pcm = Some(block.into_samples());
                        if let Err(error) = encoder.reset() {
                            let _ = encoded_tx.blocking_send(Err(error));
                            return;
                        }
                        continue;
                    }
                    let captured_at = block.captured_at;
                    let mut batch = recycle_rx.try_recv().unwrap_or_else(|_| EncodedAudioBatch::new());
                    batch.captured_at = captured_at;
                    let encode_result = encoder.encode_flat_into(
                        &block,
                        &mut batch.payload,
                        &mut batch.packet_lens,
                    );
                    if encode_result.is_ok()
                        && let Some(tap) = &audio_tap
                    {
                        // Push to the observation tap only after Opus encoding
                        // so an `observe` WAV snapshot never stalls the 10 ms path.
                        tap.push_stereo(block.samples());
                    }
                    // Carry the finished PCM buffer to the next fused pop.
                    finished_pcm = Some(block.into_samples());
                    if let Err(error) = encode_result {
                        let _ = encoded_tx.blocking_send(Err(error));
                        return;
                    }
                    if batch.packet_lens.is_empty() {
                        let _ = worker_recycle_tx.try_send(batch);
                        continue;
                    }
                    if encoded_tx.blocking_send(Ok(batch)).is_err() {
                        return;
                    }
                }
                if let Some(buf) = finished_pcm {
                    queue.recycle_buffer(buf);
                }
            })
            .map_err(|error| AudioError::Worker(format!("spawn audio sender thread: {error}")))?;
        guard.join = Some(handle);

        let mut slab = BytesMut::with_capacity(RTP_PACKET_SLAB_BYTES);
        let result = loop {
            let received = tokio::select! {
                _ = cancellation.cancelled() => break Ok(()),
                item = encoded_rx.recv() => item,
            };
            let Some(batch) = received else {
                break Ok(());
            };
            let mut batch = match batch {
                Ok(batch) => batch,
                Err(error) => break Err(error),
            };
            let captured_at = batch.captured_at;
            let mut write_error: Option<AudioError> = None;
            let mut offset = 0usize;
            for &pkt_len in &batch.packet_lens {
                let pkt_bytes = &batch.payload[offset..offset + pkt_len];
                offset += pkt_len;
                // One QPC read serves freshness check, Sample timestamp, and
                // write latency start instead of four separate Instant::now().
                let now = Instant::now();
                let age = now.saturating_duration_since(captured_at);
                if age > self.maximum_age {
                    if let Some(metrics) = &self.metrics {
                        metrics.record_stale_packet_drop();
                    }
                    reset_encoder.store(true, Ordering::Release);
                    break;
                }
                if slab.capacity() < pkt_len {
                    slab.reserve(RTP_PACKET_SLAB_BYTES.max(pkt_len));
                }
                slab.extend_from_slice(pkt_bytes);
                let data: Bytes = slab.split_to(pkt_len).freeze();
                let sample = Sample {
                    data,
                    duration: FRAME_DURATION,
                    ..Sample::new(now)
                };
                let result = tokio::select! {
                    _ = cancellation.cancelled() => break,
                    result = self.track.write_sample(self.ssrc, self.payload_type, &sample, &[]) => result,
                };
                if let Err(error) = result {
                    if let Some(metrics) = &self.metrics {
                        metrics.record_write_error();
                    }
                    write_error = Some(AudioError::Device(format!("audio RTP: {error}")));
                    break;
                }
                if let Some(metrics) = &self.metrics {
                    metrics.record(RealtimeAudioWriteSample {
                        captured_to_write_age_ns: age.as_nanos().min(u64::MAX as u128) as u64,
                        write_duration_ns: now.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    });
                }
            }
            batch.clear();
            let _ = recycle_tx.try_send(batch);
            if let Some(error) = write_error {
                break Err(error);
            }
            if cancellation.is_cancelled() {
                break Ok(());
            }
        };

        // Drop the receiver before joining so any blocked `blocking_send`
        // wakes immediately on shutdown.
        drop(encoded_rx);
        guard.stop.store(true, Ordering::Release);
        let _ = tokio::task::spawn_blocking(move || guard.stop_and_join()).await;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_flat_into_matches_encode_and_preserves_capacity() {
        let mut flat_enc = OpusPcmEncoder::new().unwrap();
        let mut vec_enc = OpusPcmEncoder::new().unwrap();
        let samples: Vec<i16> = (0..FRAME_SAMPLES * 2)
            .map(|i| ((i * 73) % 10_000) as i16)
            .collect();
        let block = PcmBlock::new(samples, Instant::now(), false).unwrap();

        let expected = vec_enc.encode(&block).unwrap();
        let mut payload = Vec::with_capacity(512);
        let mut lens = Vec::with_capacity(4);
        flat_enc
            .encode_flat_into(&block, &mut payload, &mut lens)
            .unwrap();
        assert_eq!(lens.len(), expected.len());
        let mut off = 0usize;
        for (pkt, &len) in expected.iter().zip(&lens) {
            assert_eq!(&payload[off..off + len], pkt.as_slice());
            off += len;
        }
        assert_eq!(off, payload.len());
        assert!(payload.capacity() >= 512);
    }

    #[test]
    fn audio_sender_metrics_ring_bounds_writes_without_dropping_counts() {
        let metrics = RealtimeAudioSenderMetrics::default();
        for i in 0..(MAX_RECORDED_WRITES + 40) as u64 {
            metrics.record_for_test(i * 10, i);
        }
        assert_eq!(metrics.writes_count(), MAX_RECORDED_WRITES + 40);
        let snap = metrics.snapshot();
        assert_eq!(snap.writes.len(), MAX_RECORDED_WRITES);
        assert_eq!(snap.writes.first().unwrap().write_duration_ns, 40);
        assert_eq!(
            snap.writes.last().unwrap().write_duration_ns,
            (MAX_RECORDED_WRITES + 39) as u64
        );
    }

    #[tokio::test]
    async fn aborting_audio_sender_while_channel_full_does_not_deadlock() {
        use rtc::{
            media_stream::MediaStreamTrack,
            rtp_transceiver::rtp_sender::{
                RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
            },
        };
        use std::future::Future;

        let track = Arc::new(
            TrackLocalStaticSample::new(
                Instant::now(),
                MediaStreamTrack::new(
                    "audio-abort-stream".into(),
                    "audio-abort-track".into(),
                    "audio".into(),
                    RtpCodecKind::Audio,
                    vec![RTCRtpEncodingParameters {
                        rtp_coding_parameters: RTCRtpCodingParameters {
                            ssrc: Some(55),
                            ..Default::default()
                        },
                        codec: RTCRtpCodec {
                            mime_type: "audio/opus".into(),
                            clock_rate: 48_000,
                            channels: 2,
                            ..Default::default()
                        },
                        ..Default::default()
                    }],
                ),
            )
            .unwrap(),
        );
        let queue = Arc::new(AudioQueue::new(16).unwrap());
        let sender =
            RealtimeAudioSender::new(Arc::clone(&queue), track, 55, 111, Duration::from_secs(5))
                .unwrap();
        let token = CancellationToken::new();
        let mut fut = Box::pin(sender.run(token.clone()));
        // Poll once to spawn `multicu-audio-sender`, then fill the bounded
        // channel (depth 4) with > 4 blocks without polling `fut` again.
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        for _ in 0..8 {
            queue
                .push(PcmBlock::new(vec![100i16; FRAME_SAMPLES], Instant::now(), false).unwrap())
                .unwrap();
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
        // Dropping `fut` must drop `encoded_rx` BEFORE `guard` joins worker.
        let drop_done = tokio::task::spawn_blocking(move || drop(fut));
        tokio::time::timeout(Duration::from_secs(2), drop_done)
            .await
            .expect("dropping audio sender future timed out (deadlock)")
            .unwrap();
        assert!(!token.is_cancelled());
    }
}
