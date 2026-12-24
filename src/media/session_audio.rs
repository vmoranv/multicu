//! Session ownership for native audio devices and negotiated Opus transport.

use std::{
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicU32, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use rtc::rtp_transceiver::rtp_sender::RtpCodecKind;
use tokio::{
    sync::{mpsc, oneshot},
    task::{JoinHandle, JoinSet},
};
use tokio_util::sync::CancellationToken;
use webrtc::media_stream::{
    Track,
    track_local::static_sample::TrackLocalStaticSample,
    track_remote::{TrackRemote, TrackRemoteEvent},
};

use super::{
    audio::AudioQueue,
    observation::AudioObservationTap,
    realtime_audio::{OpusPlaybackReceiver, RealtimeAudioSender, RealtimeAudioSenderMetrics},
    wasapi::{CaptureSource, WasapiWorker},
};
use crate::realtime::session::{AudioCaptureSource, SessionMediaOptions};

const QUEUE_BLOCKS: usize = 4;
const MAX_AUDIO_AGE: Duration = Duration::from_millis(150);

/// The SSRC and payload type must come from the negotiated sender parameters.
/// The track's codec capability alone does not contain a payload type.
#[derive(Clone, Copy, Debug)]
pub struct AudioSenderBinding {
    pub ssrc: u32,
    pub payload_type: u8,
}

struct AudioLifetime {
    cancellation: CancellationToken,
    queues: Vec<Arc<AudioQueue>>,
}
impl Drop for AudioLifetime {
    fn drop(&mut self) {
        self.cancellation.cancel();
        for queue in &self.queues {
            queue.close();
        }
    }
}

#[derive(Default)]
struct Devices(Vec<WasapiWorker>);
impl Devices {
    fn request_stop(&self) {
        for worker in &self.0 {
            worker.request_stop();
        }
    }
    fn stop_inner(&mut self) -> Result<(), String> {
        self.request_stop();
        let mut failure = None;
        // Every device is stopped, even when an earlier device reports failure.
        for worker in std::mem::take(&mut self.0) {
            match worker.stop() {
                Ok(stats) => tracing::debug!(?stats, "session audio device stopped"),
                Err(error) => {
                    failure.get_or_insert_with(|| error.to_string());
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for Devices {
    fn drop(&mut self) {
        if let Err(error) = self.stop_inner() {
            tracing::warn!(%error, "native audio cleanup failed");
        }
    }
}

trait DeviceState: Send + 'static {
    fn is_finished(&self) -> bool;
    fn stop(self) -> Result<(), String>;
}
impl DeviceState for Devices {
    fn is_finished(&self) -> bool {
        self.0.iter().any(WasapiWorker::is_finished)
    }
    fn stop(mut self) -> Result<(), String> {
        self.stop_inner()
    }
}

struct CancelStartup(Option<CancellationToken>);
impl Drop for CancelStartup {
    fn drop(&mut self) {
        if let Some(token) = self.0.take() {
            token.cancel();
        }
    }
}

/// The blocking owner retains capacity through initialization and native joins,
/// even if its awaiting initializer or async supervisor is dropped. Devices
/// never cross into an async task, so their fallback Drop can safely join.
async fn start_native_devices<G, D, F>(
    cancellation: CancellationToken,
    capacity_guard: G,
    initialize: F,
) -> Result<JoinHandle<Result<(), String>>, String>
where
    G: Send + 'static,
    D: DeviceState,
    F: FnOnce() -> Result<D, String> + Send + 'static,
{
    let mut startup = CancelStartup(Some(cancellation.clone()));
    let (ready_tx, mut ready_rx) = mpsc::channel(1);
    let worker_token = cancellation.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let _capacity_guard = capacity_guard;
        if worker_token.is_cancelled() {
            let error = "audio startup cancelled".to_string();
            let _ = ready_tx.try_send(Err(error.clone()));
            return Err(error);
        }
        let devices = match initialize() {
            Ok(devices) => devices,
            Err(error) => {
                // Publish the error before signalling cancellation so the biased
                // startup select reports it instead of "audio startup cancelled".
                let _ = ready_tx.try_send(Err(error.clone()));
                worker_token.cancel();
                return Err(error);
            }
        };
        if ready_tx.try_send(Ok(())).is_err() {
            worker_token.cancel();
        }
        // Wake on cancellation via a watcher; the bounded condvar wait covers a
        // device thread exiting on its own without a 10 ms polling loop.
        let gate = Arc::new((Mutex::new(()), Condvar::new()));
        let watcher_gate = Arc::clone(&gate);
        let watcher_token = worker_token.clone();
        let watcher = tokio::spawn(async move {
            watcher_token.cancelled().await;
            let _guard = watcher_gate
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            watcher_gate.1.notify_all();
        });
        let result = loop {
            if worker_token.is_cancelled() {
                break Ok(());
            }
            if devices.is_finished() {
                break Err("native audio worker stopped before cancellation".into());
            }
            let guard = gate.0.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = gate
                .1
                .wait_timeout(guard, Duration::from_millis(50))
                .unwrap_or_else(PoisonError::into_inner);
        };
        watcher.abort();
        worker_token.cancel();
        match (result, devices.stop()) {
            (Err(error), Err(cleanup)) => Err(format!("{error}; device failure: {cleanup}")),
            (Err(error), _) | (_, Err(error)) => Err(error),
            _ => Ok(()),
        }
    });
    tokio::select! {
        biased;
        ready = ready_rx.recv() => ready.ok_or("audio startup worker stopped")??,
        _ = cancellation.cancelled() => return Err("audio startup cancelled".into()),
    }
    startup.0.take();
    Ok(worker)
}

/// Attach explicit capture/playback options to one session. Device work and
/// decoding run on blocking workers. The returned supervisor owns every device
/// and reports failures only after requesting cancellation and cleanup.
///
/// `binding` is required only for capture and is supplied by the signaling
/// coordinator after negotiation; no codec payload type is guessed here.
pub async fn attach_audio<G>(
    options: SessionMediaOptions,
    audio_track: Arc<TrackLocalStaticSample>,
    remote_tracks: mpsc::Receiver<Arc<dyn TrackRemote>>,
    cancellation: CancellationToken,
    binding: Option<AudioSenderBinding>,
    capacity_guard: G,
) -> Result<Vec<JoinHandle<Result<(), String>>>, String>
where
    G: Clone + Send + 'static,
{
    attach_audio_with_metrics(
        options,
        audio_track,
        remote_tracks,
        cancellation,
        binding,
        capacity_guard,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn attach_audio_with_metrics<G>(
    options: SessionMediaOptions,
    audio_track: Arc<TrackLocalStaticSample>,
    remote_tracks: mpsc::Receiver<Arc<dyn TrackRemote>>,
    cancellation: CancellationToken,
    binding: Option<AudioSenderBinding>,
    capacity_guard: G,
    metrics: Option<RealtimeAudioSenderMetrics>,
    audio_tap: Option<Arc<AudioObservationTap>>,
) -> Result<Vec<JoinHandle<Result<(), String>>>, String>
where
    G: Clone + Send + 'static,
{
    let mut lifetime = AudioLifetime {
        cancellation: cancellation.clone(),
        queues: Vec::new(),
    };
    if cancellation.is_cancelled() {
        return Err("audio startup cancelled".into());
    }
    let capture_source = match options.audio_capture {
        AudioCaptureSource::Disabled => None,
        AudioCaptureSource::SystemLoopback => Some(CaptureSource::Loopback),
        AudioCaptureSource::Microphone => Some(CaptureSource::Microphone),
    };
    let mut sender = None;
    let capture_queue = if capture_source.is_some() {
        let binding = binding.ok_or("negotiated audio sender binding is required")?;
        if audio_track.kind().await != RtpCodecKind::Audio
            || !audio_track.ssrcs().await.contains(&binding.ssrc)
        {
            return Err("audio sender binding does not match the local audio track".into());
        }
        let codec = audio_track
            .codec(binding.ssrc)
            .await
            .ok_or("audio sender codec is absent")?;
        if !codec.mime_type.eq_ignore_ascii_case("audio/opus")
            || codec.clock_rate != 48_000
            || codec.channels != 2
        {
            return Err("capture requires negotiated stereo Opus at 48 kHz".into());
        }
        let queue = Arc::new(AudioQueue::new(QUEUE_BLOCKS).map_err(|e| e.to_string())?);
        let mut new_sender = RealtimeAudioSender::new(
            Arc::clone(&queue),
            audio_track,
            binding.ssrc,
            binding.payload_type,
            MAX_AUDIO_AGE,
        )
        .map_err(|e| e.to_string())?;
        if let Some(metrics) = metrics {
            new_sender = new_sender.with_metrics(metrics);
        }
        if let Some(tap) = audio_tap {
            new_sender = new_sender.with_audio_tap(tap);
        }
        sender = Some(new_sender);
        lifetime.queues.push(Arc::clone(&queue));
        Some(queue)
    } else {
        None
    };
    let playback_queue = if options.audio_playback {
        let queue = Arc::new(AudioQueue::new(QUEUE_BLOCKS).map_err(|e| e.to_string())?);
        lifetime.queues.push(Arc::clone(&queue));
        Some(queue)
    } else {
        None
    };
    let worker_playback_queue = playback_queue.clone();
    let worker_cancellation = cancellation.clone();
    let capture_queue_for_devices = capture_queue;
    let mut devices = if capture_source.is_some() || worker_playback_queue.is_some() {
        Some(
            start_native_devices(cancellation.clone(), capacity_guard.clone(), move || {
                let mut devices = Devices::default();
                let startup: Result<(), String> = (|| {
                    if let (Some(source), Some(queue)) = (capture_source, capture_queue_for_devices)
                    {
                        devices
                            .0
                            .push(WasapiWorker::capture(source, queue).map_err(|e| e.to_string())?);
                    }
                    if worker_cancellation.is_cancelled() {
                        return Err("audio startup cancelled".into());
                    }
                    if let Some(queue) = worker_playback_queue {
                        devices
                            .0
                            .push(WasapiWorker::playback(queue).map_err(|e| e.to_string())?);
                    }
                    if worker_cancellation.is_cancelled() {
                        return Err("audio startup cancelled".into());
                    }
                    Ok(())
                })();
                match startup {
                    Ok(()) => Ok(devices),
                    Err(error) => {
                        let _ = devices.stop_inner();
                        Err(error)
                    }
                }
            })
            .await?,
        )
    } else {
        None
    };

    let task = tokio::spawn(async move {
        let mut jobs = JoinSet::new();
        if let Some(sender) = sender {
            let sender_cancel = cancellation.clone();
            jobs.spawn(async move { sender.run(sender_cancel).await.map_err(|e| e.to_string()) });
        }
        let receiver_cancel = cancellation.clone();
        jobs.spawn(receive_audio(
            remote_tracks,
            playback_queue,
            receiver_cancel,
            capacity_guard,
        ));
        let mut native_result = None;
        let mut native_completed = false;
        let result = {
            match devices.as_mut() {
                Some(devices) => tokio::select! {
                    biased;
                    _ = cancellation.cancelled() => Ok(()),
                    joined = devices => {
                        native_completed = true;
                        let result = joined.map_err(|e| format!("audio device owner: {e}")).and_then(|r| r);
                        native_result = Some(result.clone());
                        result
                    },
                    joined = jobs.join_next() => {
                        if cancellation.is_cancelled() { Ok(()) } else { match joined {
                            Some(Ok(Err(error))) => Err(error),
                            Some(Err(error)) => Err(format!("audio task: {error}")),
                            _ => Err("audio pipeline stopped before cancellation".into()),
                        } }
                    },
                },
                None => tokio::select! {
                    biased;
                    _ = cancellation.cancelled() => Ok(()),
                    joined = jobs.join_next() => {
                        if cancellation.is_cancelled() { Ok(()) } else { match joined {
                            Some(Ok(Err(error))) => Err(error),
                            Some(Err(error)) => Err(format!("audio task: {error}")),
                            _ => Err("audio pipeline stopped before cancellation".into()),
                        } }
                    },
                },
            }
        };
        drop(lifetime);
        jobs.shutdown().await;
        let cleanup = match native_result {
            Some(result) => result,
            None if native_completed => Ok(()),
            None => match devices {
                Some(devices) => devices
                    .await
                    .map_err(|error| format!("audio cleanup worker: {error}"))?,
                None => Ok(()),
            },
        };
        match (result, cleanup) {
            (Err(error), Err(cleanup)) => Err(format!("{error}; device failure: {cleanup}")),
            (Err(error), _) | (_, Err(error)) => Err(error),
            _ => Ok(()),
        }
    });
    Ok(vec![task])
}

const DECODE_QUEUE_DEPTH: usize = 4;
const NO_SEQUENCE: u32 = u32::MAX;

struct DecodePacket {
    sequence: u16,
    payload: Bytes,
    received_at: Instant,
}

struct PersistentAudioDecoder {
    tx: Option<std_mpsc::SyncSender<DecodePacket>>,
    error_rx: oneshot::Receiver<String>,
    last_sequence: Arc<AtomicU32>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl PersistentAudioDecoder {
    fn spawn<G>(playback: Arc<AudioQueue>, capacity_guard: G) -> Result<Self, String>
    where
        G: Send + 'static,
    {
        let mut decoder = OpusPlaybackReceiver::new(playback).map_err(|e| e.to_string())?;
        let (tx, rx) = std_mpsc::sync_channel::<DecodePacket>(DECODE_QUEUE_DEPTH);
        let (error_tx, error_rx) = oneshot::channel::<String>();
        let last_sequence = Arc::new(AtomicU32::new(NO_SEQUENCE));
        let worker_last_seq = Arc::clone(&last_sequence);
        let join = std::thread::Builder::new()
            .name("multicu-audio-decoder".into())
            .spawn(move || {
                let _capacity_guard = capacity_guard;
                let mut recycled_pcm: Option<Vec<i16>> = None;
                while let Ok(pkt) = rx.recv() {
                    match decoder.push_rtp_block_with_recycled(
                        pkt.sequence,
                        &pkt.payload,
                        pkt.received_at,
                        recycled_pcm.take(),
                    ) {
                        Ok((decoded, next_recycled)) => {
                            recycled_pcm = next_recycled;
                            if decoded {
                                worker_last_seq.store(u32::from(pkt.sequence), Ordering::Release);
                            }
                        }
                        Err(error) => {
                            let _ = error_tx.send(error.to_string());
                            return;
                        }
                    }
                }
            })
            .map_err(|error| format!("spawn audio decoder thread: {error}"))?;
        Ok(Self {
            tx: Some(tx),
            error_rx,
            last_sequence,
            join: Some(join),
        })
    }

    #[inline]
    fn is_late_sequence(&self, sequence: u16) -> bool {
        let prev = self.last_sequence.load(Ordering::Acquire);
        if prev == NO_SEQUENCE {
            return false;
        }
        let delta = sequence.wrapping_sub(prev as u16);
        delta == 0 || delta >= 0x8000
    }

    async fn shutdown(mut self) {
        self.tx.take();
        if let Some(join) = self.join.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = join.join();
            })
            .await;
        }
    }
}

impl Drop for PersistentAudioDecoder {
    fn drop(&mut self) {
        // Dropping `tx` wakes and terminates the decoder thread so it releases
        // its `capacity_guard` even if the async task is aborted before `shutdown`.
        self.tx.take();
    }
}

async fn receive_audio<G>(
    mut tracks: mpsc::Receiver<Arc<dyn TrackRemote>>,
    playback: Option<Arc<AudioQueue>>,
    cancellation: CancellationToken,
    capacity_guard: G,
) -> Result<(), String>
where
    G: Clone + Send + 'static,
{
    let Some(playback) = playback else {
        // Drain notifications even without playback so optional inbound media
        // cannot fill the session's bounded track notification queue.
        loop {
            tokio::select! {
                _ = cancellation.cancelled() => return Ok(()),
                track = tracks.recv() => { if track.is_none() { return Err("remote track source closed".into()); } },
            }
        }
    };
    let mut active: Option<(Arc<dyn TrackRemote>, u32)> = None;
    let mut decoder = PersistentAudioDecoder::spawn(playback, capacity_guard)?;
    let mut tracks_open = true;
    let result = loop {
        tokio::select! {
            _ = cancellation.cancelled() => break Ok(()),
            err = &mut decoder.error_rx => {
                break match err {
                    Ok(msg) => Err(msg),
                    Err(_) => Err("audio decode worker stopped unexpectedly".into()),
                };
            },
            track = tracks.recv(), if tracks_open => {
                let Some(track) = track else {
                    tracks_open = false;
                    if active.is_none() { break Err("remote track source closed".into()); }
                    continue;
                };
                if track.kind().await != RtpCodecKind::Audio { continue; }
                if active.is_some() { break Err("only one remote Opus track is supported".into()); }
                let ssrcs = track.ssrcs().await;
                if ssrcs.len() != 1 { break Err("remote audio must have exactly one SSRC".into()); }
                let ssrc = ssrcs[0];
                let codec = match track.codec(ssrc).await {
                    Some(codec) => codec,
                    None => break Err("remote audio codec is absent".into()),
                };
                if !codec.mime_type.eq_ignore_ascii_case("audio/opus")
                    || codec.clock_rate != 48_000 || !(1..=2).contains(&codec.channels) {
                    break Err("remote playback requires Opus at 48 kHz".into());
                }
                active = Some((track, ssrc));
            },
            event = async { active.as_ref().expect("active track").0.poll().await }, if active.is_some() => {
                match event {
                    Some(TrackRemoteEvent::OnRtpPacket(packet)) => {
                        if packet.header.ssrc != active.as_ref().expect("active track").1 {
                            break Err("remote audio SSRC changed".into());
                        }
                        // Late or duplicate packets decode nothing; check the
                        // wrap-aware predicate on the async side to skip the
                        // channel handoff completely.
                        if decoder.is_late_sequence(packet.header.sequence_number) {
                            continue;
                        }
                        let pkt = DecodePacket {
                            sequence: packet.header.sequence_number,
                            payload: packet.payload,
                            received_at: Instant::now(),
                        };
                        let Some(tx) = decoder.tx.as_ref() else {
                            break Err("audio decode worker closed".into());
                        };
                        match tx.try_send(pkt) {
                            Ok(()) => {}
                            Err(std_mpsc::TrySendError::Full(pkt)) => {
                                // Rare backpressure: offload the blocking send so
                                // the async executor never stalls.
                                let tx = tx.clone();
                                let send = tokio::task::spawn_blocking(move || tx.send(pkt));
                                tokio::select! {
                                    _ = cancellation.cancelled() => break Ok(()),
                                    res = send => {
                                        if res.map_err(|e| format!("audio decode send: {e}"))?.is_err() {
                                            break Err("audio decode worker stopped".into());
                                        }
                                    }
                                }
                            }
                            Err(std_mpsc::TrySendError::Disconnected(_)) => {
                                break match decoder.error_rx.try_recv() {
                                    Ok(msg) => Err(msg),
                                    Err(_) => Err("audio decode worker stopped".into()),
                                };
                            }
                        }
                    },
                    Some(TrackRemoteEvent::OnError | TrackRemoteEvent::OnEnding | TrackRemoteEvent::OnEnded) | None => {
                        break Err("remote audio track ended before cancellation".into());
                    },
                    _ => {},
                }
            },
        }
    };
    decoder.shutdown().await;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::WindowId;
    use rtc::{
        media_stream::MediaStreamTrack,
        rtp_transceiver::rtp_sender::{
            RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters,
        },
    };
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as sync_mpsc,
    };
    use tokio::sync::Semaphore;

    fn track() -> Arc<TrackLocalStaticSample> {
        Arc::new(
            TrackLocalStaticSample::new(
                Instant::now(),
                MediaStreamTrack::new(
                    "audio-test-stream".into(),
                    "audio-test-track".into(),
                    "audio".into(),
                    RtpCodecKind::Audio,
                    vec![RTCRtpEncodingParameters {
                        rtp_coding_parameters: RTCRtpCodingParameters {
                            ssrc: Some(43),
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
        )
    }
    fn options(source: AudioCaptureSource) -> SessionMediaOptions {
        SessionMediaOptions {
            window_id: WindowId::parse("audio-test".into()).unwrap(),
            audio_capture: source,
            audio_playback: false,
        }
    }

    struct TestDevices {
        finished: Arc<AtomicBool>,
        stopped: Arc<AtomicUsize>,
        cleanup_started: sync_mpsc::Sender<()>,
        cleanup_release: sync_mpsc::Receiver<()>,
        cleanup_failure: bool,
    }
    impl DeviceState for TestDevices {
        fn is_finished(&self) -> bool {
            self.finished.load(Ordering::Acquire)
        }
        fn stop(self) -> Result<(), String> {
            self.cleanup_started.send(()).unwrap();
            self.cleanup_release
                .recv_timeout(Duration::from_secs(3))
                .unwrap();
            self.stopped.fetch_add(1, Ordering::AcqRel);
            if self.cleanup_failure {
                Err("injected cleanup failure".into())
            } else {
                Ok(())
            }
        }
    }

    async fn wait_signal(receiver: sync_mpsc::Receiver<()>) {
        tokio::task::spawn_blocking(move || receiver.recv_timeout(Duration::from_secs(3)))
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn dropped_initializer_holds_capacity_until_native_cleanup_finishes() {
        let capacity = Arc::new(Semaphore::new(1));
        let guard = Arc::new(Arc::clone(&capacity).acquire_owned().await.unwrap());
        let token = CancellationToken::new();
        let worker_token = token.clone();
        let (init_started_tx, init_started_rx) = sync_mpsc::channel();
        let (init_release_tx, init_release_rx) = sync_mpsc::channel();
        let (cleanup_started_tx, cleanup_started_rx) = sync_mpsc::channel();
        let (cleanup_release_tx, cleanup_release_rx) = sync_mpsc::channel();
        let stopped = Arc::new(AtomicUsize::new(0));
        let device_stopped = Arc::clone(&stopped);
        let initializer = tokio::spawn(start_native_devices(worker_token, guard, move || {
            init_started_tx.send(()).unwrap();
            init_release_rx
                .recv_timeout(Duration::from_secs(3))
                .unwrap();
            Ok(TestDevices {
                finished: Arc::new(AtomicBool::new(false)),
                stopped: device_stopped,
                cleanup_started: cleanup_started_tx,
                cleanup_release: cleanup_release_rx,
                cleanup_failure: false,
            })
        }));
        wait_signal(init_started_rx).await;
        initializer.abort();
        assert!(initializer.await.unwrap_err().is_cancelled());
        assert!(token.is_cancelled());
        assert_eq!(capacity.available_permits(), 0);
        init_release_tx.send(()).unwrap();
        wait_signal(cleanup_started_rx).await;
        assert_eq!(capacity.available_permits(), 0);
        assert_eq!(stopped.load(Ordering::Acquire), 0);
        cleanup_release_tx.send(()).unwrap();
        let _permit = tokio::time::timeout(
            Duration::from_secs(3),
            Arc::clone(&capacity).acquire_owned(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(stopped.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn detached_supervisor_keeps_capacity_and_reports_native_cleanup_failure() {
        let capacity = Arc::new(Semaphore::new(1));
        let guard = Arc::new(Arc::clone(&capacity).acquire_owned().await.unwrap());
        let token = CancellationToken::new();
        let finished = Arc::new(AtomicBool::new(false));
        let device_finished = Arc::clone(&finished);
        let stopped = Arc::new(AtomicUsize::new(0));
        let device_stopped = Arc::clone(&stopped);
        let (cleanup_started_tx, cleanup_started_rx) = sync_mpsc::channel();
        let (cleanup_release_tx, cleanup_release_rx) = sync_mpsc::channel();
        let worker = start_native_devices(token.clone(), guard, move || {
            Ok(TestDevices {
                finished: device_finished,
                stopped: device_stopped,
                cleanup_started: cleanup_started_tx,
                cleanup_release: cleanup_release_rx,
                cleanup_failure: true,
            })
        })
        .await
        .unwrap();
        finished.store(true, Ordering::Release);
        wait_signal(cleanup_started_rx).await;
        assert!(token.is_cancelled());
        assert_eq!(capacity.available_permits(), 0);
        cleanup_release_tx.send(()).unwrap();
        let error = worker.await.unwrap().unwrap_err();
        assert!(error.contains("native audio worker stopped"));
        assert!(error.contains("injected cleanup failure"));
        assert_eq!(stopped.load(Ordering::Acquire), 1);
        assert_eq!(capacity.available_permits(), 1);
    }

    #[tokio::test]
    async fn initialization_failure_cancels_and_releases_capacity() {
        let capacity = Arc::new(Semaphore::new(1));
        let guard = Arc::new(Arc::clone(&capacity).acquire_owned().await.unwrap());
        let token = CancellationToken::new();
        let error = start_native_devices::<_, TestDevices, _>(token.clone(), guard, || {
            Err("injected initialization failure".into())
        })
        .await
        .unwrap_err();
        assert!(error.contains("initialization failure"));
        assert!(token.is_cancelled());
        let _permit = tokio::time::timeout(
            Duration::from_secs(3),
            Arc::clone(&capacity).acquire_owned(),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn disabled_audio_cancels_without_opening_devices() {
        let (tx, rx) = mpsc::channel(2);
        let cancellation = CancellationToken::new();
        let tasks = attach_audio(
            options(AudioCaptureSource::Disabled),
            track(),
            rx,
            cancellation.clone(),
            None,
            (),
        )
        .await
        .unwrap();
        assert!(!cancellation.is_cancelled());
        cancellation.cancel();
        for task in tasks {
            tokio::time::timeout(Duration::from_secs(1), task)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        }
        drop(tx);
    }

    #[tokio::test]
    async fn missing_or_wrong_sender_binding_fails_before_device_start() {
        for binding in [
            None,
            Some(AudioSenderBinding {
                ssrc: 99,
                payload_type: 111,
            }),
        ] {
            let (_tx, rx) = mpsc::channel(2);
            let cancellation = CancellationToken::new();
            let result = attach_audio(
                options(AudioCaptureSource::SystemLoopback),
                track(),
                rx,
                cancellation.clone(),
                binding,
                (),
            )
            .await;
            assert!(result.is_err());
            assert!(cancellation.is_cancelled());
        }
    }

    #[tokio::test]
    async fn remote_track_source_failure_cancels_the_audio_session() {
        let (tx, rx) = mpsc::channel(2);
        let cancellation = CancellationToken::new();
        let tasks = attach_audio(
            options(AudioCaptureSource::Disabled),
            track(),
            rx,
            cancellation.clone(),
            None,
            (),
        )
        .await
        .unwrap();
        drop(tx);
        for task in tasks {
            let error = tokio::time::timeout(Duration::from_secs(1), task)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err();
            assert!(error.contains("remote track source closed"));
        }
        assert!(cancellation.is_cancelled());
    }

    #[tokio::test]
    async fn persistent_audio_decoder_shuts_down_and_releases_capacity_guard() {
        let capacity = Arc::new(Semaphore::new(1));
        let guard = Arc::new(Arc::clone(&capacity).acquire_owned().await.unwrap());
        let queue = Arc::new(AudioQueue::new(2).unwrap());
        let decoder = PersistentAudioDecoder::spawn(queue, guard).unwrap();
        assert_eq!(capacity.available_permits(), 0);
        assert!(!decoder.is_late_sequence(1));
        decoder.shutdown().await;
        assert_eq!(capacity.available_permits(), 1);
    }
}
