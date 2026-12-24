//! Latest-frame H.264 sender for an already negotiated WebRTC video track.
//!
//! This adapter consumes the WGC mailbox contract; it does not own the capture
//! device, PeerConnection, signaling, or remote decoder. A session coordinator
//! creates the track, starts this sender, and cancels it before closing the peer.

use std::{
    collections::VecDeque,
    error::Error,
    fmt,
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use openh264::{
    OpenH264API, Timestamp,
    encoder::{
        BitRate, Complexity, Encoder, EncoderConfig, FrameRate, IntraFramePeriod, Profile,
        RateControlMode, UsageType,
    },
    formats::{BGRA8Source, BgraSliceU8, RGB8Source, RGBSource, YUVBuffer},
};
use rtc::media::Sample;
use tokio_util::sync::CancellationToken;
use webrtc::media_stream::track_local::{TrackLocal, static_sample::TrackLocalStaticSample};

use super::{FramePixels, FrameSnapshot, LatestFrameMailbox};

#[derive(Debug, Default)]
#[repr(align(64))]
struct CachePadded<T>(T);

const MAILBOX_WAIT: Duration = Duration::from_millis(100);
const VIDEO_CLOCK_RATE: u32 = 90_000;
/// Bounded encoded-frame queue between the dedicated `multicu-video-encoder`
/// OS thread and the async WebRTC RTP writer, allowing RTP submission to
/// overlap with next-frame capture/encode without building latency backlog.
const ENCODED_VIDEO_QUEUE_DEPTH: usize = 2;

#[derive(Debug)]
pub enum RealtimeVideoError {
    InvalidPixelLimit,
    InvalidEncodingPolicy,
    UnboundSsrc(u32),
    InvalidPayloadType(u8),
    InvalidFrameDuration,
    InvalidFrameDimensions {
        width: u32,
        height: u32,
    },
    FrameTooLarge {
        pixels: u64,
        maximum: u64,
    },
    InvalidFrameBuffer {
        expected: usize,
        actual: usize,
    },
    DimensionsChanged {
        expected: (u32, u32),
        actual: (u32, u32),
    },
    Encoder(String),
    Transport(String),
    BlockingTask(String),
}

impl fmt::Display for RealtimeVideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEncodingPolicy => f.write_str("invalid desktop H.264 policy"),
            Self::UnboundSsrc(value) => write!(f, "SSRC {value} is not bound to the video track"),
            Self::InvalidPixelLimit => f.write_str("maximum frame pixels must be positive"),
            Self::InvalidPayloadType(value) => {
                write!(f, "invalid negotiated H.264 payload type {value}")
            }
            Self::InvalidFrameDuration => {
                f.write_str("frame duration must map to a non-zero 32-bit RTP timestamp interval")
            }
            Self::InvalidFrameDimensions { width, height } => {
                write!(f, "unsupported H.264 frame dimensions {width}x{height}")
            }
            Self::FrameTooLarge { pixels, maximum } => {
                write!(f, "frame has {pixels} pixels, exceeding maximum {maximum}")
            }
            Self::InvalidFrameBuffer { expected, actual } => {
                write!(
                    f,
                    "invalid BGRA frame buffer: expected {expected} bytes, got {actual}"
                )
            }
            Self::DimensionsChanged { expected, actual } => {
                write!(
                    f,
                    "frame dimensions changed from {}x{} to {}x{}; restart the sender",
                    expected.0, expected.1, actual.0, actual.1
                )
            }
            Self::Encoder(message) => write!(f, "H.264 encoder failed: {message}"),
            Self::Transport(message) => write!(f, "WebRTC video track failed: {message}"),
            Self::BlockingTask(message) => write!(f, "frame mailbox wait failed: {message}"),
        }
    }
}

impl Error for RealtimeVideoError {}

/// Minimum slice size accepted by OpenH264's size-limited slice mode
/// (its `MAX_MACROBLOCK_SIZE_IN_BYTE` floor plus NAL header overhead).
const MIN_H264_SLICE_BYTES: u32 = 512;

/// Software fallback policy. Baseline avoids B-picture reordering; realtime
/// usage alone does not promise an end-to-end latency bound.
#[derive(Clone, Copy, Debug)]
pub struct DesktopH264Policy {
    pub bitrate_bps: u32,
    pub encoder_threads: u16,
    pub idr_interval_frames: u32,
    /// Enables size-limited slices so `encoder_threads > 1` actually runs
    /// slices in parallel; `None` keeps OpenH264's single-slice mode.
    pub max_slice_len: Option<u32>,
    /// OpenH264 rate-control mode. Timestamp mode derives the bitrate window
    /// from frame timestamps, which matches screen capture's variable frame
    /// cadence: at 1080p it avoided the rate-control frame skips and IDR
    /// spikes measured with `Bitrate` mode.
    pub rate_control_mode: RateControlMode,
}
impl Default for DesktopH264Policy {
    fn default() -> Self {
        Self {
            bitrate_bps: 8_000_000,
            encoder_threads: 4,
            idr_interval_frames: 60,
            max_slice_len: Some(4096),
            rate_control_mode: RateControlMode::Timestamp,
        }
    }
}
impl DesktopH264Policy {
    fn create_encoder(self, frame_duration: Duration) -> Result<Encoder, RealtimeVideoError> {
        if self.bitrate_bps == 0
            || self.bitrate_bps > i32::MAX as u32
            || !(1..=16).contains(&self.encoder_threads)
            || self.idr_interval_frames == 0
            || self
                .max_slice_len
                .is_some_and(|max_slice_len| max_slice_len < MIN_H264_SLICE_BYTES)
        {
            return Err(RealtimeVideoError::InvalidEncodingPolicy);
        }
        let mut config = EncoderConfig::new()
            .usage_type(UsageType::ScreenContentRealTime)
            .profile(Profile::Baseline)
            .complexity(Complexity::Low)
            .num_threads(self.encoder_threads)
            .bitrate(BitRate::from_bps(self.bitrate_bps))
            .rate_control_mode(self.rate_control_mode)
            .max_frame_rate(FrameRate::from_hz(
                (1.0 / frame_duration.as_secs_f32()).min(60.0),
            ))
            .skip_frames(true)
            .long_term_reference(false)
            .intra_frame_period(IntraFramePeriod::from_num_frames(self.idr_interval_frames));
        if let Some(max_slice_len) = self.max_slice_len {
            config = config.max_slice_len(max_slice_len);
        }
        Encoder::with_api_config(OpenH264API::from_source(), config)
            .map_err(|error| RealtimeVideoError::Encoder(error.to_string()))
    }
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct VideoFrameTiming {
    pub sequence: u64,
    pub mailbox_age: Duration,
    /// Worker scheduling, colorspace conversion and native encoding.
    pub encode_wall_time: Duration,
    /// Local submission only, not remote delivery or presentation.
    pub transport_write_time: Duration,
    pub capture_to_submit: Duration,
    pub encoded_bytes: usize,
}
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct VideoSenderSnapshot {
    pub sent_frames: u64,
    pub overwritten_frames: u64,
    pub age_drops: u64,
    pub encoder_skips: u64,
    /// Bounded to the most recent 256 frames.
    pub recent_timings: VecDeque<VideoFrameTiming>,
    /// End-to-end act-to-pixel-change for accepted actions: injection timestamp
    /// -> first frame captured after it. Bounded to the most recent 256.
    pub act_to_change_ns: VecDeque<u64>,
}
#[derive(Default)]
struct VideoTimingQueues {
    recent_timings: VecDeque<VideoFrameTiming>,
    act_to_change_ns: VecDeque<u64>,
}

#[repr(align(64))]
#[derive(Default)]
struct VideoSenderCounters {
    sent_frames: AtomicU64,
    overwritten_frames: AtomicU64,
    age_drops: AtomicU64,
    encoder_skips: AtomicU64,
}

#[derive(Default)]
pub struct VideoSenderStatistics {
    counters: VideoSenderCounters,
    timings: CachePadded<Mutex<VideoTimingQueues>>,
}

impl VideoSenderStatistics {
    pub fn snapshot(&self) -> VideoSenderSnapshot {
        let guard = self.timings.0.lock().unwrap_or_else(PoisonError::into_inner);
        VideoSenderSnapshot {
            sent_frames: self.counters.sent_frames.load(Ordering::Acquire),
            overwritten_frames: self.counters.overwritten_frames.load(Ordering::Acquire),
            age_drops: self.counters.age_drops.load(Ordering::Acquire),
            encoder_skips: self.counters.encoder_skips.load(Ordering::Acquire),
            recent_timings: guard.recent_timings.clone(),
            act_to_change_ns: guard.act_to_change_ns.clone(),
        }
    }

    fn add_overwritten(&self, count: u64) {
        self.counters
            .overwritten_frames
            .fetch_add(count, Ordering::Relaxed);
    }

    fn inc_age_drops(&self) {
        self.counters.age_drops.fetch_add(1, Ordering::Relaxed);
    }

    fn inc_encoder_skips(&self) {
        self.counters.encoder_skips.fetch_add(1, Ordering::Relaxed);
    }

    fn record_sent(&self, timing: VideoFrameTiming, act_to_change_ns: Option<u64>) {
        self.counters.sent_frames.fetch_add(1, Ordering::Release);
        let mut guard = self.timings.0.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.recent_timings.len() == 256 {
            guard.recent_timings.pop_front();
        }
        guard.recent_timings.push_back(timing);
        if let Some(ns) = act_to_change_ns {
            if guard.act_to_change_ns.len() == 256 {
                guard.act_to_change_ns.pop_front();
            }
            guard.act_to_change_ns.push_back(ns);
        }
    }
}

impl Default for VideoSenderControlInner {
    fn default() -> Self {
        Self {
            keyframe: AtomicBool::new(false),
            immediate: AtomicBool::new(false),
            waiting_for_immediate: AtomicBool::new(false),
            _pad_flags: [0; 61],
            act_injection_us: AtomicU64::new(NO_PENDING_ACT),
            _pad_act: [0; 56],
            immediate_wake: (Mutex::new(()), Condvar::new()),
        }
    }
}

#[repr(C, align(64))]
struct VideoSenderControlInner {
    keyframe: AtomicBool,
    immediate: AtomicBool,
    waiting_for_immediate: AtomicBool,
    _pad_flags: [u8; 61],
    // Injection timestamp of the newest accepted action, raced with the
    // capture clock. `NO_PENDING_ACT` means "none pending"; microseconds on
    // the process-wide `CLOCK_EPOCH` keep it lock-free and comparable across
    // threads without passing an `Instant` through atomics.
    act_injection_us: AtomicU64,
    _pad_act: [u8; 56],
    // Lets the blocking pacing wait sleep on the frame deadline and wake
    // immediately when an action requests the next frame, instead of sleeping
    // the full frame interval before noticing `immediate`.
    immediate_wake: (Mutex<()>, Condvar),
}

#[derive(Clone, Default)]
pub struct VideoSenderControl(Arc<VideoSenderControlInner>);
impl VideoSenderControl {
    /// Coalesced request for an IDR on the next input frame.
    pub fn request_keyframe(&self) {
        self.0.keyframe.store(true, Ordering::Release);
    }

    /// Coalesced request to encode the newest frame without waiting for the
    /// pacing deadline (used after an action to deliver the next observation
    /// as soon as the desktop changes).
    pub fn request_immediate_frame(&self) {
        self.0.immediate.store(true, Ordering::SeqCst);
        if self.0.waiting_for_immediate.load(Ordering::SeqCst) {
            let _guard = self
                .0
                .immediate_wake
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.0.immediate_wake.1.notify_all();
        }
    }

    fn wake_waiters(&self) {
        let _guard = self
            .0
            .immediate_wake
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.0.immediate_wake.1.notify_all();
    }

    fn take_immediate_frame(&self) -> bool {
        self.0.immediate.swap(false, Ordering::SeqCst)
    }

    /// Stamp the injection of an accepted action so the next frame captured
    /// after it yields an act-to-pixel-change sample. Lock-free: the action
    /// thread never waits on the encoder.
    pub fn record_act_injection(&self) {
        self.0
            .act_injection_us
            .store(now_micros(), Ordering::Release);
    }

    /// Consume the pending injection stamp when `matches` accepts it; a stamp
    /// the frame predates stays pending for the next capture.
    fn take_act_injection(&self, matches: impl FnOnce(u64) -> bool) -> Option<u64> {
        let stamp = self.0.act_injection_us.load(Ordering::Acquire);
        if stamp == NO_PENDING_ACT || !matches(stamp) {
            return None;
        }
        self.0
            .act_injection_us
            .compare_exchange(stamp, NO_PENDING_ACT, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| stamp)
    }

    #[cfg(test)]
    pub(crate) fn immediate_pending(&self) -> bool {
        self.0.immediate.load(Ordering::Acquire)
    }
}

/// Monotonic microseconds shared by the action thread, capture clock and the
/// status snapshot. One process-wide epoch keeps cross-thread comparison
/// meaningful without passing an `Instant` through atomics.
static CLOCK_EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
const NO_PENDING_ACT: u64 = u64::MAX;

fn now_micros() -> u64 {
    CLOCK_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_micros()
        .min(u128::from(NO_PENDING_ACT - 1)) as u64
}

fn instant_to_micros(instant: Instant) -> u64 {
    instant
        .saturating_duration_since(*CLOCK_EPOCH.get_or_init(Instant::now))
        .as_micros()
        .min(u128::from(NO_PENDING_ACT - 1)) as u64
}

/// Runs a bounded latest-frame encoder and writes H.264 access units to one
/// negotiated RTP track. Old frames beyond `maximum_frame_age` are discarded.
pub struct RealtimeVideoSender {
    mailbox: Arc<LatestFrameMailbox>,
    track: Arc<TrackLocalStaticSample>,
    ssrc: u32,
    payload_type: u8,
    maximum_pixels: u64,
    frame_duration: Duration,
    maximum_frame_age: Duration,
    // Boxed so per-frame `spawn_blocking` handoffs move a pointer instead of
    // the multi-kilobyte codec state.
    encoder: Option<Box<Encoder>>,
    yuv: Option<YUVBuffer>,
    dimensions: Option<(u32, u32)>,
    scratch: Vec<u8>,
    started_at: Instant,
    statistics: Arc<VideoSenderStatistics>,
    control: VideoSenderControl,
}

impl RealtimeVideoSender {
    pub fn new(
        mailbox: Arc<LatestFrameMailbox>,
        track: Arc<TrackLocalStaticSample>,
        ssrc: u32,
        payload_type: u8,
        maximum_pixels: u64,
        frame_duration: Duration,
        maximum_frame_age: Duration,
    ) -> Result<Self, RealtimeVideoError> {
        if maximum_pixels == 0 {
            return Err(RealtimeVideoError::InvalidPixelLimit);
        }
        if !(96..=127).contains(&payload_type) {
            return Err(RealtimeVideoError::InvalidPayloadType(payload_type));
        }
        let timestamp_ticks =
            frame_duration.as_nanos() * u128::from(VIDEO_CLOCK_RATE) / 1_000_000_000;
        if timestamp_ticks == 0 || timestamp_ticks > u128::from(u32::MAX) {
            return Err(RealtimeVideoError::InvalidFrameDuration);
        }
        let encoder = DesktopH264Policy::default().create_encoder(frame_duration)?;
        Ok(Self {
            mailbox,
            track,
            ssrc,
            payload_type,
            maximum_pixels,
            frame_duration,
            maximum_frame_age,
            encoder: Some(Box::new(encoder)),
            yuv: None,
            dimensions: None,
            scratch: Vec::new(),
            started_at: Instant::now(),
            statistics: Arc::new(VideoSenderStatistics::default()),
            control: VideoSenderControl::default(),
        })
    }

    pub fn with_encoding_policy(
        mut self,
        policy: DesktopH264Policy,
    ) -> Result<Self, RealtimeVideoError> {
        self.encoder = Some(Box::new(policy.create_encoder(self.frame_duration)?));
        Ok(self)
    }
    pub fn statistics(&self) -> Arc<VideoSenderStatistics> {
        Arc::clone(&self.statistics)
    }
    pub fn control(&self) -> VideoSenderControl {
        self.control.clone()
    }

    /// Encode and send every fresh frame currently available, always skipping
    /// overwritten mailbox frames. Runs encoding on a dedicated named OS thread
    /// (`multicu-video-encoder`) so multi-MB OpenH264 & YUV state stays L2-warm
    /// on one core instead of bouncing across Tokio's blocking pool per frame.
    pub async fn run(mut self, cancellation: CancellationToken) -> Result<(), RealtimeVideoError> {
        if !self
            .track
            .track()
            .await
            .ssrcs()
            .any(|ssrc| ssrc == self.ssrc)
        {
            return Err(RealtimeVideoError::UnboundSsrc(self.ssrc));
        }
        let mut state = Box::new(BlockingFrameState {
            prepared: PreparedBlockingState {
                encoder: Some(
                    self.encoder
                        .take()
                        .expect("encoder is present outside the blocking encode task"),
                ),
                scratch: std::mem::take(&mut self.scratch),
                dimensions: self.dimensions,
                yuv: self.yuv.take(),
            },
            after_sequence: 0,
            next_frame_at: Instant::now(),
        });

        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let control = self.control.clone();
        let worker_control = control.clone();
        let worker_cancellation = cancellation.child_token();
        // Declare `guard` BEFORE `encoded_rx` so reverse drop order on future
        // abort/panic ALWAYS drops `encoded_rx` first (unblocking any
        // `encoded_tx.blocking_send(...)`) before `guard` joins the worker.
        let mut guard = VideoSenderThreadGuard {
            stop,
            control,
            worker_cancel: worker_cancellation.clone(),
            join: None,
        };
        let (encoded_tx, mut encoded_rx) = tokio::sync::mpsc::channel::<
            Result<EncodedVideoPacket, RealtimeVideoError>,
        >(ENCODED_VIDEO_QUEUE_DEPTH);
        let mailbox = Arc::clone(&self.mailbox);
        let statistics = Arc::clone(&self.statistics);
        let maximum_pixels = self.maximum_pixels;
        let maximum_frame_age = self.maximum_frame_age;
        let frame_duration = self.frame_duration;
        let started_at = self.started_at;

        let handle = std::thread::Builder::new()
            .name("multicu-video-encoder".into())
            .spawn(move || {
                while !worker_stop.load(Ordering::Acquire) && !worker_cancellation.is_cancelled() {
                    let outcome = blocking_frame_cycle(
                        &mut state,
                        &mailbox,
                        &statistics,
                        &worker_control,
                        maximum_pixels,
                        maximum_frame_age,
                        frame_duration,
                        started_at,
                        &worker_cancellation,
                    );
                    match outcome {
                        Ok(BlockingFrameOutcome::Cancelled | BlockingFrameOutcome::Closed) => {
                            return;
                        }
                        Ok(BlockingFrameOutcome::NoFrame { closed }) => {
                            if closed {
                                return;
                            }
                        }
                        Ok(BlockingFrameOutcome::AgeDropped) => {
                            statistics.inc_age_drops();
                        }
                        Ok(BlockingFrameOutcome::EncoderSkipped) => {
                            statistics.inc_encoder_skips();
                        }
                        Ok(BlockingFrameOutcome::Encoded {
                            sequence,
                            captured_at,
                            encoded,
                            mailbox_age,
                            encode_started,
                            act_injection_us,
                        }) => {
                            let packet = EncodedVideoPacket {
                                sequence,
                                captured_at,
                                encoded,
                                mailbox_age,
                                encode_started,
                                encoded_at: Instant::now(),
                                act_injection_us,
                            };
                            if encoded_tx.blocking_send(Ok(packet)).is_err() {
                                return;
                            }
                        }
                        Err(error) => {
                            let _ = encoded_tx.blocking_send(Err(error));
                            return;
                        }
                    }
                }
            })
            .map_err(|error| RealtimeVideoError::BlockingTask(error.to_string()))?;
        guard.join = Some(handle);

        let result = loop {
            let received = tokio::select! {
                () = cancellation.cancelled() => break Ok(()),
                item = encoded_rx.recv() => item,
            };
            let Some(item) = received else {
                break Ok(());
            };
            let packet = match item {
                Ok(packet) => packet,
                Err(error) => break Err(error),
            };
            if packet.encoded_at.saturating_duration_since(packet.captured_at)
                > self.maximum_frame_age
            {
                // An encoded reference frame was not sent. Refresh the reference
                // chain so subsequent pictures do not depend on missing pixels.
                self.control.request_keyframe();
                self.statistics.inc_age_drops();
                continue;
            }
            let encoded_bytes = packet.encoded.len();
            let sample = Sample {
                data: Bytes::from(packet.encoded),
                duration: self.frame_duration,
                ..Sample::new(packet.captured_at)
            };
            let write_res = tokio::select! {
                () = cancellation.cancelled() => break Ok(()),
                result = self.track.write_sample(
                    self.ssrc,
                    self.payload_type,
                    &sample,
                    &[],
                ) => result,
            };
            if let Err(error) = write_res {
                break Err(RealtimeVideoError::Transport(error.to_string()));
            }
            let submitted_at = Instant::now();
            let act_ns = packet
                .act_injection_us
                .map(|injected| instant_to_micros(submitted_at).saturating_sub(injected) * 1_000);
            self.statistics.record_sent(
                VideoFrameTiming {
                    sequence: packet.sequence,
                    mailbox_age: packet.mailbox_age,
                    encode_wall_time: packet
                        .encoded_at
                        .saturating_duration_since(packet.encode_started),
                    transport_write_time: submitted_at.saturating_duration_since(packet.encoded_at),
                    capture_to_submit: submitted_at.saturating_duration_since(packet.captured_at),
                    encoded_bytes,
                },
                act_ns,
            );
        };

        // Drop receiver before joining so any blocked `blocking_send` unblocks.
        drop(encoded_rx);
        guard.stop.store(true, Ordering::Release);
        guard.control.wake_waiters();
        let _ = tokio::task::spawn_blocking(move || guard.stop_and_join()).await;
        result
    }

    #[cfg(test)]
    async fn encode_and_send(
        &mut self,
        snapshot: &FrameSnapshot,
    ) -> Result<(), RealtimeVideoError> {
        let snapshot = FrameSnapshot {
            sequence: snapshot.sequence,
            captured_at: snapshot.captured_at,
            pixels: snapshot.pixels.clone(),
        };
        let encoder = self
            .encoder
            .take()
            .expect("encoder is present outside the blocking encode task");
        let yuv = self.yuv.take();
        let dimensions = self.dimensions;
        let control = self.control.clone();
        let maximum_pixels = self.maximum_pixels;
        let started_at = self.started_at;
        let encode = tokio::task::spawn_blocking(move || {
            let mut encoder = encoder;
            let mut yuv = yuv;
            let mut dimensions = dimensions;
            let mut scratch = Vec::new();
            let encoded = encode_snapshot(
                &mut encoder,
                &mut yuv,
                &mut dimensions,
                &mut scratch,
                &control,
                maximum_pixels,
                started_at,
                &snapshot,
            );
            (encoder, yuv, dimensions, snapshot, encoded)
        });
        let (encoder, yuv, dimensions, snapshot, encoded) = encode
            .await
            .map_err(|error| RealtimeVideoError::BlockingTask(error.to_string()))?;
        self.encoder = Some(encoder);
        self.yuv = yuv;
        self.dimensions = dimensions;
        let encoded = encoded?;
        let encoded_at = Instant::now();
        if encoded.encoded.is_empty() {
            self.statistics.inc_encoder_skips();
            return Ok(());
        }
        if snapshot.age_at(encoded_at) > self.maximum_frame_age {
            // An encoded reference frame was not sent. Refresh the reference
            // chain so subsequent pictures do not depend on missing pixels.
            self.control.request_keyframe();
            self.statistics.inc_age_drops();
            return Ok(());
        }
        let encoded_bytes = encoded.encoded.len();
        self.track
            .write_sample(
                self.ssrc,
                self.payload_type,
                &Sample {
                    data: Bytes::from(encoded.encoded),
                    duration: self.frame_duration,
                    ..Sample::new(snapshot.captured_at)
                },
                &[],
            )
            .await
            .map_err(|error| RealtimeVideoError::Transport(error.to_string()))?;
        let submitted_at = Instant::now();
        self.statistics.record_sent(
            VideoFrameTiming {
                sequence: snapshot.sequence,
                mailbox_age: encoded.mailbox_age,
                encode_wall_time: encoded_at.saturating_duration_since(encoded.encode_started),
                transport_write_time: submitted_at.saturating_duration_since(encoded_at),
                capture_to_submit: snapshot.age_at(submitted_at),
                encoded_bytes,
            },
            None,
        );
        Ok(())
    }
}

/// Codec state that travels between consecutive blocking frame cycles and is
/// always returned to the async loop. Kept in a boxed task-local struct so the
/// hand-off moves one pointer; `#[repr(C)]` groups the enum tag of `Option`
/// with its pointer payload instead of surrounding it with other fields.
#[repr(C)]
struct PreparedBlockingState {
    encoder: Option<Box<Encoder>>,
    scratch: Vec<u8>,
    dimensions: Option<(u32, u32)>,
    // Compact BGRA scratch reused only when a mapped capture frame has row
    // padding; the normal zero-copy path converts directly from the mapping.
    yuv: Option<YUVBuffer>,
}

#[repr(C)]
struct BlockingFrameState {
    prepared: PreparedBlockingState,
    after_sequence: u64,
    next_frame_at: Instant,
}

struct EncodedVideoPacket {
    sequence: u64,
    captured_at: Instant,
    encoded: Vec<u8>,
    mailbox_age: Duration,
    encode_started: Instant,
    encoded_at: Instant,
    act_injection_us: Option<u64>,
}

struct VideoSenderThreadGuard {
    stop: Arc<AtomicBool>,
    control: VideoSenderControl,
    worker_cancel: CancellationToken,
    join: Option<std::thread::JoinHandle<()>>,
}

impl VideoSenderThreadGuard {
    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.worker_cancel.cancel();
        self.control.wake_waiters();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for VideoSenderThreadGuard {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

enum BlockingFrameOutcome {
    Cancelled,
    NoFrame {
        closed: bool,
    },
    Closed,
    AgeDropped,
    EncoderSkipped,
    Encoded {
        sequence: u64,
        captured_at: Instant,
        encoded: Vec<u8>,
        mailbox_age: Duration,
        encode_started: Instant,
        /// Consumed act-injection stamp (microseconds, process epoch) while the
        /// pending action predates this frame's capture.
        act_injection_us: Option<u64>,
    },
}

struct EncodedFrame {
    encoded: Vec<u8>,
    mailbox_age: Duration,
    encode_started: Instant,
}

/// Maximum time the blocking pacing sleep runs before re-checking cancellation.
const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Blocks for the next frame, applies frame pacing and age checks, then encodes
/// it. Returns the encoder scratch state to the async loop after the task ends.
#[allow(clippy::too_many_arguments)]
fn blocking_frame_cycle(
    state: &mut BlockingFrameState,
    mailbox: &LatestFrameMailbox,
    statistics: &VideoSenderStatistics,
    control: &VideoSenderControl,
    maximum_pixels: u64,
    maximum_frame_age: Duration,
    frame_duration: Duration,
    started_at: Instant,
    cancellation: &CancellationToken,
) -> Result<BlockingFrameOutcome, RealtimeVideoError> {
    if cancellation.is_cancelled() {
        return Ok(BlockingFrameOutcome::Cancelled);
    }
    let frame_ready_at = state.next_frame_at;
    let Some(mut snapshot) = mailbox.wait_after(state.after_sequence, MAILBOX_WAIT) else {
        return Ok(BlockingFrameOutcome::NoFrame {
            closed: mailbox.is_closed(),
        });
    };
    if !control.take_immediate_frame() && frame_ready_at > Instant::now() {
        if !wait_until_ready(frame_ready_at, cancellation, control) {
            return Ok(BlockingFrameOutcome::Cancelled);
        }
        if let Some(latest) = mailbox.latest() {
            let old = std::mem::replace(&mut snapshot, latest);
            mailbox.recycle_pixels(old.pixels);
        } else if mailbox.is_closed() {
            mailbox.recycle_pixels(snapshot.pixels);
            return Ok(BlockingFrameOutcome::Closed);
        }
    }
    if cancellation.is_cancelled() {
        return Ok(BlockingFrameOutcome::Cancelled);
    }
    let overwritten = snapshot
        .sequence
        .saturating_sub(state.after_sequence.saturating_add(1));
    if overwritten > 0 {
        statistics.add_overwritten(overwritten);
    }
    state.after_sequence = snapshot.sequence;
    if snapshot.age_at(Instant::now()) > maximum_frame_age {
        mailbox.recycle_pixels(snapshot.pixels);
        return Ok(BlockingFrameOutcome::AgeDropped);
    }
    state.next_frame_at = Instant::now() + frame_duration;
    let encoded = encode_snapshot(
        state
            .prepared
            .encoder
            .as_mut()
            .expect("encoder is present in the blocking task"),
        &mut state.prepared.yuv,
        &mut state.prepared.dimensions,
        &mut state.prepared.scratch,
        control,
        maximum_pixels,
        started_at,
        &snapshot,
    );
    let FrameSnapshot {
        sequence,
        captured_at,
        pixels,
    } = snapshot;
    mailbox.recycle_pixels(pixels);
    let encoded = encoded?;
    // Pair an accepted action with the first captured frame after it. The
    // stamp is only consumed once such a frame exists, so an action whose
    // immediate frame predates it (or is still in flight) keeps waiting.
    let captured_us = instant_to_micros(captured_at);
    let act_injection_us = control.take_act_injection(|injected| injected <= captured_us);
    if encoded.encoded.is_empty() {
        Ok(BlockingFrameOutcome::EncoderSkipped)
    } else {
        Ok(BlockingFrameOutcome::Encoded {
            sequence,
            captured_at,
            encoded: encoded.encoded,
            mailbox_age: encoded.mailbox_age,
            encode_started: encoded.encode_started,
            act_injection_us,
        })
    }
}

/// Wait for the frame deadline, cancellation, or a pending immediate-frame
/// request (an accepted action). Wakes on `request_immediate_frame` through
/// the control condvar instead of sleeping the full frame interval, while
/// still re-checking cancellation at `CANCELLATION_POLL_INTERVAL`.
fn wait_until_ready(
    deadline: Instant,
    cancellation: &CancellationToken,
    control: &VideoSenderControl,
) -> bool {
    loop {
        if cancellation.is_cancelled() {
            return false;
        }
        if control.take_immediate_frame() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        let remaining = deadline.saturating_duration_since(now);
        let wait = remaining.min(CANCELLATION_POLL_INTERVAL);
        let guard = control
            .0
            .immediate_wake
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        control
            .0
            .waiting_for_immediate
            .store(true, Ordering::SeqCst);
        if cancellation.is_cancelled() {
            control
                .0
                .waiting_for_immediate
                .store(false, Ordering::Release);
            return false;
        }
        if !control.take_immediate_frame() {
            let _ = control
                .0
                .immediate_wake
                .1
                .wait_timeout(guard, wait)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        control
            .0
            .waiting_for_immediate
            .store(false, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_snapshot(
    encoder: &mut Encoder,
    yuv: &mut Option<YUVBuffer>,
    dimensions: &mut Option<(u32, u32)>,
    scratch: &mut Vec<u8>,
    control: &VideoSenderControl,
    maximum_pixels: u64,
    started_at: Instant,
    snapshot: &FrameSnapshot,
) -> Result<EncodedFrame, RealtimeVideoError> {
    let (width, height) = snapshot.pixels.dimensions();
    let frame_dimensions = (width, height);
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(RealtimeVideoError::InvalidFrameDimensions { width, height });
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > maximum_pixels {
        return Err(RealtimeVideoError::FrameTooLarge {
            pixels,
            maximum: maximum_pixels,
        });
    }
    if let Some(expected) = *dimensions
        && expected != frame_dimensions
    {
        return Err(RealtimeVideoError::DimensionsChanged {
            expected,
            actual: frame_dimensions,
        });
    }
    if let FramePixels::Bgra(frame) = &snapshot.pixels {
        let expected = usize::try_from(pixels)
            .ok()
            .and_then(|count| count.checked_mul(4))
            .ok_or(RealtimeVideoError::InvalidFrameBuffer {
                expected: usize::MAX,
                actual: frame.bgra.len(),
            })?;
        if frame.bgra.len() != expected {
            return Err(RealtimeVideoError::InvalidFrameBuffer {
                expected,
                actual: frame.bgra.len(),
            });
        }
    }
    let initialized = dimensions.is_some();
    *dimensions = Some(frame_dimensions);
    let force_keyframe = control.0.keyframe.swap(false, Ordering::AcqRel) && initialized;
    let yuv_buffer = yuv.get_or_insert_with(|| YUVBuffer::new(width as usize, height as usize));
    let encode_started = Instant::now();
    let mailbox_age = snapshot.age_at(encode_started);
    let timestamp = Timestamp::from_millis(
        snapshot
            .captured_at
            .saturating_duration_since(started_at)
            .as_millis()
            .min(i64::MAX as u128) as u64,
    );
    let row_bytes = width as usize * 4;
    match &snapshot.pixels {
        FramePixels::Bgra(frame) => {
            yuv_buffer.read_bgra8(BgraSliceU8::new(
                &frame.bgra,
                (width as usize, height as usize),
            ));
        }
        FramePixels::Mapped(frame) => {
            let expected = row_bytes.checked_mul(height as usize).ok_or(
                RealtimeVideoError::InvalidFrameBuffer {
                    expected: usize::MAX,
                    actual: frame.raw_bytes().len(),
                },
            )?;
            let raw = frame.raw_bytes();
            if frame.row_pitch < row_bytes
                || frame
                    .row_pitch
                    .checked_mul(height as usize)
                    .is_none_or(|len| raw.len() < len)
            {
                return Err(RealtimeVideoError::InvalidFrameBuffer {
                    expected: frame.row_pitch.saturating_mul(height as usize),
                    actual: raw.len(),
                });
            }
            if frame.row_pitch == row_bytes {
                yuv_buffer.read_bgra8(BgraSliceU8::new(
                    &raw[..expected],
                    (width as usize, height as usize),
                ));
            } else if frame.row_pitch.is_multiple_of(4) {
                // Feed OpenH264's padded-row converter straight from the D3D11
                // mapping: the row pitch becomes the padded pixel width, so no
                // scratch buffer is allocated, zero-filled, or row-copied.
                let mapped_len = frame.row_pitch * height as usize;
                yuv_buffer.read_bgra8(PaddedBgra {
                    data: &raw[..mapped_len],
                    width: width as usize,
                    height: height as usize,
                    row_pitch: frame.row_pitch,
                });
            } else {
                scratch.clear();
                scratch.reserve(expected);
                let row_bytes = width as usize * 4;
                for row in raw.chunks_exact(frame.row_pitch).take(height as usize) {
                    scratch.extend_from_slice(&row[..row_bytes]);
                }
                yuv_buffer.read_bgra8(BgraSliceU8::new(
                    &scratch[..expected],
                    (width as usize, height as usize),
                ));
            }
        }
    }
    if force_keyframe {
        encoder.force_intra_frame();
    }
    let encoded = encoder
        .encode_at(&*yuv_buffer, timestamp)
        .map_err(|error| RealtimeVideoError::Encoder(error.to_string()))?;
    // Preallocate exactly the sum of the NAL units `write_vec` will append.
    // `iFrameSizeInBytes` can exceed that for encoder-skipped or rate-control
    // corrected frames, leaving `len != capacity` on the resulting `Vec`,
    // which makes `Bytes::from(Vec)` allocate an extra reference-count header.
    let mut bytes = Vec::with_capacity(encoded_write_len(&encoded));
    encoded.write_vec(&mut bytes);
    Ok(EncodedFrame {
        encoded: bytes,
        mailbox_age,
        encode_started,
    })
}

/// Exact number of bytes `EncodedBitStream::write_vec` will append: the sum of
/// the NAL unit lengths across all layers. A skipped frame has no layers and
/// yields zero, so no empty bitstream buffer has to be reserved.
fn encoded_write_len(encoded: &openh264::encoder::EncodedBitStream<'_>) -> usize {
    (0..encoded.num_layers())
        .filter_map(|layer| encoded.layer(layer))
        .map(|layer| {
            (0..layer.nal_count())
                .filter_map(|nal| layer.nal_unit(nal))
                .map(<[u8]>::len)
                .sum::<usize>()
        })
        .sum()
}

/// BGRA8 view whose row pitch acts as OpenH264's padded pixel width. The slice
/// is validated by `encode_snapshot` before conversion; the crate's conversion
/// kernel re-checks its lengths on the scalar path and its SIMD path.
struct PaddedBgra<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    row_pitch: usize,
}

impl RGBSource for PaddedBgra<'_> {
    fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn pixel_f32(&self, x: usize, y: usize) -> (f32, f32, f32) {
        let offset = y * self.row_pitch + x * 4;
        (
            f32::from(self.data[offset + 2]),
            f32::from(self.data[offset + 1]),
            f32::from(self.data[offset]),
        )
    }
}

impl RGB8Source for PaddedBgra<'_> {
    fn dimensions_padded(&self) -> (usize, usize) {
        (self.row_pitch / 4, self.height)
    }

    fn rgb8_data(&self) -> &[u8] {
        self.data
    }

    fn pixel_stride(&self) -> usize {
        4
    }

    fn rgb_channel_offsets(&self) -> (usize, usize, usize) {
        (2, 1, 0)
    }
}

impl BGRA8Source for PaddedBgra<'_> {}

#[cfg(test)]
fn copy_padded_rows(
    raw: &[u8],
    row_pitch: usize,
    width: usize,
    height: usize,
    out: &mut [u8],
) -> Result<(), RealtimeVideoError> {
    let row_bytes = width * 4;
    let expected = row_bytes * height;
    if row_pitch < row_bytes || raw.len() < row_pitch.saturating_mul(height) || out.len() < expected
    {
        return Err(RealtimeVideoError::InvalidFrameBuffer {
            expected: row_pitch.saturating_mul(height),
            actual: raw.len(),
        });
    }
    for (row, destination) in raw
        .chunks_exact(row_pitch)
        .take(height)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        destination.copy_from_slice(&row[..row_bytes]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_write_len_matches_write_vec_output() {
        use openh264::formats::YUVBuffer;

        let mut encoder = DesktopH264Policy::default()
            .create_encoder(Duration::from_millis(33))
            .unwrap();
        let width = 96u32;
        let height = 64u32;
        let mut yuv = YUVBuffer::new(width as usize, height as usize);
        let mut frame = vec![0u8; width as usize * height as usize * 4];
        for (index, pixel) in frame.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[0] = (index % 251) as u8;
            pixel[1] = ((index / 7) % 251) as u8;
            pixel[2] = ((index / 13) % 251) as u8;
            pixel[3] = 0xFF;
        }
        // Exercise regular frames, an IDR, and encoder-skipped frames so the
        // exact-length reservation covers all three bitstream shapes.
        for step in 0..20u64 {
            yuv.read_bgra8(BgraSliceU8::new(&frame, (width as usize, height as usize)));
            let encoded = encoder
                .encode_at(&yuv, Timestamp::from_millis(step * 33))
                .unwrap();
            let mut bytes = Vec::with_capacity(encoded_write_len(&encoded));
            encoded.write_vec(&mut bytes);
            assert_eq!(
                bytes.len(),
                bytes.capacity(),
                "preallocated capacity must exactly match write_vec output"
            );
        }
    }

    #[test]
    fn padded_mapped_copy_strips_row_padding_and_rejects_short_buffers() {
        let width = 3;
        let height = 2;
        let row_pitch = 16;
        let mut raw = vec![0u8; row_pitch * height];
        raw[..12].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        raw[row_pitch..row_pitch + 12]
            .copy_from_slice(&[13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]);
        let mut compact = vec![0u8; width * height * 4];
        copy_padded_rows(&raw, row_pitch, width, height, &mut compact).unwrap();
        assert_eq!(compact, (1..=24).collect::<Vec<u8>>());
        assert!(
            copy_padded_rows(
                &raw[..row_pitch + 8],
                row_pitch,
                width,
                height,
                &mut compact
            )
            .is_err()
        );
        assert!(copy_padded_rows(&raw, 8, width, height, &mut compact).is_err());
        assert!(copy_padded_rows(&raw, row_pitch, width, height, &mut compact[..16]).is_err());
    }

    #[test]
    fn padded_bgra_view_matches_compact_conversion_for_scalar_and_simd_widths() {
        use openh264::formats::YUVSource;

        for (width, height, row_pitch) in [(4, 2, 32), (6, 4, 48), (64, 4, 320), (66, 2, 344)] {
            let mut raw = vec![0xAAu8; row_pitch * height];
            for y in 0..height {
                for x in 0..width {
                    let offset = y * row_pitch + x * 4;
                    raw[offset] = (x * 7 + y * 13) as u8;
                    raw[offset + 1] = (x * 5 + y * 11) as u8;
                    raw[offset + 2] = (x * 3 + y * 17) as u8;
                    raw[offset + 3] = 0xFF;
                }
            }
            let mut compact = vec![0u8; width * height * 4];
            copy_padded_rows(&raw, row_pitch, width, height, &mut compact).unwrap();

            let padded = YUVBuffer::from_bgra8_source(PaddedBgra {
                data: &raw,
                width,
                height,
                row_pitch,
            });
            let dense = YUVBuffer::from_bgra8_source(BgraSliceU8::new(&compact, (width, height)));
            assert_eq!(padded.y(), dense.y(), "{width}x{height} pitch {row_pitch}");
            assert_eq!(padded.u(), dense.u());
            assert_eq!(padded.v(), dense.v());
        }
    }

    #[test]
    fn direct_bgra_conversion_matches_rgb_conversion() {
        use openh264::formats::{RgbSliceU8, YUVSource};

        let bgra = [
            1, 2, 3, 255, 10, 20, 30, 0, 40, 50, 60, 128, 70, 80, 90, 255,
        ];
        let rgb = [3, 2, 1, 30, 20, 10, 60, 50, 40, 90, 80, 70];
        let direct = YUVBuffer::from_bgra8_source(BgraSliceU8::new(&bgra, (2, 2)));
        let reference = YUVBuffer::from_rgb8_source(RgbSliceU8::new(&rgb, (2, 2)));

        assert_eq!(direct.y(), reference.y());
        assert_eq!(direct.u(), reference.u());
        assert_eq!(direct.v(), reference.v());
    }

    #[test]
    fn desktop_policy_rejects_sub_floor_slice_length() {
        let policy = DesktopH264Policy {
            max_slice_len: Some(MIN_H264_SLICE_BYTES - 1),
            ..DesktopH264Policy::default()
        };
        assert!(matches!(
            policy.create_encoder(Duration::from_millis(33)),
            Err(RealtimeVideoError::InvalidEncodingPolicy)
        ));
        assert!(
            DesktopH264Policy {
                max_slice_len: None,
                encoder_threads: 1,
                ..DesktopH264Policy::default()
            }
            .create_encoder(Duration::from_millis(33))
            .is_ok()
        );
    }

    #[tokio::test]
    async fn discarded_encoded_reference_requests_a_keyframe() -> Result<(), Box<dyn Error>> {
        use crate::backend::Frame;
        use rtc::{
            media_stream::MediaStreamTrack,
            rtp_transceiver::rtp_sender::{
                RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
            },
        };

        let track = Arc::new(TrackLocalStaticSample::new(
            Instant::now(),
            MediaStreamTrack::new(
                "test-stream".into(),
                "test-video".into(),
                "video".into(),
                RtpCodecKind::Video,
                vec![RTCRtpEncodingParameters {
                    rtp_coding_parameters: RTCRtpCodingParameters {
                        ssrc: Some(1),
                        ..Default::default()
                    },
                    codec: RTCRtpCodec {
                        mime_type: "video/H264".into(),
                        clock_rate: VIDEO_CLOCK_RATE,
                        ..Default::default()
                    },
                    ..Default::default()
                }],
            ),
        )?);
        let mut sender = RealtimeVideoSender::new(
            Arc::new(LatestFrameMailbox::new(32 * 32)),
            track,
            1,
            102,
            32 * 32,
            Duration::from_millis(33),
            Duration::from_millis(1),
        )?;
        let snapshot = FrameSnapshot {
            sequence: 1,
            captured_at: Instant::now() - Duration::from_secs(1),
            pixels: FramePixels::Bgra(Arc::new(Frame {
                width: 32,
                height: 32,
                bgra: [10, 20, 230, 255].repeat(32 * 32),
            })),
        };
        // Exercise the post-encode age check directly, without the earlier
        // mailbox age check. No unbound track write should occur.
        sender.encode_and_send(&snapshot).await?;
        let statistics = sender.statistics.snapshot();
        assert_eq!(statistics.age_drops, 1);
        assert_eq!(statistics.sent_frames, 0);
        assert!(sender.control.0.keyframe.load(Ordering::Acquire));
        Ok(())
    }

    /// An accepted action's injection stamp must pair with a frame captured
    /// after it, and only after that frame is sent does a sample exist.
    #[test]
    fn accepted_action_yields_one_act_to_change_sample() {
        use crate::backend::Frame;

        let mailbox = LatestFrameMailbox::new(1024);
        let control = VideoSenderControl::default();
        let statistics = Arc::new(VideoSenderStatistics::default());
        control.record_act_injection();
        let encoder = DesktopH264Policy::default()
            .create_encoder(Duration::from_millis(33))
            .unwrap();
        let mut state = BlockingFrameState {
            prepared: PreparedBlockingState {
                encoder: Some(Box::new(encoder)),
                scratch: Vec::new(),
                dimensions: None,
                yuv: None,
            },
            after_sequence: 0,
            next_frame_at: Instant::now(),
        };
        // Publishing with a capture time after the stamp pairs the action.
        mailbox
            .publish(
                Frame {
                    width: 32,
                    height: 32,
                    bgra: [10, 20, 230, 255].repeat(32 * 32),
                },
                Instant::now(),
            )
            .unwrap();
        let started = Instant::now();
        let outcome = blocking_frame_cycle(
            &mut state,
            &mailbox,
            &statistics,
            &control,
            u64::MAX,
            Duration::from_millis(150),
            Duration::from_millis(33),
            started,
            &CancellationToken::new(),
        )
        .unwrap();
        let BlockingFrameOutcome::Encoded {
            act_injection_us, ..
        } = outcome
        else {
            panic!("expected an encoded frame");
        };
        assert!(act_injection_us.is_some(), "action stamp must be consumed");
        // Consumed exactly once: no later frame carries the same action.
        assert_eq!(
            control.0.act_injection_us.load(Ordering::Acquire),
            NO_PENDING_ACT
        );
        assert_eq!(control.take_act_injection(|_| true), None);
    }

    #[test]
    fn action_stamp_waits_for_a_later_capture() {
        let control = VideoSenderControl::default();
        control.record_act_injection();
        let stamp = control.0.act_injection_us.load(Ordering::Acquire);
        // A frame captured before the action must not consume the stamp.
        assert_eq!(
            control.take_act_injection(|injected| injected < stamp),
            None
        );
        assert_eq!(control.0.act_injection_us.load(Ordering::Acquire), stamp);
        // The next capture after it does.
        assert_eq!(
            control.take_act_injection(|injected| injected >= stamp),
            Some(stamp)
        );
        assert_eq!(
            control.0.act_injection_us.load(Ordering::Acquire),
            NO_PENDING_ACT
        );
    }

    #[test]
    fn immediate_request_skips_frame_pacing_deadline() {
        use crate::backend::Frame;

        let mailbox = LatestFrameMailbox::new(1024);
        mailbox
            .publish(
                Frame {
                    width: 32,
                    height: 32,
                    bgra: [10, 20, 230, 255].repeat(32 * 32),
                },
                Instant::now(),
            )
            .unwrap();
        let encoder = DesktopH264Policy::default()
            .create_encoder(Duration::from_millis(33))
            .unwrap();
        let mut state = BlockingFrameState {
            prepared: PreparedBlockingState {
                encoder: Some(Box::new(encoder)),
                scratch: Vec::new(),
                dimensions: None,
                yuv: None,
            },
            after_sequence: 0,
            next_frame_at: Instant::now() + Duration::from_secs(10),
        };
        let control = VideoSenderControl::default();
        control.request_immediate_frame();
        let statistics = VideoSenderStatistics::default();
        let started = Instant::now();
        let outcome = blocking_frame_cycle(
            &mut state,
            &mailbox,
            &statistics,
            &control,
            u64::MAX,
            Duration::from_millis(150),
            Duration::from_millis(33),
            started,
            &CancellationToken::new(),
        )
        .unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(matches!(outcome, BlockingFrameOutcome::Encoded { .. }));
    }

    #[test]
    fn immediate_request_wakes_pacing_wait_before_deadline() {
        let control = VideoSenderControl::default();
        let cancellation = CancellationToken::new();
        let waiter_control = control.clone();
        let waiter = std::thread::spawn(move || {
            let started = Instant::now();
            let ready = wait_until_ready(
                started + Duration::from_secs(10),
                &cancellation,
                &waiter_control,
            );
            (ready, started.elapsed())
        });
        std::thread::sleep(Duration::from_millis(40));
        control.request_immediate_frame();
        let (ready, elapsed) = waiter.join().unwrap();
        assert!(ready);
        assert!(
            elapsed < Duration::from_secs(1),
            "wait woke only after {elapsed:?}"
        );
    }

    #[test]
    fn wait_until_ready_stops_on_cancellation() {
        let control = VideoSenderControl::default();
        let cancellation = CancellationToken::new();
        let cancel = cancellation.clone();
        let waiter = std::thread::spawn(move || {
            let started = Instant::now();
            let ready = wait_until_ready(started + Duration::from_secs(10), &cancel, &control);
            (ready, started.elapsed())
        });
        std::thread::sleep(Duration::from_millis(40));
        cancellation.cancel();
        let (ready, elapsed) = waiter.join().unwrap();
        assert!(!ready);
        assert!(elapsed < Duration::from_secs(1), "cancel took {elapsed:?}");
    }

    #[tokio::test]
    async fn persistent_video_sender_cancels_cleanly_and_joins_worker() -> Result<(), Box<dyn Error>> {
        use rtc::{
            media_stream::MediaStreamTrack,
            rtp_transceiver::rtp_sender::{
                RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
            },
        };

        let track = Arc::new(TrackLocalStaticSample::new(
            Instant::now(),
            MediaStreamTrack::new(
                "test-stream-cancel".into(),
                "test-video-cancel".into(),
                "video".into(),
                RtpCodecKind::Video,
                vec![RTCRtpEncodingParameters {
                    rtp_coding_parameters: RTCRtpCodingParameters {
                        ssrc: Some(7),
                        ..Default::default()
                    },
                    codec: RTCRtpCodec {
                        mime_type: "video/H264".into(),
                        clock_rate: VIDEO_CLOCK_RATE,
                        ..Default::default()
                    },
                    ..Default::default()
                }],
            ),
        )?);
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sender = RealtimeVideoSender::new(
            Arc::clone(&mailbox),
            track,
            7,
            102,
            64 * 64,
            Duration::from_millis(33),
            Duration::from_millis(150),
        )?;
        let token = CancellationToken::new();
        let run_token = token.clone();
        let task = tokio::spawn(async move { sender.run(run_token).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        token.cancel();
        let res = tokio::time::timeout(Duration::from_secs(1), task).await??;
        assert!(res.is_ok());
        Ok(())
    }

    #[tokio::test]
    async fn aborting_video_sender_while_channel_full_does_not_deadlock()
    -> Result<(), Box<dyn Error>> {
        use crate::backend::Frame;
        use rtc::{
            media_stream::MediaStreamTrack,
            rtp_transceiver::rtp_sender::{
                RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
            },
        };

        let track = Arc::new(TrackLocalStaticSample::new(
            Instant::now(),
            MediaStreamTrack::new(
                "test-stream-abort".into(),
                "test-video-abort".into(),
                "video".into(),
                RtpCodecKind::Video,
                vec![RTCRtpEncodingParameters {
                    rtp_coding_parameters: RTCRtpCodingParameters {
                        ssrc: Some(8),
                        ..Default::default()
                    },
                    codec: RTCRtpCodec {
                        mime_type: "video/H264".into(),
                        clock_rate: VIDEO_CLOCK_RATE,
                        ..Default::default()
                    },
                    ..Default::default()
                }],
            ),
        )?);
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sender = RealtimeVideoSender::new(
            Arc::clone(&mailbox),
            track,
            8,
            102,
            64 * 64,
            Duration::from_millis(1),
            Duration::from_secs(5),
        )?;
        let token = CancellationToken::new();
        let mut fut = Box::pin(sender.run(token.clone()));
        // Poll once to spawn `multicu-video-encoder`, then stop polling so the
        // bounded channel fills up while the worker tries `blocking_send`.
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        for step in 0..8u8 {
            let _ = mailbox.publish(
                Frame {
                    width: 32,
                    height: 32,
                    bgra: [step.wrapping_mul(31), 20, 230, 255].repeat(32 * 32),
                },
                Instant::now(),
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Dropping `fut` directly without cancelling `token` must drop
        // `encoded_rx` BEFORE `guard` joins the worker thread (no deadlock).
        let drop_done = tokio::task::spawn_blocking(move || drop(fut));
        tokio::time::timeout(Duration::from_secs(2), drop_done)
            .await
            .expect("dropping video sender future timed out (deadlock)")?;
        assert!(!token.is_cancelled());
        Ok(())
    }

    #[test]
    #[ignore = "1080p encoder parameter probe"]
    fn probe_1080p_encoder_policy() {
        fn ui_frame(width: usize, height: usize, shift: usize) -> Vec<u8> {
            let mut bgra = vec![0u8; width * height * 4];
            for (row, line) in bgra.chunks_exact_mut(width * 4).enumerate() {
                for (col, px) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = (col + shift) as u32;
                    let y = row as u32;
                    let text = (y / 12).is_multiple_of(4)
                        && (y % 12) < 7
                        && x > 40
                        && x < width as u32 - 40
                        && ((x / 3 + y / 5) % 7) < 4;
                    let panel = (x / 240) % 3 == 1 && (y / 180).is_multiple_of(2);
                    let (r, g, b) = if text {
                        (24u8, 28u8, 36u8)
                    } else if panel {
                        (((x % 256) as u8), 140u8, ((y % 256) as u8))
                    } else {
                        (244u8, 246u8, 250u8)
                    };
                    px[0] = b;
                    px[1] = g;
                    px[2] = r;
                    px[3] = 0xFF;
                }
            }
            bgra
        }
        fn textured_frame(width: usize, height: usize, shift: usize) -> Vec<u8> {
            let mut bgra = vec![0u8; width * height * 4];
            for (row, line) in bgra.chunks_exact_mut(width * 4).enumerate() {
                for (col, px) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = (col + shift) as u32;
                    let y = row as u32;
                    let v = ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503)) >> 24) as u8;
                    px[0] = 255 - v;
                    px[1] = v.wrapping_add(40);
                    px[2] = v;
                    px[3] = 0xFF;
                }
            }
            bgra
        }
        fn percentile(mut values: Vec<f64>, p: f64) -> f64 {
            values.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let index = ((values.len() - 1) as f64 * p).round() as usize;
            values[index]
        }
        fn run(
            label: &str,
            width: usize,
            height: usize,
            content: fn(usize, usize, usize) -> Vec<u8>,
            config: EncoderConfig,
        ) {
            let Ok(mut encoder) = Encoder::with_api_config(OpenH264API::from_source(), config)
            else {
                eprintln!("{label}: encoder init failed");
                return;
            };
            let mut yuv = YUVBuffer::new(width, height);
            let mut samples = Vec::new();
            let mut encoded_frames = 0usize;
            let mut skipped = 0usize;
            let mut bytes = 0usize;
            for step in 0..33u64 {
                let frame = content(width, height, (step as usize * 2) % 64);
                yuv.read_bgra8(BgraSliceU8::new(&frame, (width, height)));
                let started = Instant::now();
                let encoded = encoder
                    .encode_at(&yuv, Timestamp::from_millis(step * 16))
                    .unwrap();
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                let mut out = Vec::with_capacity(encoded_write_len(&encoded));
                encoded.write_vec(&mut out);
                if out.is_empty() {
                    skipped += 1;
                } else {
                    bytes += out.len();
                    encoded_frames += 1;
                    if step >= 3 {
                        samples.push(elapsed);
                    }
                }
            }
            if samples.is_empty() {
                eprintln!("{label:36} all frames skipped");
                return;
            }
            let max = samples.iter().fold(0.0f64, |a, &b| a.max(b));
            let p50 = percentile(samples.clone(), 0.5);
            let p95 = percentile(samples, 0.95);
            eprintln!(
                "{label:36} enc {encoded_frames:2} skip {skipped:2} p50 {p50:6.2} p95 {p95:6.2} max {max:6.2} ms mean_bytes {:7}",
                bytes / encoded_frames
            );
        }
        fn gradient_frame(width: usize, height: usize, shift: usize) -> Vec<u8> {
            let mut bgra = vec![0u8; width * height * 4];
            for (row, line) in bgra.chunks_exact_mut(width * 4).enumerate() {
                for (col, px) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = ((col + shift) % width) as u32;
                    let y = row as u32;
                    let r = ((x * 255) / width as u32) as u8;
                    let g = ((y * 255) / height as u32) as u8;
                    let b = (((x + y) % 256) as u8).wrapping_add(((shift * 7) % 64) as u8);
                    px[0] = b;
                    px[1] = g;
                    px[2] = r;
                    px[3] = 0xFF;
                }
            }
            bgra
        }
        let base = || {
            let policy = DesktopH264Policy::default();
            let mut config = EncoderConfig::new()
                .usage_type(UsageType::ScreenContentRealTime)
                .profile(Profile::Baseline)
                .complexity(Complexity::Low)
                .num_threads(policy.encoder_threads)
                .bitrate(BitRate::from_bps(policy.bitrate_bps))
                .rate_control_mode(policy.rate_control_mode)
                .max_frame_rate(FrameRate::from_hz(60.0))
                .skip_frames(true)
                .long_term_reference(false)
                .intra_frame_period(IntraFramePeriod::from_num_frames(
                    policy.idr_interval_frames,
                ));
            if let Some(max_slice_len) = policy.max_slice_len {
                config = config.max_slice_len(max_slice_len);
            }
            config
        };
        let (width, height) = (1920, 1080);
        run("ui production default", width, height, ui_frame, base());
        run(
            "ui rc-bitrate",
            width,
            height,
            ui_frame,
            base().rate_control_mode(RateControlMode::Bitrate),
        );
        run(
            "ui slice2048",
            width,
            height,
            ui_frame,
            base().max_slice_len(2048),
        );
        run(
            "ui slice1024",
            width,
            height,
            ui_frame,
            base().max_slice_len(1024),
        );
        run(
            "ui no-slice t4",
            width,
            height,
            ui_frame,
            EncoderConfig::new()
                .usage_type(UsageType::ScreenContentRealTime)
                .profile(Profile::Baseline)
                .complexity(Complexity::Low)
                .num_threads(4)
                .bitrate(BitRate::from_bps(8_000_000))
                .rate_control_mode(RateControlMode::Timestamp)
                .max_frame_rate(FrameRate::from_hz(60.0))
                .skip_frames(true)
                .long_term_reference(false)
                .intra_frame_period(IntraFramePeriod::from_num_frames(60)),
        );
        run(
            "ui t8 slice4096",
            width,
            height,
            ui_frame,
            base().num_threads(8),
        );
        run(
            "ui t2 slice4096",
            width,
            height,
            ui_frame,
            base().num_threads(2),
        );
        run(
            "ui 4Mbps",
            width,
            height,
            ui_frame,
            base().bitrate(BitRate::from_bps(4_000_000)),
        );
        run(
            "ui 16Mbps",
            width,
            height,
            ui_frame,
            base().bitrate(BitRate::from_bps(16_000_000)),
        );
        run(
            "ui rc-quality",
            width,
            height,
            ui_frame,
            base().rate_control_mode(RateControlMode::Quality),
        );
        run(
            "ui no-skip",
            width,
            height,
            ui_frame,
            base().skip_frames(false),
        );
        run(
            "ui 30fps max",
            width,
            height,
            ui_frame,
            base().max_frame_rate(FrameRate::from_hz(30.0)),
        );
        run(
            "ui no-scene-detect",
            width,
            height,
            ui_frame,
            base().scene_change_detect(false),
        );
        run(
            "ui qp 20-40",
            width,
            height,
            ui_frame,
            base().qp(openh264::encoder::QpRange::new(20, 40)),
        );
        run(
            "grad production default",
            width,
            height,
            gradient_frame,
            base(),
        );
        run(
            "grad rc-bitrate",
            width,
            height,
            gradient_frame,
            base().rate_control_mode(RateControlMode::Bitrate),
        );
        run(
            "textured production default",
            width,
            height,
            textured_frame,
            base(),
        );
        run(
            "textured no-skip",
            width,
            height,
            textured_frame,
            base().skip_frames(false),
        );
        run(
            "textured 4Mbps",
            width,
            height,
            textured_frame,
            base().bitrate(BitRate::from_bps(4_000_000)),
        );
        run(
            "textured 30fps max",
            width,
            height,
            textured_frame,
            base().max_frame_rate(FrameRate::from_hz(30.0)),
        );
    }
}
