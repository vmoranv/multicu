//! Lease-bound WebRTC signaling and resource ownership.

use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, Weak,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use rtc::{
    media_stream::MediaStreamTrack,
    peer_connection::configuration::media_engine::MediaEngine,
    rtp_transceiver::rtp_sender::{
        RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
    },
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc, watch},
    task::JoinHandle,
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use webrtc::{
    media_stream::{
        track_local::{TrackLocal, static_sample::TrackLocalStaticSample},
        track_remote::TrackRemote,
    },
    peer_connection::{
        PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler, RTCIceGatheringState,
        RTCPeerConnectionState, RTCSdpType, RTCSessionDescription,
    },
};

use super::{
    CommandQueue, DEFAULT_COMMAND_MESSAGE_LIMIT_BYTES, DEFAULT_COMMAND_QUEUE_CAPACITY,
    DataChannelCommandSession, RealtimeEnvelope, spawn_data_channel_command_session,
};
use crate::{
    backend::WindowId,
    control::ControlRegistry,
    media::{realtime_audio::RealtimeAudioSenderMetrics, realtime_video::VideoSenderStatistics},
};

pub type RealtimeCommandExecutor =
    Arc<dyn Fn(RealtimeEnvelope<Value>) -> Result<(), String> + Send + Sync>;
pub type TypedRealtimeCommandExecutor = Arc<
    dyn Fn(RealtimeEnvelope<super::action::RealtimeAction>) -> Result<(), String> + Send + Sync,
>;

#[derive(Clone)]
enum CommandDispatcher {
    Json(RealtimeCommandExecutor),
    Typed(TypedRealtimeCommandExecutor),
    Direct,
}

enum SessionCommandHandle {
    Json {
        session: tokio::sync::Mutex<Option<DataChannelCommandSession<Value>>>,
        queue: Arc<CommandQueue<Value>>,
    },
    Typed {
        session:
            tokio::sync::Mutex<Option<DataChannelCommandSession<super::action::RealtimeAction>>>,
        queue: Arc<CommandQueue<super::action::RealtimeAction>>,
    },
}

impl SessionCommandHandle {
    fn shutdown(&self) {
        match self {
            Self::Json { queue, .. } => queue.shutdown(),
            Self::Typed { queue, .. } => queue.shutdown(),
        }
    }

    async fn close(&self) -> bool {
        match self {
            Self::Json { session, .. } => {
                if let Some(command) = session.lock().await.take() {
                    return !command.close().await.drained;
                }
            }
            Self::Typed { session, .. } => {
                if let Some(command) = session.lock().await.take() {
                    return !command.close().await.drained;
                }
            }
        }
        false
    }
}
pub type SessionMediaTask = JoinHandle<Result<(), String>>;
pub type SessionMediaFuture =
    Pin<Box<dyn Future<Output = Result<Vec<SessionMediaTask>, String>> + Send>>;
pub type SessionMediaFactory = Arc<dyn Fn(SessionMediaContext) -> SessionMediaFuture + Send + Sync>;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AudioCaptureSource {
    #[default]
    Disabled,
    SystemLoopback,
    Microphone,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SessionMediaOptions {
    pub window_id: WindowId,
    #[serde(default)]
    pub audio_capture: AudioCaptureSource,
    #[serde(default)]
    pub audio_playback: bool,
}

/// Platform adapters own media production/consumption and use this cancellation
/// token for every worker. A factory must return all workers it starts.
pub struct SessionMediaContext {
    pub connection: Arc<dyn PeerConnection>,
    pub session_id: String,
    pub options: SessionMediaOptions,
    pub video_track: Arc<TrackLocalStaticSample>,
    pub audio_track: Arc<TrackLocalStaticSample>,
    pub remote_tracks: mpsc::Receiver<Arc<dyn TrackRemote>>,
    pub cancellation: CancellationToken,
    /// Latest WGC mailbox sequence, exposed by stream status for action fencing.
    pub latest_observation_id: Arc<AtomicU64>,
    /// Optional media-worker counters published through `computer.stream.status`.
    pub telemetry: Arc<SessionMediaTelemetry>,
    /// Per-session direct action executor slot populated by the desktop media
    /// factory so DataChannel dispatch avoids any global mutex or map lookup.
    pub(crate) action_executor: Arc<OnceLock<Arc<super::action::RealtimeActionExecutor>>>,
}

/// Media-worker counters published through `computer.stream.status`.
///
/// The media factory records counters here once per session without an extra
/// per-frame task or callback: `computer.stream.status` and `observe` read them
/// lock-free on demand.
#[derive(Default)]
pub struct SessionMediaTelemetry {
    video: OnceLock<Arc<VideoSenderStatistics>>,
    audio: OnceLock<RealtimeAudioSenderMetrics>,
    observation: OnceLock<Arc<crate::media::observation::ObservationSampler>>,
}

impl SessionMediaTelemetry {
    pub fn set_video(&self, statistics: Arc<VideoSenderStatistics>) {
        let _ = self.video.set(statistics);
    }

    pub fn set_audio(&self, metrics: RealtimeAudioSenderMetrics) {
        let _ = self.audio.set(metrics);
    }

    pub fn set_observation(&self, sampler: Arc<crate::media::observation::ObservationSampler>) {
        let _ = self.observation.set(sampler);
    }

    /// Sample the session's latest captured frame for a model adapter.
    /// Returns `None` when the session has no realtime capture attached.
    pub fn observe(&self, force: bool) -> Option<crate::media::observation::Observation> {
        let sampler = self.observation.get()?;
        if force {
            // Move the pacing clock back exactly one interval: the first
            // `try_sample` below passes the gate and re-claims the slot, so a
            // second attempt could only observe the pacing gate it just set.
            sampler.backdate(sampler.interval());
        }
        sampler.try_sample(Instant::now())
    }

    pub fn snapshot(&self) -> SessionMediaStatus {
        let video = self.video.get().map(|stats| video_status(stats));
        let audio = self.audio.get().map(audio_status);
        let observation = self.observation.get().map(|sampler| sampler.snapshot());
        SessionMediaStatus {
            video,
            audio,
            observation,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SessionMediaStatus {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoSenderStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioSenderStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation: Option<crate::media::observation::SamplerSnapshot>,
}

#[derive(Clone, Debug, Serialize)]
pub struct VideoSenderStatus {
    pub sent_frames: u64,
    pub overwritten_frames: u64,
    pub age_drops: u64,
    pub encoder_skips: u64,
    pub recent_frames: usize,
    pub mailbox_age_p50_ns: u64,
    pub mailbox_age_p95_ns: u64,
    pub encode_wall_p50_ns: u64,
    pub encode_wall_p95_ns: u64,
    pub capture_to_submit_p50_ns: u64,
    pub capture_to_submit_p95_ns: u64,
    /// End-to-end act-to-pixel-change: injection timestamp of the last accepted
    /// action -> first frame whose capture time postdates it (Miller-1968
    /// north-star metric). 0 when no act-adjacent sample exists yet.
    #[serde(skip_serializing_if = "is_zero")]
    pub act_to_change_p50_ns: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub act_to_change_p95_ns: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Clone, Debug, Serialize)]
pub struct AudioSenderStatus {
    /// Cumulative successful writes; the metric window itself is bounded.
    pub writes: usize,
    pub stale_block_drops: u64,
    pub stale_packet_drops: u64,
    pub write_errors: u64,
    pub captured_to_write_age_p50_ns: u64,
    pub captured_to_write_age_p95_ns: u64,
    pub write_duration_p50_ns: u64,
    pub write_duration_p95_ns: u64,
}

#[cfg(test)]
fn percentile(sorted: &[u64], p95: bool) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let index = if p95 {
        ((sorted.len() as u128 * 95).div_ceil(100) as usize).saturating_sub(1)
    } else {
        (sorted.len() / 2).saturating_sub(1)
    };
    sorted[index.min(sorted.len() - 1)]
}

/// Extract exact `(p50, p95)` in O(N) time using `select_nth_unstable`,
/// matching [`percentile`] on a fully sorted slice.
fn select_p50_p95(values: &mut [u64]) -> (u64, u64) {
    let n = values.len();
    if n == 0 {
        return (0, 0);
    }
    let p95_idx = ((n as u128 * 95).div_ceil(100) as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p50_idx = (n / 2).saturating_sub(1).min(n - 1);
    let (_, &mut p95, _) = values.select_nth_unstable(p95_idx);
    let p50 = if p50_idx == p95_idx {
        p95
    } else {
        let (_, &mut p50, _) = values[..p95_idx].select_nth_unstable(p50_idx);
        p50
    };
    (p50, p95)
}

fn video_status(statistics: &VideoSenderStatistics) -> VideoSenderStatus {
    let snapshot = statistics.snapshot();
    let n = snapshot.recent_timings.len().min(256);
    let mut scratch = [0u64; 256];
    for (i, timing) in snapshot.recent_timings.iter().take(n).enumerate() {
        scratch[i] = timing.mailbox_age.as_nanos() as u64;
    }
    let (mailbox_age_p50_ns, mailbox_age_p95_ns) = select_p50_p95(&mut scratch[..n]);
    for (i, timing) in snapshot.recent_timings.iter().take(n).enumerate() {
        scratch[i] = timing.encode_wall_time.as_nanos() as u64;
    }
    let (encode_wall_p50_ns, encode_wall_p95_ns) = select_p50_p95(&mut scratch[..n]);
    for (i, timing) in snapshot.recent_timings.iter().take(n).enumerate() {
        scratch[i] = timing.capture_to_submit.as_nanos() as u64;
    }
    let (capture_to_submit_p50_ns, capture_to_submit_p95_ns) = select_p50_p95(&mut scratch[..n]);
    let na = snapshot.act_to_change_ns.len().min(256);
    for (i, &val) in snapshot.act_to_change_ns.iter().take(na).enumerate() {
        scratch[i] = val;
    }
    let (act_to_change_p50_ns, act_to_change_p95_ns) = select_p50_p95(&mut scratch[..na]);
    VideoSenderStatus {
        sent_frames: snapshot.sent_frames,
        overwritten_frames: snapshot.overwritten_frames,
        age_drops: snapshot.age_drops,
        encoder_skips: snapshot.encoder_skips,
        recent_frames: snapshot.recent_timings.len(),
        mailbox_age_p50_ns,
        mailbox_age_p95_ns,
        encode_wall_p50_ns,
        encode_wall_p95_ns,
        capture_to_submit_p50_ns,
        capture_to_submit_p95_ns,
        act_to_change_p50_ns,
        act_to_change_p95_ns,
    }
}

fn audio_status(metrics: &RealtimeAudioSenderMetrics) -> AudioSenderStatus {
    let snapshot = metrics.snapshot();
    let n = snapshot.writes.len().min(256);
    let mut scratch = [0u64; 256];
    for (i, write) in snapshot.writes.iter().take(n).enumerate() {
        scratch[i] = write.captured_to_write_age_ns;
    }
    let (captured_to_write_age_p50_ns, captured_to_write_age_p95_ns) =
        select_p50_p95(&mut scratch[..n]);
    for (i, write) in snapshot.writes.iter().take(n).enumerate() {
        scratch[i] = write.write_duration_ns;
    }
    let (write_duration_p50_ns, write_duration_p95_ns) = select_p50_p95(&mut scratch[..n]);
    AudioSenderStatus {
        writes: metrics.writes_count(),
        stale_block_drops: snapshot.stale_block_drops,
        stale_packet_drops: snapshot.stale_packet_drops,
        write_errors: snapshot.write_errors,
        captured_to_write_age_p50_ns,
        captured_to_write_age_p95_ns,
        write_duration_p50_ns,
        write_duration_p95_ns,
    }
}

#[derive(Clone, Debug)]
pub struct RealtimeSessionConfig {
    pub max_sessions: usize,
    pub signaling_timeout: Duration,
    pub max_session_lifetime: Duration,
    pub close_timeout: Duration,
    /// Local UDP socket addresses for ICE host candidates. The default
    /// `127.0.0.1:0` keeps the transport loopback-only; use `0.0.0.0:0` (or a
    /// specific interface address) together with `allow_remote_candidates` to
    /// serve a client on another machine.
    pub udp_addrs: Vec<String>,
    /// STUN/TURN server URLs (`stun:host:port`, `turn:user:pass@host:port`)
    /// used for ICE candidate gathering in remote deployments.
    pub ice_servers: Vec<String>,
    /// When false (default) the SDP answer may only advertise loopback ICE
    /// candidates, preserving the local single-machine safety contract.
    /// Enable together with non-loopback `udp_addrs` for cross-machine use.
    pub allow_remote_candidates: bool,
    /// WebRTC handshake shape. `Standard` keeps the full ICE -> DTLS -> SCTP
    /// -> DCEP sequence. `Warp` enables the WARP building blocks the `rtc`
    /// crate implements: SPED (DTLS handshake rides in ICE connectivity checks)
    /// and SNAP (SCTP INIT carried in SDP, the association is born established).
    /// Peers that do not advertise the matching SDP attributes get the standard
    /// handshake automatically. SNAP relied on the local `vendor/rtc-dtls` patch
    /// (drain queued next-epoch records without dropping them) to avoid a ~1 s
    /// SCTP T3-rtx stall on connections where the peer's first application data
    /// arrived before the DTLS handshake completed.
    pub handshake: HandshakeMode,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HandshakeMode {
    #[default]
    Standard,
    Warp,
}

impl HandshakeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Warp => "warp",
        }
    }
}

impl Default for RealtimeSessionConfig {
    fn default() -> Self {
        Self {
            max_sessions: 4,
            signaling_timeout: Duration::from_secs(10),
            max_session_lifetime: Duration::from_secs(120),
            close_timeout: Duration::from_secs(2),
            udp_addrs: vec!["127.0.0.1:0".to_owned()],
            ice_servers: Vec::new(),
            allow_remote_candidates: false,
            handshake: HandshakeMode::Standard,
        }
    }
}

impl RealtimeSessionConfig {
    /// `transport_scope` reported in the offer: `remote_allowed` when the
    /// deployment explicitly enables non-loopback candidates, otherwise the
    /// safe `loopback_only` default.
    pub fn transport_scope(&self) -> &'static str {
        if self.allow_remote_candidates {
            "remote_allowed"
        } else {
            "loopback_only"
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionError {
    InvalidArgument(String),
    LeaseRejected,
    SessionUnavailable,
    CapacityReached,
    Signaling(String),
    Media(String),
    Timeout,
}

impl SessionError {
    pub fn category(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) => "invalid_argument",
            Self::LeaseRejected => "lease_rejected",
            Self::SessionUnavailable => "session_unavailable",
            Self::CapacityReached => "capacity_reached",
            Self::Signaling(_) => "signaling_failed",
            Self::Media(_) => "media_failed",
            Self::Timeout => "timeout",
        }
    }
}
impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument(s) | Self::Signaling(s) | Self::Media(s) => f.write_str(s),
            Self::LeaseRejected => {
                f.write_str("session requires the owning active lease and epoch")
            }
            Self::SessionUnavailable => {
                f.write_str("session is absent or belongs to another MCP client")
            }
            Self::CapacityReached => {
                f.write_str("realtime session capacity is exhausted, including pending cleanup")
            }
            Self::Timeout => f.write_str("realtime operation exceeded its deadline"),
        }
    }
}
impl std::error::Error for SessionError {}

#[derive(Clone, Debug, Serialize)]
pub struct SessionOffer {
    pub session_id: String,
    pub lease_epoch: u64,
    pub description: Value,
    pub data_channel_label: &'static str,
    pub expires_in_seconds: u64,
    pub transport_scope: &'static str,
    pub handshake: &'static str,
}
#[derive(Clone, Debug, Serialize)]
pub struct SessionObservation {
    /// Use as `observation_id` when proposing an action from this frame.
    pub observation_id: String,
    pub width: u32,
    pub height: u32,
    /// Captured frame dimensions before downscaling (observation `width`/`height`
    /// are the JPEG dimensions). Scale observation-pixel action coordinates by
    /// `source_width / width` and `source_height / height`.
    pub source_width: u32,
    pub source_height: u32,
    pub media_type: &'static str,
    pub image_base64: String,
    /// Optional non-silent capture audio window (`audio/wav`, PCM16 mono
    /// 16 kHz) for omni models.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_media_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_base64: Option<String>,
    /// Optional deterministic tile-level diff metadata against the previous
    /// sampled observation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<crate::media::observation::ObservationDiffMeta>,
}
#[derive(Clone, Debug, Serialize)]
pub struct SessionStatus {
    pub session_id: String,
    pub phase: &'static str,
    pub connection_state: String,
    pub media_attached: bool,
    pub latest_observation_id: Option<String>,
    pub expires_in_seconds: u64,
    pub media: SessionMediaStatus,
    pub handshake: &'static str,
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SessionCloseReport {
    pub admission_closed: bool,
    /// An in-flight OS call may continue after the bounded close wait.
    pub cleanup_pending: bool,
}

struct Handler {
    gathered: Arc<Notify>,
    state: watch::Sender<RTCPeerConnectionState>,
    remote_tracks: mpsc::Sender<Arc<dyn TrackRemote>>,
    cancellation: CancellationToken,
    reap_notify: Arc<Notify>,
}
#[async_trait::async_trait]
impl PeerConnectionEventHandler for Handler {
    async fn on_ice_gathering_state_change(&self, state: RTCIceGatheringState) {
        if state == RTCIceGatheringState::Complete {
            self.gathered.notify_one();
        }
    }
    async fn on_connection_state_change(&self, state: RTCPeerConnectionState) {
        self.state.send_replace(state);
        if matches!(
            state,
            RTCPeerConnectionState::Failed | RTCPeerConnectionState::Closed
        ) {
            self.cancellation.cancel();
            self.reap_notify.notify_one();
        }
    }
    async fn on_track(&self, track: Arc<dyn TrackRemote>) {
        if self.remote_tracks.try_send(track).is_err() {
            self.cancellation.cancel();
            self.reap_notify.notify_one();
        }
    }
}

struct SessionRecord {
    id: String,
    client_id: String,
    lease_id: String,
    epoch: u64,
    expires_at: Instant,
    phase: AtomicU8,
    connection: Arc<dyn PeerConnection>,
    state: watch::Receiver<RTCPeerConnectionState>,
    cancellation: CancellationToken,
    latest_observation_id: Arc<AtomicU64>,
    telemetry: Arc<SessionMediaTelemetry>,
    handshake: HandshakeMode,
    command: SessionCommandHandle,
    media_context: tokio::sync::Mutex<Option<SessionMediaContext>>,
    media_tasks: tokio::sync::Mutex<Vec<SessionMediaTask>>,
    _capacity: Arc<OwnedSemaphorePermit>,
}
impl Drop for SessionRecord {
    fn drop(&mut self) {
        self.cancellation.cancel();
        self.command.shutdown();
        for task in self.media_tasks.get_mut().drain(..) {
            task.abort();
        }
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let connection = Arc::clone(&self.connection);
            runtime.spawn(async move {
                let _ = connection.close().await;
            });
        }
    }
}
struct Inner {
    controls: Arc<ControlRegistry>,
    execute: CommandDispatcher,
    factory: Option<SessionMediaFactory>,
    sessions: Mutex<HashMap<String, Arc<SessionRecord>>>,
    capacity: Arc<Semaphore>,
    config: RealtimeSessionConfig,
    /// Codec registry template cloned per offer instead of rebuilding per session.
    media_engine: MediaEngine,
    /// Wakes `reap_sessions` on session add/cancel/drop so idle managers do not poll.
    reap_notify: Arc<Notify>,
}
impl Drop for Inner {
    fn drop(&mut self) {
        for session in self
            .sessions
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
        {
            session.cancellation.cancel();
        }
        self.reap_notify.notify_one();
    }
}

#[derive(Clone)]
pub struct RealtimeSessionManager {
    inner: Arc<Inner>,
}

impl RealtimeSessionManager {
    pub fn new(controls: Arc<ControlRegistry>, execute: RealtimeCommandExecutor) -> Self {
        Self::with_config(controls, execute, None, RealtimeSessionConfig::default())
            .expect("default realtime configuration is valid")
    }
    pub fn with_config(
        controls: Arc<ControlRegistry>,
        execute: RealtimeCommandExecutor,
        factory: Option<SessionMediaFactory>,
        config: RealtimeSessionConfig,
    ) -> Result<Self, SessionError> {
        Self::with_dispatcher(controls, CommandDispatcher::Json(execute), factory, config)
    }

    /// Production constructor that deserializes DataChannel envelopes directly
    /// into [`super::action::RealtimeAction`], bypassing `serde_json::Value`.
    pub fn with_typed_config(
        controls: Arc<ControlRegistry>,
        execute: TypedRealtimeCommandExecutor,
        factory: Option<SessionMediaFactory>,
        config: RealtimeSessionConfig,
    ) -> Result<Self, SessionError> {
        Self::with_dispatcher(controls, CommandDispatcher::Typed(execute), factory, config)
    }

    /// Crate-internal desktop constructor that binds each session's DataChannel
    /// dispatcher directly to its per-session `OnceLock<Arc<RealtimeActionExecutor>>`
    /// without a global mutex or session-id map lookup.
    #[cfg(all(windows, feature = "media-codecs"))]
    pub(crate) fn with_desktop_factory(
        controls: Arc<ControlRegistry>,
        factory: SessionMediaFactory,
        config: RealtimeSessionConfig,
    ) -> Result<Self, SessionError> {
        Self::with_dispatcher(controls, CommandDispatcher::Direct, Some(factory), config)
    }

    fn with_dispatcher(
        controls: Arc<ControlRegistry>,
        execute: CommandDispatcher,
        factory: Option<SessionMediaFactory>,
        config: RealtimeSessionConfig,
    ) -> Result<Self, SessionError> {
        if !(1..=16).contains(&config.max_sessions)
            || config.signaling_timeout.is_zero()
            || config.close_timeout.is_zero()
            || config.max_session_lifetime.is_zero()
        {
            return Err(SessionError::InvalidArgument(
                "invalid realtime capacity or deadline".into(),
            ));
        }
        let mut media_engine = MediaEngine::default();
        media_engine
            .register_default_codecs()
            .map_err(signaling_error)?;
        let reap_notify = Arc::new(Notify::new());
        let inner = Arc::new(Inner {
            controls,
            execute,
            factory,
            capacity: Arc::new(Semaphore::new(config.max_sessions)),
            sessions: Mutex::new(HashMap::new()),
            config,
            media_engine,
            reap_notify: Arc::clone(&reap_notify),
        });
        tokio::spawn(reap_sessions(Arc::downgrade(&inner), reap_notify));
        Ok(Self { inner })
    }

    pub async fn create(
        &self,
        client_id: &str,
        lease_id: &str,
        lease_epoch: u64,
        options: SessionMediaOptions,
    ) -> Result<SessionOffer, SessionError> {
        if client_id.is_empty() || client_id.len() > 128 || lease_id.len() > 128 {
            return Err(SessionError::InvalidArgument(
                "invalid client or lease identity".into(),
            ));
        }
        self.authorize(lease_id, lease_epoch)?;
        let permit = Arc::clone(&self.inner.capacity)
            .try_acquire_owned()
            .map_err(|_| SessionError::CapacityReached)?;
        let cancellation = CancellationToken::new();
        let gathered = Arc::new(Notify::new());
        let (state_tx, state_rx) = watch::channel(RTCPeerConnectionState::New);
        let (remote_tx, remote_rx) = mpsc::channel(2);
        let mut builder = PeerConnectionBuilder::new()
            .with_media_engine(self.inner.media_engine.clone())
            .with_handler(Arc::new(Handler {
                gathered: Arc::clone(&gathered),
                state: state_tx,
                remote_tracks: remote_tx,
                cancellation: cancellation.clone(),
                reap_notify: Arc::clone(&self.inner.reap_notify),
            }))
            .with_udp_addrs(self.inner.config.udp_addrs.clone())
            .with_data_channel_send_buffer_limit(256 * 1024);
        if self.inner.config.handshake == HandshakeMode::Warp {
            let settings = webrtc::peer_connection::SettingEngineBuilder::new()
                .with_ice_sped(
                    rtc::peer_connection::configuration::setting_engine::IceSpedMode::Negotiated,
                )
                .with_sctp_snap(
                    rtc::peer_connection::configuration::setting_engine::SctpSnapMode::Enabled,
                )
                .build();
            builder = builder.with_setting_engine(settings);
        }
        if !self.inner.config.ice_servers.is_empty() {
            let ice_servers = self
                .inner
                .config
                .ice_servers
                .iter()
                .map(|url| rtc::peer_connection::configuration::RTCIceServer {
                    urls: vec![url.clone()],
                    ..Default::default()
                })
                .collect();
            let configuration = rtc::peer_connection::configuration::RTCConfigurationBuilder::new()
                .with_ice_servers(ice_servers)
                .build();
            builder = builder.with_configuration(configuration);
        }
        let connection: Arc<dyn PeerConnection> =
            Arc::new(builder.build().await.map_err(signaling_error)?);
        let mut guard = CloseOnDrop(Some(Arc::clone(&connection)));
        let id = Uuid::new_v4().to_string();
        let video_track = make_track(&id, RtpCodecKind::Video)?;
        let audio_track = make_track(&id, RtpCodecKind::Audio)?;
        let video_dyn: Arc<dyn TrackLocal> = video_track.clone();
        let audio_dyn: Arc<dyn TrackLocal> = audio_track.clone();
        connection
            .add_track(video_dyn)
            .await
            .map_err(signaling_error)?;
        connection
            .add_track(audio_dyn)
            .await
            .map_err(signaling_error)?;
        let channel = connection
            .create_data_channel("computer-use", None)
            .await
            .map_err(signaling_error)?;
        let offer = connection
            .create_offer(None)
            .await
            .map_err(signaling_error)?;
        connection
            .set_local_description(offer)
            .await
            .map_err(signaling_error)?;
        tokio::time::timeout(self.inner.config.signaling_timeout, gathered.notified())
            .await
            .map_err(|_| SessionError::Timeout)?;
        let description = connection
            .local_description()
            .await
            .ok_or_else(|| SessionError::Signaling("local offer is absent".into()))?;
        self.authorize(lease_id, lease_epoch)?;
        let permit = Arc::new(permit);
        let worker_permit = Arc::clone(&permit);
        let worker_cancellation = cancellation.clone();
        let action_executor: Arc<OnceLock<Arc<super::action::RealtimeActionExecutor>>> =
            Arc::new(OnceLock::new());
        let command = match &self.inner.execute {
            CommandDispatcher::Json(execute) => {
                let (queue, receiver) = CommandQueue::bounded(
                    Arc::clone(&self.inner.controls),
                    &id,
                    DEFAULT_COMMAND_QUEUE_CAPACITY,
                    lease_epoch,
                );
                let queue = Arc::new(queue);
                let execute = Arc::clone(execute);
                let session = spawn_data_channel_command_session(
                    channel,
                    Arc::clone(&queue),
                    receiver,
                    DEFAULT_COMMAND_MESSAGE_LIMIT_BYTES,
                    move |command| {
                        let _capacity = &worker_permit;
                        if worker_cancellation.is_cancelled() {
                            return Err("session_closed".into());
                        }
                        execute(command)
                    },
                )
                .map_err(|e| SessionError::Signaling(format!("command channel failed: {e:?}")))?;
                SessionCommandHandle::Json {
                    session: tokio::sync::Mutex::new(Some(session)),
                    queue,
                }
            }
            CommandDispatcher::Typed(execute) => {
                let (queue, receiver) = CommandQueue::bounded(
                    Arc::clone(&self.inner.controls),
                    &id,
                    DEFAULT_COMMAND_QUEUE_CAPACITY,
                    lease_epoch,
                );
                let queue = Arc::new(queue);
                let execute = Arc::clone(execute);
                let session = spawn_data_channel_command_session(
                    channel,
                    Arc::clone(&queue),
                    receiver,
                    DEFAULT_COMMAND_MESSAGE_LIMIT_BYTES,
                    move |command| {
                        let _capacity = &worker_permit;
                        if worker_cancellation.is_cancelled() {
                            return Err("session_closed".into());
                        }
                        execute(command)
                    },
                )
                .map_err(|e| SessionError::Signaling(format!("command channel failed: {e:?}")))?;
                SessionCommandHandle::Typed {
                    session: tokio::sync::Mutex::new(Some(session)),
                    queue,
                }
            }
            CommandDispatcher::Direct => {
                let (queue, receiver) = CommandQueue::bounded(
                    Arc::clone(&self.inner.controls),
                    &id,
                    DEFAULT_COMMAND_QUEUE_CAPACITY,
                    lease_epoch,
                );
                let queue = Arc::new(queue);
                let slot = Arc::clone(&action_executor);
                let session = spawn_data_channel_command_session(
                    channel,
                    Arc::clone(&queue),
                    receiver,
                    DEFAULT_COMMAND_MESSAGE_LIMIT_BYTES,
                    move |command| {
                        let _capacity = &worker_permit;
                        if worker_cancellation.is_cancelled() {
                            return Err("session_closed".into());
                        }
                        let executor = slot.get().ok_or("media_not_ready")?;
                        executor.execute(command)
                    },
                )
                .map_err(|e| SessionError::Signaling(format!("command channel failed: {e:?}")))?;
                SessionCommandHandle::Typed {
                    session: tokio::sync::Mutex::new(Some(session)),
                    queue,
                }
            }
        };
        let telemetry = Arc::new(SessionMediaTelemetry::default());
        let context = SessionMediaContext {
            connection: Arc::clone(&connection),
            session_id: id.clone(),
            options,
            video_track,
            audio_track,
            remote_tracks: remote_rx,
            cancellation: cancellation.clone(),
            latest_observation_id: Arc::new(AtomicU64::new(0)),
            telemetry: Arc::clone(&telemetry),
            action_executor,
        };
        let latest_observation_id = Arc::clone(&context.latest_observation_id);
        let record = Arc::new(SessionRecord {
            id: id.clone(),
            client_id: client_id.into(),
            lease_id: lease_id.into(),
            epoch: lease_epoch,
            expires_at: Instant::now() + self.inner.config.max_session_lifetime,
            phase: AtomicU8::new(0),
            connection,
            state: state_rx,
            cancellation,
            latest_observation_id,
            telemetry,
            handshake: self.inner.config.handshake,
            command,
            media_context: tokio::sync::Mutex::new(Some(context)),
            media_tasks: tokio::sync::Mutex::new(Vec::new()),
            _capacity: permit,
        });
        self.inner
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id.clone(), record);
        self.inner.reap_notify.notify_one();
        guard.0.take();
        Ok(SessionOffer {
            session_id: id,
            lease_epoch,
            description: serde_json::to_value(description).map_err(signaling_error)?,
            data_channel_label: "computer-use",
            expires_in_seconds: self.inner.config.max_session_lifetime.as_secs(),
            transport_scope: self.inner.config.transport_scope(),
            handshake: self.inner.config.handshake.as_str(),
        })
    }

    pub async fn answer(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
        description: Value,
    ) -> Result<SessionStatus, SessionError> {
        let record = self.owned(client_id, lease_id, epoch, id)?;
        validate_answer_candidates(&description, self.inner.config.allow_remote_candidates)?;
        let answer: RTCSessionDescription = serde_json::from_value(description)
            .map_err(|e| SessionError::InvalidArgument(e.to_string()))?;
        if answer.sdp_type != RTCSdpType::Answer {
            return Err(SessionError::InvalidArgument(
                "expected an SDP answer".into(),
            ));
        }
        record
            .phase
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                SessionError::InvalidArgument("session offer was already answered or closed".into())
            })?;
        let deadline = tokio::time::Instant::now() + self.inner.config.signaling_timeout;
        let result = async {
            tokio::time::timeout_at(deadline, record.connection.set_remote_description(answer))
                .await
                .map_err(|_| SessionError::Timeout)?
                .map_err(signaling_error)?;
            let mut state = record.state.clone();
            tokio::time::timeout_at(deadline, async {
                loop {
                    let current = *state.borrow_and_update();
                    match current {
                        RTCPeerConnectionState::Connected => break Ok(()),
                        RTCPeerConnectionState::Failed | RTCPeerConnectionState::Closed => {
                            break Err(SessionError::SessionUnavailable);
                        }
                        _ => {}
                    }
                    state
                        .changed()
                        .await
                        .map_err(|_| SessionError::SessionUnavailable)?;
                }
            })
            .await
            .map_err(|_| SessionError::Timeout)??;
            self.authorize(lease_id, epoch)?;
            if let Some(factory) = self.inner.factory.as_ref() {
                let context = record
                    .media_context
                    .lock()
                    .await
                    .take()
                    .ok_or(SessionError::SessionUnavailable)?;
                let tasks = tokio::time::timeout_at(deadline, factory(context))
                    .await
                    .map_err(|_| SessionError::Timeout)?
                    .map_err(SessionError::Media)?;
                *record.media_tasks.lock().await = tasks;
                record.phase.store(2, Ordering::Release);
            } else {
                record.phase.store(4, Ordering::Release);
            }
            self.status(client_id, lease_id, epoch, id)
        }
        .await;
        if result.is_err() {
            record.command.shutdown();
            record.cancellation.cancel();
            self.inner.reap_notify.notify_one();
        }
        result
    }

    pub fn status(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
    ) -> Result<SessionStatus, SessionError> {
        let record = self.owned(client_id, lease_id, epoch, id)?;
        Ok(record_status(&record))
    }

    /// Sample the session's latest captured frame as a model-facing JPEG
    /// observation. `force` bypasses the pacing interval for an immediate
    /// post-action refresh; otherwise the sampler's configured interval wins.
    pub fn observe(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
        force: bool,
    ) -> Result<SessionObservation, SessionError> {
        let record = self.owned(client_id, lease_id, epoch, id)?;
        let observation = record
            .telemetry
            .observe(force)
            .ok_or_else(|| SessionError::Media("no fresh observation available".into()))?;
        let (audio_media_type, audio_base64) = match observation.audio_base64 {
            Some(pre_encoded) if !pre_encoded.is_empty() => (Some("audio/wav"), Some(pre_encoded)),
            _ => match &observation.audio_wav {
                Some(wav) => (
                    Some("audio/wav"),
                    Some(base64::Engine::encode(
                        &base64::engine::general_purpose::STANDARD,
                        wav,
                    )),
                ),
                None => (None, None),
            },
        };
        let image_base64 = match observation.image_base64 {
            Some(pre_encoded) if !pre_encoded.is_empty() => pre_encoded,
            _ => base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                &observation.jpeg,
            ),
        };
        Ok(SessionObservation {
            observation_id: observation.observation_id.to_string(),
            width: observation.width,
            height: observation.height,
            source_width: observation.source_width,
            source_height: observation.source_height,
            media_type: "image/jpeg",
            image_base64,
            audio_media_type,
            audio_base64,
            diff: observation.diff,
        })
    }

    /// Tests and platform assemblers can attach media manually when no factory
    /// was configured. Production servers should inject a factory instead.
    pub async fn take_media_context(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
    ) -> Result<SessionMediaContext, SessionError> {
        let record = self.owned(client_id, lease_id, epoch, id)?;
        record
            .media_context
            .lock()
            .await
            .take()
            .ok_or(SessionError::SessionUnavailable)
    }

    pub async fn close(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
    ) -> Result<SessionCloseReport, SessionError> {
        // A known owner may close its own expired session. Closing is cleanup,
        // and does not authorize any new desktop or microphone operation.
        let record = self.lookup(client_id, lease_id, epoch, id)?;
        record.command.shutdown();
        record.cancellation.cancel();
        record.phase.store(3, Ordering::Release);
        self.inner
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(id);
        bounded_close(record, self.inner.config.close_timeout).await
    }

    /// Called when the last handler clone for a Streamable HTTP MCP session is
    /// dropped. The supervisor owns asynchronous cleanup.
    pub fn cancel_client(&self, client_id: &str) {
        let mut cancelled_any = false;
        for record in self
            .inner
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
        {
            if record.client_id == client_id {
                record.command.shutdown();
                record.cancellation.cancel();
                cancelled_any = true;
            }
        }
        if cancelled_any {
            self.inner.reap_notify.notify_one();
        }
    }
    pub async fn close_all(&self) {
        let records: Vec<_> = self
            .inner
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
            .map(|(_, s)| s)
            .collect();
        let mut tasks = Vec::new();
        for record in records {
            record.command.shutdown();
            record.cancellation.cancel();
            let limit = self.inner.config.close_timeout;
            tasks.push(tokio::spawn(
                async move { bounded_close(record, limit).await },
            ));
        }
        for task in tasks {
            let _ = task.await;
        }
    }
    fn authorize(&self, lease_id: &str, epoch: u64) -> Result<(), SessionError> {
        self.inner
            .controls
            .authorize_binding(lease_id, epoch)
            .map_err(|_| SessionError::LeaseRejected)
    }
    fn lookup(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
    ) -> Result<Arc<SessionRecord>, SessionError> {
        let sessions = self
            .inner
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        sessions
            .get(id)
            .filter(|r| r.client_id == client_id && r.lease_id == lease_id && r.epoch == epoch)
            .cloned()
            .ok_or(SessionError::SessionUnavailable)
    }
    fn owned(
        &self,
        client_id: &str,
        lease_id: &str,
        epoch: u64,
        id: &str,
    ) -> Result<Arc<SessionRecord>, SessionError> {
        let record = self.lookup(client_id, lease_id, epoch, id)?;
        self.authorize(lease_id, epoch)?;
        if record.cancellation.is_cancelled() || record.expires_at <= Instant::now() {
            return Err(SessionError::SessionUnavailable);
        }
        Ok(record)
    }
}

fn signaling_error(e: impl std::fmt::Display) -> SessionError {
    SessionError::Signaling(e.to_string())
}
fn record_status(record: &SessionRecord) -> SessionStatus {
    let phase = record.phase.load(Ordering::Acquire);
    SessionStatus {
        session_id: record.id.clone(),
        phase: match phase {
            0 => "awaiting_answer",
            1 => "connecting",
            2 => "streaming",
            4 => "connected",
            _ => "closing",
        },
        connection_state: connection_state_name(*record.state.borrow()).to_owned(),
        media_attached: phase == 2,
        latest_observation_id: match record.latest_observation_id.load(Ordering::Acquire) {
            0 => None,
            sequence => Some(sequence.to_string()),
        },
        expires_in_seconds: record
            .expires_at
            .saturating_duration_since(Instant::now())
            .as_secs(),
        media: record.telemetry.snapshot(),
        handshake: record.handshake.as_str(),
    }
}

fn connection_state_name(state: RTCPeerConnectionState) -> &'static str {
    match state {
        RTCPeerConnectionState::New => "new",
        RTCPeerConnectionState::Connecting => "connecting",
        RTCPeerConnectionState::Connected => "connected",
        RTCPeerConnectionState::Disconnected => "disconnected",
        RTCPeerConnectionState::Failed => "failed",
        RTCPeerConnectionState::Closed => "closed",
        _ => "unknown",
    }
}

fn make_track(id: &str, kind: RtpCodecKind) -> Result<Arc<TrackLocalStaticSample>, SessionError> {
    let audio = kind == RtpCodecKind::Audio;
    let codec = RTCRtpCodec {
        mime_type: if audio { "audio/opus" } else { "video/H264" }.into(),
        clock_rate: if audio { 48_000 } else { 90_000 },
        channels: if audio { 2 } else { 0 },
        ..Default::default()
    };
    let ssrc = if audio { 4101 } else { 4102 };
    Ok(Arc::new(
        TrackLocalStaticSample::new(
            Instant::now(),
            MediaStreamTrack::new(
                id.into(),
                format!("{id}-{}", if audio { "audio" } else { "video" }),
                if audio { "audio" } else { "video" }.into(),
                kind,
                vec![RTCRtpEncodingParameters {
                    rtp_coding_parameters: RTCRtpCodingParameters {
                        ssrc: Some(ssrc),
                        ..Default::default()
                    },
                    codec,
                    ..Default::default()
                }],
            ),
        )
        .map_err(signaling_error)?,
    ))
}

struct CloseOnDrop(Option<Arc<dyn PeerConnection>>);
impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        if let Some(connection) = self.0.take() {
            tokio::spawn(async move {
                let _ = connection.close().await;
            });
        }
    }
}

async fn bounded_close(
    record: Arc<SessionRecord>,
    limit: Duration,
) -> Result<SessionCloseReport, SessionError> {
    record.command.shutdown();
    record.cancellation.cancel();
    record.phase.store(3, Ordering::Release);
    // Retain the capacity permit until cleanup actually finishes. A hung OS
    // callback must never let callers allocate an unbounded series of workers.
    let cleanup = tokio::spawn(async move {
        for task in record.media_tasks.lock().await.drain(..) {
            let _ = task.await;
        }
        let _ = record.connection.close().await;
        record.command.close().await
    });
    match tokio::time::timeout(limit, cleanup).await {
        Ok(Ok(cleanup_pending)) => Ok(SessionCloseReport {
            admission_closed: true,
            cleanup_pending,
        }),
        Ok(Err(e)) => Err(SessionError::Signaling(format!(
            "session cleanup task failed: {e}"
        ))),
        Err(_) => Ok(SessionCloseReport {
            admission_closed: true,
            cleanup_pending: true,
        }),
    }
}

/// Upper bound between background checks for silent external lease revocation
/// while at least one session is active. When no sessions exist, `reap_sessions`
/// parks on `reap_notify` with zero timer polling.
const LEASE_RECHECK_INTERVAL: Duration = Duration::from_millis(250);

async fn reap_sessions(inner: Weak<Inner>, reap_notify: Arc<Notify>) {
    loop {
        // Register the waiter before inspecting `inner` and `sessions` so no
        // concurrent insert, cancel, or `Inner::drop` notification can be lost.
        let notified = reap_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let (records, next_deadline, close_timeout) = {
            let Some(inner) = inner.upgrade() else {
                break;
            };
            let now = Instant::now();
            let mut sessions = inner
                .sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let reaped: Vec<_> = sessions
                .extract_if(|_, r| {
                    r.cancellation.is_cancelled()
                        || r.expires_at <= now
                        || inner
                            .controls
                            .authorize_binding(&r.lease_id, r.epoch)
                            .is_err()
                })
                .map(|(_, record)| record)
                .collect();
            let earliest_expiry = sessions.values().map(|r| r.expires_at).min();
            let next_deadline =
                earliest_expiry.map(|expiry| expiry.min(now + LEASE_RECHECK_INTERVAL));
            (reaped, next_deadline, inner.config.close_timeout)
        };

        for record in records {
            record.cancellation.cancel();
            tokio::spawn(async move {
                let _ = bounded_close(record, close_timeout).await;
            });
        }

        match next_deadline {
            None => notified.await,
            Some(deadline) => {
                tokio::select! {
                    () = notified => {}
                    () = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => {}
                }
            }
        }
    }
}

fn validate_answer_candidates(description: &Value, allow_remote: bool) -> Result<(), SessionError> {
    let sdp = description
        .get("sdp")
        .and_then(Value::as_str)
        .ok_or_else(|| SessionError::InvalidArgument("SDP text is required".into()))?;
    if sdp.len() > 128 * 1024 {
        return Err(SessionError::InvalidArgument("SDP exceeds 128 KiB".into()));
    }
    let mut candidates = 0;
    for line in sdp.lines().filter(|line| line.starts_with("a=candidate:")) {
        let address = line
            .split_whitespace()
            .nth(4)
            .and_then(|address| address.parse::<std::net::IpAddr>().ok())
            .ok_or_else(|| {
                SessionError::InvalidArgument("candidate address must be an IP".into())
            })?;
        if !allow_remote && !address.is_loopback() {
            return Err(SessionError::InvalidArgument(
                "only loopback ICE candidates are supported".into(),
            ));
        }
        candidates += 1;
    }
    if candidates == 0 {
        return Err(SessionError::InvalidArgument(
            "complete non-trickle SDP with ICE candidates is required".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod status_tests {
    use super::*;

    #[test]
    fn percentile_handles_empty_single_and_multiple_samples() {
        assert_eq!(percentile(&[], false), 0);
        assert_eq!(percentile(&[], true), 0);
        assert_eq!(percentile(&[7], false), 7);
        assert_eq!(percentile(&[7], true), 7);
        let sorted = (1..=100).collect::<Vec<u64>>();
        assert_eq!(percentile(&sorted, false), 50);
        assert_eq!(percentile(&sorted, true), 95);

        // Verify O(N) select_p50_p95 matches sorted percentile across sizes and permutations.
        for len in [0usize, 1, 2, 3, 19, 20, 100, 256] {
            let mut input: Vec<u64> = (0..len)
                .map(|i| ((i * 73 + 19) % (len.max(1) * 3)) as u64)
                .collect();
            let mut sorted_ref = input.clone();
            sorted_ref.sort_unstable();
            let expected = (percentile(&sorted_ref, false), percentile(&sorted_ref, true));
            assert_eq!(select_p50_p95(&mut input), expected, "len={len}");
        }
    }

    /// `force` must produce a second sample inside the pacing interval, and a
    /// plain `observe` immediately after it must still respect pacing.
    #[test]
    fn forced_observation_bypasses_pacing_once() {
        use crate::{
            backend::Frame,
            media::{
                LatestFrameMailbox,
                observation::{ObservationSampler, SamplerConfig},
            },
        };

        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = Arc::new(ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Instant::now().elapsed() + Duration::from_secs(60),
                target: Some((8, 8)),
                ..Default::default()
            },
        ));
        let telemetry = SessionMediaTelemetry::default();
        telemetry.set_observation(Arc::clone(&sampler));
        mailbox
            .publish(
                Frame {
                    width: 16,
                    height: 16,
                    bgra: [40, 80, 120, 255].repeat(16 * 16),
                },
                Instant::now(),
            )
            .unwrap();
        sampler.backdate(Duration::from_secs(120));
        assert!(telemetry.observe(false).is_some());
        mailbox
            .publish(
                Frame {
                    width: 16,
                    height: 16,
                    bgra: [120, 80, 40, 255].repeat(16 * 16),
                },
                Instant::now(),
            )
            .unwrap();
        // A 60 s interval is still pending, so only `force` can sample now.
        assert!(telemetry.observe(false).is_none());
        assert!(telemetry.observe(true).is_some());
    }

    #[test]
    fn media_telemetry_snapshot_summarises_video_and_audio_without_frames() {
        let telemetry = SessionMediaTelemetry::default();
        assert!(telemetry.snapshot().video.is_none());
        assert!(telemetry.snapshot().audio.is_none());

        telemetry.set_video(Arc::new(VideoSenderStatistics::default()));
        let audio = RealtimeAudioSenderMetrics::default();
        audio.record_for_test(10, 4);
        audio.record_for_test(20, 6);
        telemetry.set_audio(audio);

        let snapshot = telemetry.snapshot();
        let video = snapshot.video.unwrap();
        assert_eq!(video.sent_frames, 0);
        assert_eq!(video.recent_frames, 0);
        let audio = snapshot.audio.unwrap();
        assert_eq!(audio.writes, 2);
        assert_eq!(audio.captured_to_write_age_p50_ns, 10);
        assert_eq!(audio.captured_to_write_age_p95_ns, 20);
        assert_eq!(audio.write_duration_p50_ns, 4);
        assert_eq!(audio.write_duration_p95_ns, 6);
    }
}
