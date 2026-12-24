//! Tiered fast/slow model router (`T0_Skip` / `T1_Fast` / `T2_Slow`) with
//! hysteresis thresholds, stall escalation, and voice barge-in escalation.
//!
//! Aligns with `docs/model-primitives-and-trace.md`:
//! - `T0_Skip`: zero-inference skip when `changed_tiles == 0`, `!is_keyframe`,
//!   no audio VAD, and instruction is unchanged.
//! - `T1_Fast`: Route B (`DiffReflexNet`, 5–15 ms, non-autoregressive).
//! - `T2_Slow`: Route A (2B–3B QLoRA VLM / Omni, `CompactNorm1000`).
//! - Hysteresis: `theta_down > theta_up` prevents rapid tier oscillation.

use std::{
    borrow::Cow,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use base64::Engine as _;
use serde::{Deserialize, Deserializer, de};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::Mutex as AsyncMutex,
};

use crate::media::observation::Observation;

use super::{
    model_adapter::{ModelAdapter, ProposedAction, norm1000_to_pixel},
    trace::TraceDecisionTier,
};

/// Proposal returned by a Route B (`T1_Fast`) non-autoregressive reflex model.
#[derive(Clone, Debug, PartialEq)]
pub struct FastReflexProposal {
    pub action: ProposedAction,
    /// Calibrated confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// When `Some(reason)`, the reflex model explicitly requests `T2_Slow`.
    pub escalate_reason: Option<String>,
    pub raw_text: String,
}

/// Abstraction over a System-1 (`T1_Fast`) reflex model backend (e.g. local
/// ONNX Runtime or IPC worker).
#[async_trait]
pub trait FastReflexAdapter: Send + Sync {
    async fn propose_fast(
        &self,
        observation: &Observation,
        instruction: &str,
        subgoal_hint: Option<&str>,
    ) -> Result<FastReflexProposal, String>;
}

/// Hysteresis and escalation thresholds for [`TieredModelAdapter`].
#[derive(Clone, Copy, Debug)]
pub struct TierRouterConfig {
    /// Escalate `T1 -> T2` when `confidence < theta_up`.
    pub theta_up: f32,
    /// Return `T2 -> T1` only when `confidence >= theta_down` for
    /// `down_streak_required` consecutive frames (`theta_down > theta_up`).
    pub theta_down: f32,
    /// Consecutive high-confidence `T1` probes required before handing control
    /// back from `T2_Slow` to `T1_Fast`.
    pub down_streak_required: u32,
    /// Escalate `T1 -> T2` when this many consecutive non-noop `T1` actions
    /// fail to produce visual tile changes on the subsequent observation.
    pub stall_limit: u32,
    /// Enable `T0_Skip` on static non-keyframe observations without audio.
    pub skip_static_frames: bool,
    /// Escalate immediately to `T2_Slow` when non-silent audio (VAD) arrives.
    pub escalate_on_audio: bool,
}

impl Default for TierRouterConfig {
    fn default() -> Self {
        Self {
            theta_up: 0.65,
            theta_down: 0.80,
            down_streak_required: 2,
            stall_limit: 3,
            skip_static_frames: true,
            escalate_on_audio: false,
        }
    }
}

/// Snapshot of routing counters for diagnostics and latency reporting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct TierRouterStats {
    pub t0_skips: u64,
    pub t1_fast_calls: u64,
    pub t2_slow_calls: u64,
    pub confidence_escalations: u64,
    pub explicit_escalations: u64,
    pub stall_escalations: u64,
    pub audio_escalations: u64,
}

/// Metadata describing how the most recent observation was routed.
#[derive(Clone, Debug, PartialEq)]
pub struct TierDecisionSnapshot {
    pub tier: TraceDecisionTier,
    pub confidence: Option<f32>,
    pub escalate_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveTier {
    Fast,
    Slow,
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct InternalDecision {
    tier: TraceDecisionTier,
    confidence: Option<f32>,
    escalate_reason: Option<Cow<'static, str>>,
}

struct RouterState {
    active: ActiveTier,
    last_instruction: Option<String>,
    subgoal_hint: Option<Arc<str>>,
    t1_probe_streak: u32,
    t2_cooldown: u32,
    pending_t1_action: bool,
    stall_count: u32,
    last_decision: InternalDecision,
}

struct TierRouterAtomics {
    t0_skips: AtomicU64,
    t1_fast_calls: AtomicU64,
    t2_slow_calls: AtomicU64,
    confidence_escalations: AtomicU64,
    explicit_escalations: AtomicU64,
    stall_escalations: AtomicU64,
    audio_escalations: AtomicU64,
}

/// Composite [`ModelAdapter`] that routes observations across `T0_Skip`,
/// `T1_Fast`, and `T2_Slow`.
pub struct TieredModelAdapter {
    fast: Arc<dyn FastReflexAdapter>,
    slow: Arc<dyn ModelAdapter>,
    config: TierRouterConfig,
    state: CachePadded<Mutex<RouterState>>,
    stats: CachePadded<TierRouterAtomics>,
}

impl TieredModelAdapter {
    pub fn new(
        fast: Arc<dyn FastReflexAdapter>,
        slow: Arc<dyn ModelAdapter>,
        config: TierRouterConfig,
    ) -> Self {
        let mut config = config;
        config.theta_up = config.theta_up.clamp(0.0, 1.0);
        config.theta_down = config.theta_down.clamp(config.theta_up, 1.0);
        config.down_streak_required = config.down_streak_required.max(1);
        config.stall_limit = config.stall_limit.max(1);
        Self {
            fast,
            slow,
            config,
            state: CachePadded(Mutex::new(RouterState {
                active: ActiveTier::Slow,
                last_instruction: None,
                subgoal_hint: None,
                t1_probe_streak: 0,
                t2_cooldown: 1,
                pending_t1_action: false,
                stall_count: 0,
                last_decision: InternalDecision {
                    tier: TraceDecisionTier::T2Slow,
                    confidence: None,
                    escalate_reason: None,
                },
            })),
            stats: CachePadded(TierRouterAtomics {
                t0_skips: AtomicU64::new(0),
                t1_fast_calls: AtomicU64::new(0),
                t2_slow_calls: AtomicU64::new(0),
                confidence_escalations: AtomicU64::new(0),
                explicit_escalations: AtomicU64::new(0),
                stall_escalations: AtomicU64::new(0),
                audio_escalations: AtomicU64::new(0),
            }),
        }
    }

    pub fn config(&self) -> TierRouterConfig {
        self.config
    }

    pub fn set_subgoal_hint(&self, hint: Option<String>) {
        let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.subgoal_hint = hint.map(Arc::from);
    }

    pub fn stats(&self) -> TierRouterStats {
        TierRouterStats {
            t0_skips: self.stats.0.t0_skips.load(Ordering::Relaxed),
            t1_fast_calls: self.stats.0.t1_fast_calls.load(Ordering::Relaxed),
            t2_slow_calls: self.stats.0.t2_slow_calls.load(Ordering::Relaxed),
            confidence_escalations: self.stats.0.confidence_escalations.load(Ordering::Relaxed),
            explicit_escalations: self.stats.0.explicit_escalations.load(Ordering::Relaxed),
            stall_escalations: self.stats.0.stall_escalations.load(Ordering::Relaxed),
            audio_escalations: self.stats.0.audio_escalations.load(Ordering::Relaxed),
        }
    }

    pub fn last_decision(&self) -> TierDecisionSnapshot {
        let guard = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        TierDecisionSnapshot {
            tier: guard.last_decision.tier,
            confidence: guard.last_decision.confidence,
            escalate_reason: guard
                .last_decision
                .escalate_reason
                .as_deref()
                .map(str::to_owned),
        }
    }

    async fn run_slow_path(
        &self,
        observation: &Observation,
        instruction: &str,
        reason: Option<Cow<'static, str>>,
    ) -> Result<(ProposedAction, String), String> {
        self.stats.0.t2_slow_calls.fetch_add(1, Ordering::Relaxed);
        let result = self.slow.propose(observation, instruction).await?;
        let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.last_decision = InternalDecision {
            tier: TraceDecisionTier::T2Slow,
            confidence: None,
            escalate_reason: reason,
        };
        Ok(result)
    }

    async fn run_fast_inner(
        &self,
        observation: &Observation,
        instruction: &str,
        subgoal_hint: Option<Arc<str>>,
        active: ActiveTier,
    ) -> Result<(ProposedAction, String), String> {
        self.stats.0.t1_fast_calls.fetch_add(1, Ordering::Relaxed);
        let fast_outcome = self
            .fast
            .propose_fast(observation, instruction, subgoal_hint.as_deref())
            .await;

        let (accept_fast, escalate_reason, fast_result) = match fast_outcome {
            Ok(proposal) => {
                let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(reason) = proposal.escalate_reason {
                    self.stats
                        .0
                        .explicit_escalations
                        .fetch_add(1, Ordering::Relaxed);
                    state.active = ActiveTier::Slow;
                    state.t1_probe_streak = 0;
                    state.t2_cooldown = 1;
                    (false, Some(Cow::Owned(reason)), None)
                } else if matches!(proposal.action, ProposedAction::TypeText { .. }) {
                    self.stats
                        .0
                        .explicit_escalations
                        .fetch_add(1, Ordering::Relaxed);
                    state.active = ActiveTier::Slow;
                    state.t1_probe_streak = 0;
                    state.t2_cooldown = 1;
                    (false, Some(Cow::Borrowed("type_text_requires_slow")), None)
                } else {
                    match active {
                        ActiveTier::Fast => {
                            if proposal.confidence < self.config.theta_up {
                                self.stats
                                    .0
                                    .confidence_escalations
                                    .fetch_add(1, Ordering::Relaxed);
                                state.active = ActiveTier::Slow;
                                state.t1_probe_streak = 0;
                                state.t2_cooldown = 1;
                                (false, Some(Cow::Borrowed("low_confidence")), None)
                            } else {
                                state.pending_t1_action =
                                    !matches!(proposal.action, ProposedAction::Noop);
                                state.last_decision = InternalDecision {
                                    tier: TraceDecisionTier::T1Fast,
                                    confidence: Some(proposal.confidence),
                                    escalate_reason: None,
                                };
                                (true, None, Some((proposal.action, proposal.raw_text)))
                            }
                        }
                        ActiveTier::Slow => {
                            if proposal.confidence >= self.config.theta_down {
                                state.t1_probe_streak = state.t1_probe_streak.saturating_add(1);
                                if state.t1_probe_streak >= self.config.down_streak_required {
                                    state.active = ActiveTier::Fast;
                                    state.t1_probe_streak = 0;
                                    state.pending_t1_action =
                                        !matches!(proposal.action, ProposedAction::Noop);
                                    state.last_decision = InternalDecision {
                                        tier: TraceDecisionTier::T1Fast,
                                        confidence: Some(proposal.confidence),
                                        escalate_reason: None,
                                    };
                                    (true, None, Some((proposal.action, proposal.raw_text)))
                                } else {
                                    (false, Some(Cow::Borrowed("t1_warmup_probe")), None)
                                }
                            } else {
                                state.t1_probe_streak = 0;
                                (false, Some(Cow::Borrowed("below_theta_down")), None)
                            }
                        }
                    }
                }
            }
            Err(err) => {
                let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 1;
                (false, Some(Cow::Owned(format!("fast_error:{err}"))), None)
            }
        };

        if accept_fast && let Some(res) = fast_result {
            return Ok(res);
        }

        self.run_slow_path(observation, instruction, escalate_reason)
            .await
    }

    async fn run_fast_path(
        &self,
        observation: &Observation,
        instruction: &str,
        subgoal_hint: Option<Arc<str>>,
        active: ActiveTier,
    ) -> Result<(ProposedAction, String), String> {
        let needs_jpeg_cache = observation
            .image_base64
            .as_deref()
            .is_none_or(str::is_empty);
        let needs_audio_cache = observation
            .audio_wav
            .as_deref()
            .is_some_and(|w| !w.is_empty())
            && observation
                .audio_base64
                .as_deref()
                .is_none_or(str::is_empty);
        if needs_jpeg_cache || needs_audio_cache {
            let cache = Arc::new(Mutex::new(SharedMediaB64Cache::default()));
            MEDIA_B64_CACHE
                .scope(
                    cache,
                    self.run_fast_inner(observation, instruction, subgoal_hint, active),
                )
                .await
        } else {
            self.run_fast_inner(observation, instruction, subgoal_hint, active)
                .await
        }
    }
}

enum PreRoutePlan {
    Skip,
    RunSlow {
        reason: Option<Cow<'static, str>>,
    },
    RunFast {
        subgoal_hint: Option<Arc<str>>,
        active: ActiveTier,
    },
}

#[derive(Default)]
struct SharedMediaB64Cache {
    observation_id: u64,
    jpeg_len: usize,
    jpeg_b64: Option<Arc<String>>,
    audio_len: usize,
    audio_b64: Option<Arc<String>>,
}

tokio::task_local! {
    static MEDIA_B64_CACHE: Arc<Mutex<SharedMediaB64Cache>>;
}

pub(crate) fn try_get_cached_jpeg_b64(observation: &Observation) -> Option<Arc<String>> {
    MEDIA_B64_CACHE
        .try_with(|cache| {
            let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
            (guard.observation_id == observation.observation_id
                && guard.jpeg_len == observation.jpeg.len())
            .then(|| guard.jpeg_b64.clone())
            .flatten()
        })
        .ok()
        .flatten()
}

pub(crate) fn try_get_cached_audio_b64(observation: &Observation) -> Option<Arc<String>> {
    let audio = observation.audio_wav.as_deref()?;
    MEDIA_B64_CACHE
        .try_with(|cache| {
            let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
            (guard.observation_id == observation.observation_id && guard.audio_len == audio.len())
                .then(|| guard.audio_b64.clone())
                .flatten()
        })
        .ok()
        .flatten()
}

fn get_or_encode_jpeg_b64(observation: &Observation) -> Arc<String> {
    if let Some(cached) = try_get_cached_jpeg_b64(observation) {
        return cached;
    }
    let encoded = Arc::new(base64::engine::general_purpose::STANDARD.encode(&observation.jpeg));
    let _ = MEDIA_B64_CACHE.try_with(|cache| {
        let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        guard.observation_id = observation.observation_id;
        guard.jpeg_len = observation.jpeg.len();
        guard.jpeg_b64 = Some(Arc::clone(&encoded));
    });
    encoded
}

fn get_or_encode_audio_b64(observation: &Observation) -> Option<Arc<String>> {
    let wav = observation.audio_wav.as_deref().filter(|w| !w.is_empty())?;
    if let Some(cached) = try_get_cached_audio_b64(observation) {
        return Some(cached);
    }
    let encoded = Arc::new(base64::engine::general_purpose::STANDARD.encode(wav));
    let _ = MEDIA_B64_CACHE.try_with(|cache| {
        let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        guard.observation_id = observation.observation_id;
        guard.audio_len = wav.len();
        guard.audio_b64 = Some(Arc::clone(&encoded));
    });
    Some(encoded)
}

impl ModelAdapter for TieredModelAdapter {
    fn propose<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        observation: &'life1 Observation,
        instruction: &'life2 str,
    ) -> Pin<
        Box<
            dyn Future<Output = Result<(ProposedAction, String), String>>
                + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        let has_audio = observation.audio_wav.is_some() || observation.audio_base64.is_some();
        let (is_static, changed_tiles) = match observation.diff {
            Some(diff) => (
                !diff.is_keyframe && diff.changed_tiles == 0,
                diff.changed_tiles,
            ),
            None => (false, 1),
        };

        let plan = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            let instruction_changed = state
                .last_instruction
                .as_deref()
                .is_none_or(|prev| prev != instruction);
            if instruction_changed {
                state.last_instruction = Some(instruction.to_owned());
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 1;
                state.pending_t1_action = false;
                state.stall_count = 0;
            }

            // Track visual progress after the previous T1 action.
            if state.pending_t1_action {
                state.pending_t1_action = false;
                if changed_tiles == 0 {
                    state.stall_count = state.stall_count.saturating_add(1);
                } else {
                    state.stall_count = 0;
                }
            }

            if self.config.escalate_on_audio && has_audio {
                self.stats
                    .0
                    .audio_escalations
                    .fetch_add(1, Ordering::Relaxed);
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 0;
                state.stall_count = 0;
                PreRoutePlan::RunSlow {
                    reason: Some(Cow::Borrowed("vad_audio_barge_in")),
                }
            } else if state.stall_count >= self.config.stall_limit {
                self.stats
                    .0
                    .stall_escalations
                    .fetch_add(1, Ordering::Relaxed);
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 0;
                state.stall_count = 0;
                PreRoutePlan::RunSlow {
                    reason: Some(Cow::Borrowed("visual_stall")),
                }
            } else if self.config.skip_static_frames
                && is_static
                && !instruction_changed
                && !has_audio
            {
                state.last_decision = InternalDecision {
                    tier: TraceDecisionTier::T0Skip,
                    confidence: Some(1.0),
                    escalate_reason: None,
                };
                PreRoutePlan::Skip
            } else if state.active == ActiveTier::Slow && state.t2_cooldown > 0 {
                state.t2_cooldown -= 1;
                PreRoutePlan::RunSlow { reason: None }
            } else {
                PreRoutePlan::RunFast {
                    subgoal_hint: state.subgoal_hint.clone(),
                    active: state.active,
                }
            }
        };

        match plan {
            PreRoutePlan::Skip => {
                self.stats.0.t0_skips.fetch_add(1, Ordering::Relaxed);
                Box::pin(std::future::ready(Ok((ProposedAction::Noop, "n".into()))))
            }
            PreRoutePlan::RunSlow { reason } => {
                Box::pin(self.run_slow_path(observation, instruction, reason))
            }
            PreRoutePlan::RunFast {
                subgoal_hint,
                active,
            } => Box::pin(self.run_fast_path(observation, instruction, subgoal_hint, active)),
        }
    }
}

/// Loopback HTTP client for `training/serve_system1.py` (`POST /v1/reflex`).
///
/// Sends observation JPEG (or a zero-copy `dxgi_shared_name`), `16x10` tile
/// `diff_mask_hex`, `changed_bbox`, and `instruction` / `subgoal_hint`, and
/// maps returned `0..=1000` normalized coordinates back into observation pixel
/// coordinates.
#[derive(Clone, Debug)]
pub struct HttpFastReflexConfig {
    pub address: String,
    pub timeout: Duration,
    pub prefer_dxgi_zero_copy: bool,
}

impl Default for HttpFastReflexConfig {
    fn default() -> Self {
        Self {
            address: "127.0.0.1:18081".into(),
            timeout: Duration::from_millis(500),
            prefer_dxgi_zero_copy: false,
        }
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ReflexHttpRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dxgi_shared_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_wav_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_source: Option<String>,
    pub source_width: u32,
    pub source_height: u32,
    pub instruction: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subgoal_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff_mask_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bbox: Option<[u16; 4]>,
}

#[derive(serde::Serialize)]
struct ReflexHttpRequestRef<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    image_base64: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dxgi_shared_name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_wav_base64: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_source: Option<&'a str>,
    source_width: u32,
    source_height: u32,
    instruction: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    subgoal_hint: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diff_mask_hex: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    changed_bbox: Option<[u16; 4]>,
}

/// Latest zero-copy DXGI shared-texture frame descriptor supplied by a local
/// capture producer when [`HttpFastReflexConfig::prefer_dxgi_zero_copy`] is
/// enabled. Keeping this hook on [`HttpFastReflexAdapter`] preserves an
/// endpoint-neutral [`Observation`] contract for remote WebRTC paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxgiFrameSource {
    pub shared_name: String,
    pub width: u32,
    pub height: u32,
    pub diff_mask_hex: Option<String>,
    pub changed_bbox: Option<[u16; 4]>,
}

pub type DxgiSourceProvider = Arc<dyn Fn(&Observation) -> Option<DxgiFrameSource> + Send + Sync>;

const MAX_REFLEX_RESPONSE_BYTES: usize = 1024 * 1024;
const MAX_REFLEX_HEADER_BYTES: usize = 32 * 1024;
const MAX_REFLEX_HEADER_LINES: usize = 128;
const MAX_REFLEX_HEADER_LINE_BYTES: usize = 8192;
const MAX_RETAINED_REFLEX_BUF: usize = 512 * 1024;

struct ReflexConn {
    stream: TcpStream,
    read_buf: Vec<u8>,
    body_buf: Vec<u8>,
}

struct ReflexStreamState {
    conn: Option<ReflexConn>,
    req_body_buf: Vec<u8>,
}

impl ReflexStreamState {
    fn new() -> Self {
        Self {
            conn: None,
            req_body_buf: Vec::with_capacity(16 * 1024),
        }
    }

    fn trim_oversized(&mut self) {
        if self.req_body_buf.capacity() > MAX_RETAINED_REFLEX_BUF {
            self.req_body_buf = Vec::with_capacity(16 * 1024);
        }
        if let Some(conn) = self.conn.as_mut() {
            if conn.read_buf.capacity() > MAX_RETAINED_REFLEX_BUF {
                conn.read_buf = Vec::with_capacity(4096);
            }
            if conn.body_buf.capacity() > MAX_RETAINED_REFLEX_BUF {
                conn.body_buf = Vec::with_capacity(512);
            }
        }
    }
}

#[inline]
fn format_diff_mask_hex(mask: [u64; 3]) -> [u8; 48] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 48];
    for (word_idx, &word) in mask.iter().enumerate() {
        let base = word_idx * 16;
        for nibble in 0..16 {
            let shift = 60 - nibble * 4;
            out[base + nibble] = HEX[((word >> shift) & 0xF) as usize];
        }
    }
    out
}

#[inline]
fn format_content_length_crlf(len: usize, buf: &mut [u8; 24]) -> &[u8] {
    let mut digits = [0u8; 20];
    let mut n = len;
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digit_len = digits.len() - pos;
    buf[..digit_len].copy_from_slice(&digits[pos..]);
    buf[digit_len..digit_len + 4].copy_from_slice(b"\r\n\r\n");
    &buf[..digit_len + 4]
}

#[inline]
fn find_crlf_crlf(haystack: &[u8]) -> Option<usize> {
    let mut offset = 0usize;
    while let Some(pos) = haystack[offset..].iter().position(|&b| b == b'\n') {
        let nl = offset + pos;
        if nl >= 3 && &haystack[nl - 3..=nl] == b"\r\n\r\n" {
            return Some(nl - 3);
        }
        offset = nl + 1;
    }
    None
}

#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
    })
}

fn is_stale_retryable(err: &str) -> bool {
    err.starts_with("reflex write:")
        || err.contains("UnexpectedEof")
        || err.contains("eof on status line")
}

pub struct HttpFastReflexAdapter {
    config: HttpFastReflexConfig,
    static_http_header_prefix: String,
    stream: AsyncMutex<ReflexStreamState>,
    dxgi_provider: Option<DxgiSourceProvider>,
}

#[derive(Deserialize)]
struct ReflexHttpResponse {
    action: ReflexHttpAction,
    #[serde(default)]
    compact: String,
    #[serde(default)]
    confidence: f32,
    #[serde(default)]
    escalate_reason: Option<String>,
}

enum ReflexHttpAction {
    Noop,
    Click { x: u16, y: u16 },
    TypeText { text: String },
}

impl<'de> Deserialize<'de> for ReflexHttpAction {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Kind {
            Noop,
            Click,
            TypeText,
        }
        impl<'de> Deserialize<'de> for Kind {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct KindVisitor;
                impl de::Visitor<'_> for KindVisitor {
                    type Value = Kind;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("\"noop\", \"click\", or \"type_text\"")
                    }
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Kind, E> {
                        match value {
                            "noop" => Ok(Kind::Noop),
                            "click" => Ok(Kind::Click),
                            "type_text" => Ok(Kind::TypeText),
                            other => Err(de::Error::unknown_variant(
                                other,
                                &["noop", "click", "type_text"],
                            )),
                        }
                    }
                }
                deserializer.deserialize_str(KindVisitor)
            }
        }
        enum Field {
            Kind,
            X,
            Y,
            Text,
            Ignore,
        }
        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;
                impl de::Visitor<'_> for FieldVisitor {
                    type Value = Field;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a reflex action field name")
                    }
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Field, E> {
                        Ok(match value {
                            "kind" => Field::Kind,
                            "x" => Field::X,
                            "y" => Field::Y,
                            "text" => Field::Text,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = ReflexHttpAction;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a tagged ReflexHttpAction object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut kind: Option<Kind> = None;
                let mut x: Option<u16> = None;
                let mut y: Option<u16> = None;
                let mut text: Option<String> = None;

                while let Some(field) = map.next_key::<Field>()? {
                    match field {
                        Field::Kind => {
                            if kind.is_some() {
                                return Err(de::Error::duplicate_field("kind"));
                            }
                            kind = Some(map.next_value::<Kind>()?);
                        }
                        Field::X => {
                            if x.is_some() {
                                return Err(de::Error::duplicate_field("x"));
                            }
                            x = Some(map.next_value()?);
                        }
                        Field::Y => {
                            if y.is_some() {
                                return Err(de::Error::duplicate_field("y"));
                            }
                            y = Some(map.next_value()?);
                        }
                        Field::Text => {
                            if text.is_some() {
                                return Err(de::Error::duplicate_field("text"));
                            }
                            text = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                match kind.ok_or_else(|| de::Error::missing_field("kind"))? {
                    Kind::Noop => Ok(ReflexHttpAction::Noop),
                    Kind::Click => Ok(ReflexHttpAction::Click {
                        x: x.ok_or_else(|| de::Error::missing_field("x"))?,
                        y: y.ok_or_else(|| de::Error::missing_field("y"))?,
                    }),
                    Kind::TypeText => Ok(ReflexHttpAction::TypeText {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                }
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

impl HttpFastReflexAdapter {
    pub fn new(config: HttpFastReflexConfig) -> Self {
        let static_http_header_prefix = format!(
            "POST /v1/reflex HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: ",
            config.address
        );
        Self {
            config,
            static_http_header_prefix,
            stream: AsyncMutex::new(ReflexStreamState::new()),
            dxgi_provider: None,
        }
    }

    /// Attach a local DXGI shared-texture provider consulted when
    /// [`HttpFastReflexConfig::prefer_dxgi_zero_copy`] is `true`.
    pub fn with_dxgi_provider(mut self, provider: DxgiSourceProvider) -> Self {
        self.dxgi_provider = Some(provider);
        self
    }

    /// Attach a live [`crate::media::dxgi_capture::DxgiCaptureProvider`] if
    /// DXGI Desktop Duplication is available, gracefully falling back to JPEG
    /// on headless/unavailable sessions.
    pub fn with_live_dxgi(self) -> Self {
        match crate::media::dxgi_capture::DxgiCaptureProvider::try_new() {
            Ok(provider) => self.with_dxgi_provider(Arc::new(move |_obs| {
                provider.acquire_frame_info(0).map(|info| DxgiFrameSource {
                    shared_name: info.shared_name,
                    width: info.width,
                    height: info.height,
                    diff_mask_hex: info.diff_mask_hex,
                    changed_bbox: info.changed_bbox,
                })
            })),
            Err(_) => self,
        }
    }

    pub fn config(&self) -> &HttpFastReflexConfig {
        &self.config
    }

    /// Send a [`ReflexHttpRequest`] (supporting either `image_base64` or
    /// zero-copy `dxgi_shared_name`) and map normalized `0..=1000` coordinates
    /// into `(target_width, target_height)`.
    pub async fn propose_fast_request(
        &self,
        payload: &ReflexHttpRequest,
        target_width: u32,
        target_height: u32,
    ) -> Result<FastReflexProposal, String> {
        let borrowed = ReflexHttpRequestRef {
            image_base64: payload.image_base64.as_deref(),
            dxgi_shared_name: payload.dxgi_shared_name.as_deref(),
            audio_wav_base64: payload.audio_wav_base64.as_deref(),
            audio_source: payload.audio_source.as_deref(),
            source_width: payload.source_width,
            source_height: payload.source_height,
            instruction: &payload.instruction,
            subgoal_hint: payload.subgoal_hint.as_deref(),
            diff_mask_hex: payload.diff_mask_hex.as_deref(),
            changed_bbox: payload.changed_bbox,
        };
        self.send_request_ref(&borrowed, target_width, target_height)
            .await
    }

    async fn send_request_ref(
        &self,
        payload: &ReflexHttpRequestRef<'_>,
        target_width: u32,
        target_height: u32,
    ) -> Result<FastReflexProposal, String> {
        if payload.image_base64.is_none() && payload.dxgi_shared_name.is_none() {
            return Err("reflex request requires image_base64 or dxgi_shared_name".to_owned());
        }
        let deadline = tokio::time::Instant::now() + self.config.timeout;
        let mut guard = self.stream.lock().await;
        guard.req_body_buf.clear();
        serde_json::to_writer(&mut guard.req_body_buf, payload)
            .map_err(|e| format!("reflex encode: {e}"))?;

        let mut len_buf = [0u8; 24];
        let len_bytes = format_content_length_crlf(guard.req_body_buf.len(), &mut len_buf);
        let header_prefix = self.static_http_header_prefix.as_bytes();

        let mut parsed_opt: Option<ReflexHttpResponse> = None;
        if let Some(mut conn) = guard.conn.take() {
            match self
                .send_and_read_once(
                    &mut conn,
                    header_prefix,
                    len_bytes,
                    &guard.req_body_buf,
                    deadline,
                )
                .await
            {
                Ok((resp, close_conn)) => {
                    if !close_conn {
                        guard.conn = Some(conn);
                    }
                    parsed_opt = Some(resp);
                }
                Err(err) if is_stale_retryable(&err) => {
                    // Reused keep-alive socket went stale/EOF before response; reconnect once.
                }
                Err(err) => {
                    guard.trim_oversized();
                    return Err(err);
                }
            }
        }

        let parsed = match parsed_opt {
            Some(resp) => resp,
            None => {
                let stream =
                    tokio::time::timeout_at(deadline, TcpStream::connect(&self.config.address))
                        .await
                        .map_err(|_| "reflex connect timeout".to_owned())?
                        .map_err(|e| format!("reflex connect: {e}"))?;
                let _ = stream.set_nodelay(true);
                let mut conn = ReflexConn {
                    stream,
                    read_buf: Vec::with_capacity(4096),
                    body_buf: Vec::with_capacity(512),
                };
                let (resp, close_conn) = self
                    .send_and_read_once(
                        &mut conn,
                        header_prefix,
                        len_bytes,
                        &guard.req_body_buf,
                        deadline,
                    )
                    .await?;
                if !close_conn {
                    guard.conn = Some(conn);
                }
                resp
            }
        };
        guard.trim_oversized();
        drop(guard);

        let action = match parsed.action {
            ReflexHttpAction::Noop => ProposedAction::Noop,
            ReflexHttpAction::Click { x, y } => ProposedAction::Click {
                x: norm1000_to_pixel(x, target_width),
                y: norm1000_to_pixel(y, target_height),
            },
            ReflexHttpAction::TypeText { text } => ProposedAction::TypeText { text },
        };
        Ok(FastReflexProposal {
            action,
            confidence: parsed.confidence,
            escalate_reason: parsed.escalate_reason,
            raw_text: parsed.compact,
        })
    }

    /// Zero-copy DXGI path: send `dxgi_shared_name` + `source_width` +
    /// `source_height` + `diff_mask_hex` + `changed_bbox` without JPEG encoding.
    #[allow(clippy::too_many_arguments)]
    pub async fn propose_fast_dxgi(
        &self,
        dxgi_shared_name: &str,
        source_width: u32,
        source_height: u32,
        instruction: &str,
        subgoal_hint: Option<&str>,
        diff_mask_hex: Option<String>,
        changed_bbox: Option<[u16; 4]>,
    ) -> Result<FastReflexProposal, String> {
        let payload = ReflexHttpRequestRef {
            image_base64: None,
            dxgi_shared_name: Some(dxgi_shared_name),
            audio_wav_base64: None,
            audio_source: None,
            source_width,
            source_height,
            instruction,
            subgoal_hint,
            diff_mask_hex: diff_mask_hex.as_deref(),
            changed_bbox,
        };
        self.send_request_ref(&payload, source_width, source_height)
            .await
    }

    async fn send_and_read_once(
        &self,
        conn: &mut ReflexConn,
        header_prefix: &[u8],
        len_bytes: &[u8],
        body: &[u8],
        deadline: tokio::time::Instant,
    ) -> Result<(ReflexHttpResponse, bool), String> {
        use std::io::IoSlice;

        tokio::time::timeout_at(deadline, async {
            let sock = &mut conn.stream;
            let parts = [header_prefix, len_bytes, body];
            let mut idx = 0usize;
            let mut off = 0usize;
            while idx < parts.len() {
                let slices = [
                    IoSlice::new(if idx == 0 { &parts[0][off..] } else { &[] }),
                    IoSlice::new(if idx == 0 {
                        parts[1]
                    } else if idx == 1 {
                        &parts[1][off..]
                    } else {
                        &[]
                    }),
                    IoSlice::new(if idx <= 1 { parts[2] } else { &parts[2][off..] }),
                ];
                let n = sock
                    .write_vectored(&slices)
                    .await
                    .map_err(|e| format!("reflex write: {e}"))?;
                if n == 0 {
                    return Err("reflex write: write returned 0 bytes".to_owned());
                }
                let mut left = n;
                while idx < parts.len() && left > 0 {
                    let avail = parts[idx].len() - off;
                    if left < avail {
                        off += left;
                        left = 0;
                    } else {
                        left -= avail;
                        idx += 1;
                        off = 0;
                    }
                }
            }

            conn.read_buf.clear();
            if conn.read_buf.capacity() < 4096 {
                conn.read_buf.reserve(4096);
            }
            let header_end = loop {
                let scan_from = conn.read_buf.len().saturating_sub(3);
                let n = sock.read_buf(&mut conn.read_buf).await.map_err(|e| {
                    if conn.read_buf.is_empty()
                        && matches!(
                            e.kind(),
                            std::io::ErrorKind::ConnectionReset
                                | std::io::ErrorKind::ConnectionAborted
                                | std::io::ErrorKind::BrokenPipe
                                | std::io::ErrorKind::UnexpectedEof
                        )
                    {
                        format!("reflex read: UnexpectedEof on status line: {e}")
                    } else {
                        format!("reflex read: {e}")
                    }
                })?;
                if n == 0 {
                    if conn.read_buf.is_empty() {
                        return Err("reflex read: eof on status line".to_owned());
                    }
                    return Err("reflex read: UnexpectedEof in headers".to_owned());
                }
                if let Some(pos) = find_crlf_crlf(&conn.read_buf[scan_from..]) {
                    break scan_from + pos + 4;
                }
                if conn.read_buf.len() > MAX_REFLEX_HEADER_BYTES {
                    return Err("reflex read: response headers too large".to_owned());
                }
                if conn.read_buf.capacity() == conn.read_buf.len() {
                    conn.read_buf.reserve(4096);
                }
            };

            let header_text = std::str::from_utf8(&conn.read_buf[..header_end])
                .map_err(|e| format!("reflex read: invalid utf8 headers: {e}"))?;
            let mut lines = header_text.split("\r\n");
            let status_line = lines.next().unwrap_or("");
            if status_line.len() > MAX_REFLEX_HEADER_LINE_BYTES {
                return Err("reflex read: status line too long".to_owned());
            }
            let mut status_parts = status_line.split_whitespace();
            let version = status_parts.next().unwrap_or("");
            let status_code = status_parts
                .next()
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(0);
            let mut content_length: Option<usize> = None;
            let mut close_conn = version.eq_ignore_ascii_case("HTTP/1.0");
            let mut chunked = false;
            let mut header_count = 0usize;
            for line in lines {
                if line.is_empty() {
                    break;
                }
                header_count += 1;
                if header_count > MAX_REFLEX_HEADER_LINES {
                    return Err("reflex read: too many response headers".to_owned());
                }
                if line.len() > MAX_REFLEX_HEADER_LINE_BYTES {
                    return Err("reflex read: header line too long".to_owned());
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.eq_ignore_ascii_case("content-length") {
                        let parsed = v
                            .trim()
                            .parse::<usize>()
                            .map_err(|_| "reflex read: invalid Content-Length".to_owned())?;
                        if parsed > MAX_REFLEX_RESPONSE_BYTES {
                            return Err("reflex read: reflex response exceeds limit".to_owned());
                        }
                        content_length = Some(parsed);
                    } else if k.eq_ignore_ascii_case("connection")
                        && v.trim().eq_ignore_ascii_case("close")
                    {
                        close_conn = true;
                    } else if k.eq_ignore_ascii_case("transfer-encoding")
                        && contains_ascii_ignore_case(v, "chunked")
                    {
                        chunked = true;
                    }
                }
            }

            if !(200..300).contains(&status_code) {
                return Err(format!("reflex HTTP status {status_code}"));
            }
            if chunked {
                return Err("reflex chunked transfer-encoding unsupported".to_owned());
            }

            let available = conn.read_buf.len() - header_end;
            let (body_slice, force_close): (&[u8], bool) = if let Some(len) = content_length {
                if available >= len {
                    (&conn.read_buf[header_end..header_end + len], close_conn)
                } else {
                    conn.body_buf.clear();
                    if conn.body_buf.capacity() < len {
                        conn.body_buf.reserve(len);
                    }
                    conn.body_buf
                        .extend_from_slice(&conn.read_buf[header_end..]);
                    conn.body_buf.resize(len, 0);
                    sock.read_exact(&mut conn.body_buf[available..])
                        .await
                        .map_err(|e| format!("reflex read: {e}"))?;
                    (&conn.body_buf[..len], close_conn)
                }
            } else {
                conn.body_buf.clear();
                conn.body_buf
                    .extend_from_slice(&conn.read_buf[header_end..]);
                if conn.body_buf.len() > MAX_REFLEX_RESPONSE_BYTES {
                    return Err("reflex response exceeds limit".to_owned());
                }
                loop {
                    if conn.body_buf.capacity() - conn.body_buf.len() < 4096 {
                        conn.body_buf.reserve(4096);
                    }
                    let n = sock
                        .read_buf(&mut conn.body_buf)
                        .await
                        .map_err(|e| format!("reflex read: {e}"))?;
                    if n == 0 {
                        break;
                    }
                    if conn.body_buf.len() > MAX_REFLEX_RESPONSE_BYTES {
                        return Err("reflex response exceeds limit".to_owned());
                    }
                }
                (conn.body_buf.as_slice(), true)
            };

            let parsed: ReflexHttpResponse =
                serde_json::from_slice(body_slice).map_err(|e| format!("reflex json: {e}"))?;
            Ok((parsed, force_close))
        })
        .await
        .map_err(|_| "reflex read timeout".to_owned())?
    }
}

#[async_trait]
impl FastReflexAdapter for HttpFastReflexAdapter {
    async fn propose_fast(
        &self,
        observation: &Observation,
        instruction: &str,
        subgoal_hint: Option<&str>,
    ) -> Result<FastReflexProposal, String> {
        let cached_audio_b64;
        let audio_wav_base64: Option<&str> = match observation
            .audio_base64
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            Some(pre_encoded) => Some(pre_encoded),
            None => {
                cached_audio_b64 = get_or_encode_audio_b64(observation);
                cached_audio_b64.as_deref().map(String::as_str)
            }
        };
        let audio_source = observation.audio_source.as_deref();
        let obs_diff_hex_buf: Option<[u8; 48]> =
            observation.diff.map(|d| format_diff_mask_hex(d.diff_mask));
        let obs_diff_hex_str = obs_diff_hex_buf
            .as_ref()
            .map(|b| std::str::from_utf8(b).expect("ASCII hex"));
        let obs_changed_bbox = observation.diff.and_then(|d| d.changed_bbox);

        if self.config.prefer_dxgi_zero_copy
            && let Some(dxgi) = self.dxgi_provider.as_ref().and_then(|p| p(observation))
        {
            let diff_mask_hex = dxgi.diff_mask_hex.as_deref().or(obs_diff_hex_str);
            let dxgi_payload = ReflexHttpRequestRef {
                image_base64: None,
                dxgi_shared_name: Some(&dxgi.shared_name),
                audio_wav_base64,
                audio_source,
                source_width: dxgi.width,
                source_height: dxgi.height,
                instruction,
                subgoal_hint,
                diff_mask_hex,
                changed_bbox: dxgi.changed_bbox.or(obs_changed_bbox),
            };
            match self
                .send_request_ref(&dxgi_payload, observation.width, observation.height)
                .await
            {
                Ok(prop) => return Ok(prop),
                Err(err)
                    if observation.jpeg.is_empty()
                        && observation
                            .image_base64
                            .as_deref()
                            .is_none_or(str::is_empty) =>
                {
                    return Err(err);
                }
                Err(_) => {
                    // Shared handle unavailable or server rejected DXGI; fall back to JPEG.
                }
            }
        }

        let cached_image_b64;
        let image_base64: &str = match observation
            .image_base64
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            Some(pre_encoded) => pre_encoded,
            None => {
                cached_image_b64 = get_or_encode_jpeg_b64(observation);
                cached_image_b64.as_str()
            }
        };
        let payload = ReflexHttpRequestRef {
            image_base64: Some(image_base64),
            dxgi_shared_name: None,
            audio_wav_base64,
            audio_source,
            source_width: observation.source_width,
            source_height: observation.source_height,
            instruction,
            subgoal_hint,
            diff_mask_hex: obs_diff_hex_str,
            changed_bbox: obs_changed_bbox,
        };
        self.send_request_ref(&payload, observation.width, observation.height)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::media::observation::{DIFF_GRID_COLS, DIFF_GRID_ROWS, ObservationDiffMeta};

    struct ScriptedFast {
        replies: Mutex<std::collections::VecDeque<FastReflexProposal>>,
    }

    impl ScriptedFast {
        fn new(items: Vec<FastReflexProposal>) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(items.into()),
            })
        }
    }

    #[async_trait]
    impl FastReflexAdapter for ScriptedFast {
        async fn propose_fast(
            &self,
            _observation: &Observation,
            _instruction: &str,
            _subgoal_hint: Option<&str>,
        ) -> Result<FastReflexProposal, String> {
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| "no scripted fast reply".into())
        }
    }

    struct CountingSlow {
        calls: AtomicU64,
    }

    impl CountingSlow {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicU64::new(0),
            })
        }
    }

    #[async_trait]
    impl ModelAdapter for CountingSlow {
        async fn propose(
            &self,
            _observation: &Observation,
            _instruction: &str,
        ) -> Result<(ProposedAction, String), String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok((ProposedAction::Click { x: 100, y: 100 }, "c 313 503".into()))
        }
    }

    fn make_obs(id: u64, changed_tiles: u16, is_keyframe: bool, has_audio: bool) -> Observation {
        Observation {
            observation_id: id,
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            width: 320,
            height: 200,
            source_width: 1280,
            source_height: 800,
            captured_at: Instant::now(),
            audio_wav: has_audio.then(|| b"RIFFdemo".to_vec()),
            diff: Some(ObservationDiffMeta {
                prev_observation_id: id.checked_sub(1).filter(|&p| p > 0),
                is_keyframe,
                grid_cols: DIFF_GRID_COLS,
                grid_rows: DIFF_GRID_ROWS,
                diff_mask: if changed_tiles > 0 {
                    [1, 0, 0]
                } else {
                    [0, 0, 0]
                },
                changed_tiles,
                change_ratio_bps: changed_tiles * 62,
                changed_bbox: (changed_tiles > 0).then_some([0, 0, 100, 100]),
            }),
            image_base64: None,
            audio_base64: None,
            audio_source: None,
        }
    }

    #[tokio::test]
    async fn tiered_router_skips_static_frames_and_applies_hysteresis() {
        let fast = ScriptedFast::new(vec![
            // Probe 1 while Slow -> warmup streak=1 (< 2), still confirmed by Slow
            FastReflexProposal {
                action: ProposedAction::Click { x: 20, y: 30 },
                confidence: 0.85,
                escalate_reason: None,
                raw_text: "c 63 151".into(),
            },
            // Probe 2 while Slow -> streak=2, hands over to Fast!
            FastReflexProposal {
                action: ProposedAction::Click { x: 25, y: 35 },
                confidence: 0.90,
                escalate_reason: None,
                raw_text: "c 78 176".into(),
            },
            // While Fast, confidence=0.70 (>= theta_up=0.65, < theta_down=0.80) stays Fast!
            FastReflexProposal {
                action: ProposedAction::Click { x: 26, y: 36 },
                confidence: 0.70,
                escalate_reason: None,
                raw_text: "c 82 181".into(),
            },
            // While Fast, confidence=0.50 (< theta_up=0.65) escalates to Slow!
            FastReflexProposal {
                action: ProposedAction::Click { x: 26, y: 36 },
                confidence: 0.50,
                escalate_reason: None,
                raw_text: "c 82 181".into(),
            },
        ]);
        let slow = CountingSlow::new();
        let router = TieredModelAdapter::new(
            Arc::clone(&fast) as Arc<dyn FastReflexAdapter>,
            Arc::clone(&slow) as Arc<dyn ModelAdapter>,
            TierRouterConfig::default(),
        );

        // 1. Cold start -> Slow
        let (a1, _) = router
            .propose(&make_obs(1, 160, true, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a1, ProposedAction::Click { x: 100, y: 100 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);

        // 2. Static non-keyframe -> T0_Skip (no fast or slow call)
        let (a2, _) = router
            .propose(&make_obs(2, 0, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a2, ProposedAction::Noop);
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T0Skip);

        // 3. Probe 1 (0.85) -> still Slow (needs 2 consecutive >= 0.80)
        let (a3, _) = router
            .propose(&make_obs(3, 2, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a3, ProposedAction::Click { x: 100, y: 100 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);

        // 4. Probe 2 (0.90) -> switches to Fast!
        let (a4, _) = router
            .propose(&make_obs(4, 2, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a4, ProposedAction::Click { x: 25, y: 35 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);

        // 5. Hysteresis band (0.70 >= 0.65) -> stays Fast without oscillating!
        let (a5, _) = router
            .propose(&make_obs(5, 3, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a5, ProposedAction::Click { x: 26, y: 36 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);

        // 6. Low confidence (0.50 < 0.65) -> escalates to Slow!
        let (a6, _) = router
            .propose(&make_obs(6, 3, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a6, ProposedAction::Click { x: 100, y: 100 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);

        let stats = router.stats();
        assert_eq!(stats.t0_skips, 1);
        assert_eq!(stats.t1_fast_calls, 4);
        assert_eq!(stats.t2_slow_calls, 3);
        assert_eq!(stats.confidence_escalations, 1);
    }

    #[tokio::test]
    async fn tiered_router_escalates_on_audio_barge_in_and_visual_stall() {
        let fast = ScriptedFast::new(vec![
            FastReflexProposal {
                action: ProposedAction::Click { x: 10, y: 10 },
                confidence: 0.95,
                escalate_reason: None,
                raw_text: "c 31 50".into(),
            },
            FastReflexProposal {
                action: ProposedAction::Click { x: 10, y: 10 },
                confidence: 0.95,
                escalate_reason: None,
                raw_text: "c 31 50".into(),
            },
        ]);
        let slow = CountingSlow::new();
        let router = TieredModelAdapter::new(
            Arc::clone(&fast) as Arc<dyn FastReflexAdapter>,
            Arc::clone(&slow) as Arc<dyn ModelAdapter>,
            TierRouterConfig {
                down_streak_required: 1,
                stall_limit: 2,
                skip_static_frames: false,
                escalate_on_audio: true,
                ..Default::default()
            },
        );

        // Cold start -> Slow
        let _ = router
            .propose(&make_obs(1, 160, true, false), "task")
            .await
            .unwrap();
        // Fast takes over and clicks twice with zero subsequent visual change
        let _ = router
            .propose(&make_obs(2, 2, false, false), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);
        let _ = router
            .propose(&make_obs(3, 0, false, false), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);
        // Second 0-change observation hits stall_limit=2 -> escalates to Slow!
        let _ = router
            .propose(&make_obs(4, 0, false, false), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);
        assert_eq!(router.stats().stall_escalations, 1);

        // Voice barge-in always routes immediately to Slow
        let _ = router
            .propose(&make_obs(5, 4, false, true), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);
        assert_eq!(router.stats().audio_escalations, 1);
    }

    #[tokio::test]
    async fn http_fast_reflex_adapter_maps_norm1000_response() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let body = r#"{"action":{"kind":"click","x":500,"y":250},"compact":"c 500 250","confidence":0.91,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            ..Default::default()
        });
        let obs = make_obs(1, 3, false, false);
        let prop = adapter
            .propose_fast(&obs, "click save", Some("save btn"))
            .await
            .expect("http fast reflex");
        assert_eq!(prop.action, ProposedAction::Click { x: 160, y: 50 });
        assert!((prop.confidence - 0.91).abs() < 1e-4);
        assert_eq!(prop.raw_text, "c 500 250");
        let _ = srv.await;
    }

    #[tokio::test]
    async fn http_fast_reflex_adapter_reuses_keepalive_connection() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            // Accept only ONE TCP connection and serve 2 sequential HTTP/1.1 keep-alive requests
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            for i in 0..2 {
                let n = sock.read(&mut buf).await.unwrap();
                assert!(n > 0, "expected request {i}");
                let body = r#"{"action":{"kind":"click","x":250,"y":500},"compact":"c 250 500","confidence":0.92,"escalate_reason":null}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            ..Default::default()
        });
        assert_eq!(
            HttpFastReflexConfig::default().timeout,
            Duration::from_millis(500)
        );
        assert!(!HttpFastReflexConfig::default().prefer_dxgi_zero_copy);
        let obs = make_obs(1, 3, false, false);
        for _ in 0..2 {
            let prop = adapter
                .propose_fast(&obs, "click ok", None)
                .await
                .expect("keep-alive fast reflex");
            assert_eq!(prop.action, ProposedAction::Click { x: 80, y: 100 });
        }
        let _ = srv.await;
    }

    #[tokio::test]
    async fn http_fast_reflex_adapter_sends_dxgi_shared_name_without_image_base64() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req_str = std::str::from_utf8(&buf[..n]).unwrap();
            let (_, json_part) = req_str.split_once("\r\n\r\n").unwrap();
            let req_json: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req_json.get("image_base64").is_none());
            assert_eq!(req_json["dxgi_shared_name"], "Local\\multicu_dxgi_42");
            assert_eq!(req_json["source_width"], 1920);
            assert_eq!(req_json["source_height"], 1080);
            assert_eq!(
                req_json["diff_mask_hex"],
                "000000000000000100000000000000000000000000000000"
            );
            assert_eq!(req_json["changed_bbox"], serde_json::json!([0, 0, 62, 100]));

            let body = r#"{"action":{"kind":"click","x":500,"y":500},"compact":"c 500 500","confidence":0.94,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: true,
        });
        let prop = adapter
            .propose_fast_dxgi(
                "Local\\multicu_dxgi_42",
                1920,
                1080,
                "click start",
                None,
                Some("000000000000000100000000000000000000000000000000".into()),
                Some([0, 0, 62, 100]),
            )
            .await
            .expect("dxgi fast reflex");
        assert_eq!(prop.action, ProposedAction::Click { x: 960, y: 540 });
        assert!((prop.confidence - 0.94).abs() < 1e-4);
        let _ = srv.await;
    }

    #[tokio::test]
    async fn propose_fast_uses_dxgi_provider_and_falls_back_to_jpeg() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            // Request 1: DXGI succeeds -> must omit image_base64 and keep audio_wav_base64.
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req1: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req1.get("image_base64").is_none());
            assert_eq!(req1["dxgi_shared_name"], "Local\\multicu_dxgi_99");
            assert_eq!(req1["source_width"], 1920);
            assert_eq!(req1["source_height"], 1080);
            assert!(req1.get("audio_wav_base64").is_some());
            let body1 = r#"{"action":{"kind":"click","x":500,"y":500},"compact":"c 500 500","confidence":0.91,"escalate_reason":null}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body1.len(),
                body1
            );
            sock.write_all(resp1.as_bytes()).await.unwrap();
            drop(sock);

            // Request 2: DXGI fails with 500 -> adapter retries with JPEG fallback.
            let (mut sock, _) = listener.accept().await.unwrap();
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req2: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert_eq!(req2["dxgi_shared_name"], "Local\\multicu_dxgi_99");
            let err_body = r#"{"error":"dxgi handle expired"}"#;
            let resp_err = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err_body.len(),
                err_body
            );
            sock.write_all(resp_err.as_bytes()).await.unwrap();
            drop(sock);

            let (mut sock, _) = listener.accept().await.unwrap();
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req3: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req3.get("dxgi_shared_name").is_none());
            assert!(req3.get("image_base64").is_some());
            assert!(req3.get("audio_wav_base64").is_some());
            let body3 = r#"{"action":{"kind":"click","x":250,"y":500},"compact":"c 250 500","confidence":0.88,"escalate_reason":null}"#;
            let resp3 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body3.len(),
                body3
            );
            sock.write_all(resp3.as_bytes()).await.unwrap();
        });

        let provider: DxgiSourceProvider = Arc::new(|_obs| {
            Some(DxgiFrameSource {
                shared_name: "Local\\multicu_dxgi_99".into(),
                width: 1920,
                height: 1080,
                diff_mask_hex: None,
                changed_bbox: None,
            })
        });
        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: true,
        })
        .with_dxgi_provider(provider);

        let obs = make_obs(7, 2, false, true);
        let p1 = adapter
            .propose_fast(&obs, "click", None)
            .await
            .expect("dxgi ok");
        assert_eq!(p1.action, ProposedAction::Click { x: 160, y: 100 });
        let p2 = adapter
            .propose_fast(&obs, "click", None)
            .await
            .expect("jpeg fallback ok");
        assert_eq!(p2.action, ProposedAction::Click { x: 80, y: 100 });
        let _ = srv.await;
    }

    #[tokio::test]
    async fn propose_fast_ignores_dxgi_provider_when_disabled() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req.get("dxgi_shared_name").is_none());
            assert!(req.get("image_base64").is_some());
            let body = r#"{"action":{"kind":"noop"},"compact":"n","confidence":0.9,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: false,
        })
        .with_dxgi_provider(Arc::new(|_obs| {
            Some(DxgiFrameSource {
                shared_name: "Local\\should_not_send".into(),
                width: 1920,
                height: 1080,
                diff_mask_hex: None,
                changed_bbox: None,
            })
        }));
        let obs = make_obs(3, 1, false, false);
        let prop = adapter
            .propose_fast(&obs, "noop", None)
            .await
            .expect("jpeg ok");
        assert_eq!(prop.action, ProposedAction::Noop);
        let _ = srv.await;
    }

    #[tokio::test]
    async fn http_fast_reflex_forwards_preencoded_base64_and_audio_source() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert_eq!(req["image_base64"], "PREENCODED_JPEG_B64");
            assert_eq!(req["audio_wav_base64"], "PREENCODED_WAV_B64");
            assert_eq!(req["audio_source"], "mic");
            let body = r#"{"action":{"kind":"noop"},"compact":"n","confidence":0.95,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: false,
        })
        .with_live_dxgi();
        let mut obs = make_obs(11, 1, false, false);
        obs.jpeg.clear();
        obs.image_base64 = Some("PREENCODED_JPEG_B64".into());
        obs.audio_base64 = Some("PREENCODED_WAV_B64".into());
        obs.audio_source = Some("mic".into());
        let prop = adapter
            .propose_fast(&obs, "listen", None)
            .await
            .expect("preencoded ok");
        assert_eq!(prop.action, ProposedAction::Noop);
        let _ = srv.await;
    }

    #[tokio::test]
    async fn reflex_handles_out_of_order_json_split_headers_stale_retry_and_mixed_b64_cache() {
        // 1. Verify stack hex formatting matches ObservationDiffMeta::diff_mask_hex.
        let mask = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0x0000_0000_cafe_babe];
        let diff = ObservationDiffMeta {
            prev_observation_id: None,
            is_keyframe: false,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: mask,
            changed_tiles: 5,
            change_ratio_bps: 312,
            changed_bbox: None,
        };
        let hex = format_diff_mask_hex(mask);
        assert_eq!(std::str::from_utf8(&hex).unwrap(), diff.diff_mask_hex());

        // 2. Out-of-order JSON response keys + split response chunks + stale keep-alive retry.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            // Connection 1: send response with out-of-order action keys split into 4-byte writes,
            // then close abruptly so request 2 must retry on a new socket with intact body.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n1 = sock1.read(&mut buf).await.unwrap();
            assert!(n1 > 0);
            let body1 = r#"{"action":{"y":250,"x":500,"kind":"click"},"compact":"c 500 250","confidence":0.95}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                body1.len(),
                body1
            );
            for chunk in resp1.as_bytes().chunks(4) {
                sock1.write_all(chunk).await.unwrap();
            }
            drop(sock1);

            // Connection 2: fresh socket after stale retry; verify escaped type_text response.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let n2 = sock2.read(&mut buf).await.unwrap();
            let req2_str = std::str::from_utf8(&buf[..n2]).unwrap();
            assert!(req2_str.contains("retry-check"));
            let body2 = r#"{"action":{"text":"a\"b\nc","kind":"type_text"},"compact":"t a","confidence":0.91}"#;
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body2.len(),
                body2
            );
            sock2.write_all(resp2.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: false,
        });
        let obs = make_obs(5, 2, false, false);
        let p1 = adapter.propose_fast(&obs, "first", None).await.unwrap();
        assert_eq!(p1.action, ProposedAction::Click { x: 160, y: 50 });
        let p2 = adapter.propose_fast(&obs, "retry-check", None).await.unwrap();
        assert_eq!(
            p2.action,
            ProposedAction::TypeText {
                text: "a\"b\nc".into()
            }
        );
        srv.await.unwrap();

        // 3. Mixed observation (pre-encoded image_base64 + raw audio_wav without audio_base64)
        // must still populate MEDIA_B64_CACHE for audio during T1->T2 escalation.
        struct EscalatingFast;
        #[async_trait]
        impl FastReflexAdapter for EscalatingFast {
            async fn propose_fast(
                &self,
                obs: &Observation,
                _: &str,
                _: Option<&str>,
            ) -> Result<FastReflexProposal, String> {
                let encoded = get_or_encode_audio_b64(obs);
                assert!(encoded.is_some());
                Ok(FastReflexProposal {
                    action: ProposedAction::Noop,
                    confidence: 0.1,
                    escalate_reason: Some("force_slow".into()),
                    raw_text: "n".into(),
                })
            }
        }
        struct AssertCachedAudioSlow {
            calls: AtomicU64,
        }
        #[async_trait]
        impl ModelAdapter for AssertCachedAudioSlow {
            async fn propose(
                &self,
                obs: &Observation,
                _: &str,
            ) -> Result<(ProposedAction, String), String> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                if n >= 1 {
                    assert!(
                        try_get_cached_audio_b64(obs).is_some(),
                        "audio b64 cache must be populated during T1->T2 escalation"
                    );
                }
                Ok((ProposedAction::Noop, "n".into()))
            }
        }
        let slow = Arc::new(AssertCachedAudioSlow {
            calls: AtomicU64::new(0),
        });
        let router = TieredModelAdapter::new(
            Arc::new(EscalatingFast),
            Arc::clone(&slow) as Arc<dyn ModelAdapter>,
            TierRouterConfig {
                skip_static_frames: false,
                escalate_on_audio: false,
                ..Default::default()
            },
        );
        // Prime past cold-start cooldown (call #0 -> direct T2Slow)
        let mut mixed_obs = make_obs(10, 3, true, true);
        mixed_obs.image_base64 = Some("PRE_IMG".into());
        mixed_obs.audio_base64 = None;
        let _ = router.propose(&mixed_obs, "mixed").await.unwrap();
        // Call #1 runs RunFast -> EscalatingFast populates audio cache -> AssertCachedAudioSlow reads it
        let _ = router.propose(&mixed_obs, "mixed").await.unwrap();
        assert_eq!(slow.calls.load(Ordering::Relaxed), 2);
    }
}
