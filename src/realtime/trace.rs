//! Dual-use trace recorder for Route A (System-2 QLoRA) and Route B (System-1
//! diff-reflex) training pipelines.
//!
//! Layout per session directory (`traces/<session_id>/`):
//! - `meta.json`: session environment, sampler/grid config, privacy flags.
//! - `events.jsonl`: one lightweight [`TraceStep`] JSON line per gateway cycle.
//! - `frames/<observation_id:08>.jpg`: raw sampled JPEG frames.
//! - `audio/<observation_id:08>.wav`: written only when audio is present (VAD active).
//!
//! Recording is opt-in and never logs `LeaseId` credentials.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use serde::{Deserialize, Serialize};

use crate::media::observation::{
    DIFF_DEFAULT_DELTA_THRESH, DIFF_DEFAULT_MIN_CHANGED_PIXELS, DIFF_GRID_COLS, DIFF_GRID_ROWS,
    ObservationDiffMeta,
};

use super::model_adapter::{ProposedAction, pixel_to_norm1000};

pub const TRACE_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceDecisionTier {
    T0Skip,
    T1Fast,
    T2Slow,
    Human,
    Teacher,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceOutcome {
    Skipped,
    Rejected,
    Submitted,
    PartialUnknown,
    OkNoVisualChange,
    OkVisualChanged,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSessionMeta {
    pub schema_version: u32,
    pub session_id: String,
    pub endpoint_os: String,
    pub window_title_redacted: String,
    pub sampler: TraceSamplerMeta,
    pub privacy: TracePrivacyMeta,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSamplerMeta {
    pub grid_cols: u8,
    pub grid_rows: u8,
    pub delta_thresh: u8,
    pub min_changed_pixels: u16,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TracePrivacyMeta {
    pub lease_token_redacted: bool,
    pub redact_typed_text: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceObsRecord {
    pub frame_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_frame_path: Option<String>,
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub is_keyframe: bool,
    pub diff_mask_hex: String,
    pub changed_tiles: u16,
    pub change_ratio_bps: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bbox: Option<[u16; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_path: Option<String>,
    pub vad_active: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceTaskRecord {
    pub instruction: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subgoal_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subgoal_roi: Option<[u16; 4]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceActionRecord {
    Noop,
    Click { x: u16, y: u16 },
    TypeText { text: String },
    Escalate { reason: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceDecisionRecord {
    pub tier: TraceDecisionTier,
    pub source: String,
    pub model_id: String,
    pub coord_space: String,
    pub action: TraceActionRecord,
    pub compact: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub escalate_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TraceTimingUs {
    pub inference: u64,
    pub act_submit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceExecutionRecord {
    pub outcome: TraceOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_observation_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_change_tiles: Option<u16>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceStep {
    pub v: u32,
    pub step_id: u64,
    pub mono_ts_us: u64,
    pub observation_id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_observation_id: Option<u64>,
    pub interrupt_gen: u64,
    pub obs: TraceObsRecord,
    pub task: TraceTaskRecord,
    pub decision: TraceDecisionRecord,
    pub timing_us: TraceTimingUs,
    pub execution: TraceExecutionRecord,
}

#[derive(Clone, Debug)]
pub struct TraceRecorderConfig {
    pub root_dir: PathBuf,
    pub session_id: String,
    pub window_title_redacted: String,
    pub model_id: String,
    pub source: String,
    pub default_tier: TraceDecisionTier,
    pub redact_typed_text: bool,
}

impl TraceRecorderConfig {
    pub fn new(root_dir: impl Into<PathBuf>, session_id: impl Into<String>) -> Self {
        Self {
            root_dir: root_dir.into(),
            session_id: session_id.into(),
            window_title_redacted: "redacted".into(),
            model_id: "unknown".into(),
            source: "gateway".into(),
            default_tier: TraceDecisionTier::T2Slow,
            redact_typed_text: false,
        }
    }
}

/// Input bundle for recording one completed gateway cycle.
pub struct TraceCycleInput<'a> {
    pub observation_id: u64,
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub jpeg: &'a [u8],
    pub audio_wav: Option<&'a [u8]>,
    pub diff: Option<ObservationDiffMeta>,
    pub interrupt_gen: u64,
    pub instruction: &'a str,
    pub action: &'a ProposedAction,
    pub inference_us: u64,
    pub act_submit_us: u64,
    pub outcome: TraceOutcome,
    pub error_category: Option<String>,
}

struct RecorderLinkState {
    last_observation_id: Option<u64>,
}

const TRACE_QUEUE_CAPACITY: usize = 256;
const TRACE_BUF_WRITER_CAPACITY: usize = 64 * 1024;
const MAX_RECYCLED_BUFFERS: usize = 16;
const MAX_RECYCLED_BUFFER_CAP: usize = 512 * 1024;

#[derive(Default)]
struct BufferPool {
    json_lines: Mutex<Vec<Vec<u8>>>,
    media_bufs: Mutex<Vec<Vec<u8>>>,
}

impl BufferPool {
    fn take_json(&self) -> Vec<u8> {
        let mut buf = self
            .json_lines
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(512));
        buf.clear();
        buf
    }

    fn return_json(&self, mut buf: Vec<u8>) {
        if buf.capacity() == 0 || buf.capacity() > MAX_RECYCLED_BUFFER_CAP {
            return;
        }
        buf.clear();
        let mut pool = self
            .json_lines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if pool.len() < MAX_RECYCLED_BUFFERS {
            pool.push(buf);
        }
    }

    fn take_media(&self, min_cap: usize) -> Vec<u8> {
        let mut buf = self
            .media_bufs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(min_cap));
        buf.clear();
        if buf.capacity() < min_cap {
            buf.reserve(min_cap);
        }
        buf
    }

    fn return_media(&self, mut buf: Vec<u8>) {
        if buf.capacity() == 0 || buf.capacity() > MAX_RECYCLED_BUFFER_CAP {
            return;
        }
        buf.clear();
        let mut pool = self
            .media_bufs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if pool.len() < MAX_RECYCLED_BUFFERS {
            pool.push(buf);
        }
    }
}

enum TraceCommand {
    Step {
        observation_id: u64,
        frame_bytes: Vec<u8>,
        audio_bytes: Option<Vec<u8>>,
        json_line: Vec<u8>,
    },
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

#[inline]
fn write_decimal_padded8(mut n: u64, out: &mut [u8], start: usize) -> usize {
    let mut digits = [0u8; 20];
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
    let pad = 8usize.saturating_sub(digit_len);
    for slot in &mut out[start..start + pad] {
        *slot = b'0';
    }
    let d_start = start + pad;
    out[d_start..d_start + digit_len].copy_from_slice(&digits[pos..]);
    d_start + digit_len
}

#[inline]
fn format_rel_path<'a>(
    prefix: &[u8],
    observation_id: u64,
    suffix: &[u8],
    buf: &'a mut [u8; 32],
) -> &'a str {
    buf[..prefix.len()].copy_from_slice(prefix);
    let end = write_decimal_padded8(observation_id, buf, prefix.len());
    buf[end..end + suffix.len()].copy_from_slice(suffix);
    let total = end + suffix.len();
    // Prefix, ASCII digits, and suffix are strictly ASCII.
    std::str::from_utf8(&buf[..total]).expect("ASCII trace relative path")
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
fn format_compact_click(x: u16, y: u16, buf: &mut [u8; 16]) -> &str {
    let mut pos = 0usize;
    buf[0] = b'c';
    buf[1] = b' ';
    pos += 2;
    for (idx, val) in [x, y].into_iter().enumerate() {
        if idx == 1 {
            buf[pos] = b' ';
            pos += 1;
        }
        let mut digits = [0u8; 5];
        let mut n = val;
        let mut dpos = digits.len();
        loop {
            dpos -= 1;
            digits[dpos] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let len = digits.len() - dpos;
        buf[pos..pos + len].copy_from_slice(&digits[dpos..]);
        pos += len;
    }
    std::str::from_utf8(&buf[..pos]).expect("ASCII click compact format")
}

/// Borrowed zero-copy serialization mirror of [`TraceStep`].
#[derive(Serialize)]
struct TraceObsRecordRef<'a> {
    frame_path: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    prev_frame_path: Option<&'a str>,
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    is_keyframe: bool,
    diff_mask_hex: &'a str,
    changed_tiles: u16,
    change_ratio_bps: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    changed_bbox: Option<[u16; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_path: Option<&'a str>,
    vad_active: bool,
}

#[derive(Serialize)]
struct TraceTaskRecordRef<'a> {
    instruction: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    subgoal_hint: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    subgoal_roi: Option<[u16; 4]>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum TraceActionRecordRef<'a> {
    Noop,
    Click { x: u16, y: u16 },
    TypeText { text: &'a str },
}

#[derive(Serialize)]
struct TraceDecisionRecordRef<'a> {
    tier: TraceDecisionTier,
    source: &'a str,
    model_id: &'a str,
    coord_space: &'a str,
    action: TraceActionRecordRef<'a>,
    compact: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    confidence: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    escalate_reason: Option<&'a str>,
}

#[derive(Serialize)]
struct TraceExecutionRecordRef<'a> {
    outcome: TraceOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_category: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    post_observation_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    post_change_tiles: Option<u16>,
}

#[derive(Serialize)]
struct TraceStepRef<'a> {
    v: u32,
    step_id: u64,
    mono_ts_us: u64,
    observation_id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prev_observation_id: Option<u64>,
    interrupt_gen: u64,
    obs: TraceObsRecordRef<'a>,
    task: TraceTaskRecordRef<'a>,
    decision: TraceDecisionRecordRef<'a>,
    timing_us: TraceTimingUs,
    execution: TraceExecutionRecordRef<'a>,
}

const FULL_MASK_HEX: &str = "ffffffffffffffffffffffffffffffff00000000ffffffff";
const ZERO_MASK_HEX: &str = "000000000000000000000000000000000000000000000000";

fn write_file_if_new(path: &Path, bytes: &[u8]) {
    if let Ok(mut f) = OpenOptions::new().write(true).create_new(true).open(path) {
        let _ = f.write_all(bytes);
    }
}

fn writer_loop(
    mut writer: BufWriter<File>,
    mut frames_path: PathBuf,
    mut audio_path: PathBuf,
    rx: mpsc::Receiver<TraceCommand>,
    pool: Arc<BufferPool>,
) {
    let mut name_buf = [0u8; 32];
    loop {
        let Ok(cmd) = rx.recv() else {
            let _ = writer.flush();
            break;
        };
        let mut should_flush = false;
        let mut should_exit = false;
        let mut pending = Some(cmd);
        while let Some(current) = pending.take() {
            match current {
                TraceCommand::Step {
                    observation_id,
                    frame_bytes,
                    audio_bytes,
                    json_line,
                } => {
                    if !frame_bytes.is_empty() {
                        let name = format_rel_path(b"", observation_id, b".jpg", &mut name_buf);
                        frames_path.push(name);
                        write_file_if_new(&frames_path, &frame_bytes);
                        frames_path.pop();
                    }
                    pool.return_media(frame_bytes);
                    if let Some(a_bytes) = audio_bytes {
                        if !a_bytes.is_empty() {
                            let name = format_rel_path(b"", observation_id, b".wav", &mut name_buf);
                            audio_path.push(name);
                            write_file_if_new(&audio_path, &a_bytes);
                            audio_path.pop();
                        }
                        pool.return_media(a_bytes);
                    }
                    let _ = writer.write_all(&json_line);
                    pool.return_json(json_line);
                    should_flush = true;
                }
                TraceCommand::Flush(ack) => {
                    let _ = writer.flush();
                    should_flush = false;
                    let _ = ack.send(());
                }
                TraceCommand::Shutdown => {
                    should_exit = true;
                    break;
                }
            }
            if let Ok(next_cmd) = rx.try_recv() {
                pending = Some(next_cmd);
            }
        }
        if should_flush || should_exit {
            let _ = writer.flush();
        }
        if should_exit {
            break;
        }
    }
}

/// Append-only trace writer for one gateway session backed by a dedicated
/// background I/O thread (zero disk writes or `flush()` on caller threads).
pub struct TraceRecorder {
    config: TraceRecorderConfig,
    session_dir: PathBuf,
    started_at: Instant,
    next_step_id: AtomicU64,
    link_state: Mutex<RecorderLinkState>,
    pool: Arc<BufferPool>,
    tx: Option<mpsc::SyncSender<TraceCommand>>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for TraceRecorder {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(TraceCommand::Shutdown);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl TraceRecorder {
    pub fn create(config: TraceRecorderConfig) -> Result<Self, String> {
        if config.session_id.is_empty()
            || config.session_id.contains(['/', '\\'])
            || config.session_id.contains("..")
        {
            return Err("invalid trace session_id".into());
        }
        let session_dir = config.root_dir.join(&config.session_id);
        fs::create_dir_all(session_dir.join("frames"))
            .map_err(|e| format!("create trace frames dir: {e}"))?;
        fs::create_dir_all(session_dir.join("audio"))
            .map_err(|e| format!("create trace audio dir: {e}"))?;

        let meta = TraceSessionMeta {
            schema_version: TRACE_SCHEMA_VERSION,
            session_id: config.session_id.clone(),
            endpoint_os: std::env::consts::OS.into(),
            window_title_redacted: config.window_title_redacted.clone(),
            sampler: TraceSamplerMeta {
                grid_cols: DIFF_GRID_COLS,
                grid_rows: DIFF_GRID_ROWS,
                delta_thresh: DIFF_DEFAULT_DELTA_THRESH,
                min_changed_pixels: DIFF_DEFAULT_MIN_CHANGED_PIXELS,
            },
            privacy: TracePrivacyMeta {
                lease_token_redacted: true,
                redact_typed_text: config.redact_typed_text,
            },
        };
        let meta_bytes =
            serde_json::to_vec_pretty(&meta).map_err(|e| format!("serialize trace meta: {e}"))?;
        fs::write(session_dir.join("meta.json"), meta_bytes)
            .map_err(|e| format!("write trace meta.json: {e}"))?;

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(session_dir.join("events.jsonl"))
            .map_err(|e| format!("open trace events.jsonl: {e}"))?;
        let (tx, rx) = mpsc::sync_channel(TRACE_QUEUE_CAPACITY);
        let pool = Arc::new(BufferPool::default());
        let worker_pool = Arc::clone(&pool);
        let frames_dir = session_dir.join("frames");
        let audio_dir = session_dir.join("audio");
        let worker = thread::Builder::new()
            .name("multicu-trace-writer".into())
            .spawn(move || {
                writer_loop(
                    BufWriter::with_capacity(TRACE_BUF_WRITER_CAPACITY, file),
                    frames_dir,
                    audio_dir,
                    rx,
                    worker_pool,
                )
            })
            .map_err(|e| format!("spawn trace writer thread: {e}"))?;

        Ok(Self {
            config,
            session_dir,
            started_at: Instant::now(),
            next_step_id: AtomicU64::new(1),
            link_state: Mutex::new(RecorderLinkState {
                last_observation_id: None,
            }),
            pool,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    /// Wait until all queued trace steps are flushed to disk.
    pub fn flush(&self) -> Result<(), String> {
        let Some(tx) = &self.tx else {
            return Err("trace writer stopped".into());
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(TraceCommand::Flush(ack_tx))
            .map_err(|e| format!("trace flush send: {e}"))?;
        ack_rx.recv().map_err(|e| format!("trace flush wait: {e}"))
    }

    pub fn record_cycle(&self, input: TraceCycleInput<'_>) -> Result<u64, String> {
        let step_id = self.next_step_id.fetch_add(1, Ordering::Relaxed);
        let mono_ts_us = self
            .started_at
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;

        let mut frame_rel_buf = [0u8; 32];
        let frame_rel = format_rel_path(b"frames/", input.observation_id, b".jpg", &mut frame_rel_buf);

        let mut audio_rel_buf = [0u8; 32];
        let (audio_rel, audio_bytes) = match input.audio_wav {
            Some(wav) if !wav.is_empty() => {
                let rel =
                    format_rel_path(b"audio/", input.observation_id, b".wav", &mut audio_rel_buf);
                let mut buf = self.pool.take_media(wav.len());
                buf.extend_from_slice(wav);
                (Some(rel), Some(buf))
            }
            _ => (None, None),
        };

        let mut compact_click_buf = [0u8; 16];
        let mut compact_type_owned: Option<String> = None;
        let (action_record, compact): (TraceActionRecordRef<'_>, &str) = match input.action {
            ProposedAction::Noop => (TraceActionRecordRef::Noop, "n"),
            ProposedAction::Click { x, y } => {
                let nx = pixel_to_norm1000(*x, input.width);
                let ny = pixel_to_norm1000(*y, input.height);
                (
                    TraceActionRecordRef::Click { x: nx, y: ny },
                    format_compact_click(nx, ny, &mut compact_click_buf),
                )
            }
            ProposedAction::TypeText { text } => {
                let text_ref: &str = if self.config.redact_typed_text {
                    "[REDACTED]"
                } else {
                    text.as_str()
                };
                let compact_ref: &str = if self.config.redact_typed_text {
                    "t [REDACTED]"
                } else {
                    let mut s = String::with_capacity(text_ref.len() + 2);
                    s.push_str("t ");
                    s.push_str(text_ref);
                    compact_type_owned.insert(s).as_str()
                };
                (TraceActionRecordRef::TypeText { text: text_ref }, compact_ref)
            }
        };

        let (prev_frame_obs_id, prev_observation_id) = {
            let mut guard = self
                .link_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let prev_link = guard.last_observation_id;
            let prev_obs = input.diff.and_then(|d| d.prev_observation_id).or(prev_link);
            guard.last_observation_id = Some(input.observation_id);
            (prev_link, prev_obs)
        };
        let mut prev_frame_buf = [0u8; 32];
        let prev_frame_path = prev_frame_obs_id
            .map(|id| format_rel_path(b"frames/", id, b".jpg", &mut prev_frame_buf));

        let mask_hex_buf: [u8; 48];
        let (is_keyframe, diff_mask_hex, changed_tiles, change_ratio_bps, changed_bbox) =
            match input.diff {
                Some(diff) => {
                    mask_hex_buf = format_diff_mask_hex(diff.diff_mask);
                    (
                        diff.is_keyframe,
                        std::str::from_utf8(&mask_hex_buf).expect("ASCII hex"),
                        diff.changed_tiles,
                        diff.change_ratio_bps,
                        diff.changed_bbox,
                    )
                }
                None => {
                    if prev_observation_id.is_none() {
                        let total_tiles = u16::from(DIFF_GRID_COLS) * u16::from(DIFF_GRID_ROWS);
                        (
                            true,
                            FULL_MASK_HEX,
                            total_tiles,
                            10_000,
                            Some([0, 0, 1000, 1000]),
                        )
                    } else {
                        (false, ZERO_MASK_HEX, 0, 0, None)
                    }
                }
            };

        let step = TraceStepRef {
            v: TRACE_SCHEMA_VERSION,
            step_id,
            mono_ts_us,
            observation_id: input.observation_id,
            prev_observation_id,
            interrupt_gen: input.interrupt_gen,
            obs: TraceObsRecordRef {
                frame_path: frame_rel,
                prev_frame_path,
                width: input.width,
                height: input.height,
                source_width: input.source_width,
                source_height: input.source_height,
                is_keyframe,
                diff_mask_hex,
                changed_tiles,
                change_ratio_bps,
                changed_bbox,
                vad_active: audio_rel.is_some(),
                audio_path: audio_rel,
            },
            task: TraceTaskRecordRef {
                instruction: input.instruction,
                subgoal_hint: None,
                subgoal_roi: None,
            },
            decision: TraceDecisionRecordRef {
                tier: self.config.default_tier,
                source: &self.config.source,
                model_id: &self.config.model_id,
                coord_space: "window_client_norm_1000",
                action: action_record,
                compact,
                confidence: None,
                escalate_reason: None,
            },
            timing_us: TraceTimingUs {
                inference: input.inference_us,
                act_submit: input.act_submit_us,
            },
            execution: TraceExecutionRecordRef {
                outcome: input.outcome,
                error_category: input.error_category.as_deref(),
                post_observation_id: None,
                post_change_tiles: None,
            },
        };

        let mut json_line = self.pool.take_json();
        serde_json::to_writer(&mut json_line, &step)
            .map_err(|e| format!("serialize trace step: {e}"))?;
        json_line.push(b'\n');

        let mut frame_bytes = self.pool.take_media(input.jpeg.len());
        frame_bytes.extend_from_slice(input.jpeg);

        let Some(tx) = &self.tx else {
            return Err("trace writer stopped".into());
        };
        tx.send(TraceCommand::Step {
            observation_id: input.observation_id,
            frame_bytes,
            audio_bytes,
            json_line,
        })
        .map_err(|e| format!("enqueue trace step: {e}"))?;
        Ok(step_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_recorder_writes_meta_jsonl_frames_and_optional_audio() {
        let root =
            std::env::temp_dir().join(format!("multicu-trace-test-{}", uuid::Uuid::new_v4()));
        let mut config = TraceRecorderConfig::new(&root, "session-01");
        config.model_id = "qwen2.5-vl-3b".into();
        let recorder = TraceRecorder::create(config).expect("create recorder");

        let diff = ObservationDiffMeta {
            prev_observation_id: None,
            is_keyframe: true,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: [1, 0, 0],
            changed_tiles: 1,
            change_ratio_bps: 62,
            changed_bbox: Some([0, 0, 62, 100]),
        };

        let step1 = recorder
            .record_cycle(TraceCycleInput {
                observation_id: 1,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: Some(diff),
                interrupt_gen: 0,
                instruction: "click ok",
                action: &ProposedAction::Click { x: 160, y: 100 },
                inference_us: 12_000,
                act_submit_us: 300,
                outcome: TraceOutcome::Submitted,
                error_category: None,
            })
            .expect("step 1");
        assert_eq!(step1, 1);

        let step2 = recorder
            .record_cycle(TraceCycleInput {
                observation_id: 2,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0x00, 0xD9],
                audio_wav: Some(b"RIFFdemo"),
                diff: None,
                interrupt_gen: 1,
                instruction: "type hi",
                action: &ProposedAction::TypeText { text: "hi".into() },
                inference_us: 8_000,
                act_submit_us: 200,
                outcome: TraceOutcome::Submitted,
                error_category: None,
            })
            .expect("step 2");
        assert_eq!(step2, 2);
        recorder.flush().expect("flush trace");

        let dir = recorder.session_dir();
        assert!(dir.join("meta.json").exists());
        assert!(dir.join("frames/00000001.jpg").exists());
        assert!(dir.join("frames/00000002.jpg").exists());
        assert!(!dir.join("audio/00000001.wav").exists());
        assert!(dir.join("audio/00000002.wav").exists());

        let content = fs::read_to_string(dir.join("events.jsonl")).expect("read events");
        let lines: Vec<TraceStep> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("parse trace step"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].decision.compact, "c 502 503");
        assert!(!lines[0].obs.vad_active);
        assert_eq!(lines[1].prev_observation_id, Some(1));
        assert_eq!(
            lines[1].obs.prev_frame_path.as_deref(),
            Some("frames/00000001.jpg")
        );
        assert!(lines[1].obs.vad_active);
        assert_eq!(lines[1].decision.compact, "t hi");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn trace_recorder_emits_full_mask_for_initial_keyframe_without_diff() {
        let root =
            std::env::temp_dir().join(format!("multicu-trace-kf-test-{}", uuid::Uuid::new_v4()));
        let recorder =
            TraceRecorder::create(TraceRecorderConfig::new(&root, "kf-session")).expect("create");
        recorder
            .record_cycle(TraceCycleInput {
                observation_id: 1,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: None,
                interrupt_gen: 0,
                instruction: "init",
                action: &ProposedAction::Noop,
                inference_us: 100,
                act_submit_us: 0,
                outcome: TraceOutcome::Skipped,
                error_category: None,
            })
            .expect("record step 1");
        recorder
            .record_cycle(TraceCycleInput {
                observation_id: 2,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: None,
                interrupt_gen: 0,
                instruction: "next",
                action: &ProposedAction::Noop,
                inference_us: 100,
                act_submit_us: 0,
                outcome: TraceOutcome::Skipped,
                error_category: None,
            })
            .expect("record step 2");
        recorder.flush().expect("flush kf trace");

        let content =
            fs::read_to_string(recorder.session_dir().join("events.jsonl")).expect("read events");
        let lines: Vec<TraceStep> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("parse"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].obs.is_keyframe);
        assert_eq!(
            lines[0].obs.diff_mask_hex,
            "ffffffffffffffffffffffffffffffff00000000ffffffff"
        );
        assert_eq!(lines[0].obs.changed_tiles, 160);
        assert_eq!(lines[0].obs.change_ratio_bps, 10_000);
        assert_eq!(lines[0].obs.changed_bbox, Some([0, 0, 1000, 1000]));
        assert!(!lines[1].obs.is_keyframe);
        assert_eq!(lines[1].obs.diff_mask_hex, "0".repeat(48));
        assert_eq!(lines[1].obs.changed_tiles, 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn trace_recorder_stack_formatters_match_reference_and_handle_u64_max_and_redaction() {
        let mask = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0x0000_0000_00ff_00aa];
        let diff = ObservationDiffMeta {
            prev_observation_id: None,
            is_keyframe: false,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: mask,
            changed_tiles: 3,
            change_ratio_bps: 187,
            changed_bbox: Some([10, 20, 30, 40]),
        };
        let stack_hex = format_diff_mask_hex(mask);
        assert_eq!(std::str::from_utf8(&stack_hex).unwrap(), diff.diff_mask_hex());

        let mut buf = [0u8; 32];
        assert_eq!(
            format_rel_path(b"frames/", u64::MAX, b".jpg", &mut buf),
            format!("frames/{:08}.jpg", u64::MAX)
        );

        let root =
            std::env::temp_dir().join(format!("multicu-trace-redact-{}", uuid::Uuid::new_v4()));
        let mut cfg = TraceRecorderConfig::new(&root, "redact-session");
        cfg.redact_typed_text = true;
        let recorder = TraceRecorder::create(cfg).unwrap();
        recorder
            .record_cycle(TraceCycleInput {
                observation_id: u64::MAX,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: Some(diff),
                interrupt_gen: 0,
                instruction: "enter password",
                action: &ProposedAction::TypeText {
                    text: "secret123".into(),
                },
                inference_us: 500,
                act_submit_us: 100,
                outcome: TraceOutcome::Submitted,
                error_category: None,
            })
            .unwrap();
        recorder.flush().unwrap();
        let content = fs::read_to_string(recorder.session_dir().join("events.jsonl")).unwrap();
        let step: TraceStep = serde_json::from_str(content.trim()).unwrap();
        assert_eq!(step.obs.frame_path, format!("frames/{:08}.jpg", u64::MAX));
        assert_eq!(step.obs.diff_mask_hex, diff.diff_mask_hex());
        assert_eq!(step.decision.compact, "t [REDACTED]");
        assert_eq!(
            step.decision.action,
            TraceActionRecord::TypeText {
                text: "[REDACTED]".into()
            }
        );
        let _ = fs::remove_dir_all(&root);
    }
}
