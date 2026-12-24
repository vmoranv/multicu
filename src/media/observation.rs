//! Model-facing observation sampling.
//!
//! `LatestFrameMailbox` -> bounded sampler -> JPEG payload for inference
//! adapters. It is deliberately model-neutral: the adapter receives a
//! sampled frame plus the capture sequence (`observation_id`) that actions
//! must cite. A slow model cannot build a backlog because only one sample is
//! produced per `interval` and the newest frame is always used.

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use jpeg_encoder::{Encoder, ImageBuffer, JpegColorType, rgb_to_ycbcr};

use super::{FramePixels, LatestFrameMailbox};

#[repr(align(64))]
struct CachePadded<T>(T);

/// Sample rate of the mono PCM sent to the model (`input_audio` WAV).
pub const AUDIO_MODEL_SAMPLE_RATE: u32 = 16_000;
/// Sample rate delivered by WASAPI capture (`PcmBlock`).
pub const AUDIO_CAPTURE_SAMPLE_RATE: u32 = 48_000;
/// Default peak amplitude floor (-40 dBFS) for the simple energy VAD: blocks
/// below this level are treated as silence and no audio part is attached.
pub const AUDIO_DEFAULT_SILENCE_PEAK: u16 = 300;
/// Default observation audio window length in milliseconds (500 ms ≈ 8,000
/// mono 16 kHz samples).
pub const AUDIO_DEFAULT_WINDOW_MS: u32 = 500;
/// Minimum window accepted by [`AudioObservationTap::with_window_ms`].
pub const AUDIO_MIN_WINDOW_MS: u32 = 100;
/// Maximum window accepted by [`AudioObservationTap::with_window_ms`].
pub const AUDIO_MAX_WINDOW_MS: u32 = 1000;
/// Tile grid columns for deterministic frame-diff bitmaps (16x10 = 160 tiles).
pub const DIFF_GRID_COLS: u8 = 16;
/// Tile grid rows for deterministic frame-diff bitmaps (16x10 = 160 tiles).
pub const DIFF_GRID_ROWS: u8 = 10;
/// Default per-pixel luma delta threshold to filter capture/compression jitter.
pub const DIFF_DEFAULT_DELTA_THRESH: u8 = 16;
/// Default minimum changed pixels inside a tile to mark the tile dirty.
pub const DIFF_DEFAULT_MIN_CHANGED_PIXELS: u16 = 12;
/// Default heartbeat interval forcing a keyframe even on a static screen.
pub const DIFF_DEFAULT_HEARTBEAT_MS: u64 = 1000;

/// Deterministic tile-level frame diff metadata produced by the sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ObservationDiffMeta {
    pub prev_observation_id: Option<u64>,
    pub is_keyframe: bool,
    pub grid_cols: u8,
    pub grid_rows: u8,
    /// 160-bit dirty tile bitmap (`diff_mask[0]` bits 0..64, `[1]` 64..128,
    /// `[2]` 128..160).
    pub diff_mask: [u64; 3],
    pub changed_tiles: u16,
    /// Changed tile ratio in basis points (`0..=10000`).
    pub change_ratio_bps: u16,
    /// Bounding box `[x0, y0, x1, y1]` of dirty tiles in `0..=1000` normalized
    /// coordinates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bbox: Option<[u16; 4]>,
}

/// Format a 160-bit tile diff mask (`[u64; 3]`) into 48 lowercase ASCII hex
/// characters with a single exact 48-byte allocation and zero `core::fmt` work.
pub(crate) fn format_diff_mask_hex(mask: [u64; 3]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut raw = [0u8; 48];
    for (word_idx, &word) in mask.iter().enumerate() {
        let base = word_idx * 16;
        for nibble in 0..16 {
            let shift = 60 - nibble * 4;
            raw[base + nibble] = HEX[((word >> shift) & 0xF) as usize];
        }
    }
    let mut out = Vec::with_capacity(48);
    out.extend_from_slice(&raw);
    // SAFETY: `raw` is populated exclusively from ASCII hex bytes in `HEX`.
    unsafe { String::from_utf8_unchecked(out) }
}

impl ObservationDiffMeta {
    /// Encode `diff_mask` as 48 lowercase hex characters (`mask[0]`, `mask[1]`,
    /// `mask[2]`).
    pub fn diff_mask_hex(&self) -> String {
        format_diff_mask_hex(self.diff_mask)
    }
}

/// Latest-window PCM tap for model audio input.
///
/// WASAPI capture produces interleaved stereo 48 kHz `i16` blocks. The tap
/// downmixes to mono and decimates 48 kHz -> 16 kHz (3-sample box average,
/// phase retained across block boundaries) into a bounded ring holding the
/// newest `window_ms`. [`Self::snapshot_wav`] renders the current window as a
/// RIFF/WAVE (PCM16 mono 16 kHz) payload for OpenAI-compatible
/// `input_audio`, or `None` when the window is silent (energy VAD).
pub struct AudioObservationTap {
    window_samples: usize,
    silence_peak: u16,
    audio_source: Option<String>,
    state: CachePadded<Mutex<AudioTapState>>,
}

struct AudioTapState {
    /// Fixed-length contiguous circular ring buffer (`ring.len() == window_samples`).
    ring: Vec<i16>,
    head: usize,
    len: usize,
    pending: [i16; 2],
    pending_len: u8,
}

impl AudioTapState {
    fn new(window_samples: usize) -> Self {
        Self {
            ring: vec![0; window_samples],
            head: 0,
            len: 0,
            pending: [0; 2],
            pending_len: 0,
        }
    }

    #[inline]
    fn push_sample(&mut self, sample: i16) {
        let cap = self.ring.len();
        let mut write_idx = self.head + self.len;
        if write_idx >= cap {
            write_idx -= cap;
        }
        self.ring[write_idx] = sample;
        if self.len == cap {
            self.head += 1;
            if self.head == cap {
                self.head = 0;
            }
        } else {
            self.len += 1;
        }
    }

    #[inline]
    fn as_slices(&self) -> (&[i16], &[i16]) {
        if self.len == 0 {
            return (&[], &[]);
        }
        let cap = self.ring.len();
        let end = self.head + self.len;
        if end <= cap {
            (&self.ring[self.head..end], &[])
        } else {
            (&self.ring[self.head..cap], &self.ring[..end - cap])
        }
    }

    fn resize_window(&mut self, new_cap: usize) {
        let mut next = vec![0i16; new_cap];
        let keep = self.len.min(new_cap);
        if keep > 0 {
            let skip = self.len - keep;
            let (s1, s2) = self.as_slices();
            if skip < s1.len() {
                let take1 = (s1.len() - skip).min(keep);
                next[..take1].copy_from_slice(&s1[skip..skip + take1]);
                if take1 < keep {
                    let take2 = keep - take1;
                    next[take1..take1 + take2].copy_from_slice(&s2[..take2]);
                }
            } else {
                let s2_skip = skip - s1.len();
                next[..keep].copy_from_slice(&s2[s2_skip..s2_skip + keep]);
            }
        }
        self.ring = next;
        self.head = 0;
        self.len = keep;
    }
}

impl Default for AudioObservationTap {
    fn default() -> Self {
        Self::new(AUDIO_DEFAULT_WINDOW_MS)
    }
}

impl AudioObservationTap {
    /// `window_ms` is the amount of most-recent audio attached per observation.
    pub fn new(window_ms: u32) -> Self {
        let samples = AUDIO_MODEL_SAMPLE_RATE as usize * window_ms.max(20) as usize / 1000;
        let window_samples = samples.max(1);
        Self {
            window_samples,
            silence_peak: AUDIO_DEFAULT_SILENCE_PEAK,
            audio_source: None,
            state: CachePadded(Mutex::new(AudioTapState::new(window_samples))),
        }
    }

    /// Reconfigure the retained audio window length in milliseconds, clamped
    /// to [`AUDIO_MIN_WINDOW_MS`]..=[`AUDIO_MAX_WINDOW_MS`] (`100..=1000`).
    ///
    /// Defaults to [`AUDIO_DEFAULT_WINDOW_MS`] (`500` ms). Reducing the window
    /// immediately trims older samples so only the newest `window_ms` remains.
    pub fn with_window_ms(mut self, window_ms: u32) -> Self {
        let clamped = window_ms.clamp(AUDIO_MIN_WINDOW_MS, AUDIO_MAX_WINDOW_MS);
        let window_samples = (AUDIO_MODEL_SAMPLE_RATE as usize * clamped as usize / 1000).max(1);
        self.window_samples = window_samples;
        let mut guard = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        guard.resize_window(window_samples);
        drop(guard);
        self
    }

    /// Current retained audio window length in milliseconds.
    pub fn window_ms(&self) -> u32 {
        (self.window_samples * 1000 / AUDIO_MODEL_SAMPLE_RATE as usize) as u32
    }

    pub fn with_silence_peak(mut self, peak: u16) -> Self {
        self.silence_peak = peak;
        self
    }

    /// Tag observations produced by this tap with an audio source (`"mic"` or
    /// `"loopback"`).
    pub fn with_audio_source(mut self, source: impl Into<String>) -> Self {
        self.audio_source = Some(source.into());
        self
    }

    pub fn audio_source(&self) -> Option<&str> {
        self.audio_source.as_deref()
    }

    /// Feed interleaved stereo 48 kHz `i16` capture samples.
    pub fn push_stereo(&self, samples: &[i16]) {
        if samples.len() < 2 {
            return;
        }
        let mut guard = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut iter = samples.as_chunks::<2>().0;
        if guard.pending_len > 0 {
            let need = (3 - usize::from(guard.pending_len)).min(iter.len());
            for pair in &iter[..need] {
                let mono = ((i32::from(pair[0]) + i32::from(pair[1])) / 2) as i16;
                let idx = usize::from(guard.pending_len);
                if idx < 2 {
                    guard.pending[idx] = mono;
                }
                guard.pending_len += 1;
                if guard.pending_len == 3 {
                    let sum =
                        i32::from(guard.pending[0]) + i32::from(guard.pending[1]) + i32::from(mono);
                    guard.push_sample((sum / 3) as i16);
                    guard.pending_len = 0;
                    break;
                }
            }
            iter = &iter[need..];
        }

        let (mut triples, rem) = iter.as_chunks::<3>();
        if !triples.is_empty() {
            let cap = guard.ring.len();
            if triples.len() >= cap {
                triples = &triples[triples.len() - cap..];
                guard.head = 0;
                guard.len = 0;
            }
            for t in triples {
                let m0 = (i32::from(t[0][0]) + i32::from(t[0][1])) / 2;
                let m1 = (i32::from(t[1][0]) + i32::from(t[1][1])) / 2;
                let m2 = (i32::from(t[2][0]) + i32::from(t[2][1])) / 2;
                guard.push_sample(((m0 + m1 + m2) / 3) as i16);
            }
        }
        for pair in rem {
            let mono = ((i32::from(pair[0]) + i32::from(pair[1])) / 2) as i16;
            let idx = usize::from(guard.pending_len);
            guard.pending[idx] = mono;
            guard.pending_len += 1;
        }
    }

    /// Render the newest window as WAV, or `None` when empty/silent.
    pub fn snapshot_wav(&self) -> Option<Vec<u8>> {
        let guard = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len == 0 {
            return None;
        }
        let (s1, s2) = guard.as_slices();
        let peak = peak_abs_i16(s1).max(peak_abs_i16(s2));
        if i32::from(peak) < i32::from(self.silence_peak) {
            return None;
        }
        let data_len = guard.len * 2;
        let mut header = [0u8; 44];
        header[0..4].copy_from_slice(b"RIFF");
        header[4..8].copy_from_slice(&((36 + data_len) as u32).to_le_bytes());
        header[8..12].copy_from_slice(b"WAVE");
        header[12..16].copy_from_slice(b"fmt ");
        header[16..20].copy_from_slice(&16u32.to_le_bytes());
        header[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
        header[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
        header[24..28].copy_from_slice(&AUDIO_MODEL_SAMPLE_RATE.to_le_bytes());
        header[28..32].copy_from_slice(&(AUDIO_MODEL_SAMPLE_RATE * 2).to_le_bytes());
        header[32..34].copy_from_slice(&2u16.to_le_bytes());
        header[34..36].copy_from_slice(&16u16.to_le_bytes());
        header[36..40].copy_from_slice(b"data");
        header[40..44].copy_from_slice(&(data_len as u32).to_le_bytes());

        let mut wav = Vec::with_capacity(44 + data_len);
        wav.extend_from_slice(&header);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `i16` has no padding bytes and on little-endian targets
            // its in-memory layout is identical to `i16::to_le_bytes()`.
            let b1 = unsafe { std::slice::from_raw_parts(s1.as_ptr().cast::<u8>(), s1.len() * 2) };
            let b2 = unsafe { std::slice::from_raw_parts(s2.as_ptr().cast::<u8>(), s2.len() * 2) };
            wav.extend_from_slice(b1);
            wav.extend_from_slice(b2);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &sample in s1 {
                wav.extend_from_slice(&sample.to_le_bytes());
            }
            for &sample in s2 {
                wav.extend_from_slice(&sample.to_le_bytes());
            }
        }
        Some(wav)
    }
}

/// Compute `max(sample.saturating_abs())` over `samples`, using AVX2 when
/// available and falling back to scalar for short slices or non-AVX2 hosts.
#[inline]
fn peak_abs_i16(samples: &[i16]) -> i16 {
    #[cfg(target_arch = "x86_64")]
    if samples.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability was checked immediately above.
        return unsafe { peak_abs_i16_avx2(samples) };
    }
    peak_abs_i16_scalar(samples)
}

#[inline]
fn peak_abs_i16_scalar(samples: &[i16]) -> i16 {
    let mut peak = 0i16;
    for &sample in samples {
        peak = peak.max(sample.saturating_abs());
    }
    peak
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn peak_abs_i16_avx2(samples: &[i16]) -> i16 {
    use std::arch::x86_64::{
        __m256i, _mm_extract_epi16, _mm_max_epu16, _mm_srli_si128, _mm256_abs_epi16,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epu16,
        _mm256_min_epu16, _mm256_set1_epi16, _mm256_setzero_si256,
    };
    let max_pos = _mm256_set1_epi16(i16::MAX);
    let mut acc = _mm256_setzero_si256();
    let (chunks, rem) = samples.as_chunks::<16>();
    for chunk in chunks {
        // SAFETY: `chunk` contains 16 initialized `i16` values (32 bytes).
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
        // `_mm256_abs_epi16(i16::MIN)` produces `0x8000` (32768u16); clamping
        // via unsigned min with `32767` maps it to `i16::MAX`, matching
        // `i16::saturating_abs()` bit-for-bit.
        let abs = _mm256_min_epu16(_mm256_abs_epi16(v), max_pos);
        acc = _mm256_max_epu16(acc, abs);
    }
    let hi = _mm256_extracti128_si256::<1>(acc);
    let lo = _mm256_castsi256_si128(acc);
    let mut m = _mm_max_epu16(lo, hi);
    m = _mm_max_epu16(m, _mm_srli_si128::<8>(m));
    m = _mm_max_epu16(m, _mm_srli_si128::<4>(m));
    m = _mm_max_epu16(m, _mm_srli_si128::<2>(m));
    let mut peak = _mm_extract_epi16::<0>(m) as i16;
    for &sample in rem {
        peak = peak.max(sample.saturating_abs());
    }
    peak
}

/// Configuration for the model observation sampler.
#[derive(Clone, Copy, Debug)]
pub struct SamplerConfig {
    /// Minimum interval between samples (100 ms for 10 Hz).
    pub interval: Duration,
    /// Frames older than this are dropped instead of sent to a model.
    pub max_frame_age: Duration,
    /// Optional target size; smaller targets reduce model prompt tokens and
    /// JPEG cost. `None` sends the captured dimensions.
    pub target: Option<(u32, u32)>,
    /// JPEG quality (1..=100).
    pub quality: u8,
    /// Maximum accepted captured pixels; larger frames are an error.
    pub max_pixels: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_millis(100),
            max_frame_age: Duration::from_millis(500),
            target: Some((320, 200)),
            quality: 80,
            // Matches the capture ceiling in `realtime/desktop.rs`
            // (3840x2160): a 1080p/4K window must still be observable for
            // the model loop. With a downscale target only the target-sized
            // pixel grid is sampled, so source resolution does not change
            // the per-sample scan work.
            max_pixels: 3840 * 2160,
        }
    }
}

impl SamplerConfig {
    /// CUDAGraph-aligned Ring-1 HD preset (`1024x576`, matching `(576, 1024)`).
    pub fn ring1_hd() -> Self {
        Self {
            target: Some((1024, 576)),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct Observation {
    /// Mailbox sequence of the captured frame. Use it as `observation_id`
    /// when proposing an action derived from this observation.
    pub observation_id: u64,
    /// Encoded JPEG (RGB, baseline) for `data:image/jpeg;base64,...`.
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Dimensions of the captured frame before downscaling. Gateways use it to
    /// map observation-pixel action coordinates back to window client pixels.
    pub source_width: u32,
    pub source_height: u32,
    pub captured_at: Instant,
    /// Optional WAV (PCM16 mono 16 kHz) of the newest non-silent audio window.
    pub audio_wav: Option<Vec<u8>>,
    /// Deterministic tile-level frame diff against the previous sampled frame.
    pub diff: Option<ObservationDiffMeta>,
    /// Optional pre-encoded base64 JPEG payload (avoids re-encoding in adapters).
    pub image_base64: Option<String>,
    /// Optional pre-encoded base64 WAV payload (avoids re-encoding in adapters).
    pub audio_base64: Option<String>,
    /// Optional audio capture source tag (`"mic"` or `"loopback"`).
    pub audio_source: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct SamplerSnapshot {
    pub sampled: u64,
    pub stale_drops: u64,
    pub encode_errors: u64,
    pub skipped_pacing: u64,
    pub empty: u64,
    pub last_observation_id: u64,
    pub mean_encode_ns: u64,
}

#[derive(Default)]
struct SamplerScratch {
    curr_luma: Vec<u8>,
    x_offsets: Vec<i32>,
    x_offsets_dims: (u32, u32),
    last_jpeg_len: usize,
}

struct SamplerState {
    last_sample: Instant,
    prev_luma: Vec<u8>,
    prev_dims: (u32, u32),
    prev_observation_id: Option<u64>,
    last_keyframe_at: Option<Instant>,
    scratch: SamplerScratch,
}

#[repr(align(64))]
struct SamplerCounters {
    sampled: AtomicU64,
    stale_drops: AtomicU64,
    encode_errors: AtomicU64,
    skipped_pacing: AtomicU64,
    empty: AtomicU64,
    latest_id: AtomicU64,
    encode_ns_total: AtomicU64,
    encode_count: AtomicU64,
}

impl SamplerCounters {
    fn new() -> Self {
        Self {
            sampled: AtomicU64::new(0),
            stale_drops: AtomicU64::new(0),
            encode_errors: AtomicU64::new(0),
            skipped_pacing: AtomicU64::new(0),
            empty: AtomicU64::new(0),
            latest_id: AtomicU64::new(0),
            encode_ns_total: AtomicU64::new(0),
            encode_count: AtomicU64::new(0),
        }
    }
}

/// Latest-frame mailbox + pacing gate + JPEG encode. Only one sample is kept.
pub struct ObservationSampler {
    mailbox: Arc<LatestFrameMailbox>,
    audio: Option<Arc<AudioObservationTap>>,
    config: CachePadded<Mutex<SamplerConfig>>,
    state: CachePadded<Mutex<SamplerState>>,
    counters: SamplerCounters,
}

impl ObservationSampler {
    pub fn new(mailbox: Arc<LatestFrameMailbox>, config: SamplerConfig) -> Self {
        let now = Instant::now();
        Self {
            mailbox,
            audio: None,
            config: CachePadded(Mutex::new(config)),
            state: CachePadded(Mutex::new(SamplerState {
                last_sample: now.checked_sub(config.interval).unwrap_or(now),
                prev_luma: Vec::new(),
                prev_dims: (0, 0),
                prev_observation_id: None,
                last_keyframe_at: None,
                scratch: SamplerScratch::default(),
            })),
            counters: SamplerCounters::new(),
        }
    }

    /// Attach the capture audio tap so observations carry a WAV window when
    /// non-silent (`input_audio` for omni models).
    pub fn with_audio(mut self, audio: Arc<AudioObservationTap>) -> Self {
        self.audio = Some(audio);
        self
    }

    pub fn config(&self) -> SamplerConfig {
        *self.config.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Inference-side tuning: change the pacing interval and/or target size.
    pub fn set_pacing(&self, interval: Option<Duration>, target: Option<(u32, u32)>) {
        let mut config = self.config.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(interval) = interval {
            config.interval = interval.max(Duration::from_millis(20));
        }
        if let Some(target) = target {
            config.target = Some(target);
        }
    }

    pub fn mailbox(&self) -> Arc<LatestFrameMailbox> {
        Arc::clone(&self.mailbox)
    }

    pub fn interval(&self) -> Duration {
        self.config().interval
    }

    /// Return the elapsed time since the last sample was attempted.
    pub fn since_last_sample(&self) -> Duration {
        self.state
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_sample
            .elapsed()
    }

    /// Test/benchmark hook: move the pacing clock back as if the last sample
    /// happened `elapsed` ago.
    pub fn backdate(&self, elapsed: Duration) {
        let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.last_sample = Instant::now()
            .checked_sub(elapsed)
            .unwrap_or_else(Instant::now);
    }

    /// Sample immediately if the pacing interval elapsed and the newest frame
    /// is fresh; returns `None` when the caller should wait.
    pub fn try_sample(&self, now: Instant) -> Option<Observation> {
        let config = self.config();
        let (mut scratch, mut prev_luma, prev_dims, prev_observation_id, heartbeat_due) = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if now.duration_since(state.last_sample) < config.interval {
                return None;
            }
            // Claim the pacing slot and take reusable buffers before releasing
            // the lock so concurrent callers back off immediately and encoding
            // + tile diffing execute completely lock-free.
            state.last_sample = now;
            let heartbeat_due = state.last_keyframe_at.is_none_or(|last| {
                now.saturating_duration_since(last)
                    >= Duration::from_millis(DIFF_DEFAULT_HEARTBEAT_MS)
            });
            (
                std::mem::take(&mut state.scratch),
                std::mem::take(&mut state.prev_luma),
                state.prev_dims,
                state.prev_observation_id,
                heartbeat_due,
            )
        };
        let restore_state = |scratch: SamplerScratch, prev_luma: Vec<u8>| {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            state.scratch = scratch;
            if state.prev_luma.is_empty() {
                state.prev_luma = prev_luma;
            }
        };
        let Some(snapshot) = self.mailbox.latest() else {
            restore_state(scratch, prev_luma);
            self.counters.empty.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if snapshot.age_at(now) > config.max_frame_age {
            self.mailbox.recycle_pixels(snapshot.pixels);
            restore_state(scratch, prev_luma);
            self.counters.stale_drops.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let (source_width, source_height) = snapshot.pixels.dimensions();
        if u64::from(source_width) * u64::from(source_height) > config.max_pixels {
            self.mailbox.recycle_pixels(snapshot.pixels);
            restore_state(scratch, prev_luma);
            self.counters.encode_errors.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let encode_started = Instant::now();
        let encoded = encode_snapshot_jpeg_with_luma(
            &snapshot.pixels,
            config.target,
            config.quality,
            &mut scratch,
        );
        let encode_ns = encode_started
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        let sequence = snapshot.sequence;
        let captured_at = snapshot.captured_at;
        self.mailbox.recycle_pixels(snapshot.pixels);
        let Ok((width, height, jpeg)) = encoded else {
            restore_state(scratch, prev_luma);
            self.counters.encode_errors.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let diff = compute_tile_diff(
            &scratch.curr_luma,
            &prev_luma,
            (width, height),
            prev_dims,
            prev_observation_id,
            heartbeat_due,
            DIFF_DEFAULT_DELTA_THRESH,
            DIFF_DEFAULT_MIN_CHANGED_PIXELS,
        );
        // Swap buffers instead of freeing/re-allocating luma planes each sample.
        std::mem::swap(&mut prev_luma, &mut scratch.curr_luma);
        {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            state.prev_luma = prev_luma;
            state.scratch = scratch;
            state.prev_dims = (width, height);
            state.prev_observation_id = Some(sequence);
            if diff.is_keyframe {
                state.last_keyframe_at = Some(now);
            }
        }
        self.counters.sampled.fetch_add(1, Ordering::Relaxed);
        self.counters.latest_id.store(sequence, Ordering::Release);
        self.counters
            .encode_ns_total
            .fetch_add(encode_ns, Ordering::Relaxed);
        self.counters.encode_count.fetch_add(1, Ordering::Relaxed);
        let audio_wav = self.audio.as_ref().and_then(|tap| tap.snapshot_wav());
        let audio_source = if audio_wav.is_some() {
            self.audio
                .as_ref()
                .and_then(|tap| tap.audio_source().map(str::to_owned))
        } else {
            None
        };
        Some(Observation {
            observation_id: sequence,
            jpeg,
            width,
            height,
            source_width,
            source_height,
            captured_at,
            audio_wav,
            diff: Some(diff),
            image_base64: None,
            audio_base64: None,
            audio_source,
        })
    }

    /// Wait for the pacing deadline or cancellation, then sample the newest
    /// frame. Returns `None` only when cancelled or the mailbox closes.
    pub async fn next_sample(
        &self,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Option<Observation> {
        loop {
            if cancellation.is_cancelled() || self.mailbox.is_closed() {
                return None;
            }
            let now = Instant::now();
            if let Some(observation) = self.try_sample(now) {
                return Some(observation);
            }
            let config = self.config();
            let previous = self
                .state
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .last_sample
                .elapsed();
            if previous < config.interval {
                let wait = config.interval - previous;
                tokio::select! {
                    () = cancellation.cancelled() => {}
                    () = tokio::time::sleep(wait) => {}
                    () = self.mailbox.wait_closed_async() => {}
                }
            } else {
                // Missing or stale frame: wait asynchronously on mailbox
                // notification with a bounded 5 ms fallback, avoiding
                // per-wait `spawn_blocking` tasks and thread leaks on cancel.
                self.counters.skipped_pacing.fetch_add(1, Ordering::Relaxed);
                let after_seq = {
                    let seq = self.mailbox.latest_sequence();
                    if seq > 0 {
                        seq
                    } else {
                        self.counters.latest_id.load(Ordering::Acquire)
                    }
                };
                tokio::select! {
                    () = cancellation.cancelled() => {}
                    () = tokio::time::sleep(Duration::from_millis(5)) => {}
                    () = self.mailbox.wait_after_async(after_seq) => {}
                }
            }
        }
    }

    pub fn snapshot(&self) -> SamplerSnapshot {
        let count = self.counters.encode_count.load(Ordering::Relaxed);
        SamplerSnapshot {
            sampled: self.counters.sampled.load(Ordering::Relaxed),
            stale_drops: self.counters.stale_drops.load(Ordering::Relaxed),
            encode_errors: self.counters.encode_errors.load(Ordering::Relaxed),
            skipped_pacing: self.counters.skipped_pacing.load(Ordering::Relaxed),
            empty: self.counters.empty.load(Ordering::Relaxed),
            last_observation_id: self.counters.latest_id.load(Ordering::Acquire),
            mean_encode_ns: self
                .counters
                .encode_ns_total
                .load(Ordering::Relaxed)
                .checked_div(count)
                .unwrap_or(0),
        }
    }
}

#[inline]
fn rgb_to_luma(r: u8, g: u8, b: u8) -> u8 {
    ((u16::from(r) * 77 + u16::from(g) * 150 + u16::from(b) * 29) >> 8) as u8
}

/// Convert packed BGRA8 pixels (`bgra.len() == out_luma.len() * 4`) to luma
/// using bit-exact `((77*r + 150*g + 29*b) >> 8) as u8`. Dispatches to AVX2
/// at runtime when supported and `out_luma.len() >= 8`.
#[cfg(test)]
#[inline]
fn bgra_to_luma_slice(bgra: &[u8], out_luma: &mut [u8]) {
    debug_assert_eq!(bgra.len(), out_luma.len() * 4);
    #[cfg(target_arch = "x86_64")]
    if out_luma.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support checked above; slice length relation verified.
        unsafe { bgra_to_luma_avx2(bgra, out_luma) };
        return;
    }
    bgra_to_luma_scalar(bgra, out_luma);
}

#[cfg(test)]
#[inline]
fn bgra_to_luma_scalar(bgra: &[u8], out_luma: &mut [u8]) {
    for (dst, px) in out_luma.iter_mut().zip(bgra.as_chunks::<4>().0) {
        *dst = rgb_to_luma(px[2], px[1], px[0]);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn bgra_to_luma_avx2(bgra: &[u8], out_luma: &mut [u8]) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_packus_epi16, _mm_storel_epi64, _mm256_add_epi32, _mm256_and_si256,
        _mm256_castsi256_si128, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_packus_epi16,
        _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_srli_epi16,
        _mm256_srli_epi32, _mm256_storeu_si256,
    };

    let n = out_luma.len();
    let mask_ff = _mm256_set1_epi16(0x00FF);
    // Even u16 lanes hold [B, R]; odd u16 lanes hold [G, A].
    let w_br = _mm256_set1_epi32((77 << 16) | 29);
    let w_ga = _mm256_set1_epi32(150);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    let mut i = 0usize;
    let src_ptr = bgra.as_ptr();
    let dst_ptr = out_luma.as_mut_ptr();

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees 128 readable BGRA bytes and 32
        // writable luma bytes.
        unsafe {
            let v0 = _mm256_loadu_si256(src_ptr.add(i * 4).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src_ptr.add((i + 8) * 4).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(src_ptr.add((i + 16) * 4).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(src_ptr.add((i + 24) * 4).cast::<__m256i>());

            let y0 = _mm256_srli_epi32::<8>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_and_si256(v0, mask_ff), w_br),
                _mm256_madd_epi16(_mm256_srli_epi16::<8>(v0), w_ga),
            ));
            let y1 = _mm256_srli_epi32::<8>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_and_si256(v1, mask_ff), w_br),
                _mm256_madd_epi16(_mm256_srli_epi16::<8>(v1), w_ga),
            ));
            let y2 = _mm256_srli_epi32::<8>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_and_si256(v2, mask_ff), w_br),
                _mm256_madd_epi16(_mm256_srli_epi16::<8>(v2), w_ga),
            ));
            let y3 = _mm256_srli_epi32::<8>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_and_si256(v3, mask_ff), w_br),
                _mm256_madd_epi16(_mm256_srli_epi16::<8>(v3), w_ga),
            ));

            let p01 = _mm256_packus_epi32(y0, y1);
            let p23 = _mm256_packus_epi32(y2, y3);
            let packed = _mm256_packus_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(packed, perm_idx);
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), ordered);
        }
        i += 32;
    }

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 32 readable BGRA bytes and 8 writable
        // luma bytes.
        unsafe {
            let v0 = _mm256_loadu_si256(src_ptr.add(i * 4).cast::<__m256i>());
            let y0 = _mm256_srli_epi32::<8>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_and_si256(v0, mask_ff), w_br),
                _mm256_madd_epi16(_mm256_srli_epi16::<8>(v0), w_ga),
            ));
            let p0 = _mm256_packus_epi32(y0, y0);
            let p0 = _mm256_permute4x64_epi64::<0xD8>(p0);
            let lo128 = _mm256_castsi256_si128(p0);
            let bytes = _mm_packus_epi16(lo128, lo128);
            _mm_storel_epi64(dst_ptr.add(i).cast::<__m128i>(), bytes);
        }
        i += 8;
    }

    if i < n {
        bgra_to_luma_scalar(&bgra[i * 4..], &mut out_luma[i..]);
    }
}

/// Compute deterministic `16x10` tile diff metadata between two luma planes.
#[allow(clippy::too_many_arguments)]
pub fn compute_tile_diff(
    curr_luma: &[u8],
    prev_luma: &[u8],
    dims: (u32, u32),
    prev_dims: (u32, u32),
    prev_observation_id: Option<u64>,
    force_keyframe: bool,
    delta_thresh: u8,
    min_changed_pixels: u16,
) -> ObservationDiffMeta {
    let cols = usize::from(DIFF_GRID_COLS);
    let rows = usize::from(DIFF_GRID_ROWS);
    let total_tiles = cols * rows;
    let expected = dims.0 as usize * dims.1 as usize;
    let same_layout = dims == prev_dims
        && dims.0 > 0
        && dims.1 > 0
        && curr_luma.len() == expected
        && prev_luma.len() == expected
        && prev_observation_id.is_some();

    if !same_layout {
        let mut mask = [0u64; 3];
        mask[0] = u64::MAX;
        mask[1] = u64::MAX;
        mask[2] = (1u64 << (total_tiles - 128)) - 1;
        return ObservationDiffMeta {
            prev_observation_id,
            is_keyframe: true,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: mask,
            changed_tiles: total_tiles as u16,
            change_ratio_bps: 10_000,
            changed_bbox: Some([0, 0, 1000, 1000]),
        };
    }

    let w = dims.0 as usize;
    let h = dims.1 as usize;
    let (mask, changed_tiles, min_col, max_col, min_row, max_row) = {
        #[cfg(target_arch = "x86_64")]
        {
            if w >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support was checked immediately above and
                // `curr_luma.len() == prev_luma.len() == w * h` with `w >= 32`.
                unsafe {
                    compute_tile_diff_rows_avx2(
                        curr_luma,
                        prev_luma,
                        w,
                        h,
                        delta_thresh,
                        min_changed_pixels,
                    )
                }
            } else {
                compute_tile_diff_rows_scalar(
                    curr_luma,
                    prev_luma,
                    w,
                    h,
                    delta_thresh,
                    min_changed_pixels,
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            compute_tile_diff_rows_scalar(
                curr_luma,
                prev_luma,
                w,
                h,
                delta_thresh,
                min_changed_pixels,
            )
        }
    };

    let changed_bbox = if changed_tiles > 0 {
        let x0 = ((min_col * 1000) / cols) as u16;
        let y0 = ((min_row * 1000) / rows) as u16;
        let x1 = (((max_col + 1) * 1000) / cols).min(1000) as u16;
        let y1 = (((max_row + 1) * 1000) / rows).min(1000) as u16;
        Some([x0, y0, x1, y1])
    } else {
        None
    };

    let change_ratio_bps = ((u32::from(changed_tiles) * 10_000) / total_tiles as u32) as u16;
    ObservationDiffMeta {
        prev_observation_id,
        is_keyframe: force_keyframe,
        grid_cols: DIFF_GRID_COLS,
        grid_rows: DIFF_GRID_ROWS,
        diff_mask: mask,
        changed_tiles,
        change_ratio_bps,
        changed_bbox,
    }
}

fn compute_tile_diff_rows_scalar(
    curr_luma: &[u8],
    prev_luma: &[u8],
    w: usize,
    h: usize,
    delta_thresh: u8,
    min_changed_pixels: u16,
) -> ([u64; 3], u16, usize, usize, usize, usize) {
    let cols = usize::from(DIFF_GRID_COLS);
    let rows = usize::from(DIFF_GRID_ROWS);
    let mut mask = [0u64; 3];
    let mut changed_tiles = 0u16;
    let mut min_col = cols;
    let mut max_col = 0usize;
    let mut min_row = rows;
    let mut max_row = 0usize;

    for ty in 0..rows {
        let y0 = ty * h / rows;
        let y1 = ((ty + 1) * h / rows).max(y0 + 1).min(h);
        for tx in 0..cols {
            let x0 = tx * w / cols;
            let x1 = ((tx + 1) * w / cols).max(x0 + 1).min(w);
            let mut changed_px = 0u16;
            'tile: for y in y0..y1 {
                let row_off = y * w;
                let c_row = &curr_luma[row_off + x0..row_off + x1];
                let p_row = &prev_luma[row_off + x0..row_off + x1];
                let mut row_changed = 0u16;
                for (&c, &p) in c_row.iter().zip(p_row) {
                    row_changed += u16::from(c.abs_diff(p) >= delta_thresh);
                }
                changed_px = changed_px.saturating_add(row_changed);
                if changed_px >= min_changed_pixels {
                    break 'tile;
                }
            }
            if changed_px >= min_changed_pixels {
                let bit = ty * cols + tx;
                mask[bit / 64] |= 1u64 << (bit % 64);
                changed_tiles += 1;
                min_col = min_col.min(tx);
                max_col = max_col.max(tx);
                min_row = min_row.min(ty);
                max_row = max_row.max(ty);
            }
        }
    }
    (mask, changed_tiles, min_col, max_col, min_row, max_row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_tile_diff_rows_avx2(
    curr_luma: &[u8],
    prev_luma: &[u8],
    w: usize,
    h: usize,
    delta_thresh: u8,
    min_changed_pixels: u16,
) -> ([u64; 3], u16, usize, usize, usize, usize) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_movemask_epi8,
        _mm_or_si128, _mm_set1_epi8, _mm_subs_epu8, _mm256_cmpeq_epi8, _mm256_loadu_si256,
        _mm256_max_epu8, _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_subs_epu8,
    };

    const COLS: usize = DIFF_GRID_COLS as usize;
    const ROWS: usize = DIFF_GRID_ROWS as usize;

    let mut mask = [0u64; 3];
    let mut changed_tiles = 0u16;
    let mut min_col = COLS;
    let mut max_col = 0usize;
    let mut min_row = ROWS;
    let mut max_row = 0usize;

    if min_changed_pixels == 0 {
        mask[0] = u64::MAX;
        mask[1] = u64::MAX;
        mask[2] = (1u64 << (COLS * ROWS - 128)) - 1;
        return (mask, (COLS * ROWS) as u16, 0, COLS - 1, 0, ROWS - 1);
    }

    // For `w >= 32`, `cols = 16`, every tile has width >= 2 and tiles strictly
    // partition `0..w` with `tile_x1[tx] == tile_x0[tx + 1]`.
    let mut tile_x0 = [0usize; COLS];
    let mut tile_x1 = [0usize; COLS];
    for tx in 0..COLS {
        tile_x0[tx] = tx * w / COLS;
        tile_x1[tx] = (tx + 1) * w / COLS;
    }

    let thresh256 = _mm256_set1_epi8(delta_thresh as i8);
    let thresh128 = _mm_set1_epi8(delta_thresh as i8);

    for ty in 0..ROWS {
        let y0 = ty * h / ROWS;
        let y1 = ((ty + 1) * h / ROWS).max(y0 + 1).min(h);
        let mut counts = [0u16; COLS];
        let mut row_dirty = 0u16;

        for y in y0..y1 {
            if row_dirty == u16::MAX {
                break;
            }
            let row_off = y * w;
            let c_ptr = curr_luma[row_off..row_off + w].as_ptr();
            let p_ptr = prev_luma[row_off..row_off + w].as_ptr();
            let mut x = 0usize;
            let mut tx = 0usize;

            while x + 32 <= w {
                while tx < COLS && tile_x1[tx] <= x {
                    tx += 1;
                }
                let mut t_end = tx;
                let mut chunk_mask = 0u16;
                while t_end < COLS && tile_x0[t_end] < x + 32 {
                    chunk_mask |= 1u16 << t_end;
                    t_end += 1;
                }
                if (row_dirty & chunk_mask) != chunk_mask {
                    // SAFETY: `x + 32 <= w` guarantees 32 readable bytes in both rows.
                    let bits = unsafe {
                        let cv = _mm256_loadu_si256(c_ptr.add(x).cast::<__m256i>());
                        let pv = _mm256_loadu_si256(p_ptr.add(x).cast::<__m256i>());
                        let diff = _mm256_or_si256(
                            _mm256_subs_epu8(cv, pv),
                            _mm256_subs_epu8(pv, cv),
                        );
                        let ge = _mm256_cmpeq_epi8(_mm256_max_epu8(diff, thresh256), diff);
                        _mm256_movemask_epi8(ge) as u32
                    };
                    if bits != 0 {
                        for t in tx..t_end {
                            if (row_dirty & (1u16 << t)) != 0 {
                                continue;
                            }
                            let lo = tile_x0[t].saturating_sub(x);
                            let hi = tile_x1[t].min(x + 32) - x;
                            let len = hi - lo;
                            let t_mask = if len == 32 {
                                u32::MAX
                            } else {
                                ((1u32 << len) - 1) << lo
                            };
                            let add = (bits & t_mask).count_ones() as u16;
                            counts[t] = counts[t].saturating_add(add);
                            if counts[t] >= min_changed_pixels {
                                row_dirty |= 1u16 << t;
                            }
                        }
                    }
                }
                x += 32;
            }

            if x + 16 <= w {
                while tx < COLS && tile_x1[tx] <= x {
                    tx += 1;
                }
                let mut t_end = tx;
                let mut chunk_mask = 0u16;
                while t_end < COLS && tile_x0[t_end] < x + 16 {
                    chunk_mask |= 1u16 << t_end;
                    t_end += 1;
                }
                if (row_dirty & chunk_mask) != chunk_mask {
                    // SAFETY: `x + 16 <= w` guarantees 16 readable bytes in both rows.
                    let bits = unsafe {
                        let cv = _mm_loadu_si128(c_ptr.add(x).cast::<__m128i>());
                        let pv = _mm_loadu_si128(p_ptr.add(x).cast::<__m128i>());
                        let diff = _mm_or_si128(_mm_subs_epu8(cv, pv), _mm_subs_epu8(pv, cv));
                        let ge = _mm_cmpeq_epi8(_mm_max_epu8(diff, thresh128), diff);
                        _mm_movemask_epi8(ge) as u32
                    };
                    if bits != 0 {
                        for t in tx..t_end {
                            if (row_dirty & (1u16 << t)) != 0 {
                                continue;
                            }
                            let lo = tile_x0[t].saturating_sub(x);
                            let hi = tile_x1[t].min(x + 16) - x;
                            let len = hi - lo;
                            let t_mask = ((1u32 << len) - 1) << lo;
                            let add = (bits & t_mask).count_ones() as u16;
                            counts[t] = counts[t].saturating_add(add);
                            if counts[t] >= min_changed_pixels {
                                row_dirty |= 1u16 << t;
                            }
                        }
                    }
                }
                x += 16;
            }

            if x < w {
                while tx < COLS && tile_x1[tx] <= x {
                    tx += 1;
                }
                let c_tail = &curr_luma[row_off..row_off + w];
                let p_tail = &prev_luma[row_off..row_off + w];
                for t in tx..COLS {
                    if (row_dirty & (1u16 << t)) != 0 {
                        continue;
                    }
                    let start = x.max(tile_x0[t]);
                    let end = tile_x1[t];
                    if start >= end {
                        continue;
                    }
                    let mut add = 0u16;
                    for (&c, &p) in c_tail[start..end].iter().zip(&p_tail[start..end]) {
                        add += u16::from(c.abs_diff(p) >= delta_thresh);
                    }
                    counts[t] = counts[t].saturating_add(add);
                    if counts[t] >= min_changed_pixels {
                        row_dirty |= 1u16 << t;
                    }
                }
            }
        }

        if row_dirty != 0 {
            let word = ty >> 2;
            let shift = (ty & 3) << 4;
            mask[word] |= u64::from(row_dirty) << shift;
            changed_tiles += row_dirty.count_ones() as u16;
            min_col = min_col.min(row_dirty.trailing_zeros() as usize);
            max_col = max_col.max(15 - row_dirty.leading_zeros() as usize);
            min_row = min_row.min(ty);
            max_row = max_row.max(ty);
        }
    }

    (mask, changed_tiles, min_col, max_col, min_row, max_row)
}

/// Encode a mailbox snapshot as JPEG, optionally resized to `target`.
/// The snapshot is borrowed; `Mapped` padding is stripped only if present.
pub fn encode_snapshot_jpeg(
    pixels: &FramePixels,
    target: Option<(u32, u32)>,
    quality: u8,
) -> Result<(u32, u32, Vec<u8>), String> {
    let mut scratch = SamplerScratch::default();
    encode_snapshot_jpeg_with_luma(pixels, target, quality, &mut scratch)
}

#[inline]
fn jpeg_capacity_hint(last_len: usize, pixel_count: usize) -> usize {
    if last_len > 0 {
        last_len.saturating_add((last_len / 16).max(1024)).max(4096)
    } else {
        (pixel_count / 4).clamp(4096, 65_536)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
const fn pack_i16_pair(lo: i16, hi: i16) -> i32 {
    (((hi as u16) as u32) << 16 | ((lo as u16) as u32)) as i32
}

/// Zero-copy `jpeg_encoder::ImageBuffer` adapter over a borrowed BGRA source
/// (dense or row-padded, unscaled or nearest-neighbor downscaled).
///
/// Fuses BGRA -> JPEG `(Y, Cb, Cr)` conversion with `curr_luma` plane
/// generation inside a single AVX2 `vpmaddwd` pass directly into
/// `jpeg-encoder`'s MCU strip buffers, eliminating the intermediate `scratch.bgra`
/// buffer and avoiding per-row CPU feature detection.
struct DirectBgraImageBuffer<'a> {
    raw: &'a [u8],
    pitch: usize,
    row_bytes: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    /// Precomputed byte offsets into each source row (`0 <= off && off + 4 <= row_bytes`)
    /// when scaling, or `None` when unscaled.
    x_offsets: Option<&'a [i32]>,
    luma_ptr: *mut u8,
    luma_len: usize,
    _luma: PhantomData<&'a mut [u8]>,
    #[cfg(target_arch = "x86_64")]
    has_avx2: bool,
    last_sy: Cell<usize>,
    last_row_start: Cell<usize>,
    written_luma_rows: Cell<usize>,
    last_luma_row: Cell<usize>,
}

impl<'a> DirectBgraImageBuffer<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        raw: &'a [u8],
        pitch: usize,
        row_bytes: usize,
        src_h: usize,
        out_w: usize,
        out_h: usize,
        x_offsets: Option<&'a [i32]>,
        curr_luma: &'a mut [u8],
    ) -> Self {
        assert!(src_h > 0 && out_w > 0 && out_h > 0);
        assert!(pitch >= row_bytes);
        assert!(raw.len() >= pitch.saturating_mul(src_h));
        assert!(curr_luma.len() >= out_w.saturating_mul(out_h));
        if let Some(offsets) = x_offsets {
            assert_eq!(offsets.len(), out_w);
            assert!(row_bytes >= 4 && row_bytes <= i32::MAX as usize);
            debug_assert!(
                offsets
                    .iter()
                    .all(|&off| off >= 0 && (off as usize) + 4 <= row_bytes)
            );
        } else {
            assert!(row_bytes >= out_w.saturating_mul(4));
        }

        let luma_len = curr_luma.len();
        let luma_ptr = curr_luma.as_mut_ptr();
        Self {
            raw,
            pitch,
            row_bytes,
            src_h,
            out_w,
            out_h,
            x_offsets,
            luma_ptr,
            luma_len,
            _luma: PhantomData,
            #[cfg(target_arch = "x86_64")]
            has_avx2: std::arch::is_x86_feature_detected!("avx2"),
            last_sy: Cell::new(usize::MAX),
            last_row_start: Cell::new(0),
            written_luma_rows: Cell::new(0),
            last_luma_row: Cell::new(0),
        }
    }
}

impl ImageBuffer for DirectBgraImageBuffer<'_> {
    fn get_jpeg_color_type(&self) -> JpegColorType {
        JpegColorType::Ycbcr
    }

    fn width(&self) -> u16 {
        self.out_w as u16
    }

    fn height(&self) -> u16 {
        self.out_h as u16
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let y_usize = usize::from(y);
        let sy = if self.x_offsets.is_some() {
            ((y_usize * self.src_h) / self.out_h).min(self.src_h - 1)
        } else {
            y_usize.min(self.src_h - 1)
        };
        let write_luma = y_usize < self.out_h && y_usize == self.written_luma_rows.get();

        // Repeated-row fast path (MCU bottom padding for `height % 16 != 0` or
        // vertical upscaling): copy the previously converted unpadded `out_w`
        // bytes directly inside L1D cache. Automatically bypassed on new MCU
        // strips where `jpeg-encoder` cleared `buffers[0..3]` (`y_len == 0`).
        let prev_start = self.last_row_start.get();
        let y_len = buffers[0].len();
        if sy == self.last_sy.get()
            && y_len > 0
            && y_len == buffers[1].len()
            && y_len == buffers[2].len()
            && y_len >= prev_start + self.out_w
        {
            let range = prev_start..prev_start + self.out_w;
            buffers[0].extend_from_within(range.clone());
            buffers[1].extend_from_within(range.clone());
            buffers[2].extend_from_within(range);
            self.last_row_start.set(y_len);
            if write_luma {
                let prev_row = self.last_luma_row.get();
                debug_assert!(prev_row < y_usize && (y_usize + 1) * self.out_w <= self.luma_len);
                // SAFETY: `prev_row < y_usize < out_h` and `luma_len >= out_w * out_h`,
                // so source and destination rows are strictly in-bounds and non-overlapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.luma_ptr.add(prev_row * self.out_w),
                        self.luma_ptr.add(y_usize * self.out_w),
                        self.out_w,
                    );
                }
                self.last_luma_row.set(y_usize);
                self.written_luma_rows.set(y_usize + 1);
            }
            return;
        }

        let src_start = sy * self.pitch;
        let src_row = &self.raw[src_start..src_start + self.row_bytes];

        let cur_y = buffers[0].len();
        let cur_cb = buffers[1].len();
        let cur_cr = buffers[2].len();
        buffers[0].reserve(self.out_w);
        buffers[1].reserve(self.out_w);
        buffers[2].reserve(self.out_w);

        // SAFETY: `reserve(self.out_w)` guarantees `out_w` writable bytes beyond
        // `len()` in each channel buffer; when `write_luma` is true,
        // `(y_usize + 1) * out_w <= luma_len` guarantees `out_w` writable bytes
        // in `curr_luma`.
        unsafe {
            let y_dst = buffers[0].as_mut_ptr().add(cur_y);
            let cb_dst = buffers[1].as_mut_ptr().add(cur_cb);
            let cr_dst = buffers[2].as_mut_ptr().add(cur_cr);
            let luma_dst = if write_luma {
                debug_assert!((y_usize + 1) * self.out_w <= self.luma_len);
                self.luma_ptr.add(y_usize * self.out_w)
            } else {
                std::ptr::null_mut()
            };

            let mut handled_avx2 = false;
            #[cfg(target_arch = "x86_64")]
            if self.has_avx2 && self.out_w >= 8 {
                handled_avx2 = true;
                match (self.x_offsets, write_luma) {
                    (Some(x_offsets), true) => fill_row_scaled_avx2::<true>(
                        src_row, x_offsets, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                    (Some(x_offsets), false) => fill_row_scaled_avx2::<false>(
                        src_row, x_offsets, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                    (None, true) => fill_row_unscaled_avx2::<true>(
                        src_row, self.out_w, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                    (None, false) => fill_row_unscaled_avx2::<false>(
                        src_row, self.out_w, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                }
            }

            if !handled_avx2 {
                match (self.x_offsets, write_luma) {
                    (Some(x_offsets), true) => fill_row_scaled_scalar::<true>(
                        src_row, x_offsets, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                    (Some(x_offsets), false) => fill_row_scaled_scalar::<false>(
                        src_row, x_offsets, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                    (None, true) => fill_row_unscaled_scalar::<true>(
                        src_row, self.out_w, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                    (None, false) => fill_row_unscaled_scalar::<false>(
                        src_row, self.out_w, y_dst, cb_dst, cr_dst, luma_dst,
                    ),
                }
            }

            buffers[0].set_len(cur_y + self.out_w);
            buffers[1].set_len(cur_cb + self.out_w);
            buffers[2].set_len(cur_cr + self.out_w);
        }

        if cur_y == cur_cb && cur_y == cur_cr {
            self.last_sy.set(sy);
            self.last_row_start.set(cur_y);
        } else {
            self.last_sy.set(usize::MAX);
        }
        if write_luma {
            self.last_luma_row.set(y_usize);
            self.written_luma_rows.set(y_usize + 1);
        }
    }
}

#[inline]
unsafe fn fill_row_unscaled_scalar<const WRITE_LUMA: bool>(
    src_row: &[u8],
    out_w: usize,
    y_dst: *mut u8,
    cb_dst: *mut u8,
    cr_dst: *mut u8,
    luma_dst: *mut u8,
) {
    let src_ptr = src_row.as_ptr();
    for x in 0..out_w {
        // SAFETY: Caller guarantees `src_row.len() >= out_w * 4` and all output
        // pointers (plus `luma_dst` when `WRITE_LUMA`) are valid for `out_w` bytes.
        unsafe {
            let px = src_ptr.add(x * 4);
            let b = *px;
            let g = *px.add(1);
            let r = *px.add(2);
            let (yy, cb, cr) = rgb_to_ycbcr(r, g, b);
            *y_dst.add(x) = yy;
            *cb_dst.add(x) = cb;
            *cr_dst.add(x) = cr;
            if WRITE_LUMA {
                *luma_dst.add(x) = rgb_to_luma(r, g, b);
            }
        }
    }
}

#[inline]
unsafe fn fill_row_scaled_scalar<const WRITE_LUMA: bool>(
    src_row: &[u8],
    x_offsets: &[i32],
    y_dst: *mut u8,
    cb_dst: *mut u8,
    cr_dst: *mut u8,
    luma_dst: *mut u8,
) {
    let src_ptr = src_row.as_ptr();
    for (x, &off) in x_offsets.iter().enumerate() {
        // SAFETY: Caller guarantees `0 <= off && (off as usize) + 4 <= src_row.len()`
        // and all output pointers (plus `luma_dst` when `WRITE_LUMA`) are valid
        // for `x_offsets.len()` bytes.
        unsafe {
            let px = src_ptr.add(off as usize);
            let b = *px;
            let g = *px.add(1);
            let r = *px.add(2);
            let (yy, cb, cr) = rgb_to_ycbcr(r, g, b);
            *y_dst.add(x) = yy;
            *cb_dst.add(x) = cb;
            *cr_dst.add(x) = cr;
            if WRITE_LUMA {
                *luma_dst.add(x) = rgb_to_luma(r, g, b);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_8_u32_as_u8_avx2(v: std::arch::x86_64::__m256i, dst: *mut u8) {
    use std::arch::x86_64::{
        __m128i, _mm_packus_epi16, _mm_storel_epi64, _mm256_castsi256_si128, _mm256_packus_epi32,
        _mm256_permute4x64_epi64,
    };
    let p16 = _mm256_packus_epi32(v, v);
    let p16 = _mm256_permute4x64_epi64::<0xD8>(p16);
    let lo128 = _mm256_castsi256_si128(p16);
    let bytes = _mm_packus_epi16(lo128, lo128);
    // SAFETY: Caller guarantees `dst` is valid for 8 writable bytes.
    unsafe {
        _mm_storel_epi64(dst.cast::<__m128i>(), bytes);
    }
}

/// Convert 8 packed BGRA8 pixels in `v` into exact `jpeg_encoder::rgb_to_ycbcr`
/// `(Y, Cb, Cr)` bytes and (when `WRITE_LUMA`) exact `rgb_to_luma` bytes using
/// `vpmaddwd` (zero `vpmulld` stalls) and store 8 contiguous bytes per plane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn convert_8_bgra_pixels_avx2<const WRITE_LUMA: bool>(
    v: std::arch::x86_64::__m256i,
    y_dst: *mut u8,
    cb_dst: *mut u8,
    cr_dst: *mut u8,
    luma_dst: *mut u8,
) {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_and_si256, _mm256_madd_epi16, _mm256_set1_epi16,
        _mm256_set1_epi32, _mm256_slli_epi32, _mm256_srli_epi16, _mm256_srli_epi32,
    };

    let mask_00ff_16 = _mm256_set1_epi16(0x00FF);
    let mask_ff_32 = _mm256_set1_epi32(0x0000_00FF);
    let round_y = _mm256_set1_epi32(0x7FFF);
    let round_c = _mm256_set1_epi32((128 << 16) + 0x7FFF);

    // Split 32-bit BGRA lanes into paired signed i16 lanes:
    // `br = [B, R]` and `ga = [G, A]` (all in 0..=255).
    let br = _mm256_and_si256(v, mask_00ff_16);
    let ga = _mm256_srli_epi16::<8>(v);
    let b_i32 = _mm256_and_si256(br, mask_ff_32);
    let r_i32 = _mm256_srli_epi32::<16>(br);
    let g_i32 = _mm256_and_si256(ga, mask_ff_32);

    // Y = (19595 * R + (32768 + 5702) * G + 7471 * B + 0x7FFF) >> 16
    let w_y_br = _mm256_set1_epi32(pack_i16_pair(7471, 19595));
    let w_y_g = _mm256_set1_epi32(pack_i16_pair(5702, 0));
    let y_sum = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(br, w_y_br), _mm256_madd_epi16(ga, w_y_g)),
        _mm256_add_epi32(_mm256_slli_epi32::<15>(g_i32), round_y),
    );
    let y_u8 = _mm256_srli_epi32::<16>(y_sum);

    // Cb = (-11059 * R - 21709 * G + 32768 * B + (128 << 16) + 0x7FFF) >> 16
    let w_cb_br = _mm256_set1_epi32(pack_i16_pair(0, -11059));
    let w_cb_g = _mm256_set1_epi32(pack_i16_pair(-21709, 0));
    let cb_sum = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(br, w_cb_br),
            _mm256_madd_epi16(ga, w_cb_g),
        ),
        _mm256_add_epi32(_mm256_slli_epi32::<15>(b_i32), round_c),
    );
    let cb_u8 = _mm256_srli_epi32::<16>(cb_sum);

    // Cr = (32768 * R - 27439 * G - 5329 * B + (128 << 16) + 0x7FFF) >> 16
    let w_cr_br = _mm256_set1_epi32(pack_i16_pair(-5329, 0));
    let w_cr_g = _mm256_set1_epi32(pack_i16_pair(-27439, 0));
    let cr_sum = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_madd_epi16(br, w_cr_br),
            _mm256_madd_epi16(ga, w_cr_g),
        ),
        _mm256_add_epi32(_mm256_slli_epi32::<15>(r_i32), round_c),
    );
    let cr_u8 = _mm256_srli_epi32::<16>(cr_sum);

    // SAFETY: Caller guarantees destination pointers are valid for 8 writable bytes.
    unsafe {
        store_8_u32_as_u8_avx2(y_u8, y_dst);
        store_8_u32_as_u8_avx2(cb_u8, cb_dst);
        store_8_u32_as_u8_avx2(cr_u8, cr_dst);
        if WRITE_LUMA {
            let w_luma_br = _mm256_set1_epi32(pack_i16_pair(29, 77));
            let w_luma_g = _mm256_set1_epi32(pack_i16_pair(150, 0));
            let luma_u8 = _mm256_srli_epi32::<8>(_mm256_add_epi32(
                _mm256_madd_epi16(br, w_luma_br),
                _mm256_madd_epi16(ga, w_luma_g),
            ));
            store_8_u32_as_u8_avx2(luma_u8, luma_dst);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_row_unscaled_avx2<const WRITE_LUMA: bool>(
    src_row: &[u8],
    out_w: usize,
    y_dst: *mut u8,
    cb_dst: *mut u8,
    cr_dst: *mut u8,
    luma_dst: *mut u8,
) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256};

    let src_ptr = src_row.as_ptr();
    let mut x = 0usize;
    while x + 8 <= out_w {
        // SAFETY: `x + 8 <= out_w` and `src_row.len() >= out_w * 4` guarantee 32
        // readable BGRA bytes; destination pointers are valid for 8 writable bytes.
        unsafe {
            let v = _mm256_loadu_si256(src_ptr.add(x * 4).cast::<__m256i>());
            convert_8_bgra_pixels_avx2::<WRITE_LUMA>(
                v,
                y_dst.add(x),
                cb_dst.add(x),
                cr_dst.add(x),
                if WRITE_LUMA {
                    luma_dst.add(x)
                } else {
                    std::ptr::null_mut()
                },
            );
        }
        x += 8;
    }
    if x < out_w {
        // SAFETY: Remaining `out_w - x` pixels stay inside `src_row` and output buffers.
        unsafe {
            fill_row_unscaled_scalar::<WRITE_LUMA>(
                &src_row[x * 4..],
                out_w - x,
                y_dst.add(x),
                cb_dst.add(x),
                cr_dst.add(x),
                if WRITE_LUMA {
                    luma_dst.add(x)
                } else {
                    std::ptr::null_mut()
                },
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_row_scaled_avx2<const WRITE_LUMA: bool>(
    src_row: &[u8],
    x_offsets: &[i32],
    y_dst: *mut u8,
    cb_dst: *mut u8,
    cr_dst: *mut u8,
    luma_dst: *mut u8,
) {
    use std::arch::x86_64::{__m256i, _mm256_i32gather_epi32, _mm256_loadu_si256};

    let out_w = x_offsets.len();
    let src_ptr = src_row.as_ptr().cast::<i32>();
    let off_ptr = x_offsets.as_ptr();
    let mut x = 0usize;
    while x + 8 <= out_w {
        // SAFETY: `x + 8 <= out_w == x_offsets.len()` guarantees 8 readable `i32`
        // byte offsets each satisfying `0 <= off && off + 4 <= src_row.len()`,
        // so `vpgatherdd` with scale=1 stays strictly inside `src_row`.
        unsafe {
            let idx = _mm256_loadu_si256(off_ptr.add(x).cast::<__m256i>());
            let v = _mm256_i32gather_epi32::<1>(src_ptr, idx);
            convert_8_bgra_pixels_avx2::<WRITE_LUMA>(
                v,
                y_dst.add(x),
                cb_dst.add(x),
                cr_dst.add(x),
                if WRITE_LUMA {
                    luma_dst.add(x)
                } else {
                    std::ptr::null_mut()
                },
            );
        }
        x += 8;
    }
    if x < out_w {
        // SAFETY: Remaining `out_w - x` offsets and destination slices are in bounds.
        unsafe {
            fill_row_scaled_scalar::<WRITE_LUMA>(
                src_row,
                &x_offsets[x..],
                y_dst.add(x),
                cb_dst.add(x),
                cr_dst.add(x),
                if WRITE_LUMA {
                    luma_dst.add(x)
                } else {
                    std::ptr::null_mut()
                },
            );
        }
    }
}

fn encode_snapshot_jpeg_with_luma(
    pixels: &FramePixels,
    target: Option<(u32, u32)>,
    quality: u8,
    scratch: &mut SamplerScratch,
) -> Result<(u32, u32, Vec<u8>), String> {
    let (src_w, src_h) = pixels.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err("empty frame".into());
    }
    let row_bytes = src_w as usize * 4;
    if row_bytes > i32::MAX as usize {
        return Err("frame width exceeds supported stride".into());
    }
    let raw: &[u8] = match pixels {
        FramePixels::Bgra(frame) => frame.bgra.as_slice(),
        FramePixels::Mapped(frame) => frame.raw_bytes(),
    };
    let pitch = match pixels {
        FramePixels::Bgra(_) => row_bytes,
        FramePixels::Mapped(frame) => frame.row_pitch,
    };
    if pitch < row_bytes || raw.len() < pitch.saturating_mul(src_h as usize) {
        return Err("frame buffer shorter than dimensions".into());
    }
    let (out_w, out_h) = target.unwrap_or((src_w, src_h));
    if out_w == 0 || out_h == 0 {
        return Err("empty target".into());
    }
    if u16::try_from(out_w).is_err() || u16::try_from(out_h).is_err() {
        return Err("target dimensions exceed JPEG limit".into());
    }
    let out_w_usize = out_w as usize;
    let out_h_usize = out_h as usize;
    let pixel_count = out_w_usize * out_h_usize;

    if scratch.curr_luma.len() != pixel_count {
        scratch.curr_luma.resize(pixel_count, 0);
    }

    let is_scaled = (out_w, out_h) != (src_w, src_h);
    if is_scaled && scratch.x_offsets_dims != (src_w, out_w) {
        let src_w_usize = src_w as usize;
        scratch.x_offsets.clear();
        scratch.x_offsets.reserve(out_w_usize);
        for x in 0..out_w_usize {
            let sx = ((x * src_w_usize) / out_w_usize).min(src_w_usize - 1);
            scratch.x_offsets.push((sx * 4) as i32);
        }
        scratch.x_offsets_dims = (src_w, out_w);
    }

    let x_offsets = if is_scaled {
        Some(scratch.x_offsets.as_slice())
    } else {
        None
    };
    let image = DirectBgraImageBuffer::new(
        raw,
        pitch,
        row_bytes,
        src_h as usize,
        out_w_usize,
        out_h_usize,
        x_offsets,
        scratch.curr_luma.as_mut_slice(),
    );

    let mut output = Vec::with_capacity(jpeg_capacity_hint(scratch.last_jpeg_len, pixel_count));
    Encoder::new(&mut output, quality)
        .encode_image(image)
        .map_err(|error| format!("jpeg encode failed: {error}"))?;
    scratch.last_jpeg_len = output.len();
    Ok((out_w, out_h, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Frame;
    use jpeg_encoder::ColorType;

    fn frame(width: u32, height: u32, color: [u8; 4]) -> Frame {
        Frame {
            width,
            height,
            bgra: color.repeat(width as usize * height as usize),
        }
    }

    #[test]
    fn sampler_respects_pacing_and_staleness() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: None,
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let sequence = mailbox
            .publish(frame(32, 32, [10, 20, 30, 255]), t0)
            .unwrap();
        // Force the sampler clock into the past so t0 is eligible.
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler.try_sample(t0).unwrap();
        assert_eq!(observation.observation_id, sequence);
        assert_eq!((observation.width, observation.height), (32, 32));
        assert!(observation.jpeg.starts_with(&[0xFF, 0xD8]));
        // Pacing gate blocks an immediate second sample.
        assert!(sampler.try_sample(t0).is_none());
        // A frame older than max_frame_age is dropped.
        let stale_time = t0 + Duration::from_secs(2);
        assert!(sampler.try_sample(stale_time).is_none());
        assert_eq!(sampler.snapshot().stale_drops, 1);
    }

    #[test]
    fn sampler_downscales_target_and_reports_statistics() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: Some((16, 16)),
                ..Default::default()
            },
        );
        mailbox
            .publish(frame(32, 32, [200, 10, 10, 255]), Instant::now())
            .unwrap();
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler.try_sample(Instant::now()).unwrap();
        assert_eq!((observation.width, observation.height), (16, 16));
        assert!(observation.jpeg.len() < 16 * 16 * 3);
        assert_eq!(sampler.snapshot().sampled, 1);
        assert!(sampler.snapshot().mean_encode_ns > 0);
    }

    #[test]
    fn default_sampler_accepts_1080p_frames() {
        let mailbox = Arc::new(LatestFrameMailbox::new(3840 * 2160));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                ..Default::default()
            },
        );
        mailbox
            .publish(frame(1920, 1080, [80, 160, 240, 255]), Instant::now())
            .unwrap();
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler
            .try_sample(Instant::now())
            .expect("1080p observation");
        assert_eq!((observation.width, observation.height), (320, 200));
        assert!(observation.jpeg.starts_with(&[0xFF, 0xD8]));
        assert_eq!(sampler.snapshot().encode_errors, 0);
    }

    fn stereo_tone(frames: usize, amplitude: i16) -> Vec<i16> {
        let mut samples = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let phase = 2.0 * std::f32::consts::PI * 440.0 * index as f32 / 48_000.0;
            let value = (amplitude as f32 * phase.sin()) as i16;
            samples.push(value);
            samples.push(value);
        }
        samples
    }

    #[test]
    fn audio_tap_builds_16khz_mono_wav_and_filters_silence() {
        let tap = AudioObservationTap::new(100);
        assert!(tap.snapshot_wav().is_none());
        // 100 ms of 48 kHz stereo tone -> 100 ms (1600 samples) at 16 kHz mono.
        for _ in 0..10 {
            tap.push_stereo(&stereo_tone(480, 12_000));
        }
        let wav = tap.snapshot_wav().expect("active audio window");
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1, "mono");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            AUDIO_MODEL_SAMPLE_RATE
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16, "PCM16");
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, 1600 * 2);
        assert_eq!(wav.len(), 44 + data_len);
        // A full silent window must be filtered by the energy VAD.
        for _ in 0..50 {
            tap.push_stereo(&vec![0i16; 480 * 2]);
        }
        assert!(tap.snapshot_wav().is_none());
    }

    #[test]
    fn audio_tap_with_window_ms_clamps_and_trims() {
        let default_tap = AudioObservationTap::default();
        assert_eq!(default_tap.window_ms(), AUDIO_DEFAULT_WINDOW_MS);
        assert_eq!(default_tap.window_ms(), 500);

        let min_tap = AudioObservationTap::default().with_window_ms(50);
        assert_eq!(min_tap.window_ms(), AUDIO_MIN_WINDOW_MS);
        let max_tap = AudioObservationTap::default().with_window_ms(2000);
        assert_eq!(max_tap.window_ms(), AUDIO_MAX_WINDOW_MS);

        // Push 500 ms of active audio, then shrink to 200 ms.
        let tap = AudioObservationTap::default();
        for _ in 0..50 {
            tap.push_stereo(&stereo_tone(480, 12_000));
        }
        let full_wav = tap.snapshot_wav().expect("500 ms wav");
        let full_data_len =
            u32::from_le_bytes([full_wav[40], full_wav[41], full_wav[42], full_wav[43]]) as usize;
        assert_eq!(full_data_len, 8000 * 2);

        let trimmed = tap.with_window_ms(200);
        assert_eq!(trimmed.window_ms(), 200);
        let wav = trimmed.snapshot_wav().expect("200 ms wav");
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, 3200 * 2);
        assert_eq!(wav.len(), 44 + data_len);
    }

    #[test]
    fn audio_tap_keeps_decimation_phase_and_bounds_window() {
        let tap = AudioObservationTap::new(20); // 320 samples at 16 kHz
        // Constant stereo sample = 2000 -> box average stays 2000.
        for _ in 0..3 {
            tap.push_stereo(&[2000i16; 960 * 2]);
        }
        let wav = tap.snapshot_wav().unwrap();
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, 320 * 2, "window trimmed to 20 ms");
        let samples: Vec<i16> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect();
        assert!(samples.iter().all(|&sample| sample == 2000));
    }

    #[test]
    fn sampler_attaches_audio_when_tap_is_active() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let tap = Arc::new(AudioObservationTap::new(100));
        tap.push_stereo(&stereo_tone(4800, 10_000));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: Some((16, 16)),
                ..Default::default()
            },
        )
        .with_audio(Arc::clone(&tap));
        mailbox
            .publish(frame(32, 32, [1, 2, 3, 255]), Instant::now())
            .unwrap();
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler.try_sample(Instant::now()).unwrap();
        let wav = observation.audio_wav.expect("audio attached");
        assert!(wav.starts_with(b"RIFF"));
    }

    /// `target: None` takes the direct `ColorType::Bgra` path; it must emit the
    /// same dimensions and a valid JPEG rather than panicking on colour order.
    #[test]
    fn unscaled_observation_encodes_directly_from_bgra() {
        let mut bgra = vec![0u8; 64 * 48 * 4];
        for (index, pixel) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let x = index % 64;
            let y = index / 64;
            pixel.copy_from_slice(&[(x * 4) as u8, (y * 5) as u8, 0x40, 0xFF]);
        }
        let frame = Frame {
            width: 64,
            height: 48,
            bgra: bgra.clone(),
        };
        let (width, height, jpeg) =
            encode_snapshot_jpeg(&FramePixels::Bgra(Arc::new(frame)), None, 90)
                .expect("unscaled encode");
        assert_eq!((width, height), (64, 48));
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
        // The scoped-off RGBYUV path reorders channels; the direct path must not
        // copy, so the returned payload has to fit the original colour density.
        assert!(jpeg.len() < bgra.len());
        // Downscaling still takes the resampling path and stays valid.
        let scaled = encode_snapshot_jpeg(
            &FramePixels::Bgra(Arc::new(Frame {
                width: 64,
                height: 48,
                bgra,
            })),
            Some((16, 16)),
            90,
        )
        .expect("scaled encode");
        assert_eq!((scaled.0, scaled.1), (16, 16));
        assert!(scaled.2.starts_with(&[0xFF, 0xD8]));
    }

    /// Benchmark probe: `cargo test --release --all-features --lib
    /// probe_observation_encode -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn probe_observation_encode() {
        // 1366-wide frames are the padded-mapping case (dense row 5,464 B vs
        // DWM pitch 5,504 B); 1920/3840 are already 256-aligned.
        for (width, height) in [(1366u32, 768u32), (1920, 1080), (3840, 2160)] {
            let mut bgra = vec![0u8; width as usize * height as usize * 4];
            for (index, px) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = index % width as usize;
                let y = index / width as usize;
                let (r, g, b) = if (x / 240) % 3 == 1 && (y / 180).is_multiple_of(2) {
                    ((x % 256) as u8, 140, (y % 256) as u8)
                } else if (y / 12).is_multiple_of(4) && (y % 12) < 7 && ((x / 3 + y / 5) % 7) < 4 {
                    (24, 28, 36)
                } else {
                    (244, 246, 250)
                };
                px[0] = b;
                px[1] = g;
                px[2] = r;
                px[3] = 0xFF;
            }
            let pixels = FramePixels::Bgra(Arc::new(Frame {
                width,
                height,
                bgra: bgra.clone(),
            }));
            let config = SamplerConfig::default();
            // Padded mapping shape: DWM row pitch is 256-byte aligned, so a
            // 1366-wide frame arrives at pitch 5504 vs 5464 dense bytes.
            let padded_pitch = (width as usize * 4).div_ceil(256) * 256;
            if padded_pitch != width as usize * 4 {
                let padded_len = padded_pitch * height as usize;
                let mut padded = vec![0u8; padded_len];
                for (destination, source) in padded
                    .chunks_exact_mut(padded_pitch)
                    .zip(bgra.chunks_exact(width as usize * 4))
                {
                    destination[..source.len()].copy_from_slice(source);
                }
                let leaked: &'static mut [u8] = Box::leak(padded.into_boxed_slice());
                let lease = Arc::new(crate::media::MappedLease::new());
                lease.set_mapping(leaked.as_mut_ptr(), leaked.len());
                let mapping = crate::media::MappedFrame::new(
                    Arc::clone(&lease),
                    width,
                    height,
                    padded_pitch,
                    padded_len,
                );
                let pixels = FramePixels::Mapped(mapping);
                let mut samples = Vec::new();
                for _ in 0..12 {
                    let started = Instant::now();
                    let (_, _, jpeg) =
                        encode_snapshot_jpeg(&pixels, config.target, config.quality).unwrap();
                    samples.push((started.elapsed().as_secs_f64() * 1_000.0, jpeg.len()));
                }
                samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                println!(
                    "{width}x{height} padded pitch {padded_pitch} -> 320x200: p50 {:.3} ms, jpeg {} B",
                    samples[samples.len() / 2].0,
                    samples[samples.len() / 2].1
                );
                // Legacy shape: densify every padded row into a dense frame
                // first (the allocation this change removed).
                let row_bytes = width as usize * 4;
                let mut densify = Vec::new();
                for _ in 0..12 {
                    let started = Instant::now();
                    let mut dense = vec![0u8; row_bytes * height as usize];
                    for (destination, source) in dense
                        .chunks_exact_mut(row_bytes)
                        .zip(leaked.chunks_exact(padded_pitch))
                    {
                        destination.copy_from_slice(&source[..row_bytes]);
                    }
                    std::hint::black_box(&dense);
                    densify.push(started.elapsed().as_secs_f64() * 1_000.0);
                }
                densify.sort_by(f64::total_cmp);
                println!(
                    "{width}x{height} legacy padded densify: p50 {:.3} ms",
                    densify[densify.len() / 2]
                );
                lease.clear_mapping();
            }
            // WAV window cost: 500 ms @ 16 kHz mono PCM16 = 8,000 samples.
            let tap = AudioObservationTap::new(500);
            for _ in 0..40 {
                tap.push_stereo(&[1200i16; 960 * 2]);
            }
            let mut wav_samples = Vec::new();
            for _ in 0..20 {
                let started = Instant::now();
                let wav = tap.snapshot_wav().expect("active window");
                wav_samples.push((started.elapsed().as_secs_f64() * 1_000_000.0, wav.len()));
            }
            wav_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "wav 500ms window: p50 {:.1} us, {} B",
                wav_samples[wav_samples.len() / 2].0,
                wav_samples[wav_samples.len() / 2].1
            );
            // Legacy per-sample tail: 8,000 two-byte extends per window.
            let samples: Vec<i16> = (0..8_000).map(|index| (index % 1000) as i16).collect();
            let data_len = samples.len() * 2;
            let mut legacy_wav = Vec::new();
            for _ in 0..20 {
                let started = Instant::now();
                let mut wav = Vec::with_capacity(44 + data_len);
                wav.extend_from_slice(&[0u8; 44]);
                for &sample in &samples {
                    wav.extend_from_slice(&sample.to_le_bytes());
                }
                legacy_wav.push((started.elapsed().as_secs_f64() * 1_000_000.0, wav.len()));
            }
            legacy_wav.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "wav 500ms legacy per-sample: p50 {:.1} us, {} B",
                legacy_wav[legacy_wav.len() / 2].0,
                legacy_wav[legacy_wav.len() / 2].1
            );
            // Both call shapes: the default sampler downscales to 320x200, and a
            // target-free config takes the direct BGRA path.
            // Legacy unscaled shape: full BGRA->RGB reorder, then `ColorType::Rgb`.
            // Kept in the probe as the before/after baseline of the direct path.
            let FramePixels::Bgra(frame) = &pixels else {
                unreachable!()
            };
            let mut rgb_legacy = vec![0u8; width as usize * height as usize * 3];
            for (dst, src) in rgb_legacy
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(frame.bgra.as_chunks::<4>().0)
            {
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
            }
            let mut legacy = Vec::new();
            for _ in 0..12 {
                let started = Instant::now();
                let mut output = Vec::with_capacity(64 + width as usize * height as usize);
                Encoder::new(&mut output, config.quality)
                    .encode(&rgb_legacy, width as u16, height as u16, ColorType::Rgb)
                    .unwrap();
                legacy.push((started.elapsed().as_secs_f64() * 1000.0, output.len()));
            }
            legacy.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "{width}x{height} -> unscaled legacy RGB path: p50 {:.3} ms, jpeg {} B",
                legacy[legacy.len() / 2].0,
                legacy[legacy.len() / 2].1
            );
            for target in [config.target, None] {
                let mut samples = Vec::new();
                for _ in 0..12 {
                    let started = Instant::now();
                    let (out_w, out_h, jpeg) =
                        encode_snapshot_jpeg(&pixels, target, config.quality).unwrap();
                    samples.push((
                        (started.elapsed().as_secs_f64() * 1000.0),
                        out_w,
                        out_h,
                        jpeg.len(),
                    ));
                }
                samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                let p50 = samples[samples.len() / 2];
                let p95 = samples[samples.len() * 19 / 20];
                println!(
                    "{width}x{height} -> {}x{} quality {}: p50 {:.3} ms, p95 {:.3} ms, jpeg {} B",
                    p50.1, p50.2, config.quality, p50.0, p95.0, p50.3
                );
            }
        }
    }

    #[test]
    fn sampler_emits_tile_diff_metadata_for_static_and_changed_frames() {
        let mailbox = Arc::new(LatestFrameMailbox::new(320 * 200));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(20),
                target: Some((320, 200)),
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let base = frame(320, 200, [40, 40, 40, 255]);
        mailbox.publish(base.clone(), t0).unwrap();
        sampler.backdate(Duration::from_millis(50));
        let first = sampler.try_sample(t0).expect("first sample");
        let first_diff = first.diff.expect("first diff");
        assert!(first_diff.is_keyframe);
        assert_eq!(first_diff.prev_observation_id, None);
        assert_eq!(first_diff.changed_tiles, 160);
        assert_eq!(first_diff.change_ratio_bps, 10_000);
        assert_eq!(first_diff.changed_bbox, Some([0, 0, 1000, 1000]));

        // Identical frame within heartbeat produces zero dirty tiles.
        let t1 = t0 + Duration::from_millis(40);
        mailbox.publish(base.clone(), t1).unwrap();
        let second = sampler.try_sample(t1).expect("second sample");
        let second_diff = second.diff.expect("second diff");
        assert!(!second_diff.is_keyframe);
        assert_eq!(second_diff.prev_observation_id, Some(first.observation_id));
        assert_eq!(second_diff.changed_tiles, 0);
        assert_eq!(second_diff.diff_mask, [0, 0, 0]);
        assert_eq!(second_diff.changed_bbox, None);
        assert_eq!(second_diff.diff_mask_hex().len(), 48);

        // Paint one 20x20 tile at grid (col=3, row=2) -> x in 60..80, y in 40..60.
        let mut mutated = base;
        for y in 40..60 {
            for x in 60..80 {
                let offset = (y * 320 + x) * 4;
                mutated.bgra[offset..offset + 4].copy_from_slice(&[240, 240, 240, 255]);
            }
        }
        let t2 = t1 + Duration::from_millis(40);
        mailbox.publish(mutated, t2).unwrap();
        let third = sampler.try_sample(t2).expect("third sample");
        let third_diff = third.diff.expect("third diff");
        assert!(!third_diff.is_keyframe);
        assert_eq!(third_diff.changed_tiles, 1);
        let expected_bit = 2 * 16 + 3;
        assert_eq!(third_diff.diff_mask[0], 1u64 << expected_bit);
        assert_eq!(third_diff.diff_mask[1], 0);
        assert_eq!(third_diff.diff_mask[2], 0);
        assert_eq!(third_diff.changed_bbox, Some([187, 200, 250, 300]));
    }

    #[test]
    fn ring1_hd_sampler_config_targets_1024x576() {
        let cfg = SamplerConfig::ring1_hd();
        assert_eq!(cfg.target, Some((1024, 576)));
        assert_eq!(SamplerConfig::default().target, Some((320, 200)));
    }

    #[test]
    fn bgra_to_luma_avx2_matches_scalar_bit_for_bit_across_sizes() {
        for pixels in [0usize, 1, 7, 8, 15, 16, 31, 32, 33, 73, 101, 320, 641, 1366, 1919] {
            let mut bgra = vec![0u8; pixels * 4];
            for (i, px) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                px[0] = ((i * 73 + 11) % 256) as u8;
                px[1] = ((i * 151 + 29) % 256) as u8;
                px[2] = ((i * 211 + 53) % 256) as u8;
                px[3] = ((i * 17) % 256) as u8;
            }
            let mut expected = vec![0u8; pixels];
            bgra_to_luma_scalar(&bgra, &mut expected);
            let mut actual = vec![0u8; pixels];
            bgra_to_luma_slice(&bgra, &mut actual);
            assert_eq!(actual, expected, "luma mismatch at {pixels} pixels");
        }
        // Extreme corners (0, 255) across all channels including alpha=0/255.
        let mut corners = Vec::new();
        for &b in &[0u8, 1, 127, 128, 254, 255] {
            for &g in &[0u8, 1, 127, 128, 254, 255] {
                for &r in &[0u8, 1, 127, 128, 254, 255] {
                    corners.extend_from_slice(&[b, g, r, 0xAB]);
                }
            }
        }
        let n = corners.len() / 4;
        let mut expected = vec![0u8; n];
        let mut actual = vec![0u8; n];
        bgra_to_luma_scalar(&corners, &mut expected);
        bgra_to_luma_slice(&corners, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn compute_tile_diff_avx2_matches_scalar_across_sizes_and_threshold_edges() {
        let sizes = [
            (16u32, 16u32),
            (31, 20),
            (32, 20),
            (101, 73),
            (320, 200),
            (641, 541),
            (1024, 576),
            (1366, 768),
            (1919, 1079),
        ];
        for (w, h) in sizes {
            let n = w as usize * h as usize;
            let prev: Vec<u8> = (0..n).map(|i| ((i * 37) % 256) as u8).collect();
            let mut curr = prev.clone();
            // Inject threshold-edge diffs at exact `thresh - 1`, `thresh`, `thresh + 1`, `255`.
            for (k, thresh) in [0u8, 1, 16, 128, 255].into_iter().enumerate() {
                curr.copy_from_slice(&prev);
                let base_y = (h as usize / 3).min(h as usize - 1);
                let base_x = (w as usize / 4).min(w as usize - 1);
                for dy in 0..4usize {
                    let y = (base_y + dy).min(h as usize - 1);
                    for dx in 0..8usize {
                        let x = (base_x + dx).min(w as usize - 1);
                        let idx = y * w as usize + x;
                        let p = prev[idx];
                        let delta = match (dx + k) % 4 {
                            0 => thresh.saturating_sub(1),
                            1 => thresh,
                            2 => thresh.saturating_add(1),
                            _ => 255,
                        };
                        curr[idx] = if p >= delta {
                            p - delta
                        } else {
                            p.saturating_add(delta)
                        };
                    }
                }
                for min_px in [0u16, 1, 4, 12] {
                    let scalar_res = compute_tile_diff_rows_scalar(
                        &curr,
                        &prev,
                        w as usize,
                        h as usize,
                        thresh,
                        min_px,
                    );
                    let actual = compute_tile_diff(
                        &curr,
                        &prev,
                        (w, h),
                        (w, h),
                        Some(1),
                        false,
                        thresh,
                        min_px,
                    );
                    assert_eq!(
                        actual.diff_mask, scalar_res.0,
                        "mask mismatch at {w}x{h} thresh={thresh} min_px={min_px}"
                    );
                    assert_eq!(
                        actual.changed_tiles, scalar_res.1,
                        "changed_tiles mismatch at {w}x{h} thresh={thresh} min_px={min_px}"
                    );
                }
            }
        }
    }

    #[test]
    fn peak_abs_i16_avx2_handles_i16_min_and_max_in_simd_and_tail() {
        // Test i16::MIN (-32768) and i16::MAX (32767) at every lane position
        // across SIMD body (0..32) and scalar tail (32..39).
        for len in [1usize, 15, 16, 17, 31, 32, 39] {
            for pos in 0..len {
                for &val in &[i16::MIN, i16::MAX, -32767, -1, 0, 1, 300] {
                    let mut buf = vec![0i16; len];
                    buf[pos] = val;
                    assert_eq!(
                        peak_abs_i16(&buf),
                        peak_abs_i16_scalar(&buf),
                        "peak mismatch len={len} pos={pos} val={val}"
                    );
                    if val == i16::MIN {
                        assert_eq!(peak_abs_i16(&buf), i16::MAX);
                    }
                }
            }
        }
    }

    #[test]
    fn format_diff_mask_hex_matches_std_format() {
        let mask = [
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0x0000_0000_ffff_ffff,
        ];
        assert_eq!(
            format_diff_mask_hex(mask),
            format!("{:016x}{:016x}{:016x}", mask[0], mask[1], mask[2])
        );
    }

    #[test]
    fn padded_mapped_frames_encode_identically_to_dense_across_odd_widths() {
        for (width, height, target) in [
            (101u32, 73u32, None),
            (641, 541, Some((320, 200))),
            (641, 541, None),
            (1366, 768, Some((320, 200))),
        ] {
            let row_bytes = width as usize * 4;
            let pitch = row_bytes.div_ceil(256) * 256;
            assert!(pitch > row_bytes);
            let mut dense = vec![0u8; row_bytes * height as usize];
            for (i, px) in dense.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                px[0] = ((i * 19 + 3) % 256) as u8;
                px[1] = ((i * 37 + 17) % 256) as u8;
                px[2] = ((i * 53 + 29) % 256) as u8;
                px[3] = 0xFF;
            }
            let mut padded = vec![0xEEu8; pitch * height as usize];
            for (dst, src) in padded
                .chunks_exact_mut(pitch)
                .zip(dense.chunks_exact(row_bytes))
            {
                dst[..row_bytes].copy_from_slice(src);
            }
            let lease = Arc::new(crate::media::MappedLease::new());
            lease.set_mapping(padded.as_mut_ptr(), padded.len());
            let mapped = crate::media::MappedFrame::new(
                Arc::clone(&lease),
                width,
                height,
                pitch,
                padded.len(),
            );
            let mut s_dense = SamplerScratch::default();
            let mut s_padded = SamplerScratch::default();
            let dense_px = FramePixels::Bgra(Arc::new(Frame {
                width,
                height,
                bgra: dense,
            }));
            let padded_px = FramePixels::Mapped(mapped);
            let (dw, dh, d_jpg) =
                encode_snapshot_jpeg_with_luma(&dense_px, target, 80, &mut s_dense).unwrap();
            let (pw, ph, p_jpg) =
                encode_snapshot_jpeg_with_luma(&padded_px, target, 80, &mut s_padded).unwrap();
            lease.clear_mapping();
            drop(padded);
            assert_eq!((dw, dh), (pw, ph));
            assert_eq!(s_dense.curr_luma, s_padded.curr_luma);
            assert_eq!(d_jpg, p_jpg, "JPEG mismatch for padded {width}x{height} -> {target:?}");
        }
    }

    #[test]
    fn direct_bgra_image_buffer_matches_reference_jpeg_and_luma_bit_for_bit() {
        fn reference_scaled_bgra(
            dense: &[u8],
            src_w: usize,
            src_h: usize,
            out_w: usize,
            out_h: usize,
        ) -> Vec<u8> {
            let mut out = vec![0u8; out_w * out_h * 4];
            for y in 0..out_h {
                let sy = ((y * src_h) / out_h).min(src_h - 1);
                for x in 0..out_w {
                    let sx = ((x * src_w) / out_w).min(src_w - 1);
                    let s = (sy * src_w + sx) * 4;
                    let d = (y * out_w + x) * 4;
                    out[d..d + 4].copy_from_slice(&dense[s..s + 4]);
                }
            }
            out
        }

        // Cover every required Round 2 dimension (including odd, unaligned, MCU-padded,
        // small, and upscaled/downscaled cases) plus dense & 256B-padded rows.
        let cases: &[(u32, u32, &[Option<(u32, u32)>])] = &[
            (1, 1, &[None, Some((7, 5))]),
            (7, 9, &[None, Some((16, 16))]),
            (16, 16, &[None, Some((32, 24))]),
            (101, 73, &[None, Some((320, 200))]),
            (320, 200, &[None]),
            (641, 541, &[None, Some((320, 200))]),
            (1024, 576, &[None, Some((320, 200))]),
            (1366, 768, &[None, Some((320, 200)), Some((1024, 576))]),
            (1919, 1079, &[None, Some((320, 200)), Some((1024, 576))]),
        ];

        for &(src_w, src_h, targets) in cases {
            let row_bytes = src_w as usize * 4;
            let pitch = row_bytes.div_ceil(256) * 256;
            let mut dense = vec![0u8; row_bytes * src_h as usize];
            for (i, px) in dense.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                // Include full 0..=255 range and edge channel values (0, 255).
                px[0] = match i % 13 {
                    0 => 0,
                    1 => 255,
                    _ => ((i * 73 + 11) % 256) as u8,
                };
                px[1] = match i % 17 {
                    0 => 0,
                    1 => 255,
                    _ => ((i * 151 + 29) % 256) as u8,
                };
                px[2] = match i % 19 {
                    0 => 0,
                    1 => 255,
                    _ => ((i * 211 + 53) % 256) as u8,
                };
                px[3] = ((i * 31) % 256) as u8;
            }
            let mut padded = vec![0xCDu8; pitch * src_h as usize];
            for (dst, src) in padded
                .chunks_exact_mut(pitch)
                .zip(dense.chunks_exact(row_bytes))
            {
                dst[..row_bytes].copy_from_slice(src);
            }

            let dense_px = FramePixels::Bgra(Arc::new(Frame {
                width: src_w,
                height: src_h,
                bgra: dense.clone(),
            }));
            let lease = Arc::new(crate::media::MappedLease::new());
            lease.set_mapping(padded.as_mut_ptr(), padded.len());
            let padded_px = FramePixels::Mapped(crate::media::MappedFrame::new(
                Arc::clone(&lease),
                src_w,
                src_h,
                pitch,
                padded.len(),
            ));

            let mut scratch_dense = SamplerScratch::default();
            let mut scratch_padded = SamplerScratch::default();

            for &target in targets {
                let (out_w, out_h) = target.unwrap_or((src_w, src_h));
                let ref_bgra = if (out_w, out_h) == (src_w, src_h) {
                    dense.clone()
                } else {
                    reference_scaled_bgra(
                        &dense,
                        src_w as usize,
                        src_h as usize,
                        out_w as usize,
                        out_h as usize,
                    )
                };
                let mut ref_luma = vec![0u8; out_w as usize * out_h as usize];
                bgra_to_luma_scalar(&ref_bgra, &mut ref_luma);
                let mut ref_jpeg = Vec::new();
                Encoder::new(&mut ref_jpeg, 80)
                    .encode(&ref_bgra, out_w as u16, out_h as u16, ColorType::Bgra)
                    .unwrap();

                let (dw, dh, dense_jpeg) =
                    encode_snapshot_jpeg_with_luma(&dense_px, target, 80, &mut scratch_dense)
                        .unwrap();
                assert_eq!((dw, dh), (out_w, out_h));
                assert_eq!(
                    scratch_dense.curr_luma, ref_luma,
                    "dense luma mismatch for {src_w}x{src_h} -> {out_w}x{out_h}"
                );
                assert_eq!(
                    dense_jpeg, ref_jpeg,
                    "dense JPEG mismatch for {src_w}x{src_h} -> {out_w}x{out_h}"
                );

                let (pw, ph, padded_jpeg) =
                    encode_snapshot_jpeg_with_luma(&padded_px, target, 80, &mut scratch_padded)
                        .unwrap();
                assert_eq!((pw, ph), (out_w, out_h));
                assert_eq!(
                    scratch_padded.curr_luma, ref_luma,
                    "padded luma mismatch for {src_w}x{src_h} -> {out_w}x{out_h}"
                );
                assert_eq!(
                    padded_jpeg, ref_jpeg,
                    "padded JPEG mismatch for {src_w}x{src_h} -> {out_w}x{out_h}"
                );
            }

            lease.clear_mapping();
            drop(padded);
        }
    }

    #[test]
    fn direct_bgra_avx2_ycbcr_matches_scalar_exhaustively_for_all_extremes() {
        let mut bgra = Vec::new();
        for &b in &[0u8, 1, 2, 127, 128, 253, 254, 255] {
            for &g in &[0u8, 1, 2, 127, 128, 253, 254, 255] {
                for &r in &[0u8, 1, 2, 127, 128, 253, 254, 255] {
                    bgra.extend_from_slice(&[b, g, r, 0x5A]);
                }
            }
        }
        // 8 * 8 * 8 = 512 pixels = 64x8 image (exact AVX2 multiple + clean MCU).
        let w = 64u32;
        let h = 8u32;
        assert_eq!(bgra.len(), (w * h * 4) as usize);

        let mut ref_luma = vec![0u8; (w * h) as usize];
        bgra_to_luma_scalar(&bgra, &mut ref_luma);
        let mut ref_jpeg = Vec::new();
        Encoder::new(&mut ref_jpeg, 95)
            .encode(&bgra, w as u16, h as u16, jpeg_encoder::ColorType::Bgra)
            .unwrap();

        let px = FramePixels::Bgra(Arc::new(Frame {
            width: w,
            height: h,
            bgra,
        }));
        let mut scratch = SamplerScratch::default();
        let (_, _, actual_jpeg) = encode_snapshot_jpeg_with_luma(&px, None, 95, &mut scratch).unwrap();
        assert_eq!(scratch.curr_luma, ref_luma);
        assert_eq!(actual_jpeg, ref_jpeg);
    }

    #[tokio::test]
    async fn next_sample_cancels_cleanly_without_blocking_leak() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = Arc::new(ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: Some((16, 16)),
                ..Default::default()
            },
        ));
        let token = tokio_util::sync::CancellationToken::new();
        let s = Arc::clone(&sampler);
        let t = token.clone();
        let waiter = tokio::spawn(async move { s.next_sample(&t).await });
        tokio::time::sleep(Duration::from_millis(15)).await;
        token.cancel();
        let res = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap();
        assert!(res.is_none());
    }
}
