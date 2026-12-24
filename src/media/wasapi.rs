//! Native WASAPI workers. COM interfaces never leave their owning STA thread.
//!
//! Fixed PCM conversion uses the shared audio engine. Device invalidation is a
//! terminal error requiring a new worker, so endpoint changes are never hidden.

use super::audio::{
    AudioError, AudioQueue, CHANNELS, MAX_BLOCK_SAMPLES, PcmBlock, SAMPLE_RATE,
    resize_for_overwrite,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::{CloseHandle, HANDLE},
        Media::Audio::{
            AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, AUDCLNT_BUFFERFLAGS_SILENT,
            AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_LOOPBACK,
            AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, IAudioCaptureClient, IAudioClient,
            IAudioRenderClient, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX, eCapture,
            eConsole, eRender,
        },
        System::{
            Com::{
                CLSCTX_ALL, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
                CoUninitialize,
            },
            Threading::{
                AVRT_PRIORITY_HIGH, AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW,
                AvSetMmThreadPriority, CreateEventW, SetEvent, WaitForMultipleObjects,
            },
        },
    },
    core::{PCWSTR, w},
};

const POLL: Duration = Duration::from_millis(2);
/// Maximum wait per event-driven wakeup before re-checking closed/stop flags.
const WAIT_SLICE_MS: u32 = 100;
const MAX_AGE: Duration = Duration::from_millis(150);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureSource {
    Microphone,
    Loopback,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AudioDeviceStats {
    pub event_driven: bool,
    /// The worker registered with Windows MMCSS ("Pro Audio" / "Audio").
    pub mmcss: bool,
    pub frames: u64,
    pub native_buffer_frames: u32,
    pub native_latency_100ns: i64,
    pub silent_frames: u64,
    pub discontinuities: u64,
    pub stale_blocks: u64,
    pub underruns: u64,
}

struct ComApartment;
impl ComApartment {
    fn new() -> Result<Self, AudioError> {
        // SAFETY: This dedicated thread has no previous COM initialization.
        unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok() }.map_err(device_error)?;
        Ok(Self)
    }
}
impl Drop for ComApartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() };
    }
}
fn device_error(error: windows::core::Error) -> AudioError {
    AudioError::Device(error.to_string())
}

/// Registers the calling audio worker with the Windows Multimedia Class
/// Scheduler so buffer refills are not preempted by ordinary work. Failure is
/// non-fatal: the device still operates without MMCSS protection.
struct MmcssGuard(HANDLE);
impl MmcssGuard {
    fn enter() -> Option<Self> {
        let mut task_index = 0u32;
        let handle = [w!("Pro Audio"), w!("Audio")]
            .into_iter()
            .find_map(|task| {
                unsafe { AvSetMmThreadCharacteristicsW(task, &mut task_index) }.ok()
            })?;
        let _ = unsafe { AvSetMmThreadPriority(handle, AVRT_PRIORITY_HIGH) };
        Some(Self(handle))
    }
}
impl Drop for MmcssGuard {
    fn drop(&mut self) {
        let _ = unsafe { AvRevertMmThreadCharacteristics(self.0) };
    }
}

struct Client(IAudioClient);
impl Drop for Client {
    fn drop(&mut self) {
        let _ = unsafe { self.0.Stop() };
    }
}

/// Auto-reset Win32 event used for WASAPI event callbacks or worker stop wakeup.
/// SAFETY: kernel event handles may be signaled/waited from any thread; ownership
/// is shared through `Arc` and closed exactly once on the last drop.
struct AudioEvent(HANDLE);
unsafe impl Send for AudioEvent {}
unsafe impl Sync for AudioEvent {}
impl AudioEvent {
    fn new() -> Result<Self, AudioError> {
        let handle =
            unsafe { CreateEventW(None, false, false, PCWSTR::null()) }.map_err(device_error)?;
        Ok(Self(handle))
    }
    fn handle(&self) -> HANDLE {
        self.0
    }
    fn set(&self) {
        let _ = unsafe { SetEvent(self.0) };
    }
}
impl Drop for AudioEvent {
    fn drop(&mut self) {
        let _ = unsafe { CloseHandle(self.0) };
    }
}

struct Initialized {
    client: Client,
    event: Option<AudioEvent>,
    event_driven: bool,
}

fn initialize(source: Option<CaptureSource>) -> Result<Initialized, AudioError> {
    match initialize_with(source, true) {
        Ok(initialized) => Ok(initialized),
        // Some shared-mode endpoints reject AUDCLNT_STREAMFLAGS_EVENTCALLBACK
        // (for example older loopback implementations); retry with polling.
        Err(_) => initialize_with(source, false),
    }
}

fn initialize_with(
    source: Option<CaptureSource>,
    want_events: bool,
) -> Result<Initialized, AudioError> {
    // SAFETY: COM is initialized on this worker and all interface calls stay here.
    unsafe {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(device_error)?;
        let flow = if source == Some(CaptureSource::Microphone) {
            eCapture
        } else {
            eRender
        };
        let endpoint = enumerator
            .GetDefaultAudioEndpoint(flow, eConsole)
            .map_err(device_error)?;
        let client: IAudioClient = endpoint.Activate(CLSCTX_ALL, None).map_err(device_error)?;
        let format = WAVEFORMATEX {
            wFormatTag: 1,
            nChannels: CHANNELS as u16,
            nSamplesPerSec: SAMPLE_RATE,
            nAvgBytesPerSec: SAMPLE_RATE * CHANNELS as u32 * 2,
            nBlockAlign: CHANNELS as u16 * 2,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        let mut flags =
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        if source == Some(CaptureSource::Loopback) {
            flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
        }
        if want_events {
            flags |= AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
        }
        // Request the minimum shared-engine buffer; actual buffer and latency are queried.
        client
            .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 0, 0, &format, None)
            .map_err(device_error)?;
        let event = if want_events {
            let event = AudioEvent::new()?;
            client
                .SetEventHandle(event.handle())
                .map_err(device_error)?;
            Some(event)
        } else {
            None
        };
        Ok(Initialized {
            client: Client(client),
            event,
            event_driven: want_events,
        })
    }
}

/// Wait for the next audio buffer event, the stop signal, or the slice timeout.
/// Falls back to the original 2 ms park loop when event callbacks are unavailable.
fn wait_for_audio(event: Option<&AudioEvent>, stop_event: &AudioEvent, timeout_ms: u32) {
    if let Some(event) = event {
        let handles = [event.handle(), stop_event.handle()];
        unsafe {
            WaitForMultipleObjects(&handles, false, timeout_ms);
        }
    } else {
        thread::park_timeout(POLL);
    }
}

/// Owns one device thread. Request stop before shutting down its queue.
/// Native driver calls are synchronous and cannot be forcibly cancelled.
pub struct WasapiWorker {
    stop: Arc<AtomicBool>,
    stop_event: Arc<AudioEvent>,
    worker: Option<JoinHandle<Result<AudioDeviceStats, AudioError>>>,
}
impl WasapiWorker {
    pub fn capture(source: CaptureSource, queue: Arc<AudioQueue>) -> Result<Self, AudioError> {
        Self::spawn(move |stop, stop_event, ready| capture(source, queue, stop, stop_event, ready))
    }
    pub fn playback(queue: Arc<AudioQueue>) -> Result<Self, AudioError> {
        Self::spawn(move |stop, stop_event, ready| playback(queue, stop, stop_event, ready))
    }
    fn spawn(
        work: impl FnOnce(
            Arc<AtomicBool>,
            Arc<AudioEvent>,
            mpsc::SyncSender<Result<(), AudioError>>,
        ) -> Result<AudioDeviceStats, AudioError>
        + Send
        + 'static,
    ) -> Result<Self, AudioError> {
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let stop_event = Arc::new(AudioEvent::new()?);
        let worker_stop_event = Arc::clone(&stop_event);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("multicu-wasapi".into())
            .spawn(move || work(worker_stop, worker_stop_event, ready_tx))
            .map_err(|error| AudioError::Worker(error.to_string()))?;
        let handle = Self {
            stop,
            stop_event,
            worker: Some(worker),
        };
        match ready_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(())) => Ok(handle),
            Ok(Err(error)) => {
                handle.request_stop();
                Err(error)
            }
            Err(error) => {
                handle.request_stop();
                Err(AudioError::Worker(format!("audio startup: {error}")))
            }
        }
    }
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.stop_event.set();
        if let Some(worker) = &self.worker {
            worker.thread().unpark();
        }
    }
    /// Call from a blocking executor, never on a Tokio worker thread.
    pub fn stop(mut self) -> Result<AudioDeviceStats, AudioError> {
        self.request_stop();
        self.worker
            .take()
            .expect("owned audio worker")
            .join()
            .map_err(|_| AudioError::Worker("audio thread panicked".into()))?
    }
    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }
}
impl Drop for WasapiWorker {
    fn drop(&mut self) {
        self.request_stop();
    }
}

fn capture(
    source: CaptureSource,
    queue: Arc<AudioQueue>,
    stop: Arc<AtomicBool>,
    stop_event: Arc<AudioEvent>,
    ready: mpsc::SyncSender<Result<(), AudioError>>,
) -> Result<AudioDeviceStats, AudioError> {
    let result: Result<AudioDeviceStats, AudioError> = (|| {
        let _apartment = ComApartment::new()?;
        let mmcss = MmcssGuard::enter();
        let initialized = initialize(Some(source))?;
        let client = &initialized.client;
        let event = initialized.event.as_ref();
        let capture: IAudioCaptureClient =
            unsafe { client.0.GetService() }.map_err(device_error)?;
        unsafe { client.0.Start() }.map_err(device_error)?;
        let mut stats = AudioDeviceStats {
            event_driven: initialized.event_driven,
            mmcss: mmcss.is_some(),
            native_buffer_frames: unsafe { client.0.GetBufferSize() }.map_err(device_error)?,
            native_latency_100ns: unsafe { client.0.GetStreamLatency() }.map_err(device_error)?,
            ..AudioDeviceStats::default()
        };
        let _ = ready.send(Ok(()));
        let mut recycled_buf: Option<Vec<i16>> = None;
        while !stop.load(Ordering::Acquire) && !queue.is_closed() {
            while unsafe { capture.GetNextPacketSize() }.map_err(device_error)? > 0 {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0, 0);
                unsafe { capture.GetBuffer(&mut data, &mut frames, &mut flags, None, None) }
                    .map_err(device_error)?;
                let captured_at = Instant::now();
                let count = frames as usize * CHANNELS;
                let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0;
                let discontinuity = flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0;
                // Copy before releasing the borrowed device buffer, including SILENT null data.
                let copied =
                    if count > MAX_BLOCK_SAMPLES || (!silent && count > 0 && data.is_null()) {
                        Err(AudioError::InvalidBlock(count))
                    } else {
                        // SILENT blocks keep a zeroed buffer. Captured blocks are
                        // fully overwritten by the device copy below, so they
                        // take a recycled buffer without the zero-fill pass.
                        let samples = if silent {
                            if let Some(mut buf) = recycled_buf.take() {
                                buf.clear();
                                buf.resize(count, 0);
                                buf
                            } else {
                                queue.acquire_buffer(count)
                            }
                        } else {
                            let mut samples = match recycled_buf.take() {
                                Some(buf) => resize_for_overwrite(buf, count),
                                None => queue.acquire_buffer_for_overwrite(count),
                            };
                            // SAFETY: `data` is a non-null device buffer of `frames`
                            // interleaved stereo i16 samples, validated above.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    data.cast::<u8>(),
                                    samples.as_mut_ptr().cast::<u8>(),
                                    count * 2,
                                );
                            }
                            samples
                        };
                        if samples.is_empty() {
                            Ok(None)
                        } else {
                            PcmBlock::new(samples, captured_at, discontinuity).map(Some)
                        }
                    };
                // Every successful GetBuffer is paired, including validation failures.
                unsafe { capture.ReleaseBuffer(frames) }.map_err(device_error)?;
                if let Some(block) = copied? {
                    match queue.push_block_and_take_recycled(block) {
                        Ok(next_buf) => {
                            if recycled_buf.is_none() {
                                recycled_buf = next_buf;
                            }
                        }
                        Err(AudioError::Closed) => break,
                        Err(error) => return Err(error),
                    }
                }
                stats.frames += u64::from(frames);
                if silent {
                    stats.silent_frames += u64::from(frames);
                }
                if discontinuity {
                    stats.discontinuities += 1;
                }
            }
            wait_for_audio(event, &stop_event, WAIT_SLICE_MS);
        }
        Ok(stats)
    })();
    if let Err(error) = &result {
        let _ = ready.try_send(Err(error.clone()));
    }
    queue.close();
    result
}

fn playback(
    queue: Arc<AudioQueue>,
    stop: Arc<AtomicBool>,
    stop_event: Arc<AudioEvent>,
    ready: mpsc::SyncSender<Result<(), AudioError>>,
) -> Result<AudioDeviceStats, AudioError> {
    let result: Result<AudioDeviceStats, AudioError> = (|| {
        let _apartment = ComApartment::new()?;
        let mmcss = MmcssGuard::enter();
        let initialized = initialize(None)?;
        let client = &initialized.client;
        let event = initialized.event.as_ref();
        let event_driven = initialized.event_driven;
        let render: IAudioRenderClient = unsafe { client.0.GetService() }.map_err(device_error)?;
        let buffer_frames = unsafe { client.0.GetBufferSize() }.map_err(device_error)?;
        if buffer_frames == 0 || buffer_frames > SAMPLE_RATE {
            return Err(AudioError::Device("invalid render buffer size".into()));
        }
        unsafe { client.0.Start() }.map_err(device_error)?;
        let mut stats = AudioDeviceStats {
            event_driven,
            mmcss: mmcss.is_some(),
            native_buffer_frames: buffer_frames,
            native_latency_100ns: unsafe { client.0.GetStreamLatency() }.map_err(device_error)?,
            ..AudioDeviceStats::default()
        };
        let _ = ready.send(Ok(()));
        let mut pending: Option<(PcmBlock, usize)> = None;
        let mut finished_buf: Option<Vec<i16>> = None;
        while !stop.load(Ordering::Acquire) && !queue.is_closed() {
            if pending.is_none() {
                let wait = if event_driven { Duration::ZERO } else { POLL };
                pending = queue
                    .pop_and_recycle(finished_buf.take(), wait)
                    .map(|block| (block, 0));
            }
            if let Some((block, _)) = &pending
                && block.captured_at.elapsed() > MAX_AGE
            {
                if let Some((block, _)) = pending.take() {
                    finished_buf = Some(block.into_samples());
                }
                stats.stale_blocks += 1;
                continue;
            }
            let padding = unsafe { client.0.GetCurrentPadding() }.map_err(device_error)?;
            let available = buffer_frames
                .checked_sub(padding)
                .ok_or_else(|| AudioError::Device("render padding exceeds buffer".into()))?;
            if available == 0 {
                wait_for_audio(event, &stop_event, WAIT_SLICE_MS);
                continue;
            }
            let Some((block, offset)) = pending.as_mut() else {
                stats.underruns += 1;
                // Keep the shared render endpoint fed with silence instead of
                // leaving an available period unwritten and spinning until the
                // audio engine reports padding.
                let _data = unsafe { render.GetBuffer(available) }.map_err(device_error)?;
                unsafe { render.ReleaseBuffer(available, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) }
                    .map_err(device_error)?;
                stats.silent_frames = stats.silent_frames.saturating_add(u64::from(available));
                if event_driven {
                    wait_for_audio(event, &stop_event, WAIT_SLICE_MS);
                }
                continue;
            };
            let frames = available.min(((block.samples().len() - *offset) / CHANNELS) as u32);
            let samples = frames as usize * CHANNELS;
            let data = unsafe { render.GetBuffer(frames) }.map_err(device_error)?;
            if data.is_null() {
                let _ =
                    unsafe { render.ReleaseBuffer(frames, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) };
                return Err(AudioError::Device("null render buffer".into()));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    block.samples().as_ptr().add(*offset).cast::<u8>(),
                    data,
                    samples * 2,
                );
            }
            unsafe { render.ReleaseBuffer(frames, 0) }.map_err(device_error)?;
            *offset += samples;
            stats.frames += u64::from(frames);
            if *offset == block.samples().len()
                && let Some((block, _)) = pending.take()
            {
                finished_buf = Some(block.into_samples());
            }
            if !event_driven {
                thread::park_timeout(POLL);
            }
        }
        Ok(stats)
    })();
    if let Err(error) = &result {
        let _ = ready.try_send(Err(error.clone()));
    }
    queue.close();
    result
}
