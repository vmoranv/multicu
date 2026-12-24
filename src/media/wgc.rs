//! Windows Graphics Capture producer for a single HWND.
//!
//! Frames are read from double-buffered CPU-mapped staging textures and
//! published to a bounded latest-frame mailbox without an intermediate BGRA
//! copy. captured_at records callback delivery after mapping; it is not the
//! compositor's presentation timestamp. HDR is not preserved.

use std::{
    error::Error,
    ffi::c_void,
    fmt,
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use windows_capture::{
    capture::{CaptureControl, Context, GraphicsCaptureApiHandler},
    d3d11::StagingTexture,
    frame::Frame,
    graphics_capture_api::InternalCaptureControl,
    settings::{
        ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
        GraphicsCaptureItemType, MinimumUpdateIntervalSettings, SecondaryWindowSettings, Settings,
    },
    window::Window,
};
use windows_v062::Win32::Graphics::{
    Direct3D11::{D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, ID3D11DeviceContext},
    Dxgi::Common::DXGI_FORMAT,
};

use super::{LatestFrameMailbox, MappedFrame, MappedLease};

// Three slots let the capture thread publish a new frame while the mailbox
// retains the previous latest snapshot and the consumer still holds the one it
// is encoding, instead of skipping callbacks and adding a pacing interval.
const STAGING_SLOT_COUNT: usize = 3;
const SHUTDOWN_LEASE_WAIT: Duration = Duration::from_millis(500);

#[derive(Debug)]
pub enum WgcCaptureError {
    InvalidHwnd,
    InvalidPixelLimit,
    Start(String),
    Stop(String),
}

impl fmt::Display for WgcCaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHwnd => f.write_str("HWND must be non-null"),
            Self::InvalidPixelLimit => f.write_str("maximum capture pixels must be positive"),
            Self::Start(message) => write!(f, "failed to start WGC capture: {message}"),
            Self::Stop(message) => write!(f, "failed to stop WGC capture: {message}"),
        }
    }
}

impl Error for WgcCaptureError {}

#[derive(Debug)]
struct HandlerError(String);

impl fmt::Display for HandlerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for HandlerError {}

#[derive(Clone)]
struct HandlerContext {
    mailbox: Arc<LatestFrameMailbox>,
    max_pixels: u64,
}

struct StagingSlot {
    lease: Arc<MappedLease>,
    texture: Option<StagingTexture>,
    width: u32,
    height: u32,
    format: Option<DXGI_FORMAT>,
    mapped: bool,
}

impl StagingSlot {
    fn new() -> Self {
        Self {
            lease: Arc::new(MappedLease::new()),
            texture: None,
            width: 0,
            height: 0,
            format: None,
            mapped: false,
        }
    }
}

struct CaptureHandler {
    context: HandlerContext,
    slots: [StagingSlot; STAGING_SLOT_COUNT],
    next_slot: usize,
    device_context: Option<ID3D11DeviceContext>,
}

impl GraphicsCaptureApiHandler for CaptureHandler {
    type Flags = HandlerContext;
    type Error = HandlerError;

    fn new(context: Context<Self::Flags>) -> Result<Self, Self::Error> {
        Ok(Self {
            context: context.flags,
            slots: std::array::from_fn(|_| StagingSlot::new()),
            next_slot: 0,
            device_context: None,
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame<'_>,
        _: InternalCaptureControl,
    ) -> Result<(), Self::Error> {
        let result = copy_and_publish(
            frame,
            &mut self.slots,
            &mut self.next_slot,
            &mut self.device_context,
            &self.context,
        );
        if result.is_err() {
            self.context.mailbox.close();
        }
        result
    }

    fn on_closed(&mut self) -> Result<(), Self::Error> {
        self.context.mailbox.close();
        Ok(())
    }
}

#[allow(clippy::mem_forget)] // deliberate leak keeps an active D3D11 mapping valid
fn copy_and_publish(
    frame: &mut Frame<'_>,
    slots: &mut [StagingSlot; STAGING_SLOT_COUNT],
    next_slot: &mut usize,
    device_context: &mut Option<ID3D11DeviceContext>,
    context: &HandlerContext,
) -> Result<(), HandlerError> {
    if frame.color_format() != ColorFormat::Bgra8 {
        return Err(HandlerError(format!(
            "WGC returned unsupported pixel format {:?}; expected BGRA8",
            frame.color_format()
        )));
    }

    let width = frame.width();
    let height = frame.height();
    expected_buffer_len(width, height, context.max_pixels)?;
    let format = frame.desc().Format;
    let d3d = frame.device_context();
    // Round-robin slot selection avoids immediately remapping the staging
    // texture that was just unmapped when another free slot is available.
    let start = *next_slot % STAGING_SLOT_COUNT;
    let Some(index) = (0..STAGING_SLOT_COUNT)
        .map(|offset| (start + offset) % STAGING_SLOT_COUNT)
        .find(|&idx| Arc::get_mut(&mut slots[idx].lease).is_some())
    else {
        // All staging buffers are still being read by the consumer. Skipping
        // this callback applies natural backpressure without copying.
        return Ok(());
    };
    *next_slot = (index + 1) % STAGING_SLOT_COUNT;
    let slot = &mut slots[index];
    if slot.mapped {
        if let Some(texture) = slot.texture.as_ref() {
            // SAFETY: the lease is unique, so no snapshot can still read the
            // mapping; Unmap runs on the same capture thread that mapped it.
            unsafe {
                d3d.Unmap(texture.texture(), 0);
            }
        }
        slot.mapped = false;
        slot.lease.clear_mapping();
    }
    let stale = slot.texture.is_none()
        || slot.width != width
        || slot.height != height
        || slot.format != Some(format);
    if stale {
        let texture =
            StagingTexture::new(frame.device(), width, height, format).map_err(|error| {
                HandlerError(format!("failed to create WGC staging texture: {error}"))
            })?;
        slot.texture = Some(texture);
        slot.width = width;
        slot.height = height;
        slot.format = Some(format);
        *device_context = Some(d3d.clone());
    }
    let texture = slot
        .texture
        .as_ref()
        .ok_or_else(|| HandlerError("WGC staging texture unavailable".into()))?;
    // SAFETY: both textures belong to this capture's D3D11 device, have
    // matching dimensions/format, and the slot is unmapped and unreferenced.
    unsafe {
        d3d.CopyResource(texture.texture(), frame.as_raw_texture());
    }
    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    // SAFETY: the staging texture is created CPU-readable and is not mapped.
    unsafe { d3d.Map(texture.texture(), 0, D3D11_MAP_READ, 0, Some(&mut mapped)) }
        .map_err(|error| HandlerError(format!("failed to map WGC frame: {error}")))?;
    let row_pitch = mapped.RowPitch as usize;
    let row_bytes = width as usize * 4;
    let raw_len = row_pitch.checked_mul(height as usize);
    if mapped.pData.is_null() || row_pitch < row_bytes || raw_len.is_none() {
        // SAFETY: Map succeeded above, so the texture must be unmapped even on
        // validation failure.
        unsafe {
            d3d.Unmap(texture.texture(), 0);
        }
        return Err(HandlerError(if mapped.pData.is_null() {
            "WGC mapped frame has a null pointer".into()
        } else if row_pitch < row_bytes {
            format!("WGC mapped row pitch {row_pitch} is smaller than {row_bytes}-byte row")
        } else {
            "WGC mapped buffer length overflow".into()
        }));
    }
    let raw_len = raw_len.unwrap_or(0);
    slot.mapped = true;
    slot.lease.set_mapping(mapped.pData.cast::<u8>(), raw_len);
    let mapped_frame = MappedFrame::new(Arc::clone(&slot.lease), width, height, row_pitch, raw_len);
    if let Err(error) = context.mailbox.publish_mapped(mapped_frame, Instant::now()) {
        // No snapshot took ownership of the mapping; reclaim it immediately.
        // SAFETY: Map succeeded above and the lease has no external owners.
        unsafe {
            d3d.Unmap(texture.texture(), 0);
        }
        slot.mapped = false;
        slot.lease.clear_mapping();
        return Err(HandlerError(format!(
            "failed to publish WGC frame: {error:?}"
        )));
    }
    Ok(())
}

impl Drop for CaptureHandler {
    fn drop(&mut self) {
        // One shutdown budget for all staging slots: consumers release every
        // lease in the same mailbox-close window, so waiting 500 ms per slot
        // (1.5 s with three) only delays session teardown.
        let deadline = Instant::now() + SHUTDOWN_LEASE_WAIT;
        for slot in &mut self.slots {
            let mut unique = Arc::get_mut(&mut slot.lease).is_some();
            while !unique && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
                unique = Arc::get_mut(&mut slot.lease).is_some();
            }
            if !slot.mapped {
                continue;
            }
            if unique {
                if let (Some(texture), Some(d3d)) =
                    (slot.texture.as_ref(), self.device_context.as_ref())
                {
                    // SAFETY: the lease is unique, so no snapshot can read the
                    // mapping, and this is the thread that created it.
                    unsafe {
                        d3d.Unmap(texture.texture(), 0);
                    }
                }
                slot.mapped = false;
                slot.lease.clear_mapping();
            } else if let Some(texture) = slot.texture.take() {
                // A consumer still holds this mapping. Releasing the texture
                // while it reads mapped memory would be use-after-free; leak
                // it instead so the mapping stays valid for process lifetime.
                std::mem::forget(texture);
            }
        }
    }
}

fn expected_buffer_len(width: u32, height: u32, max_pixels: u64) -> Result<usize, HandlerError> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 {
        return Err(HandlerError("WGC returned an empty frame".into()));
    }
    if pixels > max_pixels {
        return Err(HandlerError(format!(
            "WGC frame has {pixels} pixels, exceeding configured maximum {max_pixels}"
        )));
    }
    usize::try_from(pixels)
        .ok()
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| HandlerError("WGC frame byte length overflow".into()))
}

/// Owns a running WGC capture. Stopping or dropping it joins the capture
/// thread and closes the mailbox so blocked consumers wake immediately.
pub struct WgcCapture {
    mailbox: Arc<LatestFrameMailbox>,
    control: Option<CaptureControl<CaptureHandler, HandlerError>>,
}

#[derive(Clone)]
struct HwndCaptureItem {
    hwnd: isize,
    conversion_error: Arc<Mutex<Option<String>>>,
}

impl TryInto<GraphicsCaptureItemType> for HwndCaptureItem {
    type Error = String;

    fn try_into(self) -> Result<GraphicsCaptureItemType, Self::Error> {
        let result: Result<GraphicsCaptureItemType, _> =
            Window::from_raw_hwnd(self.hwnd as *mut c_void).try_into();
        if let Err(error) = &result {
            *self
                .conversion_error
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(error.to_string());
        }
        result.map_err(|error| error.to_string())
    }
}

impl WgcCapture {
    /// Start continuous capture for hwnd, retaining at most the newest frame.
    /// The frame pixel cap is enforced before mapping GPU memory.
    pub fn start(hwnd: isize, max_pixels: u64) -> Result<Self, WgcCaptureError> {
        if hwnd == 0 {
            return Err(WgcCaptureError::InvalidHwnd);
        }
        if max_pixels == 0 {
            return Err(WgcCaptureError::InvalidPixelLimit);
        }

        let mailbox = Arc::new(LatestFrameMailbox::new(max_pixels));
        let context = HandlerContext {
            mailbox: Arc::clone(&mailbox),
            max_pixels,
        };
        let conversion_error = Arc::new(Mutex::new(None));
        let settings = Settings::new(
            HwndCaptureItem {
                hwnd,
                conversion_error: Arc::clone(&conversion_error),
            },
            CursorCaptureSettings::Default,
            DrawBorderSettings::Default,
            SecondaryWindowSettings::Default,
            MinimumUpdateIntervalSettings::Default,
            DirtyRegionSettings::Default,
            ColorFormat::Bgra8,
            context,
        );
        let control = CaptureHandler::start_free_threaded(settings).map_err(|error| {
            mailbox.close();
            let detail = conversion_error
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            WgcCaptureError::Start(match detail {
                Some(detail) => format!("{error}: {detail}"),
                None => error.to_string(),
            })
        })?;

        Ok(Self {
            mailbox,
            control: Some(control),
        })
    }

    pub fn mailbox(&self) -> Arc<LatestFrameMailbox> {
        Arc::clone(&self.mailbox)
    }

    pub fn stop(mut self) -> Result<(), WgcCaptureError> {
        // Drop the mailbox's snapshot reference before joining the capture
        // thread so its handler can reclaim and unmap staging leases.
        self.mailbox.close();
        self.control.take().map_or(Ok(()), |control| {
            control
                .stop()
                .map_err(|error| WgcCaptureError::Stop(error.to_string()))
        })
    }
}

impl Drop for WgcCapture {
    fn drop(&mut self) {
        self.mailbox.close();
        if let Some(control) = self.control.take() {
            let _ = control.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_byte_size_checks_zero_over_limit_and_overflow() {
        assert!(expected_buffer_len(0, 10, 100).is_err());
        assert!(expected_buffer_len(11, 10, 100).is_err());
        assert!(expected_buffer_len(u32::MAX, u32::MAX, u64::MAX).is_err());
        assert_eq!(expected_buffer_len(2, 3, 6).unwrap(), 24);
    }
}
