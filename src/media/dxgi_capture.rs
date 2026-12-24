//! Zero-copy DXGI Desktop Duplication (`IDXGIOutputDuplication`) with OS-level
//! dirty-rectangle tracking (`GetFrameDirtyRects`) and a persistent GPU-only
//! named shared `ID3D11Texture2D` (`CreateSharedHandle`).
//!
//! Pixel data never crosses to the CPU: `AcquireNextFrame` -> `GetFrameDirtyRects`
//! -> `CopyResource` -> `Flush` keeps the desktop surface entirely in VRAM so
//! downstream inference workers (e.g. CUDA/DirectML/PyTorch) can open the shared
//! NT handle directly by name (`Local\multicu_dxgi_<pid>_<id>`).

use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use windows::{
    Win32::{
        Foundation::{CloseHandle, HANDLE, HMODULE, RECT},
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0},
            Direct3D11::{
                D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION,
                D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11CreateDevice, ID3D11Device,
                ID3D11DeviceContext, ID3D11Resource, ID3D11Texture2D,
            },
            Dxgi::{
                Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC},
                DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
                DXGI_OUTDUPL_MOVE_RECT, DXGI_SHARED_RESOURCE_READ, IDXGIDevice, IDXGIOutput1,
                IDXGIOutputDuplication, IDXGIResource, IDXGIResource1,
            },
        },
    },
    core::{Interface, PCWSTR},
};

use super::observation::{DIFF_GRID_COLS, DIFF_GRID_ROWS, ObservationDiffMeta};

fn format_diff_mask_hex(mask: [u64; 3]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 48];
    for (w_idx, &word) in mask.iter().enumerate() {
        let base = w_idx * 16;
        for nibble in 0..16 {
            let shift = (15 - nibble) * 4;
            out[base + nibble] = HEX[((word >> shift) & 0xF) as usize];
        }
    }
    // SAFETY: Every byte in `out` is drawn from ASCII `HEX`.
    unsafe { String::from_utf8_unchecked(out.to_vec()) }
}

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(0);

/// Result of acquiring a desktop frame into the persistent shared GPU texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxgiSharedFrame {
    pub shared_name: Arc<str>,
    pub width: u32,
    pub height: u32,
    pub timed_out: bool,
    pub is_keyframe: bool,
    /// 160-bit dirty tile bitmap (`16x10` grid, matching [`ObservationDiffMeta`]).
    pub diff_mask: [u64; 3],
    pub changed_tiles: u16,
    /// Changed tile ratio in basis points (`0..=10000`).
    pub change_ratio_bps: u16,
    /// Bounding box `[x0, y0, x1, y1]` of dirty tiles in `0..=1000` normalized
    /// coordinates.
    pub changed_bbox: Option<[u16; 4]>,
}

impl DxgiSharedFrame {
    /// Encode `diff_mask` as 48 lowercase hex characters (`mask[0]`, `mask[1]`,
    /// `mask[2]`).
    pub fn diff_mask_hex(&self) -> String {
        format_diff_mask_hex(self.diff_mask)
    }

    /// Convert into [`ObservationDiffMeta`] for tiered routing and trace logs.
    pub fn to_diff_meta(&self, prev_observation_id: Option<u64>) -> ObservationDiffMeta {
        ObservationDiffMeta {
            prev_observation_id,
            is_keyframe: self.is_keyframe,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: self.diff_mask,
            changed_tiles: self.changed_tiles,
            change_ratio_bps: self.change_ratio_bps,
            changed_bbox: self.changed_bbox,
        }
    }
}

/// Convert OS-level dirty rectangles `[left, top, right, bottom]` in source
/// desktop coordinates into a `16x10` tile bitmap (`[u64; 3]`), changed tile
/// count, and `0..=1000` normalized `changed_bbox` without reading pixels.
pub fn dirty_rects_to_diff_mask(
    rects: &[[i32; 4]],
    width: u32,
    height: u32,
) -> ([u64; 3], u16, Option<[u16; 4]>) {
    dirty_rects_iter_to_diff_mask(rects.iter().copied(), width, height)
}

fn dirty_rects_iter_to_diff_mask(
    rects: impl Iterator<Item = [i32; 4]>,
    width: u32,
    height: u32,
) -> ([u64; 3], u16, Option<[u16; 4]>) {
    if width == 0 || height == 0 {
        return ([0, 0, 0], 0, None);
    }

    let cols = usize::from(DIFF_GRID_COLS);
    let rows = usize::from(DIFF_GRID_ROWS);
    let w = width as usize;
    let h = height as usize;
    let w_i32 = width.min(i32::MAX as u32) as i32;
    let h_i32 = height.min(i32::MAX as u32) as i32;

    let mut mask = [0u64; 3];
    let mut min_col = cols;
    let mut max_col = 0usize;
    let mut min_row = rows;
    let mut max_row = 0usize;
    let mut any_dirty = false;

    for [left, top, right, bottom] in rects {
        let x0 = left.clamp(0, w_i32) as usize;
        let y0 = top.clamp(0, h_i32) as usize;
        let x1 = right.clamp(0, w_i32) as usize;
        let y1 = bottom.clamp(0, h_i32) as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }

        let tx_start = ((x0 << 4) / w).min(cols - 1);
        let tx_end = ((x1 << 4).div_ceil(w)).max(tx_start + 1).min(cols);
        let ty_start = ((y0 * rows) / h).min(rows - 1);
        let ty_end = ((y1 * rows).div_ceil(h)).max(ty_start + 1).min(rows);
        let row_bits: u64 = ((1u64 << (tx_end - tx_start)) - 1) << tx_start;

        for ty in ty_start..ty_end {
            let word = ty >> 2;
            let shift = (ty & 3) << 4;
            mask[word] |= row_bits << shift;
        }
        any_dirty = true;
        min_col = min_col.min(tx_start);
        max_col = max_col.max(tx_end - 1);
        min_row = min_row.min(ty_start);
        max_row = max_row.max(ty_end - 1);
    }

    let changed_tiles = (mask[0].count_ones() + mask[1].count_ones() + mask[2].count_ones()) as u16;
    let changed_bbox = if any_dirty && changed_tiles > 0 {
        let x0 = ((min_col * 1000) / cols) as u16;
        let y0 = ((min_row * 1000) / rows) as u16;
        let x1 = (((max_col + 1) * 1000) / cols).min(1000) as u16;
        let y1 = (((max_row + 1) * 1000) / rows).min(1000) as u16;
        Some([x0, y0, x1, y1])
    } else {
        None
    };

    (mask, changed_tiles, changed_bbox)
}

fn full_screen_mask() -> ([u64; 3], u16, u16, Option<[u16; 4]>) {
    let total_tiles = u16::from(DIFF_GRID_COLS) * u16::from(DIFF_GRID_ROWS);
    let mask = [u64::MAX, u64::MAX, (1u64 << (total_tiles - 128)) - 1];
    (mask, total_tiles, 10_000, Some([0, 0, 1000, 1000]))
}

/// Maximum dirty rect count eligible for sparse `CopySubresourceRegion`
/// instead of a full-surface `CopyResource`.
const MAX_SPARSE_DIRTY_RECTS: usize = 8;

/// Zero-copy DXGI Desktop Duplication producer backed by a persistent named
/// shared `ID3D11Texture2D` in GPU memory.
pub struct DxgiDesktopDuplicator {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    output1: IDXGIOutput1,
    duplication: IDXGIOutputDuplication,
    shared_resource: ID3D11Resource,
    shared_handle: HANDLE,
    shared_name: Arc<str>,
    width: u32,
    height: u32,
    dirty_buf: Vec<RECT>,
    move_buf: Vec<DXGI_OUTDUPL_MOVE_RECT>,
    needs_keyframe: bool,
}

// SAFETY: `DxgiDesktopDuplicator` owns its D3D11/DXGI COM interfaces and NT
// handle; all mutating methods require `&mut self`, so concurrent access across
// threads is prevented by Rust's borrowing rules.
unsafe impl Send for DxgiDesktopDuplicator {}

impl Drop for DxgiDesktopDuplicator {
    fn drop(&mut self) {
        if !self.shared_handle.is_invalid() {
            // SAFETY: `self.shared_handle` was created by `CreateSharedHandle`
            // and is owned exclusively by this struct until drop.
            let _ = unsafe { CloseHandle(self.shared_handle) };
        }
    }
}

impl DxgiDesktopDuplicator {
    /// Initialize D3D11 + DXGI Desktop Duplication on the primary monitor (`output 0`)
    /// and create the persistent GPU-only shared `ID3D11Texture2D`.
    pub fn new() -> Result<Self, String> {
        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;

        // SAFETY: Valid pointers and feature-level slice passed to `D3D11CreateDevice`.
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&[D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        }
        .map_err(|e| format!("D3D11CreateDevice failed: {e}"))?;

        let device = device.ok_or_else(|| "D3D11CreateDevice returned null device".to_owned())?;
        let context =
            context.ok_or_else(|| "D3D11CreateDevice returned null context".to_owned())?;

        let dxgi_device: IDXGIDevice = device
            .cast()
            .map_err(|e| format!("cast IDXGIDevice failed: {e}"))?;
        // SAFETY: `IDXGIDevice::GetAdapter` returns the adapter that owns `device`.
        let adapter = unsafe { dxgi_device.GetAdapter() }
            .map_err(|e| format!("IDXGIDevice::GetAdapter failed: {e}"))?;
        // SAFETY: Enumerates primary monitor output (index 0) on the adapter.
        let output = unsafe { adapter.EnumOutputs(0) }
            .map_err(|e| format!("IDXGIAdapter::EnumOutputs(0) failed: {e}"))?;
        let output1: IDXGIOutput1 = output
            .cast()
            .map_err(|e| format!("cast IDXGIOutput1 failed: {e}"))?;

        // SAFETY: `output1` is a valid COM interface.
        let output_desc = unsafe { output1.GetDesc() }
            .map_err(|e| format!("IDXGIOutput1::GetDesc failed: {e}"))?;
        let coords = output_desc.DesktopCoordinates;
        let width = u32::try_from(coords.right - coords.left)
            .ok()
            .filter(|&w| w > 0)
            .ok_or_else(|| format!("invalid desktop width in {coords:?}"))?;
        let height = u32::try_from(coords.bottom - coords.top)
            .ok()
            .filter(|&h| h > 0)
            .ok_or_else(|| format!("invalid desktop height in {coords:?}"))?;

        // SAFETY: `device` is the D3D11 device associated with `output1`.
        let duplication = unsafe { output1.DuplicateOutput(&device) }
            .map_err(|e| format!("IDXGIOutput1::DuplicateOutput failed: {e}"))?;

        let tex_desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED).0 as u32,
        };

        let mut shared_texture: Option<ID3D11Texture2D> = None;
        // SAFETY: `tex_desc` is a valid GPU-only BGRA8 shared texture description.
        unsafe { device.CreateTexture2D(&tex_desc, None, Some(&mut shared_texture)) }
            .map_err(|e| format!("CreateTexture2D(shared) failed: {e}"))?;
        let shared_texture =
            shared_texture.ok_or_else(|| "CreateTexture2D returned null texture".to_owned())?;
        let shared_resource: ID3D11Resource = shared_texture
            .cast()
            .map_err(|e| format!("cast shared ID3D11Resource failed: {e}"))?;

        let resource1: IDXGIResource1 = shared_texture
            .cast()
            .map_err(|e| format!("cast IDXGIResource1 failed: {e}"))?;

        let instance_id = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let shared_name: Arc<str> = if instance_id == 0 {
            format!("Local\\multicu_dxgi_{}", std::process::id()).into()
        } else {
            format!("Local\\multicu_dxgi_{}_{}", std::process::id(), instance_id).into()
        };
        let wide_name: Vec<u16> = shared_name
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        // SAFETY: `wide_name` is null-terminated UTF-16 and `resource1` is valid.
        let shared_handle = unsafe {
            resource1.CreateSharedHandle(
                None,
                DXGI_SHARED_RESOURCE_READ.0,
                PCWSTR(wide_name.as_ptr()),
            )
        }
        .map_err(|e| format!("IDXGIResource1::CreateSharedHandle failed: {e}"))?;

        Ok(Self {
            device,
            context,
            output1,
            duplication,
            shared_resource,
            shared_handle,
            shared_name,
            width,
            height,
            dirty_buf: Vec::with_capacity(64),
            move_buf: Vec::with_capacity(16),
            needs_keyframe: true,
        })
    }

    pub fn shared_name(&self) -> &str {
        &self.shared_name
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn reinit_duplication(&mut self) -> Result<(), String> {
        // SAFETY: Re-creates duplication from the retained `output1` and `device`.
        let duplication = unsafe { self.output1.DuplicateOutput(&self.device) }
            .map_err(|e| format!("IDXGIOutput1::DuplicateOutput(reinit) failed: {e}"))?;
        self.duplication = duplication;
        self.needs_keyframe = true;
        Ok(())
    }

    /// Acquire the next desktop frame, extract OS-level dirty rectangles into a
    /// `16x10` tile diff bitmap, and copy the GPU surface into the shared texture.
    pub fn acquire_shared_frame(&mut self, timeout_ms: u32) -> Result<DxgiSharedFrame, String> {
        for attempt in 0..2 {
            let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut desktop_resource: Option<IDXGIResource> = None;

            // SAFETY: Valid pointers for `frame_info` and `desktop_resource`.
            let acquire_res = unsafe {
                self.duplication.AcquireNextFrame(
                    timeout_ms,
                    &mut frame_info,
                    &mut desktop_resource,
                )
            };

            match acquire_res {
                Ok(()) => {
                    let result = self.process_acquired_frame(&frame_info, desktop_resource);
                    // SAFETY: Must release the acquired frame before the next acquire.
                    let _ = unsafe { self.duplication.ReleaseFrame() };
                    return result;
                }
                Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => {
                    return Ok(DxgiSharedFrame {
                        shared_name: Arc::clone(&self.shared_name),
                        width: self.width,
                        height: self.height,
                        timed_out: true,
                        is_keyframe: false,
                        diff_mask: [0, 0, 0],
                        changed_tiles: 0,
                        change_ratio_bps: 0,
                        changed_bbox: None,
                    });
                }
                Err(e) if e.code() == DXGI_ERROR_ACCESS_LOST && attempt == 0 => {
                    self.reinit_duplication()?;
                }
                Err(e) => {
                    return Err(format!("AcquireNextFrame failed: {e}"));
                }
            }
        }

        Err("AcquireNextFrame failed after DXGI_ERROR_ACCESS_LOST reinit".to_owned())
    }

    fn process_acquired_frame(
        &mut self,
        frame_info: &DXGI_OUTDUPL_FRAME_INFO,
        desktop_resource: Option<IDXGIResource>,
    ) -> Result<DxgiSharedFrame, String> {
        let desktop_resource = desktop_resource
            .ok_or_else(|| "AcquireNextFrame succeeded with null resource".to_owned())?;

        let has_image_update = frame_info.LastPresentTime != 0;
        let mut dirty_count = 0usize;
        let mut move_count = 0usize;
        let (is_keyframe, diff_mask, changed_tiles, change_ratio_bps, changed_bbox) = if self
            .needs_keyframe
        {
            self.needs_keyframe = false;
            let (mask, tiles, bps, bbox) = full_screen_mask();
            (true, mask, tiles, bps, bbox)
        } else if frame_info.TotalMetadataBufferSize > 0 {
            let move_size = std::mem::size_of::<DXGI_OUTDUPL_MOVE_RECT>();
            let needed_moves = (frame_info.TotalMetadataBufferSize as usize).div_ceil(move_size);
            if self.move_buf.len() < needed_moves {
                self.move_buf
                    .resize(needed_moves, DXGI_OUTDUPL_MOVE_RECT::default());
            }
            let move_buf_bytes = (self.move_buf.len() * move_size) as u32;
            let mut move_required_bytes = 0u32;
            // Query move rects so sparse `CopySubresourceRegion` is only used
            // when zero move rects occurred.
            if unsafe {
                self.duplication.GetFrameMoveRects(
                    move_buf_bytes,
                    self.move_buf.as_mut_ptr(),
                    &mut move_required_bytes,
                )
            }
            .is_ok()
            {
                move_count = (move_required_bytes as usize) / move_size;
            } else {
                // Conservatively force full CopyResource if move-rect query fails.
                move_count = 1;
            }

            let rect_size = std::mem::size_of::<RECT>();
            let needed_rects = (frame_info.TotalMetadataBufferSize as usize).div_ceil(rect_size);
            if self.dirty_buf.len() < needed_rects {
                self.dirty_buf.resize(needed_rects, RECT::default());
            }
            let buf_bytes = (self.dirty_buf.len() * rect_size) as u32;
            let mut required_bytes = 0u32;
            // SAFETY: `self.dirty_buf` has capacity for at least `buf_bytes` bytes.
            unsafe {
                self.duplication.GetFrameDirtyRects(
                    buf_bytes,
                    self.dirty_buf.as_mut_ptr(),
                    &mut required_bytes,
                )
            }
            .map_err(|e| format!("GetFrameDirtyRects failed: {e}"))?;

            dirty_count = (required_bytes as usize) / rect_size;
            let (mask, tiles, bbox) = dirty_rects_iter_to_diff_mask(
                self.dirty_buf[..dirty_count]
                    .iter()
                    .map(|r| [r.left, r.top, r.right, r.bottom]),
                self.width,
                self.height,
            );
            let total_tiles = u32::from(DIFF_GRID_COLS) * u32::from(DIFF_GRID_ROWS);
            let bps = ((u32::from(tiles) * 10_000) / total_tiles) as u16;
            (false, mask, tiles, bps, bbox)
        } else {
            (false, [0, 0, 0], 0, 0, None)
        };

        if is_keyframe || has_image_update || changed_tiles > 0 {
            // Cast `IDXGIResource` directly to `ID3D11Resource` without an
            // intermediate `ID3D11Texture2D` COM QueryInterface round-trip.
            let src_res: ID3D11Resource = desktop_resource
                .cast()
                .map_err(|e| format!("cast src ID3D11Resource failed: {e}"))?;
            let sparse_boxes = if !is_keyframe
                && frame_info.AccumulatedFrames > 0
                && move_count == 0
                && (1..=MAX_SPARSE_DIRTY_RECTS).contains(&dirty_count)
            {
                build_sparse_copy_boxes(
                    &self.dirty_buf[..dirty_count],
                    self.width,
                    self.height,
                )
            } else {
                None
            };
            // SAFETY: Both resources are `ID3D11Texture2D` with identical
            // dimensions/format, and every `D3D11_BOX` is strictly clamped to
            // `0 <= left < right <= width`, `0 <= top < bottom <= height`, `0..1`.
            unsafe {
                if let Some((boxes, count)) = sparse_boxes {
                    for b in &boxes[..count] {
                        self.context.CopySubresourceRegion(
                            &self.shared_resource,
                            0,
                            b.left,
                            b.top,
                            0,
                            &src_res,
                            0,
                            Some(b),
                        );
                    }
                } else {
                    self.context.CopyResource(&self.shared_resource, &src_res);
                }
                self.context.Flush();
            }
        }

        Ok(DxgiSharedFrame {
            shared_name: Arc::clone(&self.shared_name),
            width: self.width,
            height: self.height,
            timed_out: false,
            is_keyframe,
            diff_mask,
            changed_tiles,
            change_ratio_bps,
            changed_bbox,
        })
    }
}

/// Validate and clamp up to `MAX_SPARSE_DIRTY_RECTS` dirty rects into stack
/// `D3D11_BOX` regions when their combined area is strictly below 25% of the
/// frame. Returns `None` to trigger a full-frame `CopyResource`.
fn build_sparse_copy_boxes(
    rects: &[RECT],
    width: u32,
    height: u32,
) -> Option<([D3D11_BOX; MAX_SPARSE_DIRTY_RECTS], usize)> {
    if rects.is_empty() || rects.len() > MAX_SPARSE_DIRTY_RECTS || width == 0 || height == 0 {
        return None;
    }
    let w_i32 = width.min(i32::MAX as u32) as i32;
    let h_i32 = height.min(i32::MAX as u32) as i32;
    let area_budget = (u64::from(width) * u64::from(height)) / 4;
    let mut boxes = [D3D11_BOX::default(); MAX_SPARSE_DIRTY_RECTS];
    let mut count = 0usize;
    let mut dirty_area = 0u64;
    for r in rects {
        let left = r.left.clamp(0, w_i32) as u32;
        let top = r.top.clamp(0, h_i32) as u32;
        let right = r.right.clamp(0, w_i32) as u32;
        let bottom = r.bottom.clamp(0, h_i32) as u32;
        if left >= right || top >= bottom {
            continue;
        }
        dirty_area = dirty_area.saturating_add(u64::from(right - left) * u64::from(bottom - top));
        if dirty_area >= area_budget {
            return None;
        }
        boxes[count] = D3D11_BOX {
            left,
            top,
            front: 0,
            right,
            bottom,
            back: 1,
        };
        count += 1;
    }
    (count > 0).then_some((boxes, count))
}

/// Lightweight zero-copy DXGI frame descriptor returned by [`DxgiCaptureProvider`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxgiFrameInfo {
    pub shared_name: String,
    pub width: u32,
    pub height: u32,
    pub diff_mask_hex: Option<String>,
    pub changed_bbox: Option<[u16; 4]>,
}

/// Thread-safe wrapper around [`DxgiDesktopDuplicator`] for zero-copy frame
/// acquisition from async adapters.
#[derive(Clone)]
pub struct DxgiCaptureProvider {
    duplicator: Arc<Mutex<Option<DxgiDesktopDuplicator>>>,
}

impl DxgiCaptureProvider {
    /// Initialize a live DXGI desktop duplicator on the primary monitor.
    /// Returns `Err` on headless or locked desktop sessions.
    pub fn try_new() -> Result<Self, String> {
        let dup = DxgiDesktopDuplicator::new()?;
        Ok(Self {
            duplicator: Arc::new(Mutex::new(Some(dup))),
        })
    }

    /// Acquire the next shared desktop frame into the persistent GPU texture.
    /// Returns `None` if the duplicator is unavailable or encounters a fatal
    /// error so callers can fall back to JPEG.
    pub fn acquire_frame_info(&self, timeout_ms: u32) -> Option<DxgiFrameInfo> {
        let mut guard = self.duplicator.lock().unwrap_or_else(PoisonError::into_inner);
        let dup = guard.as_mut()?;
        match dup.acquire_shared_frame(timeout_ms) {
            Ok(frame) => Some(DxgiFrameInfo {
                shared_name: frame.shared_name.as_ref().to_owned(),
                width: frame.width,
                height: frame.height,
                diff_mask_hex: (!frame.timed_out).then(|| frame.diff_mask_hex()),
                changed_bbox: if frame.timed_out {
                    None
                } else {
                    frame.changed_bbox
                },
            }),
            Err(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_rects_to_diff_mask_maps_tiles_and_bbox() {
        // 1920x1080 desktop: each 16x10 tile is 120x108 pixels.
        // Dirty rect inside tile (tx=1, ty=2) -> [120..240, 216..324]
        let (mask, tiles, bbox) = dirty_rects_to_diff_mask(&[[130, 220, 230, 300]], 1920, 1080);
        assert_eq!(tiles, 1);
        let expected_bit = 2 * 16 + 1;
        assert_eq!(mask, [1u64 << expected_bit, 0, 0]);
        // tx=1 -> x0 = 1*1000/16 = 62, x1 = 2*1000/16 = 125
        // ty=2 -> y0 = 2*1000/10 = 200, y1 = 3*1000/10 = 300
        assert_eq!(bbox, Some([62, 200, 125, 300]));

        // Multi-rect spanning tiles in word 2 (ty=9, tx=15 -> bit 159)
        let (mask2, tiles2, bbox2) =
            dirty_rects_to_diff_mask(&[[0, 0, 10, 10], [1900, 1070, 1920, 1080]], 1920, 1080);
        assert_eq!(tiles2, 2);
        assert_eq!(mask2[0], 1);
        assert_eq!(mask2[1], 0);
        assert_eq!(mask2[2], 1u64 << (159 - 128));
        assert_eq!(bbox2, Some([0, 0, 1000, 1000]));

        // Empty / out-of-bounds rect -> 0 changed tiles
        let (mask_empty, tiles_empty, bbox_empty) =
            dirty_rects_to_diff_mask(&[[100, 100, 100, 200]], 1920, 1080);
        assert_eq!(mask_empty, [0, 0, 0]);
        assert_eq!(tiles_empty, 0);
        assert_eq!(bbox_empty, None);
    }

    #[test]
    fn sparse_copy_boxes_clamp_and_reject_large_or_invalid_regions() {
        let small = [RECT {
            left: -10,
            top: 20,
            right: 100,
            bottom: 120,
        }];
        let (boxes, count) = build_sparse_copy_boxes(&small, 1920, 1080).expect("sparse box");
        assert_eq!(count, 1);
        assert_eq!(
            (
                boxes[0].left,
                boxes[0].top,
                boxes[0].right,
                boxes[0].bottom,
                boxes[0].front,
                boxes[0].back
            ),
            (0, 20, 100, 120, 0, 1)
        );

        // Over 25% of 1920x1080 -> must fall back to full CopyResource (None).
        let big = [RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 400,
        }];
        assert!(build_sparse_copy_boxes(&big, 1920, 1080).is_none());

        // Empty/degenerate rect -> None.
        let degenerate = [RECT {
            left: 100,
            top: 100,
            right: 100,
            bottom: 200,
        }];
        assert!(build_sparse_copy_boxes(&degenerate, 1920, 1080).is_none());
    }

    #[test]
    fn dxgi_desktop_duplicator_smoke_if_desktop_active() {
        let mut dup = match DxgiDesktopDuplicator::new() {
            Ok(d) => d,
            Err(err) => {
                // Headless CI / locked desktop sessions cannot initialize DXGI duplication.
                eprintln!("skipping dxgi_desktop_duplicator_smoke_if_desktop_active: {err}");
                return;
            }
        };
        assert!(dup.shared_name().starts_with("Local\\multicu_dxgi_"));
        let (w, h) = dup.dimensions();
        assert!(w > 0 && h > 0);
        let frame = dup.acquire_shared_frame(100).expect("acquire_shared_frame");
        assert_eq!((frame.width, frame.height), (w, h));
    }
}
