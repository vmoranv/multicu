//! HWND-targeted operations for the interactive Windows desktop.
//!
//! These functions never activate a window or inject physical input. Mouse and
//! text operations post messages to the requested HWND. Some applications
//! ignore posted messages, and PrintWindow may fail or block while an
//! unresponsive application paints; call these blocking functions off an async
//! executor and report failures instead of silently falling back to SendInput.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::mem::{MaybeUninit, size_of};
use std::slice;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Mutex, OnceLock};
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

#[path = "win32/window_identity.rs"]
mod window_identity;
use window_identity::{
    GuardedSubmitError, WindowIdentity, WindowIdentityGuard, WindowTargetIdentity, guarded_submit,
    guarded_submit_with_recovery, validate_stable_hit,
};

use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS,
    DeleteDC, DeleteObject, GetDC, HBITMAP, HDC, HGDIOBJ, MapWindowPoints, ReleaseDC, SelectObject,
};
use windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PW_CLIENTONLY, PrintWindow};
use windows::Win32::UI::Controls::{
    CreateSyntheticPointerDevice, DestroySyntheticPointerDevice, HSYNTHETICPOINTERDEVICE,
    POINTER_FEEDBACK_NONE, POINTER_TYPE_INFO, POINTER_TYPE_INFO_0,
};
use windows::Win32::UI::Input::Pointer::{
    InjectSyntheticPointerInput, POINTER_FLAG_CONFIDENCE, POINTER_FLAG_DOWN,
    POINTER_FLAG_INCONTACT, POINTER_FLAG_INRANGE, POINTER_FLAG_UP, POINTER_FLAG_UPDATE,
    POINTER_INFO, POINTER_TOUCH_INFO,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CWP_SKIPDISABLED, CWP_SKIPINVISIBLE, CWP_SKIPTRANSPARENT, ChildWindowFromPointEx, EnumWindows,
    GA_ROOT, GUITHREADINFO, GetAncestor, GetClientRect, GetGUIThreadInfo, GetSystemMetrics,
    GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsWindow, IsWindowVisible,
    PT_TOUCH, PostMessageW, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN, WM_CHAR, WM_LBUTTONDOWN, WM_LBUTTONUP,
};
use windows::core::BOOL;

use crate::backend::{
    Availability, BackendError, BackendErrorKind, Capability, CapabilityLimits, DeliverySemantics,
    ExecutionOutcome, ExecutionPath, ExecutionProgress, Frame, Operation, SideEffect, TouchAction,
    TouchContact, WindowId, WindowInfo,
};

const TITLE_STACK_CAPACITY: usize = 256;
const TITLE_CAPACITY: usize = 4096;
const MAX_TEXT_UTF16_UNITS: usize = 4096;
const MAX_FRAME_PIXELS: u64 = 16_777_216;
const MAX_CACHED_DIB_PIXELS: u64 = 4096 * 2160;

#[repr(align(64))]
struct CachePadded<T>(T);

impl<T: Default> Default for CachePadded<T> {
    fn default() -> Self {
        Self(T::default())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Win32ErrorKind {
    InvalidWindow,
    InvalidArgument,
    LimitExceeded,
    SystemCall,
    CaptureFailed,
    InputPostFailed,
    PartialSubmission,
}

#[derive(Debug)]
pub struct Win32Error {
    pub kind: Win32ErrorKind,
    pub message: String,
    pub submitted: usize,
    pub attempted: usize,
    pub submission_outcome_unknown: bool,
}

impl Win32Error {
    fn new(kind: Win32ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            submitted: 0,
            attempted: 0,
            submission_outcome_unknown: false,
        }
    }
}

impl fmt::Display for Win32Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for Win32Error {}

impl From<String> for Win32Error {
    fn from(message: String) -> Self {
        Self::new(Win32ErrorKind::SystemCall, message)
    }
}

impl From<&str> for Win32Error {
    fn from(message: &str) -> Self {
        Self::new(Win32ErrorKind::SystemCall, message)
    }
}

struct ScreenDc {
    hwnd: HWND,
    handle: HDC,
}

impl Drop for ScreenDc {
    fn drop(&mut self) {
        // ReleaseDC is paired with GetDC; the desktop/window handle is still
        // passed even if the target window was destroyed during capture.
        unsafe {
            ReleaseDC(Some(self.hwnd), self.handle);
        }
    }
}

struct MemoryDc(HDC);

impl Drop for MemoryDc {
    fn drop(&mut self) {
        unsafe {
            let _ = DeleteDC(self.0);
        }
    }
}

struct DibBitmap {
    handle: HBITMAP,
    bits: *mut c_void,
}

impl Drop for DibBitmap {
    fn drop(&mut self) {
        unsafe {
            let _ = DeleteObject(HGDIOBJ(self.handle.0));
        }
    }
}

struct CachedCaptureDib {
    width: i32,
    height: i32,
    last_hwnd: isize,
    // `bitmap` drops before `memory_dc` after `Drop::drop` restores `previous`.
    bitmap: DibBitmap,
    memory_dc: MemoryDc,
    previous: HGDIOBJ,
}

impl CachedCaptureDib {
    fn acquire_or_create(
        hwnd: HWND,
        width: i32,
        height: i32,
        byte_len: usize,
        cache: Option<&Mutex<Option<Self>>>,
    ) -> Result<Self, Win32Error> {
        let cached = cache.and_then(|slot| slot.try_lock().ok().and_then(|mut guard| guard.take()));
        match cached {
            Some(mut existing) if existing.width == width && existing.height == height => {
                if existing.last_hwnd != hwnd.0 as isize {
                    // Zero the reusable DIB when switching windows of identical dimensions
                    // so transparent/unpainted regions can never bleed pixels from a prior window.
                    unsafe {
                        slice::from_raw_parts_mut(existing.bitmap.bits.cast::<u8>(), byte_len)
                            .fill(0);
                    }
                    existing.last_hwnd = hwnd.0 as isize;
                }
                Ok(existing)
            }
            _ => Self::new(hwnd, width, height),
        }
    }

    fn new(hwnd: HWND, width: i32, height: i32) -> Result<Self, Win32Error> {
        let memory_handle = unsafe { CreateCompatibleDC(None) };
        let (memory_dc, _screen_dc) = if !memory_handle.0.is_null() {
            (MemoryDc(memory_handle), None)
        } else {
            let screen_handle = unsafe { GetDC(Some(hwnd)) };
            if screen_handle.0.is_null() {
                return Err("GetDC returned a null handle".into());
            }
            let screen_dc = ScreenDc {
                hwnd,
                handle: screen_handle,
            };
            let handle = unsafe { CreateCompatibleDC(Some(screen_dc.handle)) };
            if handle.0.is_null() {
                return Err("CreateCompatibleDC returned a null handle".into());
            }
            (MemoryDc(handle), Some(screen_dc))
        };

        let bitmap_info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits = std::ptr::null_mut();
        let bitmap_handle = unsafe {
            CreateDIBSection(
                Some(memory_dc.0),
                &bitmap_info,
                DIB_RGB_COLORS,
                &mut bits,
                None,
                0,
            )
        }
        .map_err(|error| Win32Error::from(format!("CreateDIBSection failed: {error}")))?;
        if bits.is_null() {
            unsafe {
                let _ = DeleteObject(HGDIOBJ(bitmap_handle.0));
            }
            return Err("CreateDIBSection returned a null pixel buffer".into());
        }
        let bitmap = DibBitmap {
            handle: bitmap_handle,
            bits,
        };

        let previous = unsafe { SelectObject(memory_dc.0, HGDIOBJ(bitmap.handle.0)) };
        if previous.0.is_null() || previous.0 as isize == -1 {
            return Err("SelectObject failed to select the capture bitmap".into());
        }
        Ok(Self {
            width,
            height,
            last_hwnd: hwnd.0 as isize,
            bitmap,
            memory_dc,
            previous,
        })
    }
}

impl Drop for CachedCaptureDib {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.memory_dc.0, self.previous);
        }
    }
}

// SAFETY: `CachedCaptureDib` owns an offscreen GDI memory DC and DIB section
// that is exclusively owned when taken out of the cache Mutex and never shared
// concurrently across threads.
unsafe impl Send for CachedCaptureDib {}

#[derive(Clone)]
struct RawWindowInfo {
    hwnd: isize,
    title: String,
    process_id: u32,
}

#[inline]
fn cmp_title_case_insensitive(left: &str, right: &str) -> std::cmp::Ordering {
    if left.is_ascii() && right.is_ascii() {
        return left
            .bytes()
            .map(|b| b.to_ascii_lowercase())
            .cmp(right.bytes().map(|b| b.to_ascii_lowercase()));
    }
    left.chars()
        .flat_map(char::to_lowercase)
        .cmp(right.chars().flat_map(char::to_lowercase))
}

/// Enumerate visible, titled top-level windows in the current desktop session.
fn list_windows() -> Result<Vec<RawWindowInfo>, Win32Error> {
    let mut windows: Vec<RawWindowInfo> = Vec::with_capacity(64);
    let parameter = LPARAM(std::ptr::from_mut(&mut windows) as isize);
    unsafe { EnumWindows(Some(collect_window), parameter) }
        .map_err(|error| Win32Error::from(format!("EnumWindows failed: {error}")))?;
    // Case-insensitive order without allocating a lowercase copy per window.
    windows.sort_by(|left, right| cmp_title_case_insensitive(&left.title, &right.title));
    Ok(windows)
}

unsafe extern "system" fn collect_window(hwnd: HWND, parameter: LPARAM) -> BOOL {
    // EnumWindows invokes this callback synchronously, so the stack-owned Vec
    // passed in LPARAM remains valid for the duration of the enumeration.
    let windows = unsafe { &mut *(parameter.0 as *mut Vec<RawWindowInfo>) };
    // Check IsWindowVisible first to short-circuit ~85-90% of invisible HWNDs
    // before invoking IsWindow or GetWindowTextLengthW.
    if !unsafe { IsWindowVisible(hwnd) }.as_bool() || !unsafe { IsWindow(Some(hwnd)) }.as_bool() {
        return BOOL(1);
    }

    let text_len = unsafe { GetWindowTextLengthW(hwnd) };
    if text_len <= 0 {
        return BOOL(1);
    }

    let mut stack_buf = [0u16; TITLE_STACK_CAPACITY];
    let mut heap_buf;
    let buffer: &mut [u16] = if (text_len as usize) < TITLE_STACK_CAPACITY {
        &mut stack_buf
    } else {
        let capacity = (text_len as usize).saturating_add(1).min(TITLE_CAPACITY);
        heap_buf = vec![0u16; capacity];
        &mut heap_buf
    };
    let length = unsafe { GetWindowTextW(hwnd, buffer) };
    if length <= 0 {
        return BOOL(1);
    }

    let title = String::from_utf16_lossy(&buffer[..length as usize]);
    let mut process_id = 0;
    unsafe { GetWindowThreadProcessId(hwnd, Some(&mut process_id)) };
    if process_id != 0 {
        windows.push(RawWindowInfo {
            hwnd: hwnd.0 as isize,
            title,
            process_id,
        });
    }
    BOOL(1)
}

/// Capture the client area of a top-level HWND as top-down BGRA pixels.
///
/// This uses PrintWindow with PW_CLIENTONLY and PW_RENDERFULLCONTENT. Minimized,
/// GPU-rendered, or otherwise incompatible applications may return a blank
/// frame or report failure. It does not switch focus or capture the desktop.
pub fn capture_window(hwnd_value: isize) -> Result<Frame, Win32Error> {
    capture_window_hwnd_with_cache(checked_hwnd(hwnd_value)?, None)
}

fn capture_window_hwnd_with_cache(
    hwnd: HWND,
    cache: Option<&Mutex<Option<CachedCaptureDib>>>,
) -> Result<Frame, Win32Error> {
    let mut rect = RECT::default();
    unsafe { GetClientRect(hwnd, &mut rect) }
        .map_err(|error| Win32Error::from(format!("GetClientRect failed: {error}")))?;

    let width = rect.right - rect.left;
    let height = rect.bottom - rect.top;
    if width <= 0 || height <= 0 {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidWindow,
            "window client area is empty",
        ));
    }
    let pixels = (width as u64) * (height as u64);
    if pixels > MAX_FRAME_PIXELS {
        return Err(Win32Error::new(
            Win32ErrorKind::LimitExceeded,
            format!("window client area exceeds {MAX_FRAME_PIXELS} pixels"),
        ));
    }

    let byte_len = (pixels * 4) as usize;
    let mut dib = CachedCaptureDib::acquire_or_create(hwnd, width, height, byte_len, cache)?;

    // PW_RENDERFULLCONTENT (0x2) is an undocumented compatibility flag; the
    // documented PrintWindow contract does not guarantee GPU/minimized output.
    let flags = PRINT_WINDOW_FLAGS(PW_CLIENTONLY.0 | 2);
    let captured = unsafe { PrintWindow(hwnd, dib.memory_dc.0, flags) }.as_bool();
    if !captured {
        if pixels <= MAX_CACHED_DIB_PIXELS
            && let Some(slot) = cache
            && let Ok(mut guard) = slot.try_lock()
        {
            // Force a clean clear if reused after a failed PrintWindow.
            dib.last_hwnd = 0;
            *guard = Some(dib);
        }
        return Err(Win32Error::new(
            Win32ErrorKind::CaptureFailed,
            "PrintWindow failed for the requested HWND",
        ));
    }

    // The DIB section owns this buffer; it remains valid while `dib` is alive.
    let bgra = unsafe { slice::from_raw_parts(dib.bitmap.bits.cast::<u8>(), byte_len) }.to_vec();
    if pixels <= MAX_CACHED_DIB_PIXELS
        && let Some(slot) = cache
        && let Ok(mut guard) = slot.try_lock()
    {
        *guard = Some(dib);
    }
    Ok(Frame {
        width: width as u32,
        height: height as u32,
        bgra,
    })
}

/// Post a left click to the deepest child HWND under a point in the requested
/// top-level window's client coordinates.
///
/// The operation is asynchronous: a successful return means Windows queued
/// the messages, not that the target application handled them.
pub fn click_window(hwnd_value: isize, x: i32, y: i32) -> Result<(), Win32Error> {
    click_window_with_validator(hwnd_value, x, y, |target, _point, _check_hit_test| {
        if unsafe { IsWindow(Some(target)) }.as_bool() {
            Ok(())
        } else {
            Err("message target window is invalid".into())
        }
    })
}

fn click_window_with_validator(
    hwnd_value: isize,
    x: i32,
    y: i32,
    validate: impl FnMut(HWND, POINT, bool) -> Result<(), String>,
) -> Result<(), Win32Error> {
    click_window_hwnd(checked_hwnd(hwnd_value)?, x, y, validate)
}

fn click_window_hwnd(
    hwnd: HWND,
    x: i32,
    y: i32,
    validate: impl FnMut(HWND, POINT, bool) -> Result<(), String>,
) -> Result<(), Win32Error> {
    let (width, height) = client_size(hwnd)?;
    if x < 0 || y < 0 || x >= width || y >= height || x > i16::MAX as i32 || y > i16::MAX as i32 {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidArgument,
            format!("client point ({x}, {y}) is outside the {width}x{height} client area"),
        ));
    }

    let (target, point) = child_at(hwnd, x, y)?;
    if point.x < 0 || point.y < 0 || point.x > i16::MAX as i32 || point.y > i16::MAX as i32 {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidArgument,
            "child client coordinate cannot be represented in a mouse message",
        ));
    }
    // WM_* mouse messages pack signed 16-bit client coordinates into LPARAM.
    let packed = ((point.y as u16 as u32) << 16) | (point.x as u16 as u32);
    let position = LPARAM(packed as isize);
    let validate = RefCell::new(validate);
    guarded_submit_with_recovery(
        [(WM_LBUTTONDOWN, WPARAM(1)), (WM_LBUTTONUP, WPARAM(0))],
        || validate.borrow_mut()(target, point, true),
        |(message, state)| {
            unsafe { PostMessageW(Some(target), message, state, position) }
                .map_err(|error| format!("PostMessageW failed: {error}"))
        },
        || {
            validate.borrow_mut()(target, point, false)?;
            unsafe { PostMessageW(Some(target), WM_LBUTTONUP, WPARAM(0), position) }
                .map_err(|error| format!("recovery PostMessageW(WM_LBUTTONUP) failed: {error}"))
        },
    )
    .map_err(submit_failure)
}

/// Post Unicode WM_CHAR messages to the currently focused descendant control.
///
/// This does not change focus. Applications using raw input or custom input
/// paths can still ignore posted character messages.
pub fn type_text(hwnd_value: isize, text: &str) -> Result<(), Win32Error> {
    let hwnd = HWND(hwnd_value as *mut c_void);
    type_text_with_validator(
        hwnd_value,
        text,
        |target| {
            if unsafe { IsWindow(Some(target)) }.as_bool()
                && unsafe { GetAncestor(target, GA_ROOT) } == hwnd
            {
                Ok(())
            } else {
                Err("message target window is invalid".into())
            }
        },
        false,
    )
}

/// `root_checked` lets the identity-backed backend skip the per-character
/// `GetAncestor(focus, GA_ROOT)` probe: `current_focus` already proved the
/// focus belongs to `hwnd`, and `identity.target` re-checks `GA_ROOT` before
/// the first character via `validate_target`.
fn type_text_with_validator(
    hwnd_value: isize,
    text: &str,
    validate: impl FnMut(HWND) -> Result<(), String>,
    root_checked: bool,
) -> Result<(), Win32Error> {
    type_text_hwnd(checked_hwnd(hwnd_value)?, text, validate, root_checked)
}

fn type_text_hwnd(
    hwnd: HWND,
    text: &str,
    mut validate: impl FnMut(HWND) -> Result<(), String>,
    root_checked: bool,
) -> Result<(), Win32Error> {
    // Every UTF-8 byte produces at most 1 UTF-16 code unit, so skip scanning
    // whenever `text.len() <= MAX_TEXT_UTF16_UNITS`.
    if text.len() > MAX_TEXT_UTF16_UNITS && text.encode_utf16().count() > MAX_TEXT_UTF16_UNITS {
        return Err(Win32Error::new(
            Win32ErrorKind::LimitExceeded,
            format!("text exceeds the {MAX_TEXT_UTF16_UNITS} UTF-16 unit limit"),
        ));
    }

    let (focus, thread_id) = current_focus(hwnd)?;
    let mut validated_once = false;
    guarded_submit(
        text.encode_utf16(),
        || {
            // Validate root/target identity first (which already checks IsWindow,
            // GetAncestor, and owner thread for both root and target), then read
            // focus directly from the cached thread ID without re-querying
            // GetWindowThreadProcessId or GetAncestor on every UTF-16 unit.
            let repeated = validated_once;
            if !repeated {
                validate(focus)?;
            }
            if !root_checked
                && (focus.0.is_null() || unsafe { GetAncestor(focus, GA_ROOT) } != hwnd)
            {
                return Err("message target window is invalid".into());
            }
            validated_once = true;
            let current = focus_in_thread(thread_id).map_err(|error| error.to_string())?;
            if current != focus {
                return Err("focused control changed during text submission".into());
            }
            if repeated {
                validate(focus)?;
            }
            Ok(())
        },
        |unit| {
            unsafe { PostMessageW(Some(focus), WM_CHAR, WPARAM(unit as usize), LPARAM(1)) }
                .map_err(|error| format!("PostMessageW(WM_CHAR) failed: {error}"))
        },
    )
    .map_err(submit_failure)
}

fn current_focus(hwnd: HWND) -> Result<(HWND, u32), Win32Error> {
    let thread_id = unsafe { GetWindowThreadProcessId(hwnd, None) };
    if thread_id == 0 {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidWindow,
            "target window thread is no longer available",
        ));
    }
    let focus = focus_in_thread(thread_id)?;
    if focus.0.is_null() || unsafe { GetAncestor(focus, GA_ROOT) } != hwnd {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidWindow,
            "target window has no focused descendant control",
        ));
    }
    Ok((focus, thread_id))
}

fn focus_in_thread(thread_id: u32) -> Result<HWND, Win32Error> {
    let mut thread_info = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    unsafe { GetGUIThreadInfo(thread_id, &mut thread_info) }.map_err(|error| {
        Win32Error::new(
            Win32ErrorKind::InputPostFailed,
            format!("could not read the target thread focus: {error}"),
        )
    })?;
    Ok(thread_info.hwndFocus)
}

fn child_at(hwnd: HWND, x: i32, y: i32) -> Result<(HWND, POINT), Win32Error> {
    let mut point = POINT { x, y };
    let mut parent = hwnd;
    loop {
        let child = unsafe {
            ChildWindowFromPointEx(
                parent,
                point,
                CWP_SKIPINVISIBLE | CWP_SKIPDISABLED | CWP_SKIPTRANSPARENT,
            )
        };
        if child == parent || child.0.is_null() {
            return Ok((parent, point));
        }
        unsafe { MapWindowPoints(Some(parent), Some(child), slice::from_mut(&mut point)) };
        parent = child;
    }
}

/// Fixed-capacity contact table: 10 active pointers (index 1..=256) with
/// O(1) lookup, no heap allocation, and cheap copy for transactional frames.
#[derive(Clone)]
struct TouchState {
    device: usize,
    active: [Option<ActiveTouch>; 257],
    active_ids: [u16; 10],
    active_len: usize,
}

impl Default for TouchState {
    fn default() -> Self {
        Self {
            device: 0,
            active: [None; 257],
            active_ids: [0; 10],
            active_len: 0,
        }
    }
}

impl TouchState {
    fn active_count(&self) -> usize {
        self.active_len
    }
    fn set_active(&mut self, pointer_id: u16, touch: ActiveTouch) {
        if self.active[pointer_id as usize].is_none() {
            debug_assert!(self.active_len < self.active_ids.len());
            if self.active_len < self.active_ids.len() {
                self.active_ids[self.active_len] = pointer_id;
                self.active_len += 1;
            }
        }
        self.active[pointer_id as usize] = Some(touch);
    }
    fn remove_active(&mut self, pointer_id: u16) {
        if self.active[pointer_id as usize].take().is_some()
            && let Some(pos) = self.active_ids[..self.active_len]
                .iter()
                .position(|&id| id == pointer_id)
        {
            self.active_len -= 1;
            self.active_ids[pos] = self.active_ids[self.active_len];
        }
    }
    #[cfg(test)]
    fn get(&self, pointer_id: u32) -> Option<&ActiveTouch> {
        self.active
            .get(pointer_id as usize)
            .and_then(Option::as_ref)
    }
    #[cfg(test)]
    fn contains(&self, pointer_id: u32) -> bool {
        self.get(pointer_id).is_some()
    }
    #[cfg(test)]
    fn insert(&mut self, pointer_id: u32, touch: ActiveTouch) {
        self.set_active(pointer_id as u16, touch);
    }
    fn clear(&mut self) {
        for &id in &self.active_ids[..self.active_len] {
            self.active[id as usize] = None;
        }
        self.active_len = 0;
    }
    fn iter(&self) -> impl Iterator<Item = (u32, &ActiveTouch)> {
        self.active_ids[..self.active_len].iter().filter_map(|&id| {
            self.active[id as usize]
                .as_ref()
                .map(|touch| (u32::from(id), touch))
        })
    }
}

#[derive(Clone, Copy)]
struct ActiveTouch {
    slot: u32,
    x: i32,
    y: i32,
}

fn allocate_touch_slot(used_slots: u16) -> Option<u32> {
    let available = (!used_slots) & 0x03ff;
    (available != 0).then_some(available.trailing_zeros())
}

struct ThreadDpiAwareness(*mut c_void);

impl ThreadDpiAwareness {
    fn per_monitor_v2() -> Result<Self, Win32Error> {
        let previous = unsafe { SetThreadDpiAwarenessContext((-4_isize) as *mut c_void) };
        if previous.is_null() {
            return Err(Win32Error::new(
                Win32ErrorKind::SystemCall,
                "SetThreadDpiAwarenessContext failed",
            ));
        }
        Ok(Self(previous))
    }
}

impl Drop for ThreadDpiAwareness {
    fn drop(&mut self) {
        unsafe {
            SetThreadDpiAwarenessContext(self.0);
        }
    }
}

#[link(name = "user32")]
unsafe extern "system" {
    fn SetThreadDpiAwarenessContext(context: *mut c_void) -> *mut c_void;
}

/// Serializes all synthetic touch frames through one desktop pointer device.
#[derive(Default)]
pub struct TouchInjector {
    state: Mutex<TouchState>,
    active_count: CachePadded<AtomicUsize>,
}

pub struct WindowsBackend {
    touch: TouchInjector,
    windows: Mutex<HashMap<WindowId, WindowIdentity>>,
    window_registry_update: Mutex<()>,
    window_property: std::sync::Arc<[u16]>,
    capture_dib: Mutex<Option<CachedCaptureDib>>,
}

impl Default for WindowsBackend {
    fn default() -> Self {
        Self {
            touch: TouchInjector::default(),
            windows: Mutex::default(),
            window_registry_update: Mutex::default(),
            window_property: format!("MultiCU.WindowIdentity.{}", uuid::Uuid::new_v4())
                .encode_utf16()
                .chain(Some(0))
                .collect::<Vec<_>>()
                .into(),
            capture_dib: Mutex::default(),
        }
    }
}

impl WindowsBackend {
    fn window_guard(&self, window_id: &WindowId) -> Result<WindowIdentityGuard, BackendError> {
        let identity = {
            let registry = self
                .windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(handle) = registry.get(window_id) else {
                return Err(BackendError::new(
                    BackendErrorKind::InvalidWindow,
                    "window_id is unknown or expired; list windows again",
                ));
            };
            handle.guard()?
        };
        if let Err(error) = identity.validate() {
            self.retire_window_id(window_id, &identity);
            return Err(error);
        }
        Ok(identity)
    }

    fn retire_window_id(&self, window_id: &WindowId, identity: &WindowIdentityGuard) {
        let _update = self
            .window_registry_update
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut registry = self
            .windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let retired = if registry
            .get(window_id)
            .is_some_and(|current| current.snapshot_guard().same_instance(identity))
        {
            registry.remove(window_id)
        } else {
            None
        };
        drop(registry);
        drop(retired);
    }

    fn with_window<T>(
        &self,
        window_id: &WindowId,
        action: impl FnOnce(&WindowIdentityGuard) -> Result<T, BackendError>,
    ) -> Result<T, BackendError> {
        let identity = self.window_guard(window_id)?;
        let result = action(&identity);
        if matches!(
            result,
            Err(BackendError {
                kind: BackendErrorKind::InvalidWindow,
                ..
            })
        ) {
            let error = result.err().expect("matched error");
            self.retire_window_id(window_id, &identity);
            return Err(error);
        }
        result
    }
}

fn submit_failure(error: GuardedSubmitError) -> Win32Error {
    let kind = if error.submission_outcome_unknown {
        Win32ErrorKind::PartialSubmission
    } else {
        Win32ErrorKind::InvalidWindow
    };
    let message = if error.submission_outcome_unknown {
        format!(
            "partial submission: {} message(s) returned success, {} submission call(s) were attempted; target delivery is unknown ({})",
            error.submitted, error.attempted, error.reason
        )
    } else {
        format!(
            "window identity invalidated before message submission: {}",
            error.reason
        )
    };
    let mut win32_error = Win32Error::new(kind, message);
    win32_error.submitted = error.submitted;
    win32_error.attempted = error.attempted;
    win32_error.submission_outcome_unknown = error.submission_outcome_unknown;
    win32_error
}

fn validate_target(
    identity: &WindowIdentityGuard,
    target: HWND,
    target_identity: &mut Option<WindowTargetIdentity>,
) -> Result<(), String> {
    if let Some(existing) = target_identity.as_ref() {
        if existing.hwnd() != target {
            return Err("message target changed during submission".into());
        }
        return existing.validate();
    }
    // `identity.target(target)` already validates both root and target.
    *target_identity = Some(identity.target(target)?);
    Ok(())
}

fn operation_availability(operation: Operation) -> Availability {
    match operation {
        Operation::ListWindows => Availability::Supported,
        Operation::CaptureWindow
        | Operation::ClickWindow
        | Operation::TypeText
        | Operation::InjectTouchFrame => Availability::Conditional,
    }
}

impl crate::backend::ComputerBackend for WindowsBackend {
    fn capability_availability(&self, operation: Operation) -> Option<Availability> {
        Some(operation_availability(operation))
    }

    #[cfg(feature = "wgc")]
    fn start_capture(
        &self,
        window_id: &WindowId,
        max_pixels: u64,
    ) -> Result<Box<dyn crate::backend::FrameCapture>, BackendError> {
        let identity = self.window_guard(window_id)?;
        let capture =
            crate::media::wgc::WgcCapture::start(identity.hwnd, max_pixels).map_err(|error| {
                BackendError::new(BackendErrorKind::ResourceUnavailable, error.to_string())
            })?;
        identity.validate()?;
        Ok(Box::new(GuardedWgcCapture {
            capture: Some(capture),
            identity,
        }))
    }

    fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        // Five static entries; `computer.status` serializes them on every call,
        // so build once and hand out the shared slice.
        static CACHED: OnceLock<std::sync::Arc<[Capability]>> = OnceLock::new();
        std::sync::Arc::clone(CACHED.get_or_init(|| {
            [
                Capability {
                    operation: Operation::ListWindows,
                    availability: operation_availability(Operation::ListWindows),
                    execution_path: ExecutionPath::WindowEnumeration,
                    effects: vec![SideEffect::RegistersWindowIdentityProperty],
                    delivery: DeliverySemantics::Snapshot,
                    limits: None,
                },
                Capability {
                    operation: Operation::CaptureWindow,
                    availability: operation_availability(Operation::CaptureWindow),
                    execution_path: ExecutionPath::PrintWindow,
                    effects: vec![],
                    delivery: DeliverySemantics::Snapshot,
                    limits: Some(CapabilityLimits {
                        max_frame_pixels: Some(MAX_FRAME_PIXELS as u32),
                        ..Default::default()
                    }),
                },
                Capability {
                    operation: Operation::ClickWindow,
                    availability: operation_availability(Operation::ClickWindow),
                    execution_path: ExecutionPath::WindowMessages,
                    effects: vec![SideEffect::EnqueuesWindowMessages],
                    delivery: DeliverySemantics::MessagesQueued,
                    limits: None,
                },
                Capability {
                    operation: Operation::TypeText,
                    availability: operation_availability(Operation::TypeText),
                    execution_path: ExecutionPath::WindowMessages,
                    effects: vec![SideEffect::EnqueuesWindowMessages],
                    delivery: DeliverySemantics::MessagesQueued,
                    limits: Some(CapabilityLimits {
                        max_text_utf16_units: Some(MAX_TEXT_UTF16_UNITS as u32),
                        ..Default::default()
                    }),
                },
                Capability {
                    operation: Operation::InjectTouchFrame,
                    availability: operation_availability(Operation::InjectTouchFrame),
                    execution_path: ExecutionPath::SyntheticDesktopTouch,
                    effects: vec![
                        SideEffect::AffectsInteractiveDesktop,
                        SideEffect::MayActivateWindow,
                    ],
                    delivery: DeliverySemantics::ApiAccepted,
                    limits: Some(CapabilityLimits {
                        max_contacts: Some(10),
                        max_pointer_id: Some(256),
                        ..Default::default()
                    }),
                },
            ]
            .into()
        }))
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        let raw_windows = list_windows().map_err(BackendError::from)?;
        // Serialize only list/reconciliation calls. No capture or input call
        // takes this lock, and Win32 identity checks stay outside the registry
        // mutex so they cannot block registry readers.
        let _update = self
            .window_registry_update
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = self
            .windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(id, handle)| (id.clone(), handle.snapshot_guard()))
            .collect::<Vec<_>>();
        let raw_keys = raw_windows
            .iter()
            .map(|window| (window.hwnd, window.process_id))
            .collect::<std::collections::HashSet<_>>();
        // Single-pass reconciliation consuming `snapshot` by value: eliminates the
        // intermediate `live_instances` HashSet and avoids redundant WindowId clones.
        let mut existing_by_key = HashMap::with_capacity(snapshot.len().min(raw_windows.len()));
        let mut retired_ids = Vec::new();
        for (id, handle) in snapshot {
            let key = (handle.hwnd, handle.process_id());
            if raw_keys.contains(&key) && handle.validate().is_ok() {
                existing_by_key.entry(key).or_insert(id);
            } else {
                retired_ids.push(id);
            }
        }
        let mut prepared = Vec::with_capacity(raw_windows.len());
        for raw in raw_windows {
            let existing_id = existing_by_key.remove(&(raw.hwnd, raw.process_id));
            let (window_id, identity) = if let Some(existing_id) = existing_id {
                (existing_id, None)
            } else {
                let window_id = WindowId::new(uuid::Uuid::new_v4().to_string());
                let identity = Some(WindowIdentity::register(
                    raw.hwnd,
                    raw.process_id,
                    self.window_property.clone(),
                ));
                (window_id, identity)
            };
            prepared.push((
                WindowInfo {
                    window_id,
                    title: raw.title,
                    process_id: raw.process_id,
                },
                identity,
            ));
        }

        let mut registry = self
            .windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let retired = retired_ids
            .into_iter()
            .filter_map(|id| registry.remove(&id))
            .collect::<Vec<_>>();
        let mut windows = Vec::with_capacity(prepared.len());
        for (info, identity) in prepared {
            if let Some(identity) = identity {
                registry.insert(info.window_id.clone(), identity);
            }
            windows.push(info);
        }
        drop(registry);
        drop(retired);
        Ok(windows)
    }

    fn capture_window(&self, window_id: &WindowId) -> Result<Frame, BackendError> {
        self.with_window(window_id, |identity| {
            capture_window_hwnd_with_cache(HWND(identity.hwnd as *mut _), Some(&self.capture_dib))
                .map_err(BackendError::from)
        })
    }

    fn click_window(&self, window_id: &WindowId, x: i32, y: i32) -> Result<(), BackendError> {
        self.with_window(window_id, |identity| {
            let _operation = identity
                .operation_lock()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut target_identity = None;
            click_window_hwnd(
                HWND(identity.hwnd as *mut _),
                x,
                y,
                |target, point, check_hit_test| {
                    validate_target(identity, target, &mut target_identity)?;
                    if !check_hit_test {
                        return Ok(());
                    }
                    let current_hit = child_at(HWND(identity.hwnd as *mut _), x, y)
                        .map(|(current_target, current_point)| {
                            (current_target.0 as isize, current_point.x, current_point.y)
                        })
                        .map_err(|error| error.to_string());
                    validate_stable_hit(&(target.0 as isize, point.x, point.y), current_hit)
                },
            )
            .map_err(BackendError::from)
        })
    }

    fn type_text(&self, window_id: &WindowId, text: &str) -> Result<(), BackendError> {
        self.with_window(window_id, |identity| {
            let _operation = identity
                .operation_lock()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut target_identity = None;
            type_text_hwnd(
                HWND(identity.hwnd as *mut _),
                text,
                |target| validate_target(identity, target, &mut target_identity),
                true,
            )
            .map_err(BackendError::from)
        })
    }

    fn inject_touch_frame(&self, contacts: &[TouchContact]) -> Result<usize, BackendError> {
        self.touch
            .inject_frame(contacts)
            .map_err(BackendError::from)
    }

    fn active_touch_count(&self) -> usize {
        self.touch.active_count()
    }

    fn release_touches(&self) -> Result<(), BackendError> {
        self.touch
            .release_all()
            .map(|_| ())
            .map_err(BackendError::from)
    }

    fn reset_touch_device(&self) {
        self.touch.reset_device();
    }
}

#[cfg(feature = "wgc")]
struct GuardedWgcCapture {
    capture: Option<crate::media::wgc::WgcCapture>,
    identity: WindowIdentityGuard,
}

#[cfg(feature = "wgc")]
impl crate::backend::FrameCapture for GuardedWgcCapture {
    fn mailbox(&self) -> std::sync::Arc<crate::media::LatestFrameMailbox> {
        let mailbox = self
            .capture
            .as_ref()
            .expect("capture already stopped")
            .mailbox();
        if self.identity.validate().is_err() {
            mailbox.close();
        }
        mailbox
    }
    fn stop(&mut self) -> Result<(), BackendError> {
        if let Some(capture) = self.capture.take() {
            capture.stop().map_err(|error| {
                BackendError::new(BackendErrorKind::PlatformFailure, error.to_string())
            })?;
        }
        Ok(())
    }
}

impl From<Win32Error> for BackendError {
    fn from(error: Win32Error) -> Self {
        let kind = match error.kind {
            Win32ErrorKind::InvalidWindow => BackendErrorKind::InvalidWindow,
            Win32ErrorKind::InvalidArgument | Win32ErrorKind::LimitExceeded => {
                BackendErrorKind::InvalidArgument
            }
            Win32ErrorKind::CaptureFailed => BackendErrorKind::ResourceUnavailable,
            Win32ErrorKind::PartialSubmission => BackendErrorKind::PartialExecution,
            Win32ErrorKind::SystemCall | Win32ErrorKind::InputPostFailed => {
                BackendErrorKind::PlatformFailure
            }
        };
        let backend_error = BackendError::new(kind, error.to_string());
        match error.kind {
            Win32ErrorKind::PartialSubmission => backend_error.with_execution(ExecutionProgress {
                outcome: ExecutionOutcome::PartialOrUnknown,
                submitted: error.submitted,
                attempted: error.attempted,
            }),
            Win32ErrorKind::InvalidWindow if error.attempted == 0 => {
                backend_error.with_execution(ExecutionProgress {
                    outcome: ExecutionOutcome::NotSubmitted,
                    submitted: 0,
                    attempted: 0,
                })
            }
            _ => backend_error,
        }
    }
}

/// Per-frame sparse mutation of one active pointer; only the contacts named by
/// the frame are overlaid, so unchanged pointers stay in the committed table.
#[derive(Clone, Copy)]
enum ActiveOverlay {
    Present(ActiveTouch),
    Removed,
}

impl TouchInjector {
    pub fn inject_frame(&self, contacts: &[TouchContact]) -> Result<usize, Win32Error> {
        if contacts.is_empty() || contacts.len() > 10 {
            return Err(Win32Error::new(
                Win32ErrorKind::InvalidArgument,
                "a touch frame must contain between 1 and 10 contacts",
            ));
        }
        let _dpi_awareness = ThreadDpiAwareness::per_monitor_v2()?;
        let bounds = virtual_desktop_bounds();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Compact stack buffers (< 2 KiB total, avoiding Windows >4 KiB __chkstk):
        // - `seen`: 256-bit bitset for pointer_id 1..=256 (indexed by pointer_id - 1)
        // - `pending`: at most 10 unique mutations since contacts.len() <= 10
        // - `frame`: uninitialized slots written strictly for 0..frame_len
        let mut seen = [0u64; 4];
        let mut pending = [(0u16, ActiveOverlay::Removed); 10];
        let mut pending_len = 0_usize;
        let mut frame = [const { MaybeUninit::<POINTER_TYPE_INFO>::uninit() }; 10];
        let mut frame_len = 0_usize;
        let mut used_slots = 0_u16;
        for (_, active) in state.iter() {
            used_slots |= 1_u16 << active.slot;
        }

        for contact in contacts {
            if contact.pointer_id == 0 || contact.pointer_id > 256 {
                return Err(Win32Error::new(
                    Win32ErrorKind::InvalidArgument,
                    "pointer_id must be unique within the frame and in the range 1..=256",
                ));
            }
            let bit_idx = (contact.pointer_id - 1) as usize;
            let word = bit_idx >> 6;
            let mask = 1_u64 << (bit_idx & 63);
            if (seen[word] & mask) != 0 {
                return Err(Win32Error::new(
                    Win32ErrorKind::InvalidArgument,
                    "pointer_id must be unique within the frame and in the range 1..=256",
                ));
            }
            seen[word] |= mask;
            if !bounds.contains(contact.x, contact.y) {
                return Err(Win32Error::new(
                    Win32ErrorKind::InvalidArgument,
                    "touch coordinates must fall inside the virtual desktop",
                ));
            }
            // Because `seen` rejects duplicate pointer IDs within the frame,
            // `state.active[pointer_id]` is always the exact prior state.
            let committed = state.active[contact.pointer_id as usize];
            let slot = match contact.action {
                TouchAction::Down if committed.is_some() => {
                    return Err(Win32Error::new(
                        Win32ErrorKind::InvalidArgument,
                        "pointer is already down",
                    ));
                }
                TouchAction::Down => {
                    let slot = allocate_touch_slot(used_slots).ok_or_else(|| {
                        Win32Error::new(
                            Win32ErrorKind::LimitExceeded,
                            "at most 10 touch contacts may be active",
                        )
                    })?;
                    used_slots |= 1_u16 << slot;
                    pending[pending_len] = (
                        contact.pointer_id as u16,
                        ActiveOverlay::Present(ActiveTouch {
                            slot,
                            x: contact.x,
                            y: contact.y,
                        }),
                    );
                    pending_len += 1;
                    slot
                }
                TouchAction::Move => {
                    let Some(active) = committed else {
                        return Err(Win32Error::new(
                            Win32ErrorKind::InvalidArgument,
                            "move requires an active pointer",
                        ));
                    };
                    pending[pending_len] = (
                        contact.pointer_id as u16,
                        ActiveOverlay::Present(ActiveTouch {
                            slot: active.slot,
                            x: contact.x,
                            y: contact.y,
                        }),
                    );
                    pending_len += 1;
                    active.slot
                }
                TouchAction::Up => {
                    let Some(previous) = committed else {
                        return Err(Win32Error::new(
                            Win32ErrorKind::InvalidArgument,
                            "up requires an active pointer",
                        ));
                    };
                    if (previous.x, previous.y) != (contact.x, contact.y) {
                        return Err(Win32Error::new(
                            Win32ErrorKind::InvalidArgument,
                            "up coordinates must match the last accepted pointer location",
                        ));
                    }
                    pending[pending_len] = (contact.pointer_id as u16, ActiveOverlay::Removed);
                    pending_len += 1;
                    previous.slot
                }
            };
            let mapped = TouchContact {
                pointer_id: slot,
                ..*contact
            };
            frame[frame_len].write(touch_info(mapped, bounds, slot));
            frame_len += 1;
        }
        // Submit unchanged active contacts in the same frame so the injected
        // device maintains one coherent desktop contact set across MCP calls.
        for (pointer_id, active) in state.iter() {
            let bit_idx = (pointer_id - 1) as usize;
            if (seen[bit_idx >> 6] & (1_u64 << (bit_idx & 63))) == 0 {
                if frame_len == 10 {
                    return Err(Win32Error::new(
                        Win32ErrorKind::LimitExceeded,
                        "the complete injected frame cannot exceed 10 pointer entries; release contacts before adding new ones",
                    ));
                }
                frame[frame_len].write(touch_info(
                    TouchContact {
                        pointer_id,
                        action: TouchAction::Move,
                        x: active.x,
                        y: active.y,
                    },
                    bounds,
                    active.slot,
                ));
                frame_len += 1;
            }
        }

        if state.device == 0 {
            let device =
                unsafe { CreateSyntheticPointerDevice(PT_TOUCH, 10, POINTER_FEEDBACK_NONE) }
                    .map_err(|error| {
                        Win32Error::new(
                            Win32ErrorKind::SystemCall,
                            format!("CreateSyntheticPointerDevice failed: {error}"),
                        )
                    })?;
            state.device = device.0 as usize;
        }
        let device = HSYNTHETICPOINTERDEVICE(state.device as *mut _);
        assert!(frame_len <= 10);
        // SAFETY: Every element in `0..frame_len` was initialized via `.write(...)`
        // and `frame_len <= 10 == frame.len()`.
        let frame_slice = unsafe {
            slice::from_raw_parts(frame.as_ptr().cast::<POINTER_TYPE_INFO>(), frame_len)
        };
        unsafe { InjectSyntheticPointerInput(device, frame_slice) }.map_err(|error| {
            Win32Error::new(
                Win32ErrorKind::InputPostFailed,
                format!("InjectSyntheticPointerInput failed: {error}"),
            )
        })?;
        for &(id, overlay) in &pending[..pending_len] {
            match overlay {
                ActiveOverlay::Present(active) => state.set_active(id, active),
                ActiveOverlay::Removed => state.remove_active(id),
            }
        }
        let count = state.active_count();
        self.active_count.0.store(count, Ordering::Relaxed);
        Ok(count)
    }

    pub fn active_count(&self) -> usize {
        self.active_count.0.load(Ordering::Relaxed)
    }

    pub fn release_all(&self) -> Result<usize, Win32Error> {
        let mut contacts = [TouchContact {
            pointer_id: 0,
            action: TouchAction::Up,
            x: 0,
            y: 0,
        }; 10];
        let mut len = 0usize;
        {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (pointer_id, active) in state.iter() {
                contacts[len] = TouchContact {
                    pointer_id,
                    action: TouchAction::Up,
                    x: active.x,
                    y: active.y,
                };
                len += 1;
            }
        }
        if len == 0 {
            return Ok(0);
        }
        self.inject_frame(&contacts[..len])?;
        Ok(0)
    }

    /// Destroying the synthetic device causes Windows to cancel its contacts.
    pub fn reset_device(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.device != 0 {
            unsafe {
                DestroySyntheticPointerDevice(HSYNTHETICPOINTERDEVICE(state.device as *mut _));
            }
        }
        state.device = 0;
        state.clear();
        self.active_count.0.store(0, Ordering::Relaxed);
    }
}

impl Drop for TouchInjector {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.device != 0 {
            unsafe {
                DestroySyntheticPointerDevice(HSYNTHETICPOINTERDEVICE(state.device as *mut _));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VirtualDesktop {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

impl VirtualDesktop {
    fn contains(self, x: i32, y: i32) -> bool {
        x >= self.left
            && y >= self.top
            && x < self.left.saturating_add(self.width)
            && y < self.top.saturating_add(self.height)
    }
}

#[cfg(test)]
const VIRTUAL_DESKTOP_CACHE_TTL: Duration = Duration::from_millis(500);
const VIRTUAL_DESKTOP_CACHE_TTL_MS: u64 = 500;

#[cfg(test)]
struct CachedVirtualDesktop {
    fetched_at: Instant,
    bounds: VirtualDesktop,
}

#[inline]
fn pack_i32_pair(a: i32, b: i32) -> u64 {
    (u64::from(a as u32) << 32) | u64::from(b as u32)
}

#[inline]
fn unpack_i32_pair(packed: u64) -> (i32, i32) {
    ((packed >> 32) as u32 as i32, packed as u32 as i32)
}

struct AtomicVirtualDesktopCache {
    seq: AtomicU64,
    fetched_ms_plus_one: AtomicU64,
    left_top: AtomicU64,
    width_height: AtomicU64,
    refresh_lock: Mutex<()>,
}

impl AtomicVirtualDesktopCache {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            fetched_ms_plus_one: AtomicU64::new(0),
            left_top: AtomicU64::new(0),
            width_height: AtomicU64::new(0),
            refresh_lock: Mutex::new(()),
        }
    }

    #[inline]
    fn try_read(&self, now_ms: u64) -> Option<VirtualDesktop> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let fetched = self.fetched_ms_plus_one.load(Ordering::Relaxed);
        if fetched == 0 {
            return None;
        }
        let fetched_ms = fetched - 1;
        if now_ms.saturating_sub(fetched_ms) >= VIRTUAL_DESKTOP_CACHE_TTL_MS {
            return None;
        }
        let lt = self.left_top.load(Ordering::Relaxed);
        let wh = self.width_height.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != s1 {
            return None;
        }
        let (left, top) = unpack_i32_pair(lt);
        let (width, height) = unpack_i32_pair(wh);
        Some(VirtualDesktop {
            left,
            top,
            width,
            height,
        })
    }

    fn get_or_refresh(
        &self,
        now_ms: u64,
        fetch: impl FnOnce() -> VirtualDesktop,
    ) -> VirtualDesktop {
        if let Some(bounds) = self.try_read(now_ms) {
            return bounds;
        }
        let _guard = self
            .refresh_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(bounds) = self.try_read(now_ms) {
            return bounds;
        }
        let bounds = fetch();
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Release);
        fence(Ordering::Release);
        self.left_top
            .store(pack_i32_pair(bounds.left, bounds.top), Ordering::Relaxed);
        self.width_height
            .store(pack_i32_pair(bounds.width, bounds.height), Ordering::Relaxed);
        self.fetched_ms_plus_one
            .store(now_ms.saturating_add(1), Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
        bounds
    }
}

fn desktop_clock_ms(now: Instant) -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(|| now);
    u64::try_from(now.saturating_duration_since(origin).as_millis()).unwrap_or(u64::MAX - 1)
}

fn fetch_virtual_desktop_bounds() -> VirtualDesktop {
    VirtualDesktop {
        left: unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) },
        top: unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) },
        width: unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) },
        height: unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) },
    }
}

#[cfg(test)]
fn virtual_desktop_bounds_cached(
    cache: &Mutex<Option<CachedVirtualDesktop>>,
    now: Instant,
    fetch: impl FnOnce() -> VirtualDesktop,
) -> VirtualDesktop {
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = guard.as_ref()
        && now.saturating_duration_since(entry.fetched_at) < VIRTUAL_DESKTOP_CACHE_TTL
    {
        return entry.bounds;
    }
    let bounds = fetch();
    *guard = Some(CachedVirtualDesktop {
        fetched_at: now,
        bounds,
    });
    bounds
}

fn virtual_desktop_bounds() -> VirtualDesktop {
    static CACHE: AtomicVirtualDesktopCache = AtomicVirtualDesktopCache::new();
    let now_ms = desktop_clock_ms(Instant::now());
    CACHE.get_or_refresh(now_ms, fetch_virtual_desktop_bounds)
}

fn touch_info(contact: TouchContact, bounds: VirtualDesktop, slot: u32) -> POINTER_TYPE_INFO {
    let flags = match contact.action {
        TouchAction::Down => {
            POINTER_FLAG_DOWN
                | POINTER_FLAG_INRANGE
                | POINTER_FLAG_INCONTACT
                | POINTER_FLAG_CONFIDENCE
        }
        TouchAction::Move => {
            POINTER_FLAG_UPDATE
                | POINTER_FLAG_INRANGE
                | POINTER_FLAG_INCONTACT
                | POINTER_FLAG_CONFIDENCE
        }
        TouchAction::Up => POINTER_FLAG_UP,
    };
    // InjectSyntheticPointerInput expects pixel positions relative to the
    // virtual desktop's top-left, even when a monitor has negative coordinates.
    let x = contact.x - bounds.left;
    let y = contact.y - bounds.top;
    let point = POINT { x, y };
    let area = RECT {
        left: x.saturating_sub(2),
        top: y.saturating_sub(2),
        right: x.saturating_add(2),
        bottom: y.saturating_add(2),
    };
    let touch = POINTER_TOUCH_INFO {
        pointerInfo: POINTER_INFO {
            pointerType: PT_TOUCH,
            pointerId: slot,
            pointerFlags: flags,
            ptPixelLocation: point,
            ptPixelLocationRaw: point,
            ..Default::default()
        },
        touchFlags: 0,
        touchMask: windows::Win32::UI::WindowsAndMessaging::TOUCH_MASK_CONTACTAREA
            | windows::Win32::UI::WindowsAndMessaging::TOUCH_MASK_ORIENTATION
            | windows::Win32::UI::WindowsAndMessaging::TOUCH_MASK_PRESSURE,
        rcContact: area,
        rcContactRaw: area,
        orientation: 90,
        pressure: 512,
    };
    POINTER_TYPE_INFO {
        r#type: PT_TOUCH,
        Anonymous: POINTER_TYPE_INFO_0 { touchInfo: touch },
    }
}

fn checked_hwnd(hwnd_value: isize) -> Result<HWND, Win32Error> {
    if hwnd_value == 0 {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidWindow,
            "HWND must be non-zero",
        ));
    }
    let hwnd = HWND(hwnd_value as *mut c_void);
    if !unsafe { IsWindow(Some(hwnd)) }.as_bool() {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidWindow,
            "HWND is invalid or no longer exists",
        ));
    }
    Ok(hwnd)
}

fn client_size(hwnd: HWND) -> Result<(i32, i32), Win32Error> {
    let mut rect = RECT::default();
    unsafe { GetClientRect(hwnd, &mut rect) }
        .map_err(|error| Win32Error::from(format!("GetClientRect failed: {error}")))?;
    let width = rect.right - rect.left;
    let height = rect.bottom - rect.top;
    if width <= 0 || height <= 0 {
        return Err(Win32Error::new(
            Win32ErrorKind::InvalidWindow,
            "window client area is empty",
        ));
    }
    Ok((width, height))
}

#[cfg(test)]
mod touch_slot_tests {
    use super::{
        ActiveTouch, TouchAction, TouchContact, TouchInjector, Win32ErrorKind, allocate_touch_slot,
    };

    #[test]
    fn first_free_slot_is_selected_without_allocating() {
        assert_eq!(allocate_touch_slot(0), Some(0));
        assert_eq!(allocate_touch_slot(0b0000_0111), Some(3));
        assert_eq!(allocate_touch_slot(0x03ff), None);
    }

    #[test]
    fn full_frame_replacement_is_rejected_without_changing_active_contacts() {
        let injector = TouchInjector::default();
        let bounds = super::virtual_desktop_bounds();
        {
            let mut state = injector.state.lock().unwrap();
            for id in 1..=10u32 {
                state.insert(
                    id,
                    ActiveTouch {
                        slot: id - 1,
                        x: bounds.left,
                        y: bounds.top,
                    },
                );
            }
        }
        let contacts = [
            TouchContact {
                pointer_id: 1,
                action: TouchAction::Up,
                x: bounds.left,
                y: bounds.top,
            },
            TouchContact {
                pointer_id: 11,
                action: TouchAction::Down,
                x: bounds.left,
                y: bounds.top,
            },
        ];
        let error = injector.inject_frame(&contacts).unwrap_err();
        assert_eq!(error.kind, Win32ErrorKind::LimitExceeded);
        let state = injector.state.lock().unwrap();
        assert_eq!(state.active_count(), 10);
        assert!(state.contains(1));
        assert!(!state.contains(11));
        assert_eq!(state.device, 0);
    }

    #[test]
    fn invalid_later_contact_does_not_commit_an_earlier_move() {
        let injector = TouchInjector::default();
        let bounds = super::virtual_desktop_bounds();
        let (x, y) = (bounds.left, bounds.top);
        injector
            .state
            .lock()
            .unwrap()
            .insert(1, ActiveTouch { slot: 0, x, y });
        let contacts = [
            TouchContact {
                pointer_id: 1,
                action: TouchAction::Move,
                x: x + 1,
                y,
            },
            TouchContact {
                pointer_id: 1,
                action: TouchAction::Up,
                x: x + 1,
                y,
            },
        ];
        assert_eq!(
            injector.inject_frame(&contacts).unwrap_err().kind,
            Win32ErrorKind::InvalidArgument
        );
        let state = injector.state.lock().unwrap();
        let active = state.get(1).unwrap();
        assert_eq!((active.x, active.y), (x, y));
        assert_eq!(state.device, 0);
    }

    #[test]
    fn virtual_desktop_bounds_cache_reuses_within_ttl_and_refreshes_after() {
        use std::sync::Mutex;
        use std::time::Instant;

        use super::{VIRTUAL_DESKTOP_CACHE_TTL, VirtualDesktop, virtual_desktop_bounds_cached};

        let cache = Mutex::new(None);
        let start = Instant::now();
        let first_bounds = VirtualDesktop {
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
        };
        let second_bounds = VirtualDesktop {
            left: -1920,
            top: 0,
            width: 3840,
            height: 1080,
        };
        let mut fetches = 0usize;

        let got1 = virtual_desktop_bounds_cached(&cache, start, || {
            fetches += 1;
            first_bounds
        });
        assert_eq!(got1, first_bounds);
        assert_eq!(fetches, 1);

        let got2 =
            virtual_desktop_bounds_cached(&cache, start + VIRTUAL_DESKTOP_CACHE_TTL / 2, || {
                fetches += 1;
                second_bounds
            });
        assert_eq!(got2, first_bounds);
        assert_eq!(fetches, 1);

        let got3 = virtual_desktop_bounds_cached(&cache, start + VIRTUAL_DESKTOP_CACHE_TTL, || {
            fetches += 1;
            second_bounds
        });
        assert_eq!(got3, second_bounds);
        assert_eq!(fetches, 2);
    }

    #[test]
    fn cached_capture_dib_reuses_same_window_and_clears_when_switching_windows() {
        use std::sync::Mutex;
        use windows::Win32::Foundation::HWND;

        let hwnd1 = HWND(0x1001 as *mut std::ffi::c_void);
        let hwnd2 = HWND(0x2002 as *mut std::ffi::c_void);
        let byte_len = 32 * 24 * 4;
        let cache = Mutex::new(None);

        let dib1 =
            super::CachedCaptureDib::acquire_or_create(hwnd1, 32, 24, byte_len, Some(&cache))
                .unwrap();
        let first_bits = dib1.bitmap.bits as usize;
        unsafe {
            std::slice::from_raw_parts_mut(dib1.bitmap.bits.cast::<u8>(), byte_len).fill(0x5A);
        }
        *cache.lock().unwrap() = Some(dib1);

        let dib1_again =
            super::CachedCaptureDib::acquire_or_create(hwnd1, 32, 24, byte_len, Some(&cache))
                .unwrap();
        assert_eq!(dib1_again.bitmap.bits as usize, first_bits);
        assert_eq!(dib1_again.last_hwnd, hwnd1.0 as isize);
        *cache.lock().unwrap() = Some(dib1_again);

        let dib2 =
            super::CachedCaptureDib::acquire_or_create(hwnd2, 32, 24, byte_len, Some(&cache))
                .unwrap();
        assert_eq!(dib2.bitmap.bits as usize, first_bits);
        assert_eq!(dib2.last_hwnd, hwnd2.0 as isize);
        let cleared =
            unsafe { std::slice::from_raw_parts(dib2.bitmap.bits.cast::<u8>(), byte_len) };
        assert!(cleared.iter().all(|&b| b == 0));
        *cache.lock().unwrap() = Some(dib2);

        let dib3 = super::CachedCaptureDib::acquire_or_create(
            hwnd2,
            64,
            16,
            64 * 16 * 4,
            Some(&cache),
        )
        .unwrap();
        assert_eq!((dib3.width, dib3.height), (64, 16));
    }

    #[test]
    fn atomic_virtual_desktop_cache_preserves_negative_coordinates_and_ttl() {
        use super::{AtomicVirtualDesktopCache, VIRTUAL_DESKTOP_CACHE_TTL_MS, VirtualDesktop};

        let cache = AtomicVirtualDesktopCache::new();
        let negative_bounds = VirtualDesktop {
            left: -2560,
            top: -1440,
            width: 5120,
            height: 2880,
        };
        let refreshed_bounds = VirtualDesktop {
            left: -1920,
            top: -1080,
            width: 3840,
            height: 2160,
        };
        let mut fetches = 0usize;

        let got1 = cache.get_or_refresh(100, || {
            fetches += 1;
            negative_bounds
        });
        assert_eq!(got1, negative_bounds);
        assert_eq!(fetches, 1);

        let got2 = cache.get_or_refresh(100 + VIRTUAL_DESKTOP_CACHE_TTL_MS - 1, || {
            fetches += 1;
            refreshed_bounds
        });
        assert_eq!(got2, negative_bounds);
        assert_eq!(fetches, 1);

        let got3 = cache.get_or_refresh(100 + VIRTUAL_DESKTOP_CACHE_TTL_MS, || {
            fetches += 1;
            refreshed_bounds
        });
        assert_eq!(got3, refreshed_bounds);
        assert_eq!(fetches, 2);
    }

    #[test]
    fn touch_pointer_id_bounds_handle_0_256_and_257_without_off_by_one() {
        let injector = TouchInjector::default();
        let bounds = super::virtual_desktop_bounds();
        let (x, y) = (bounds.left, bounds.top);

        // pointer_id == 0 and 257 are rejected.
        for bad_id in [0u32, 257u32] {
            let err = injector
                .inject_frame(&[TouchContact {
                    pointer_id: bad_id,
                    action: TouchAction::Down,
                    x,
                    y,
                }])
                .unwrap_err();
            assert_eq!(err.kind, Win32ErrorKind::InvalidArgument);
        }

        // pointer_id == 256 (max valid ID -> word 3, bit 63) must index cleanly
        // both for duplicate rejection and for active-contact tracking.
        injector
            .state
            .lock()
            .unwrap()
            .insert(256, ActiveTouch { slot: 0, x, y });
        let dup_err = injector
            .inject_frame(&[
                TouchContact {
                    pointer_id: 256,
                    action: TouchAction::Move,
                    x,
                    y,
                },
                TouchContact {
                    pointer_id: 256,
                    action: TouchAction::Up,
                    x,
                    y,
                },
            ])
            .unwrap_err();
        assert_eq!(dup_err.kind, Win32ErrorKind::InvalidArgument);

        // Already-down rejection at pointer_id == 256 exercises state.active[256].
        let down_err = injector
            .inject_frame(&[TouchContact {
                pointer_id: 256,
                action: TouchAction::Down,
                x,
                y,
            }])
            .unwrap_err();
        assert_eq!(down_err.kind, Win32ErrorKind::InvalidArgument);
    }

    #[test]
    fn ascii_fast_path_title_sort_matches_unicode_lowercase_order() {
        let pairs = [
            ("Alpha", "alpha"),
            ("Bravo", "alpha"),
            ("notepad", "Notepad++"),
            ("Visual Studio Code", "visual studio code"),
            ("Über", "uber"),
            ("中文窗口", "Alpha"),
        ];
        for (a, b) in pairs {
            let expected = a
                .chars()
                .flat_map(char::to_lowercase)
                .cmp(b.chars().flat_map(char::to_lowercase));
            assert_eq!(super::cmp_title_case_insensitive(a, b), expected);
            assert_eq!(
                super::cmp_title_case_insensitive(b, a),
                expected.reverse()
            );
        }
    }
}
