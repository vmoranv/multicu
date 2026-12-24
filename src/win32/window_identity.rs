//! Lifetime proof for a foreign HWND. A unique window property disappears with
//! the native window, so a recycled HWND cannot inherit the old identifier.

use windows::{
    Win32::{
        Foundation::{HANDLE, HWND},
        UI::WindowsAndMessaging::{
            GA_ROOT, GetAncestor, GetPropW, GetWindowThreadProcessId, IsWindow, RemovePropW,
            SetPropW,
        },
    },
    core::PCWSTR,
};

use crate::backend::{BackendError, BackendErrorKind};
use std::sync::{Arc, Mutex};

const TARGET_CACHE_CAPACITY: usize = 16;

#[derive(Clone, Copy)]
struct CachedTargetProperty {
    hwnd: isize,
    process_id: u32,
    thread_id: u32,
    property: [u16; TARGET_PROP_LEN],
    marker: usize,
}

impl CachedTargetProperty {
    fn remove_if_matching(&self) {
        let native = HWND(self.hwnd as *mut _);
        let marker = unsafe { GetPropW(native, PCWSTR(self.property.as_ptr())) };
        if marker.0 as usize == self.marker {
            let _ = unsafe { RemovePropW(native, PCWSTR(self.property.as_ptr())) };
        }
    }
}

#[derive(Default)]
struct TargetPropertyCache {
    /// Most-recently-used entry at the back; least-recently-used at index 0.
    entries: Vec<CachedTargetProperty>,
}

impl TargetPropertyCache {
    fn get_and_touch(&mut self, hwnd: isize) -> Option<CachedTargetProperty> {
        let index = self.entries.iter().position(|entry| entry.hwnd == hwnd)?;
        let entry = self.entries[index];
        if index + 1 != self.entries.len() {
            self.entries[index..].rotate_left(1);
        }
        Some(entry)
    }

    fn remove(&mut self, hwnd: isize) -> Option<CachedTargetProperty> {
        let index = self.entries.iter().position(|entry| entry.hwnd == hwnd)?;
        Some(self.entries.remove(index))
    }

    fn insert(&mut self, entry: CachedTargetProperty) -> Option<CachedTargetProperty> {
        let mut evicted = None;
        if let Some(index) = self
            .entries
            .iter()
            .position(|existing| existing.hwnd == entry.hwnd)
        {
            evicted = Some(self.entries.remove(index));
        } else if self.entries.len() >= TARGET_CACHE_CAPACITY {
            evicted = Some(self.entries.remove(0));
        }
        self.entries.push(entry);
        evicted
    }

    fn drain_all(&mut self) -> Vec<CachedTargetProperty> {
        std::mem::take(&mut self.entries)
    }
}

impl Drop for TargetPropertyCache {
    fn drop(&mut self) {
        for entry in self.entries.drain(..) {
            entry.remove_if_matching();
        }
    }
}

struct WindowIdentityInner {
    hwnd: isize,
    process_id: u32,
    thread_id: u32,
    property: Arc<[u16]>,
    marker: usize,
    operation_lock: Mutex<()>,
    target_cache: Mutex<TargetPropertyCache>,
}

pub(super) struct WindowIdentity {
    pub(super) hwnd: isize,
    property: Arc<[u16]>,
    #[cfg(test)]
    marker: usize,
    registration_error: Option<BackendError>,
    inner: Arc<WindowIdentityInner>,
}

#[derive(Clone)]
pub(super) struct WindowIdentityGuard {
    pub(super) hwnd: isize,
    inner: Arc<WindowIdentityInner>,
}

impl std::fmt::Debug for WindowIdentityGuard {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WindowIdentityGuard")
            .field("hwnd", &self.hwnd)
            .field("process_id", &self.inner.process_id)
            .field("thread_id", &self.inner.thread_id)
            .field("marker", &self.inner.marker)
            .finish_non_exhaustive()
    }
}

const TARGET_PROP_PREFIX: &[u8] = b"MultiCU.Target.";
const TARGET_PROP_LEN: usize = 15 + 36 + 1; // "MultiCU.Target." + hyphenated UUID + NUL

fn encode_target_property_utf16(id: uuid::Uuid) -> [u16; TARGET_PROP_LEN] {
    let mut buf = [0u16; TARGET_PROP_LEN];
    let mut uuid_buf = [0u8; 36];
    let uuid_str = id.hyphenated().encode_lower(&mut uuid_buf);
    for (dst, &b) in buf[..TARGET_PROP_PREFIX.len()]
        .iter_mut()
        .zip(TARGET_PROP_PREFIX)
    {
        *dst = u16::from(b);
    }
    for (dst, &b) in buf[TARGET_PROP_PREFIX.len()..TARGET_PROP_LEN - 1]
        .iter_mut()
        .zip(uuid_str.as_bytes())
    {
        *dst = u16::from(b);
    }
    buf
}

pub(super) struct WindowTargetIdentity {
    root: WindowIdentityGuard,
    hwnd: HWND,
    process_id: u32,
    thread_id: u32,
    property: [u16; TARGET_PROP_LEN],
    marker: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct GuardedSubmitError {
    pub reason: String,
    pub submitted: usize,
    pub attempted: usize,
    pub submission_outcome_unknown: bool,
}

pub(super) fn guarded_submit<T>(
    items: impl IntoIterator<Item = T>,
    mut validate: impl FnMut() -> Result<(), String>,
    mut submit: impl FnMut(T) -> Result<(), String>,
) -> Result<(), GuardedSubmitError> {
    for (submitted, item) in items.into_iter().enumerate() {
        if let Err(reason) = validate() {
            return Err(GuardedSubmitError {
                reason,
                submitted,
                attempted: submitted,
                submission_outcome_unknown: submitted > 0,
            });
        }
        if let Err(reason) = submit(item) {
            return Err(GuardedSubmitError {
                reason,
                submitted,
                attempted: submitted + 1,
                submission_outcome_unknown: true,
            });
        }
    }
    Ok(())
}

pub(super) fn guarded_submit_with_recovery<T>(
    items: impl IntoIterator<Item = T>,
    validate: impl FnMut() -> Result<(), String>,
    submit: impl FnMut(T) -> Result<(), String>,
    recover: impl FnOnce() -> Result<(), String>,
) -> Result<(), GuardedSubmitError> {
    match guarded_submit(items, validate, submit) {
        Ok(()) => Ok(()),
        Err(mut failure) if failure.attempted > 0 => {
            failure.attempted += 1;
            match recover() {
                Ok(()) => failure.submitted += 1,
                Err(error) => {
                    failure.reason =
                        format!("{}; release recovery failed: {error}", failure.reason);
                }
            }
            failure.submission_outcome_unknown = true;
            Err(failure)
        }
        Err(failure) => Err(failure),
    }
}

/// Reject a queued action if a fresh hit test no longer resolves to the same
/// target and target-relative coordinate. The caller still needs to validate
/// the target identity separately; this only guards against visible layout
/// changes between messages in a multi-message input sequence.
pub(super) fn validate_stable_hit<T: PartialEq>(
    expected: &T,
    current: Result<T, String>,
) -> Result<(), String> {
    match current {
        Ok(current) if &current == expected => Ok(()),
        Ok(_) => Err("click target or target-relative coordinate changed".into()),
        Err(reason) => Err(reason),
    }
}

impl WindowIdentity {
    pub(super) fn register(hwnd: isize, process_id: u32, property: Arc<[u16]>) -> Self {
        let marker = (uuid::Uuid::new_v4().as_u128() as usize).max(1);
        let native = HWND(hwnd as *mut _);
        let mut actual_pid = 0;
        let thread_id = unsafe { GetWindowThreadProcessId(native, Some(&mut actual_pid)) };
        let registration_error = if thread_id == 0 || actual_pid != process_id {
            Some(stale_window())
        } else {
            unsafe { SetPropW(native, PCWSTR(property.as_ptr()), Some(HANDLE(marker as *mut _))) }
                .err().map(|error| BackendError::new(
                    if error.code().0 as u32 == 0x80070005 { BackendErrorKind::PermissionDenied } else { BackendErrorKind::PlatformFailure },
                    "could not establish window instance identity; refresh windows or check target integrity level",
                ))
        };
        let inner = Arc::new(WindowIdentityInner {
            hwnd,
            process_id,
            thread_id,
            property: Arc::clone(&property),
            marker,
            operation_lock: Mutex::new(()),
            target_cache: Mutex::new(TargetPropertyCache::default()),
        });
        Self {
            hwnd,
            property,
            #[cfg(test)]
            marker,
            registration_error,
            inner,
        }
    }

    pub(super) fn guard(&self) -> Result<WindowIdentityGuard, BackendError> {
        if let Some(error) = &self.registration_error {
            return Err(error.clone());
        }
        Ok(self.snapshot_guard())
    }

    pub(super) fn snapshot_guard(&self) -> WindowIdentityGuard {
        WindowIdentityGuard {
            hwnd: self.hwnd,
            inner: Arc::clone(&self.inner),
        }
    }

    pub(super) fn validate(&self) -> Result<(), BackendError> {
        if let Some(error) = &self.registration_error {
            return Err(error.clone());
        }
        validate_inner(&self.inner)
    }
}

fn validate_inner(inner: &WindowIdentityInner) -> Result<(), BackendError> {
    let native = HWND(inner.hwnd as *mut _);
    let mut process_id = 0;
    let thread_id = unsafe { GetWindowThreadProcessId(native, Some(&mut process_id)) };
    if thread_id == 0 || process_id != inner.process_id || thread_id != inner.thread_id {
        return Err(stale_window());
    }
    let marker = unsafe { GetPropW(native, PCWSTR(inner.property.as_ptr())) };
    if marker.0 as usize != inner.marker || !unsafe { IsWindow(Some(native)) }.as_bool() {
        return Err(stale_window());
    }
    Ok(())
}

impl WindowIdentityGuard {
    pub(super) fn process_id(&self) -> u32 {
        self.inner.process_id
    }

    pub(super) fn validate(&self) -> Result<(), BackendError> {
        validate_inner(&self.inner)
    }

    pub(super) fn operation_lock(&self) -> &Mutex<()> {
        &self.inner.operation_lock
    }

    pub(super) fn same_instance(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub(super) fn target(&self, hwnd: HWND) -> Result<WindowTargetIdentity, String> {
        self.validate().map_err(|error| error.to_string())?;
        let mut process_id = 0;
        let thread_id = if hwnd.0 as isize == self.hwnd {
            process_id = self.inner.process_id;
            self.inner.thread_id
        } else {
            if !unsafe { IsWindow(Some(hwnd)) }.as_bool()
                || unsafe { GetAncestor(hwnd, GA_ROOT) } != HWND(self.hwnd as *mut _)
            {
                return Err("message target is no longer within the registered window".into());
            }
            let tid = unsafe { GetWindowThreadProcessId(hwnd, Some(&mut process_id)) };
            if tid == 0 || process_id != self.inner.process_id {
                return Err("message target process or owner thread changed".into());
            }
            tid
        };
        // Check the bounded per-root LRU cache before generating a new UUID and
        // installing a new property. Ownership (IsWindow, GA_ROOT, PID, TID)
        // and the marker value are still validated on every reuse.
        let cached = {
            let mut cache = self
                .inner
                .target_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.get_and_touch(hwnd.0 as isize)
        };
        if let Some(entry) = cached {
            let marker = unsafe { GetPropW(hwnd, PCWSTR(entry.property.as_ptr())) };
            if entry.process_id == process_id
                && entry.thread_id == thread_id
                && marker.0 as usize == entry.marker
            {
                return Ok(WindowTargetIdentity {
                    root: self.clone(),
                    hwnd,
                    process_id,
                    thread_id,
                    property: entry.property,
                    marker: entry.marker,
                });
            }
            let stale = {
                let mut cache = self
                    .inner
                    .target_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                cache.remove(hwnd.0 as isize)
            };
            if let Some(stale) = stale {
                stale.remove_if_matching();
            }
        }
        // One UUID supplies both the unique property name and its marker value,
        // avoiding a second OS random draw and a second formatting pass.
        let identity = uuid::Uuid::new_v4();
        let marker = (identity.as_u128() as usize).max(1);
        let property = encode_target_property_utf16(identity);
        unsafe {
            SetPropW(
                hwnd,
                PCWSTR(property.as_ptr()),
                Some(HANDLE(marker as *mut _)),
            )
        }
        .map_err(|error| format!("could not mark message target identity: {error}"))?;
        let installed = unsafe { GetPropW(hwnd, PCWSTR(property.as_ptr())) };
        if installed.0 as usize != marker {
            return Err("message target instance or owner thread changed".into());
        }
        let evicted = {
            let mut cache = self
                .inner
                .target_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.insert(CachedTargetProperty {
                hwnd: hwnd.0 as isize,
                process_id,
                thread_id,
                property,
                marker,
            })
        };
        if let Some(evicted) = evicted {
            evicted.remove_if_matching();
        }
        Ok(WindowTargetIdentity {
            root: self.clone(),
            hwnd,
            process_id,
            thread_id,
            property,
            marker,
        })
    }
}

impl WindowTargetIdentity {
    pub(super) fn hwnd(&self) -> HWND {
        self.hwnd
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        self.root.validate().map_err(|error| error.to_string())?;
        if self.hwnd.0 as isize == self.root.hwnd {
            // Root validation already proved IsWindow, PID, TID, and root marker
            // for this exact HWND; only verify the target marker property.
            let marker = unsafe { GetPropW(self.hwnd, PCWSTR(self.property.as_ptr())) };
            if self.process_id != self.root.inner.process_id
                || self.thread_id != self.root.inner.thread_id
                || marker.0 as usize != self.marker
            {
                return Err("message target instance or owner thread changed".into());
            }
            return Ok(());
        }
        let mut process_id = 0;
        let thread_id = unsafe { GetWindowThreadProcessId(self.hwnd, Some(&mut process_id)) };
        if thread_id == 0 || process_id != self.process_id || thread_id != self.thread_id {
            return Err("message target instance or owner thread changed".into());
        }
        let marker = unsafe { GetPropW(self.hwnd, PCWSTR(self.property.as_ptr())) };
        if marker.0 as usize != self.marker
            || !unsafe { IsWindow(Some(self.hwnd)) }.as_bool()
            || unsafe { GetAncestor(self.hwnd, GA_ROOT) } != HWND(self.root.hwnd as *mut _)
        {
            return Err("message target instance or owner thread changed".into());
        }
        Ok(())
    }
}

impl Drop for WindowIdentity {
    fn drop(&mut self) {
        let cached = {
            let mut cache = self
                .inner
                .target_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.drain_all()
        };
        for entry in cached {
            entry.remove_if_matching();
        }
        if self.validate().is_ok() {
            // The value is a non-owning integer tag, never an allocation or kernel handle.
            let _ =
                unsafe { RemovePropW(HWND(self.hwnd as *mut _), PCWSTR(self.property.as_ptr())) };
        }
    }
}

fn stale_window() -> BackendError {
    BackendError::new(
        BackendErrorKind::InvalidWindow,
        "window_id no longer refers to the listed window; list windows again",
    )
}

#[cfg(test)]
#[path = "window_identity_tests.rs"]
mod tests;
