//! Application use cases shared by MCP transports.

use std::{
    error::Error,
    fmt,
    mem::MaybeUninit,
    panic::AssertUnwindSafe,
    sync::{
        Arc, Condvar, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use serde::Serialize;

use crate::{
    backend::{
        Availability, BackendError, BackendErrorKind, Capability, ComputerBackend,
        ExecutionProgress, Frame, Operation, TouchContact, WindowId, WindowInfo,
    },
    control::{AcquireError, ControlError, ControlRegistry, LeaseInfo, LeaseStatus},
};

const MAX_AGENT_ID_CHARS: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApplicationError {
    InvalidArgument(String),
    Busy {
        current_owner: String,
        expires_in_seconds: u64,
    },
    Control(ControlError),
    Backend(BackendError),
}

impl ApplicationError {
    pub fn category(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) => "invalid_argument",
            Self::Busy { .. } => "endpoint_busy",
            Self::Control(ControlError::LeaseExpired) => "lease_expired",
            Self::Control(ControlError::LeaseRejected) => "lease_rejected",
            Self::Control(ControlError::ReleaseFailed) => "cleanup_failed",
            Self::Control(ControlError::LeaseEpochExhausted) => "platform_failure",
            Self::Backend(error) => match error.kind {
                BackendErrorKind::InvalidArgument => "invalid_argument",
                BackendErrorKind::InvalidWindow => "window_unavailable",
                BackendErrorKind::Unsupported => "unsupported",
                BackendErrorKind::PermissionDenied => "permission_denied",
                BackendErrorKind::Timeout => "timeout",
                BackendErrorKind::Conflict => "conflict",
                BackendErrorKind::ResourceUnavailable => "resource_unavailable",
                BackendErrorKind::PartialExecution => "partial_execution",
                BackendErrorKind::PlatformFailure => "platform_failure",
            },
        }
    }

    pub fn execution_progress(&self) -> Option<ExecutionProgress> {
        match self {
            Self::Backend(error) => error.execution,
            _ => None,
        }
    }
}

impl fmt::Display for ApplicationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) => formatter.write_str(message),
            Self::Control(error) => write!(formatter, "{error}"),
            Self::Busy {
                current_owner,
                expires_in_seconds,
            } => write!(
                formatter,
                "endpoint busy: control is held by {current_owner} for about {expires_in_seconds} more seconds"
            ),
            Self::Backend(error) => write!(formatter, "{error}"),
        }
    }
}

impl Error for ApplicationError {}

impl From<BackendError> for ApplicationError {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}

/// One action in a `computer.batch` request. Items are executed with bounded
/// parallelism across windows; the same-window input sequence stays serialized
/// by the backend window lock.
#[derive(Clone, Debug, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum BatchAction {
    Click { window_id: WindowId, x: i32, y: i32 },
    TypeText { window_id: WindowId, text: String },
    TouchFrame { contacts: Vec<TouchContact> },
}

/// Per-item outcome of `computer.batch`. Items execute in order within a
/// window but may run concurrently with items targeting other windows; a
/// failure does not abort the remaining items.
#[derive(Clone, Debug, Serialize)]
pub struct BatchItemResult {
    pub index: usize,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub touched_contacts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<BatchItemError>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BatchItemError {
    pub category: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution: Option<ExecutionProgress>,
}

/// Maximum number of actions in one batch and worker threads used to execute
/// them concurrently.
pub const MAX_BATCH_ACTIONS: usize = 64;
const MAX_BATCH_WORKERS: usize = 4;
const BATCH_POOL_HELPERS: usize = MAX_BATCH_WORKERS - 1;

struct PoolJob {
    func: *const (dyn Fn(usize) + Sync + 'static),
    active_helpers: usize,
}

// SAFETY: Access to `func` is strictly bounded by `BatchWaitGuard`, which
// waits until `remaining == 0` before the caller's stack frame can return or unwind.
unsafe impl Send for PoolJob {}

struct PoolInner {
    generation: u64,
    job: Option<PoolJob>,
    remaining: usize,
    shutdown: bool,
    panic_payload: Option<Box<dyn std::any::Any + Send>>,
}

struct PoolShared {
    mu: Mutex<PoolInner>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct BatchPoolWorkers {
    shared: Arc<PoolShared>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl BatchPoolWorkers {
    fn spawn() -> Self {
        let shared = Arc::new(PoolShared {
            mu: Mutex::new(PoolInner {
                generation: 0,
                job: None,
                remaining: 0,
                shutdown: false,
                panic_payload: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(BATCH_POOL_HELPERS);
        for helper_id in 0..BATCH_POOL_HELPERS {
            let shared = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("multicu-batch-{helper_id}"))
                .spawn(move || {
                    let mut last_gen = 0u64;
                    loop {
                        let func_ptr = {
                            let mut inner =
                                shared.mu.lock().unwrap_or_else(PoisonError::into_inner);
                            loop {
                                if inner.shutdown {
                                    return;
                                }
                                if inner.generation != last_gen {
                                    last_gen = inner.generation;
                                    if let Some(job) = inner.job.as_ref()
                                        && helper_id < job.active_helpers
                                    {
                                        break job.func;
                                    }
                                }
                                inner = shared
                                    .work_cv
                                    .wait(inner)
                                    .unwrap_or_else(PoisonError::into_inner);
                            }
                        };
                        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
                            // SAFETY: Caller's `BatchWaitGuard` guarantees the closure
                            // referent remains alive until `remaining == 0`.
                            let f: &(dyn Fn(usize) + Sync) = unsafe { &*func_ptr };
                            f(helper_id + 1);
                        }));
                        let mut inner = shared.mu.lock().unwrap_or_else(PoisonError::into_inner);
                        if let Err(payload) = outcome
                            && inner.panic_payload.is_none()
                        {
                            inner.panic_payload = Some(payload);
                        }
                        inner.remaining -= 1;
                        if inner.remaining == 0 {
                            shared.done_cv.notify_one();
                        }
                    }
                })
                .expect("spawn batch worker thread");
            handles.push(handle);
        }
        Self {
            shared,
            handles: Mutex::new(handles),
        }
    }
}

impl Drop for BatchPoolWorkers {
    fn drop(&mut self) {
        {
            let mut inner = self
                .shared
                .mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            inner.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        let handles = std::mem::take(
            &mut *self
                .handles
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for handle in handles {
            let _ = handle.join();
        }
    }
}

struct ScopedBatchPool {
    in_use: AtomicBool,
    workers: OnceLock<BatchPoolWorkers>,
}

impl Default for ScopedBatchPool {
    fn default() -> Self {
        Self {
            in_use: AtomicBool::new(false),
            workers: OnceLock::new(),
        }
    }
}

struct PoolInUseGuard<'a>(&'a AtomicBool);

impl Drop for PoolInUseGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct BatchWaitGuard<'a> {
    shared: &'a PoolShared,
    joined: bool,
}

impl BatchWaitGuard<'_> {
    fn wait_and_take_panic(&mut self) -> Option<Box<dyn std::any::Any + Send>> {
        let mut inner = self
            .shared
            .mu
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while inner.remaining != 0 {
            inner = self
                .shared
                .done_cv
                .wait(inner)
                .unwrap_or_else(PoisonError::into_inner);
        }
        inner.job = None;
        let panic_payload = inner.panic_payload.take();
        drop(inner);
        self.joined = true;
        panic_payload
    }
}

impl Drop for BatchWaitGuard<'_> {
    fn drop(&mut self) {
        if !self.joined {
            let _ = self.wait_and_take_panic();
        }
    }
}

impl ScopedBatchPool {
    fn run(&self, workers: usize, job: &(dyn Fn(usize) + Sync)) {
        let helpers = workers.saturating_sub(1).min(BATCH_POOL_HELPERS);
        if helpers == 0 {
            job(0);
            return;
        }
        if self
            .in_use
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            // Another batch is concurrently active; fall back to std::thread::scope
            // rather than serializing independent callers.
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(helpers);
                for worker_id in 1..=helpers {
                    handles.push(scope.spawn(move || job(worker_id)));
                }
                job(0);
                for handle in handles {
                    if let Err(payload) = handle.join() {
                        std::panic::resume_unwind(payload);
                    }
                }
            });
            return;
        }
        // Guard `in_use` immediately so even a panic during lazy thread spawn
        // releases the flag; declared before `BatchWaitGuard` so `BatchWaitGuard`
        // always finishes waiting and clears `inner.job` before `in_use` resets.
        let _in_use_guard = PoolInUseGuard(&self.in_use);
        let pool = self.workers.get_or_init(BatchPoolWorkers::spawn);
        let raw_ptr: *const (dyn Fn(usize) + Sync) = job;
        // SAFETY: Erasing the stack lifetime to `'static` is sound because
        // `BatchWaitGuard` unconditionally blocks until `remaining == 0` and
        // clears `inner.job = None` before this function returns or unwinds.
        let static_ptr: *const (dyn Fn(usize) + Sync + 'static) =
            unsafe { std::mem::transmute(raw_ptr) };
        {
            let mut inner = pool
                .shared
                .mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            inner.job = Some(PoolJob {
                func: static_ptr,
                active_helpers: helpers,
            });
            inner.remaining = helpers;
            inner.panic_payload = None;
            inner.generation = inner.generation.wrapping_add(1);
            pool.shared.work_cv.notify_all();
        }
        let mut guard = BatchWaitGuard {
            shared: &pool.shared,
            joined: false,
        };
        job(0);
        let panic_payload = guard.wait_and_take_panic();
        drop(guard);
        drop(_in_use_guard);
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
    }
}

struct BatchSlotWriter(*mut MaybeUninit<BatchItemResult>);

// SAFETY: Each action index `0..actions.len()` belongs to exactly one domain
// bucket, and each domain bucket is claimed by at most one worker, so every
// slot is written at most once with zero aliasing.
unsafe impl Sync for BatchSlotWriter {}

impl BatchSlotWriter {
    /// # Safety
    /// Caller must ensure `index` is within bounds of the backing allocation
    /// and that no other thread concurrently accesses `index`.
    #[inline]
    unsafe fn write(&self, index: usize, item: BatchItemResult) {
        unsafe {
            self.0.add(index).write(MaybeUninit::new(item));
        }
    }
}

struct PartialInitDropGuard<'a> {
    buf: Vec<MaybeUninit<BatchItemResult>>,
    initialized: &'a [AtomicBool; MAX_BATCH_ACTIONS],
    armed: bool,
}

impl Drop for PartialInitDropGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            for (i, slot) in self.buf.iter_mut().enumerate() {
                if self.initialized[i].load(Ordering::Acquire) {
                    // SAFETY: Slot `i` was written before its flag was set.
                    unsafe { slot.assume_init_drop() };
                }
            }
        }
    }
}

fn same_batch_domain(a: &BatchAction, b: &BatchAction) -> bool {
    match (a, b) {
        (BatchAction::TouchFrame { .. }, BatchAction::TouchFrame { .. }) => true,
        (
            BatchAction::Click { window_id: w1, .. } | BatchAction::TypeText { window_id: w1, .. },
            BatchAction::Click { window_id: w2, .. } | BatchAction::TypeText { window_id: w2, .. },
        ) => w1 == w2,
        _ => false,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ApplicationStatus {
    pub control_lease: Option<LeaseStatus>,
    pub active_touch_contacts: usize,
    pub capabilities: std::sync::Arc<[Capability]>,
}

/// Coordinates endpoint policy and desktop ports without depending on MCP.
pub struct ComputerUseApplication {
    controls: Arc<ControlRegistry>,
    backend: Arc<dyn ComputerBackend>,
    batch_pool: ScopedBatchPool,
}

impl ComputerUseApplication {
    pub fn control_registry(&self) -> Arc<ControlRegistry> {
        Arc::clone(&self.controls)
    }

    pub fn authorize_realtime_session(
        &self,
        lease_id: &str,
        epoch: u64,
    ) -> Result<(), ApplicationError> {
        self.controls
            .authorize_lease_and_epoch(lease_id, epoch)
            .map_err(ApplicationError::Control)
    }

    pub fn start_capture(
        &self,
        window_id: &WindowId,
        max_pixels: u64,
    ) -> Result<Box<dyn crate::backend::FrameCapture>, ApplicationError> {
        self.backend
            .start_capture(window_id, max_pixels)
            .map_err(Into::into)
    }

    #[cfg(feature = "realtime")]
    pub fn realtime_action_executor(
        &self,
        window_id: WindowId,
        mailbox: Arc<crate::media::LatestFrameMailbox>,
        video_control: Option<crate::media::realtime_video::VideoSenderControl>,
    ) -> crate::realtime::action::RealtimeActionExecutor {
        crate::realtime::action::RealtimeActionExecutor::new(
            Arc::clone(&self.backend),
            window_id,
            mailbox,
            video_control,
        )
    }

    pub fn new(controls: Arc<ControlRegistry>, backend: Arc<dyn ComputerBackend>) -> Self {
        Self {
            controls,
            backend,
            batch_pool: ScopedBatchPool::default(),
        }
    }

    pub fn status(&self) -> ApplicationStatus {
        ApplicationStatus {
            control_lease: self.controls.current_lease(),
            active_touch_contacts: self.backend.active_touch_count(),
            capabilities: self.backend.capabilities(),
        }
    }

    pub fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        self.backend.capabilities()
    }

    pub fn list_windows(&self) -> Result<Vec<WindowInfo>, ApplicationError> {
        self.require_capability(Operation::ListWindows)?;
        self.backend.list_windows().map_err(Into::into)
    }

    pub fn capture_window(&self, window_id: &WindowId) -> Result<Frame, ApplicationError> {
        self.require_capability(Operation::CaptureWindow)?;
        self.backend.capture_window(window_id).map_err(Into::into)
    }

    pub fn acquire_control(&self, agent_id: String) -> Result<LeaseInfo, ApplicationError> {
        let agent_id = validate_agent_id(agent_id)?;
        self.expire_control_lease();
        self.controls
            .acquire(agent_id)
            .map_err(|error| match error {
                AcquireError::Busy {
                    current_owner,
                    expires_in_seconds,
                } => ApplicationError::Busy {
                    current_owner,
                    expires_in_seconds,
                },
                AcquireError::LeaseEpochExhausted => {
                    ApplicationError::Control(ControlError::LeaseEpochExhausted)
                }
            })
    }

    pub fn renew_control(&self, lease_id: &str) -> Result<LeaseInfo, ApplicationError> {
        self.controls
            .renew(lease_id)
            .map_err(ApplicationError::Control)
    }

    /// Executes one admitted realtime command behind the same endpoint lease
    /// serialization boundary used by MCP input actions. The caller must pass
    /// the fencing epoch returned when its lease was acquired.
    pub fn execute_realtime_command<T>(
        &self,
        lease_epoch: u64,
        submit: impl FnOnce() -> T,
    ) -> Result<T, ApplicationError> {
        self.controls
            .run_if_epoch_authorized(lease_epoch, submit)
            .map_err(ApplicationError::Control)
    }

    pub fn release_control(&self, lease_id: &str) -> Result<(), ApplicationError> {
        self.controls
            .release_with(lease_id, || {
                self.release_touches_or_reset();
                Ok(())
            })
            .map_err(ApplicationError::Control)
    }

    /// Expires the active lease and attempts to clear all synthetic touch state.
    /// Returns true when cleanup failed and the backend device had to be reset.
    pub fn expire_control_lease(&self) -> bool {
        self.controls
            .expire_with(|| !self.release_touches_or_reset())
    }

    fn release_touches_or_reset(&self) -> bool {
        match self.backend.release_touches() {
            Ok(()) => false,
            Err(error) => {
                tracing::warn!(%error, "touch release failed; resetting the synthetic device");
                self.backend.reset_touch_device();
                true
            }
        }
    }

    pub fn click_window(
        &self,
        lease_id: &str,
        window_id: &WindowId,
        x: i32,
        y: i32,
    ) -> Result<(), ApplicationError> {
        self.require_capability(Operation::ClickWindow)?;
        self.controls
            .run_if_authorized(lease_id, || self.backend.click_window(window_id, x, y))
            .map_err(ApplicationError::Control)??;
        Ok(())
    }

    pub fn type_text(
        &self,
        lease_id: &str,
        window_id: &WindowId,
        text: &str,
    ) -> Result<(), ApplicationError> {
        self.require_capability(Operation::TypeText)?;
        self.controls
            .run_if_authorized(lease_id, || self.backend.type_text(window_id, text))
            .map_err(ApplicationError::Control)??;
        Ok(())
    }

    pub fn inject_touch_frame(
        &self,
        lease_id: &str,
        contacts: &[TouchContact],
    ) -> Result<usize, ApplicationError> {
        self.require_capability(Operation::InjectTouchFrame)?;
        self.controls
            .run_if_authorized(lease_id, || self.backend.inject_touch_frame(contacts))
            .map_err(ApplicationError::Control)?
            .map_err(Into::into)
    }

    /// Execute a bounded batch of actions under one lease authorization fence.
    ///
    /// The lease and its operation fence are held for the whole batch, so a
    /// concurrent renew/release/expiry waits for completion (same semantics
    /// as one synchronous desktop call). Items run on up to
    /// [`MAX_BATCH_WORKERS`] scoped threads; the backend window lock keeps
    /// each window's input sequence serialized while different windows and
    /// touch frames can overlap. Results preserve request order.
    pub fn batch_execute(
        &self,
        lease_id: &str,
        actions: &[BatchAction],
    ) -> Result<Vec<BatchItemResult>, ApplicationError> {
        if actions.is_empty() || actions.len() > MAX_BATCH_ACTIONS {
            return Err(ApplicationError::InvalidArgument(format!(
                "batch must contain 1 to {MAX_BATCH_ACTIONS} actions"
            )));
        }
        // Deduplicate capability checks across up to 64 actions (at most 3 operations).
        let mut checked_ops = 0u8;
        for action in actions {
            let (bit, operation) = match action {
                BatchAction::Click { .. } => (1u8 << 0, Operation::ClickWindow),
                BatchAction::TypeText { .. } => (1u8 << 1, Operation::TypeText),
                BatchAction::TouchFrame { .. } => (1u8 << 2, Operation::InjectTouchFrame),
            };
            if (checked_ops & bit) == 0 {
                self.require_capability(operation)?;
                checked_ops |= bit;
                if checked_ops == 0b111 {
                    break;
                }
            }
        }
        self.controls
            .run_if_authorized(lease_id, || {
                if actions.len() == 1 {
                    return vec![self.execute_batch_item(0, &actions[0])];
                }
                // Group actions by execution domain (window or touch) on the stack
                // so same-window actions stay strictly ordered on one worker without
                // contending on the per-window operation lock.
                let mut domain_head = [0u8; MAX_BATCH_ACTIONS];
                let mut domain_tail = [0u8; MAX_BATCH_ACTIONS];
                let mut next_in_domain = [u8::MAX; MAX_BATCH_ACTIONS];
                let mut num_domains = 0usize;
                for (i, action) in actions.iter().enumerate() {
                    let mut matched = None;
                    for d in 0..num_domains {
                        if same_batch_domain(&actions[domain_head[d] as usize], action) {
                            matched = Some(d);
                            break;
                        }
                    }
                    if let Some(d) = matched {
                        next_in_domain[domain_tail[d] as usize] = i as u8;
                        domain_tail[d] = i as u8;
                    } else {
                        domain_head[num_domains] = i as u8;
                        domain_tail[num_domains] = i as u8;
                        num_domains += 1;
                    }
                }
                if num_domains == 1 {
                    let mut out = Vec::with_capacity(actions.len());
                    for (index, action) in actions.iter().enumerate() {
                        out.push(self.execute_batch_item(index, action));
                    }
                    return out;
                }

                let workers = num_domains.min(MAX_BATCH_WORKERS);
                let next_domain = AtomicUsize::new(0);
                let initialized: [AtomicBool; MAX_BATCH_ACTIONS] =
                    std::array::from_fn(|_| AtomicBool::new(false));
                let mut raw_buf: Vec<MaybeUninit<BatchItemResult>> =
                    Vec::with_capacity(actions.len());
                raw_buf.resize_with(actions.len(), MaybeUninit::uninit);
                let mut drop_guard = PartialInitDropGuard {
                    buf: raw_buf,
                    initialized: &initialized,
                    armed: true,
                };
                // Derive the raw slot pointer AFTER moving `raw_buf` into `drop_guard`
                // so Stacked Borrows provenance stays valid until `batch_pool.run` finishes.
                let writer = BatchSlotWriter(drop_guard.buf.as_mut_ptr());

                let run_worker = |_worker_id: usize| loop {
                    let d = next_domain.fetch_add(1, Ordering::Relaxed);
                    if d >= num_domains {
                        break;
                    }
                    let mut idx = domain_head[d];
                    while idx != u8::MAX {
                        let i = idx as usize;
                        let item = self.execute_batch_item(i, &actions[i]);
                        // SAFETY: Index `i` belongs exclusively to domain `d`,
                        // claimed by this worker only, and `i < actions.len()`.
                        unsafe {
                            writer.write(i, item);
                        }
                        initialized[i].store(true, Ordering::Release);
                        idx = next_in_domain[i];
                    }
                };
                self.batch_pool.run(workers, &run_worker);

                // Every action index was visited exactly once across domains 0..num_domains.
                drop_guard.armed = false;
                let mut completed = std::mem::ManuallyDrop::new(std::mem::take(&mut drop_guard.buf));
                let len = completed.len();
                let cap = completed.capacity();
                let ptr = completed.as_mut_ptr().cast::<BatchItemResult>();
                // SAFETY: Every slot `0..len` was initialized and `MaybeUninit<T>`
                // has identical size and alignment to `T`.
                unsafe { Vec::from_raw_parts(ptr, len, cap) }
            })
            .map_err(ApplicationError::Control)
    }

    fn execute_batch_item(&self, index: usize, action: &BatchAction) -> BatchItemResult {
        match action {
            BatchAction::Click { window_id, x, y } => {
                match self.backend.click_window(window_id, *x, *y) {
                    Ok(()) => BatchItemResult {
                        index,
                        ok: true,
                        touched_contacts: None,
                        error: None,
                    },
                    Err(error) => BatchItemResult {
                        index,
                        ok: false,
                        touched_contacts: None,
                        error: Some(batch_item_error(error.into())),
                    },
                }
            }
            BatchAction::TypeText { window_id, text } => {
                match self.backend.type_text(window_id, text) {
                    Ok(()) => BatchItemResult {
                        index,
                        ok: true,
                        touched_contacts: None,
                        error: None,
                    },
                    Err(error) => BatchItemResult {
                        index,
                        ok: false,
                        touched_contacts: None,
                        error: Some(batch_item_error(error.into())),
                    },
                }
            }
            BatchAction::TouchFrame { contacts } => {
                match self.backend.inject_touch_frame(contacts) {
                    Ok(count) => BatchItemResult {
                        index,
                        ok: true,
                        touched_contacts: Some(count),
                        error: None,
                    },
                    Err(error) => BatchItemResult {
                        index,
                        ok: false,
                        touched_contacts: None,
                        error: Some(batch_item_error(error.into())),
                    },
                }
            }
        }
    }

    fn require_capability(&self, operation: Operation) -> Result<(), ApplicationError> {
        match self.backend.capability_availability(operation) {
            Some(Availability::Supported | Availability::Conditional) => Ok(()),
            Some(Availability::Unsupported) | None => {
                Err(ApplicationError::Backend(BackendError::new(
                    BackendErrorKind::Unsupported,
                    format!("backend does not support {operation:?}"),
                )))
            }
        }
    }
}

fn batch_item_error(error: ApplicationError) -> BatchItemError {
    BatchItemError {
        category: error.category(),
        message: error.to_string(),
        execution: error.execution_progress(),
    }
}

fn validate_agent_id(agent_id: String) -> Result<String, ApplicationError> {
    if agent_id.trim_start().is_empty() {
        return Err(ApplicationError::InvalidArgument(
            "agent_id must not be empty".into(),
        ));
    }
    if agent_id.len() > MAX_AGENT_ID_CHARS && agent_id.chars().count() > MAX_AGENT_ID_CHARS {
        return Err(ApplicationError::InvalidArgument(format!(
            "agent_id must be at most {MAX_AGENT_ID_CHARS} characters"
        )));
    }
    Ok(agent_id)
}

#[cfg(test)]
mod batch_pool_tests {
    use super::*;
    use crate::backend::{
        Availability, BackendError, BackendErrorKind, Capability, ComputerBackend,
        DeliverySemantics, ExecutionPath, Frame, Operation, TouchContact, WindowId, WindowInfo,
    };
    use std::sync::Mutex;

    struct OrderAndPanicBackend {
        per_window_log: Mutex<std::collections::HashMap<String, Vec<i32>>>,
        panic_on_x: i32,
        fail_on_x: i32,
    }

    impl ComputerBackend for OrderAndPanicBackend {
        fn capabilities(&self) -> Arc<[Capability]> {
            Arc::from([Capability {
                operation: Operation::ClickWindow,
                availability: Availability::Supported,
                execution_path: ExecutionPath::WindowMessages,
                effects: vec![],
                delivery: DeliverySemantics::MessagesQueued,
                limits: None,
            }])
        }
        fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
            Ok(vec![])
        }
        fn capture_window(&self, _window_id: &WindowId) -> Result<Frame, BackendError> {
            Err(BackendError::new(BackendErrorKind::Unsupported, "unused"))
        }
        fn click_window(&self, window_id: &WindowId, x: i32, _y: i32) -> Result<(), BackendError> {
            if x == self.panic_on_x {
                panic!("intentional test panic at x={x}");
            }
            if x == self.fail_on_x {
                return Err(BackendError::new(
                    BackendErrorKind::InvalidWindow,
                    format!("failed at {x}"),
                ));
            }
            self.per_window_log
                .lock()
                .unwrap()
                .entry(window_id.as_str().to_owned())
                .or_default()
                .push(x);
            Ok(())
        }
        fn type_text(&self, _window_id: &WindowId, _text: &str) -> Result<(), BackendError> {
            Ok(())
        }
        fn inject_touch_frame(&self, _contacts: &[TouchContact]) -> Result<usize, BackendError> {
            Ok(0)
        }
        fn active_touch_count(&self) -> usize {
            0
        }
        fn release_touches(&self) -> Result<(), BackendError> {
            Ok(())
        }
        fn reset_touch_device(&self) {}
    }

    #[test]
    fn multi_domain_batch_preserves_strict_per_window_order_and_partial_failures() {
        let backend = Arc::new(OrderAndPanicBackend {
            per_window_log: Mutex::default(),
            panic_on_x: -1,
            fail_on_x: 5,
        });
        let app = ComputerUseApplication::new(Arc::new(ControlRegistry::default()), backend.clone());
        let lease = app.acquire_control("order-agent".into()).unwrap();
        let w1 = WindowId::parse("w1".into()).unwrap();
        let w2 = WindowId::parse("w2".into()).unwrap();
        let w3 = WindowId::parse("w3".into()).unwrap();
        let actions = vec![
            BatchAction::Click { window_id: w1.clone(), x: 1, y: 0 },
            BatchAction::Click { window_id: w2.clone(), x: 2, y: 0 },
            BatchAction::Click { window_id: w1.clone(), x: 3, y: 0 },
            BatchAction::Click { window_id: w3.clone(), x: 4, y: 0 },
            BatchAction::Click { window_id: w2.clone(), x: 5, y: 0 },
            BatchAction::Click { window_id: w1.clone(), x: 6, y: 0 },
            BatchAction::Click { window_id: w2.clone(), x: 7, y: 0 },
        ];
        let results = app.batch_execute(&lease.lease_id, &actions).unwrap();
        assert_eq!(results.len(), actions.len());
        for (i, item) in results.iter().enumerate() {
            assert_eq!(item.index, i);
            assert_eq!(item.ok, i != 4);
        }
        let log = backend.per_window_log.lock().unwrap();
        assert_eq!(log.get("w1").unwrap(), &[1, 3, 6]);
        assert_eq!(log.get("w2").unwrap(), &[2, 7]);
        assert_eq!(log.get("w3").unwrap(), &[4]);
    }

    #[test]
    fn batch_pool_recovers_cleanly_after_worker_or_caller_panic() {
        for panic_x in [1, 2] {
            let backend = Arc::new(OrderAndPanicBackend {
                per_window_log: Mutex::default(),
                panic_on_x: panic_x,
                fail_on_x: -1,
            });
            let app =
                ComputerUseApplication::new(Arc::new(ControlRegistry::default()), backend.clone());
            let lease = app.acquire_control("panic-agent".into()).unwrap();
            let w1 = WindowId::parse("w1".into()).unwrap();
            let w2 = WindowId::parse("w2".into()).unwrap();
            let panicking_actions = vec![
                BatchAction::Click { window_id: w1.clone(), x: 1, y: 0 },
                BatchAction::Click { window_id: w2.clone(), x: 2, y: 0 },
            ];
            let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
                let _ = app.batch_execute(&lease.lease_id, &panicking_actions);
            }));
            assert!(outcome.is_err());

            // Subsequent batch must run cleanly with zero hang or leaked lock.
            let ok_actions = vec![
                BatchAction::Click { window_id: w1, x: 10, y: 0 },
                BatchAction::Click { window_id: w2, x: 20, y: 0 },
            ];
            let results = app.batch_execute(&lease.lease_id, &ok_actions).unwrap();
            assert_eq!(results.len(), 2);
            assert!(results.iter().all(|r| r.ok));
        }
    }
}
