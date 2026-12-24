//! Application use cases shared by MCP transports.

use std::{error::Error, fmt, sync::Arc};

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
        Self { controls, backend }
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
        for action in actions {
            let operation = match action {
                BatchAction::Click { .. } => Operation::ClickWindow,
                BatchAction::TypeText { .. } => Operation::TypeText,
                BatchAction::TouchFrame { .. } => Operation::InjectTouchFrame,
            };
            self.require_capability(operation)?;
        }
        self.controls
            .run_if_authorized(lease_id, || {
                if actions.len() == 1 {
                    return vec![self.execute_batch_item(0, &actions[0])];
                }
                let single_domain = match &actions[0] {
                    BatchAction::TouchFrame { .. } => actions
                        .iter()
                        .all(|a| matches!(a, BatchAction::TouchFrame { .. })),
                    BatchAction::Click { window_id, .. }
                    | BatchAction::TypeText { window_id, .. } => actions.iter().all(|a| match a {
                        BatchAction::Click { window_id: w, .. }
                        | BatchAction::TypeText { window_id: w, .. } => w == window_id,
                        BatchAction::TouchFrame { .. } => false,
                    }),
                };
                if single_domain {
                    return actions
                        .iter()
                        .enumerate()
                        .map(|(index, action)| self.execute_batch_item(index, action))
                        .collect();
                }

                let workers = actions.len().min(MAX_BATCH_WORKERS);
                let next = std::sync::atomic::AtomicUsize::new(0);
                let run_worker = || {
                    let mut local = Vec::with_capacity(actions.len().div_ceil(workers));
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(action) = actions.get(index) else {
                            break;
                        };
                        local.push((index, self.execute_batch_item(index, action)));
                    }
                    local
                };
                let mut merged: Vec<Option<BatchItemResult>> = std::iter::repeat_with(|| None)
                    .take(actions.len())
                    .collect();
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                    for _ in 1..workers {
                        handles.push(scope.spawn(run_worker));
                    }
                    for (index, item) in run_worker() {
                        merged[index] = Some(item);
                    }
                    for handle in handles {
                        for (index, item) in handle.join().expect("batch worker panicked") {
                            merged[index] = Some(item);
                        }
                    }
                });
                merged
                    .into_iter()
                    .map(|item| item.expect("every batch item is executed exactly once"))
                    .collect()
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
    if agent_id.trim().is_empty() {
        return Err(ApplicationError::InvalidArgument(
            "agent_id must not be empty".into(),
        ));
    }
    if agent_id.chars().count() > MAX_AGENT_ID_CHARS {
        return Err(ApplicationError::InvalidArgument(format!(
            "agent_id must be at most {MAX_AGENT_ID_CHARS} characters"
        )));
    }
    Ok(agent_id)
}
