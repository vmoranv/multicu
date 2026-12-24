//! Platform-neutral desktop models and ports.

use std::{error::Error, fmt, sync::Arc};

use serde::{Deserialize, Serialize};

/// Opaque, endpoint-scoped identifier for a window returned by the backend.
///
/// The token is intentionally not a native window handle. Backends may invalidate
/// it when the underlying window disappears or the endpoint restarts.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct WindowId(#[schemars(length(min = 1, max = 128))] String);

impl WindowId {
    pub(crate) fn new(value: String) -> Self {
        Self(value)
    }

    pub fn parse(value: String) -> Result<Self, BackendError> {
        if value.trim_start().is_empty() || (value.len() > 128 && value.chars().count() > 128) {
            return Err(BackendError::new(
                BackendErrorKind::InvalidArgument,
                "window_id must contain 1 to 128 characters",
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for WindowId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::parse(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WindowInfo {
    pub window_id: WindowId,
    pub title: String,
    pub process_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Top-down, 32-bit BGRA pixels.
    pub bgra: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TouchAction {
    Down,
    Move,
    Up,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TouchContact {
    pub pointer_id: u32,
    pub action: TouchAction,
    pub x: i32,
    pub y: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    ListWindows,
    CaptureWindow,
    ClickWindow,
    TypeText,
    InjectTouchFrame,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Availability {
    Supported,
    Conditional,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPath {
    WindowEnumeration,
    PrintWindow,
    WindowMessages,
    SyntheticDesktopTouch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SideEffect {
    EnqueuesWindowMessages,
    MayActivateWindow,
    AffectsInteractiveDesktop,
    RegistersWindowIdentityProperty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeliverySemantics {
    Snapshot,
    MessagesQueued,
    ApiAccepted,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CapabilityLimits {
    pub max_contacts: Option<u32>,
    pub max_pointer_id: Option<u32>,
    pub max_text_utf16_units: Option<u32>,
    pub max_frame_pixels: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Capability {
    pub operation: Operation,
    pub availability: Availability,
    pub execution_path: ExecutionPath,
    pub effects: Vec<SideEffect>,
    pub delivery: DeliverySemantics,
    pub limits: Option<CapabilityLimits>,
}

impl Capability {
    pub fn unsupported(operation: Operation, execution_path: ExecutionPath) -> Self {
        Self {
            operation,
            availability: Availability::Unsupported,
            execution_path,
            effects: Vec::new(),
            delivery: DeliverySemantics::Snapshot,
            limits: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendErrorKind {
    InvalidArgument,
    InvalidWindow,
    Unsupported,
    PermissionDenied,
    Timeout,
    Conflict,
    ResourceUnavailable,
    PartialExecution,
    PlatformFailure,
}

/// Structured delivery progress for an operation that may have had side effects.
/// `submitted` counts calls the adapter observed as accepted; `attempted` also
/// includes a call whose delivery result could not be determined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionOutcome {
    NotSubmitted,
    PartialOrUnknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ExecutionProgress {
    pub outcome: ExecutionOutcome,
    pub submitted: usize,
    pub attempted: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendError {
    pub kind: BackendErrorKind,
    pub message: String,
    pub execution: Option<ExecutionProgress>,
}

impl BackendError {
    pub fn new(kind: BackendErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            execution: None,
        }
    }

    pub fn with_execution(mut self, execution: ExecutionProgress) -> Self {
        self.execution = Some(execution);
        self
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.message)
    }
}

impl Error for BackendError {}

/// Operations required by application use cases, independent of MCP and OS APIs.
pub trait ComputerBackend: Send + Sync {
    fn start_capture(
        &self,
        _window_id: &WindowId,
        _max_pixels: u64,
    ) -> Result<Box<dyn FrameCapture>, BackendError> {
        Err(BackendError::new(
            BackendErrorKind::Unsupported,
            "continuous capture is unavailable",
        ))
    }
    /// Capabilities are static per backend: resources that build the status
    /// payload keep a cached table instead of re-allocating it per call.
    fn capabilities(&self) -> Arc<[Capability]>;
    /// Returns the advertised availability for one operation.
    ///
    /// The default scans [`Self::capabilities`] for backends that only need to
    /// describe their capabilities once; allocation-sensitive backends should
    /// override this to answer from constants.
    fn capability_availability(&self, operation: Operation) -> Option<Availability> {
        self.capabilities()
            .iter()
            .find(|capability| capability.operation == operation)
            .map(|capability| capability.availability)
    }
    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError>;
    fn capture_window(&self, window_id: &WindowId) -> Result<Frame, BackendError>;
    fn click_window(&self, window_id: &WindowId, x: i32, y: i32) -> Result<(), BackendError>;
    fn type_text(&self, window_id: &WindowId, text: &str) -> Result<(), BackendError>;
    fn inject_touch_frame(&self, contacts: &[TouchContact]) -> Result<usize, BackendError>;
    fn active_touch_count(&self) -> usize;
    fn release_touches(&self) -> Result<(), BackendError>;
    fn reset_touch_device(&self);
}

/// A running platform capture owned by one realtime session.
pub trait FrameCapture: Send {
    fn mailbox(&self) -> std::sync::Arc<crate::media::LatestFrameMailbox>;
    fn stop(&mut self) -> Result<(), BackendError>;
}
