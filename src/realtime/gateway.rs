//! Gateway-side closed loop: `computer.stream.observe` -> model adapter ->
//! `computer.batch`.
//!
//! The endpoint stays model-neutral. This module is the Agent/Model Gateway
//! side of the contract: it binds an MCP client (`computer.stream.observe` /
//! `computer.batch`) to a [`ModelAdapter`], runs a paced, single-flight loop
//! per session, and lets a supervisor drive several sessions concurrently and
//! interrupt an in-flight model call (barge-in / user stop).

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::{
    model_adapter::{InferenceBudget, ModelAdapter, ModelProposal, ProposedAction},
    trace::{TraceCycleInput, TraceOutcome, TraceRecorder},
};
use crate::{
    backend::WindowId,
    media::observation::{Observation, ObservationDiffMeta},
};

/// Observation fetched from the endpoint through `computer.stream.observe`.
#[derive(Clone, Debug)]
pub struct GatewayObservation {
    /// Endpoint observation id; cite it when proposing an action.
    pub observation_id: String,
    /// JPEG bytes (`image/jpeg`).
    pub image: Vec<u8>,
    /// JPEG dimensions after downscaling.
    pub width: u32,
    pub height: u32,
    /// Captured frame dimensions before downscaling (used to map observation
    /// pixel coordinates back to window client pixels).
    pub source_width: u32,
    pub source_height: u32,
    /// Optional non-silent capture audio window (WAV PCM16 mono 16 kHz).
    pub audio_wav: Option<Vec<u8>>,
    /// Optional deterministic tile-level diff metadata.
    pub diff: Option<ObservationDiffMeta>,
    /// Optional pre-encoded base64 JPEG from MCP JSON for zero-reencode passthrough.
    pub image_base64: Option<String>,
    /// Optional pre-encoded base64 WAV from MCP JSON for zero-reencode passthrough.
    pub audio_base64: Option<String>,
    /// Optional audio capture source tag (`"mic"` or `"loopback"`).
    pub audio_source: Option<String>,
    pub received_at: Instant,
}

impl GatewayObservation {
    /// Decode the JSON payload returned by `computer.stream.observe`.
    pub fn from_mcp_json(value: &Value) -> Result<Self, String> {
        let observation_id = value["observation_id"]
            .as_str()
            .ok_or("observe: observation_id missing")?
            .to_owned();
        let width = value["width"]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or("observe: width missing")?;
        let height = value["height"]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or("observe: height missing")?;
        let source_width = value["source_width"]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(width);
        let source_height = value["source_height"]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(height);
        let media_type = value["media_type"].as_str().unwrap_or("image/jpeg");
        if !media_type.eq_ignore_ascii_case("image/jpeg") {
            return Err(format!("observe: unsupported media_type {media_type}"));
        }
        let image_b64 = value["image_base64"]
            .as_str()
            .ok_or("observe: image_base64 missing")?;
        let image = base64::engine::general_purpose::STANDARD
            .decode(image_b64)
            .map_err(|error| format!("observe: invalid image_base64: {error}"))?;
        let audio_b64 = value["audio_base64"].as_str();
        let audio_wav = match audio_b64 {
            Some(encoded) => Some(
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|error| format!("observe: invalid audio_base64: {error}"))?,
            ),
            None => None,
        };
        let audio_source = value["audio_source"].as_str().map(str::to_owned);
        let diff = value
            .get("diff")
            .filter(|entry| !entry.is_null())
            .and_then(|entry| serde_json::from_value::<ObservationDiffMeta>(entry.clone()).ok());
        Ok(Self {
            observation_id,
            image,
            width,
            height,
            source_width,
            source_height,
            audio_wav,
            diff,
            image_base64: Some(image_b64.to_owned()),
            audio_base64: audio_b64.map(str::to_owned),
            audio_source,
            received_at: Instant::now(),
        })
    }

    /// Decode the raw JSON text returned by `computer.stream.observe` in one
    /// pass. Base64 payloads borrow the temporary JSON document's owned strings
    /// and decode directly, skipping the intermediate `serde_json::Value` DOM
    /// and its full-document re-serialization.
    pub fn from_mcp_json_str(text: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct RawObservation<'a> {
            observation_id: String,
            width: u32,
            height: u32,
            source_width: Option<u32>,
            source_height: Option<u32>,
            #[serde(borrow)]
            media_type: Option<std::borrow::Cow<'a, str>>,
            image_base64: String,
            audio_base64: Option<String>,
            audio_source: Option<String>,
            diff: Option<ObservationDiffMeta>,
        }
        let raw: RawObservation<'_> = serde_json::from_str(text)
            .map_err(|error| format!("observe: invalid JSON: {error}"))?;
        let media_type = raw.media_type.as_deref().unwrap_or("image/jpeg");
        if !media_type.eq_ignore_ascii_case("image/jpeg") {
            return Err(format!("observe: unsupported media_type {media_type}"));
        }
        let image = base64::engine::general_purpose::STANDARD
            .decode(&raw.image_base64)
            .map_err(|error| format!("observe: invalid image_base64: {error}"))?;
        let audio_wav = match raw.audio_base64.as_deref() {
            Some(encoded) => Some(
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|error| format!("observe: invalid audio_base64: {error}"))?,
            ),
            None => None,
        };
        Ok(Self {
            observation_id: raw.observation_id,
            image,
            width: raw.width,
            height: raw.height,
            source_width: raw.source_width.unwrap_or(raw.width),
            source_height: raw.source_height.unwrap_or(raw.height),
            audio_wav,
            diff: raw.diff,
            image_base64: Some(raw.image_base64),
            audio_base64: raw.audio_base64,
            audio_source: raw.audio_source,
            received_at: Instant::now(),
        })
    }

    /// Map observation-pixel coordinates to captured-frame (window client)
    /// pixels.
    pub fn scale_to_source(&self, x: i32, y: i32) -> (i32, i32) {
        let sx = if self.width == 0 {
            x
        } else {
            ((i64::from(x) * i64::from(self.source_width)) / i64::from(self.width)) as i32
        };
        let sy = if self.height == 0 {
            y
        } else {
            ((i64::from(y) * i64::from(self.source_height)) / i64::from(self.height)) as i32
        };
        (sx, sy)
    }

    /// Convert into the adapter-facing observation.
    pub fn to_adapter_observation(&self) -> Observation {
        self.adapter_observation(
            self.image.clone(),
            self.audio_wav.clone(),
            self.image_base64.clone(),
            self.audio_base64.clone(),
            self.audio_source.clone(),
        )
    }

    fn take_adapter_observation(&mut self) -> Observation {
        let jpeg = std::mem::take(&mut self.image);
        let audio_wav = self.audio_wav.take();
        let image_base64 = self.image_base64.take();
        let audio_base64 = self.audio_base64.take();
        let audio_source = self.audio_source.take();
        self.adapter_observation(jpeg, audio_wav, image_base64, audio_base64, audio_source)
    }

    fn adapter_observation(
        &self,
        jpeg: Vec<u8>,
        audio_wav: Option<Vec<u8>>,
        image_base64: Option<String>,
        audio_base64: Option<String>,
        audio_source: Option<String>,
    ) -> Observation {
        Observation {
            observation_id: self.observation_id.parse::<u64>().unwrap_or(0),
            jpeg,
            width: self.width,
            height: self.height,
            source_width: self.source_width,
            source_height: self.source_height,
            captured_at: self.received_at,
            audio_wav,
            diff: self.diff,
            image_base64,
            audio_base64,
            audio_source,
        }
    }
}

/// Per-item outcome of a `computer.batch` call made by a transport.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayActOutcome {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl GatewayActOutcome {
    fn ok() -> Self {
        Self {
            ok: true,
            category: None,
            message: None,
        }
    }
}

/// Transport contract between the gateway loop and the endpoint's MCP tools.
#[async_trait]
pub trait GatewayTransport: Send + Sync {
    /// Call `computer.stream.observe`.
    async fn observe(&self, force: bool) -> Result<GatewayObservation, String>;
    /// Call `computer.batch` with one action derived from `action`; the
    /// transport maps observation coordinates to window client pixels.
    async fn act(
        &self,
        window_id: &WindowId,
        observation: &GatewayObservation,
        action: &ProposedAction,
    ) -> Result<GatewayActOutcome, String>;
    /// Optional speculative hint fired while waiting on model inference so
    /// transports can pre-encode or warm the next observation during model RTT.
    /// Defaults to a no-op with zero overhead.
    fn pre_observe(&self, _force: bool) {}
}

/// Events reported by [`GatewayLoop`] (each cycle).
#[derive(Clone, Debug)]
pub enum GatewayEvent {
    Observed {
        observation_id: String,
        width: u32,
        height: u32,
        has_audio: bool,
    },
    Proposed(ModelProposal),
    Acted {
        observation_id: String,
        action: ProposedAction,
        outcome: Result<GatewayActOutcome, String>,
    },
    Interrupted,
    ObserveFailed(String),
    InferenceFailed(String),
}

/// Summary of one gateway loop run.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GatewayReport {
    pub cycles: u64,
    pub proposals: u64,
    pub noops: u64,
    pub actions_attempted: u64,
    pub actions_ok: u64,
    pub actions_rejected: u64,
    pub action_errors: u64,
    pub observe_errors: u64,
    pub inference_errors: u64,
    pub interrupts: u64,
    pub mean_inference_ns: u64,
}

/// Runs one session: observe (MCP) -> model adapter -> act (batch), paced by
/// an [`InferenceBudget`]. Single-flight; an interrupt cancels the in-flight
/// model request (connection dropped) and restarts from a fresh observation.
pub struct GatewayLoop {
    transport: Arc<dyn GatewayTransport>,
    adapter: Arc<dyn ModelAdapter>,
    window_id: WindowId,
    instruction: String,
    budget: InferenceBudget,
    trace_recorder: Option<Arc<TraceRecorder>>,
    speculative_pre_observe: bool,
}

/// Resolve when the interrupt generation changes. A closed sender (no
/// interrupts remain) resolves never instead of spinning.
async fn interrupt_changed(receiver: &mut watch::Receiver<u64>) -> bool {
    match receiver.changed().await {
        Ok(()) => true,
        Err(_) => std::future::pending::<bool>().await,
    }
}

impl InferenceBudget {
    /// CUDAGraph-aligned Ring-1 HD budget (`1024x576`, backing off to `576x324`).
    pub fn ring1_hd() -> Self {
        Self::new(Duration::from_millis(100), (1024, 576), (576, 324))
    }
}

impl GatewayLoop {
    pub fn new(
        transport: Arc<dyn GatewayTransport>,
        adapter: Arc<dyn ModelAdapter>,
        window_id: WindowId,
        instruction: impl Into<String>,
    ) -> Self {
        Self {
            transport,
            adapter,
            window_id,
            instruction: instruction.into(),
            budget: InferenceBudget::new(Duration::from_millis(100), (320, 200), (160, 100)),
            trace_recorder: None,
            speculative_pre_observe: false,
        }
    }

    pub fn with_budget(mut self, budget: InferenceBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Enable speculative [`GatewayTransport::pre_observe`] hints while waiting
    /// on model inference RTT. Defaults to `false`.
    pub fn with_speculative_pre_observe(mut self, enabled: bool) -> Self {
        self.speculative_pre_observe = enabled;
        self
    }

    /// Attach an opt-in dual-use [`TraceRecorder`] to persist observations,
    /// diff metadata, proposals, and outcomes for Route A/B training.
    pub fn with_trace_recorder(mut self, recorder: Arc<TraceRecorder>) -> Self {
        self.trace_recorder = Some(recorder);
        self
    }

    pub fn budget(&self) -> &InferenceBudget {
        &self.budget
    }

    pub async fn run<F>(
        &mut self,
        cancellation: &CancellationToken,
        interrupt: &mut watch::Receiver<u64>,
        mut on_event: F,
    ) -> GatewayReport
    where
        F: FnMut(GatewayEvent),
    {
        let mut report = GatewayReport::default();
        let mut inference_total = Duration::ZERO;
        let mut force_next = true;
        while !cancellation.is_cancelled() {
            let cycle_started = tokio::time::Instant::now();
            // 1. Observe through computer.stream.observe.
            let observation = tokio::select! {
                _ = cancellation.cancelled() => break,
                _ = interrupt_changed(interrupt) => {
                    report.interrupts += 1;
                    force_next = true;
                    on_event(GatewayEvent::Interrupted);
                    continue;
                }
                result = self.transport.observe(force_next) => result,
            };
            let mut observation = match observation {
                Ok(observation) => observation,
                Err(error) => {
                    report.observe_errors += 1;
                    on_event(GatewayEvent::ObserveFailed(error));
                    tokio::select! {
                        _ = cancellation.cancelled() => break,
                        _ = interrupt_changed(interrupt) => {
                            report.interrupts += 1;
                            force_next = true;
                            on_event(GatewayEvent::Interrupted);
                        }
                        _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                    }
                    continue;
                }
            };
            force_next = false;
            report.cycles += 1;
            on_event(GatewayEvent::Observed {
                observation_id: observation.observation_id.clone(),
                width: observation.width,
                height: observation.height,
                has_audio: observation.audio_wav.is_some(),
            });

            // 2. Ask the model; an interrupt drops the in-flight request.
            let adapter_observation = observation.take_adapter_observation();
            if self.speculative_pre_observe {
                self.transport.pre_observe(force_next);
            }
            let started = Instant::now();
            let proposal = tokio::select! {
                _ = cancellation.cancelled() => break,
                _ = interrupt_changed(interrupt) => {
                    report.interrupts += 1;
                    force_next = true;
                    on_event(GatewayEvent::Interrupted);
                    continue;
                }
                result = self.adapter.propose(&adapter_observation, &self.instruction) => result,
            };
            let inference = started.elapsed();
            self.budget.observe_latency(inference);
            match proposal {
                Ok((action, text)) => {
                    report.proposals += 1;
                    inference_total += inference;
                    let proposal = ModelProposal {
                        observation_id: adapter_observation.observation_id,
                        action: action.clone(),
                        inference,
                        model_text: text,
                    };
                    on_event(GatewayEvent::Proposed(proposal));
                    let interrupt_gen = *interrupt.borrow();
                    let inference_us = inference.as_micros().min(u128::from(u64::MAX)) as u64;
                    match action {
                        ProposedAction::Noop => {
                            report.noops += 1;
                            if let Some(recorder) = &self.trace_recorder {
                                let _ = recorder.record_cycle(TraceCycleInput {
                                    observation_id: adapter_observation.observation_id,
                                    width: adapter_observation.width,
                                    height: adapter_observation.height,
                                    source_width: adapter_observation.source_width,
                                    source_height: adapter_observation.source_height,
                                    jpeg: &adapter_observation.jpeg,
                                    audio_wav: adapter_observation.audio_wav.as_deref(),
                                    diff: adapter_observation.diff,
                                    interrupt_gen,
                                    instruction: &self.instruction,
                                    action: &ProposedAction::Noop,
                                    inference_us,
                                    act_submit_us: 0,
                                    outcome: TraceOutcome::Skipped,
                                    error_category: None,
                                });
                            }
                        }
                        action => {
                            // Custom transports may inspect both payloads during act.
                            observation.image = adapter_observation.jpeg;
                            observation.audio_wav = adapter_observation.audio_wav;
                            observation.image_base64 = adapter_observation.image_base64;
                            observation.audio_base64 = adapter_observation.audio_base64;
                            observation.audio_source = adapter_observation.audio_source;
                            report.actions_attempted += 1;
                            let act_started = Instant::now();
                            let outcome = self
                                .transport
                                .act(&self.window_id, &observation, &action)
                                .await;
                            let act_submit_us =
                                act_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                            let (trace_outcome, error_category) = match &outcome {
                                Ok(result) if result.ok => {
                                    report.actions_ok += 1;
                                    force_next = true;
                                    (TraceOutcome::Submitted, None)
                                }
                                Ok(result) => {
                                    report.actions_rejected += 1;
                                    (TraceOutcome::Rejected, result.category.clone())
                                }
                                Err(err) => {
                                    report.action_errors += 1;
                                    (TraceOutcome::PartialUnknown, Some(err.clone()))
                                }
                            };
                            if let Some(recorder) = &self.trace_recorder {
                                let _ = recorder.record_cycle(TraceCycleInput {
                                    observation_id: adapter_observation.observation_id,
                                    width: observation.width,
                                    height: observation.height,
                                    source_width: observation.source_width,
                                    source_height: observation.source_height,
                                    jpeg: &observation.image,
                                    audio_wav: observation.audio_wav.as_deref(),
                                    diff: observation.diff,
                                    interrupt_gen,
                                    instruction: &self.instruction,
                                    action: &action,
                                    inference_us,
                                    act_submit_us,
                                    outcome: trace_outcome,
                                    error_category,
                                });
                            }
                            on_event(GatewayEvent::Acted {
                                observation_id: observation.observation_id.clone(),
                                action,
                                outcome,
                            });
                        }
                    }
                }
                Err(error) => {
                    report.inference_errors += 1;
                    on_event(GatewayEvent::InferenceFailed(error));
                }
            }

            // 3. Pace the next cycle to `max(target_interval, mean_latency)`
            // measured from the cycle start, so a slow model is never
            // penalised with a second full wait; interruptions restart
            // immediately.
            let wait = self
                .budget
                .next_interval()
                .saturating_sub(cycle_started.elapsed());
            if wait.is_zero() {
                continue;
            }
            tokio::select! {
                _ = cancellation.cancelled() => break,
                _ = interrupt_changed(interrupt) => {
                    report.interrupts += 1;
                    force_next = true;
                    on_event(GatewayEvent::Interrupted);
                }
                _ = tokio::time::sleep(wait) => {}
            }
        }
        if let Some(recorder) = &self.trace_recorder {
            let _ = recorder.flush();
        }
        if report.proposals > 0 {
            report.mean_inference_ns = (inference_total.as_nanos() / u128::from(report.proposals))
                .min(u64::MAX as u128) as u64;
        }
        report
    }
}

struct ManagedSession {
    stop: CancellationToken,
    interrupt: watch::Sender<u64>,
    task: tokio::task::JoinHandle<GatewayReport>,
}

/// Runs several [`GatewayLoop`]s concurrently (one per session) and lets the
/// caller interrupt or stop an individual session.
#[derive(Default)]
pub struct GatewaySupervisor {
    sessions: Mutex<HashMap<String, ManagedSession>>,
}

impl GatewaySupervisor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn one session loop. Duplicate session ids are rejected.
    pub fn spawn<F>(
        &self,
        session_id: impl Into<String>,
        mut gateway: GatewayLoop,
        on_event: F,
    ) -> Result<(), String>
    where
        F: FnMut(GatewayEvent) + Send + 'static,
    {
        let session_id = session_id.into();
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        if sessions.contains_key(&session_id) {
            return Err(format!("gateway session {session_id} already exists"));
        }
        let stop = CancellationToken::new();
        let (interrupt, mut receiver) = watch::channel(0u64);
        let task_stop = stop.clone();
        let task =
            tokio::spawn(async move { gateway.run(&task_stop, &mut receiver, on_event).await });
        sessions.insert(
            session_id,
            ManagedSession {
                stop,
                interrupt,
                task,
            },
        );
        Ok(())
    }

    /// Interrupt the in-flight model call of one session (barge-in). The loop
    /// drops the request and restarts from a forced fresh observation.
    pub fn interrupt(&self, session_id: &str) -> bool {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        match sessions.get(session_id) {
            Some(session) => {
                session.interrupt.send_modify(|generation| {
                    *generation = generation.wrapping_add(1);
                });
                true
            }
            None => false,
        }
    }

    /// Signal one session to stop (its loop exits on cancellation).
    pub fn cancel(&self, session_id: &str) -> bool {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        match sessions.get(session_id) {
            Some(session) => {
                session.stop.cancel();
                true
            }
            None => false,
        }
    }

    pub fn active_sessions(&self) -> Vec<String> {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        sessions.keys().cloned().collect()
    }

    /// Cancel every session and wait for all loops to finish, returning their
    /// reports in completion order.
    pub async fn shutdown(&self) -> Vec<(String, GatewayReport)> {
        let mut handles: Vec<(String, tokio::task::JoinHandle<GatewayReport>)> =
            std::mem::take(&mut *self.sessions.lock().unwrap_or_else(PoisonError::into_inner))
                .into_iter()
                .map(|(id, session)| {
                    session.stop.cancel();
                    (id, session.task)
                })
                .collect();
        let mut reports = Vec::with_capacity(handles.len());
        for (id, handle) in handles.drain(..) {
            if let Ok(report) = handle.await {
                reports.push((id, report));
            }
        }
        reports
    }
}

/// MCP-backed transport using an rmcp client peer. `observe` calls
/// `computer.stream.observe`; `act` calls `computer.batch`.
pub struct McpGatewayTransport {
    peer: rmcp::service::Peer<rmcp::RoleClient>,
    lease_id: String,
    lease_epoch: u64,
    session_id: String,
}

impl McpGatewayTransport {
    pub fn new(
        peer: rmcp::service::Peer<rmcp::RoleClient>,
        lease_id: impl Into<String>,
        lease_epoch: u64,
        session_id: impl Into<String>,
    ) -> Self {
        Self {
            peer,
            lease_id: lease_id.into(),
            lease_epoch,
            session_id: session_id.into(),
        }
    }

    async fn call_raw(&self, name: &'static str, arguments: Value) -> Result<String, String> {
        use rmcp::model::{CallToolRequestParams, ContentBlock};
        let Value::Object(arguments) = arguments else {
            return Err(format!("{name}: arguments must be a JSON object"));
        };
        let result = self
            .peer
            .call_tool(CallToolRequestParams::new(name).with_arguments(arguments))
            .await
            .map_err(|error| format!("{name}: MCP call failed: {error}"))?;
        let text = result
            .content
            .into_iter()
            .next()
            .and_then(|content| match content {
                ContentBlock::Text(text) => Some(text.text),
                _ => None,
            })
            .ok_or_else(|| format!("{name}: tool result has no JSON text"))?;
        if result.is_error == Some(true) {
            // Errors are tiny: only parse the DOM on the failure branch.
            let value: Value = serde_json::from_str(&text)
                .map_err(|error| format!("{name}: invalid JSON result: {error}"))?;
            let category = value["category"].as_str().unwrap_or("error");
            let message = value["message"].as_str().unwrap_or("tool call failed");
            return Err(format!("{name}: {category}: {message}"));
        }
        Ok(text)
    }
}

#[derive(Deserialize)]
struct BatchResponse {
    #[serde(default)]
    results: Vec<BatchResultItem>,
}

#[derive(Deserialize)]
struct BatchResultItem {
    ok: bool,
    #[serde(default)]
    error: Option<BatchErrorItem>,
}

#[derive(Deserialize)]
struct BatchErrorItem {
    category: String,
    message: String,
}

#[async_trait]
impl GatewayTransport for McpGatewayTransport {
    async fn observe(&self, force: bool) -> Result<GatewayObservation, String> {
        let text = self
            .call_raw(
                "computer.stream.observe",
                json!({
                    "session_id": self.session_id,
                    "lease_id": self.lease_id,
                    "lease_epoch": self.lease_epoch,
                    "force": force,
                }),
            )
            .await?;
        GatewayObservation::from_mcp_json_str(&text)
    }

    async fn act(
        &self,
        window_id: &WindowId,
        observation: &GatewayObservation,
        action: &ProposedAction,
    ) -> Result<GatewayActOutcome, String> {
        let batch_action = match action {
            ProposedAction::Noop => return Ok(GatewayActOutcome::ok()),
            ProposedAction::Click { x, y } => {
                let (x, y) = observation.scale_to_source(*x, *y);
                json!({
                    "action": "click",
                    "window_id": window_id.as_str(),
                    "x": x,
                    "y": y,
                })
            }
            ProposedAction::TypeText { text } => json!({
                "action": "type_text",
                "window_id": window_id.as_str(),
                "text": text,
            }),
        };
        let text = self
            .call_raw(
                "computer.batch",
                json!({
                    "lease_id": self.lease_id,
                    "actions": [batch_action],
                }),
            )
            .await?;
        let response: BatchResponse = serde_json::from_str(&text)
            .map_err(|error| format!("batch: invalid result: {error}"))?;
        let item = response
            .results
            .into_iter()
            .next()
            .ok_or("batch: empty results")?;
        Ok(GatewayActOutcome {
            ok: item.ok,
            category: item.error.as_ref().map(|error| error.category.clone()),
            message: item.error.map(|error| error.message),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn gateway_moves_payloads_through_inference_and_restores_them_for_act() {
        struct Probe {
            sample: Mutex<Option<GatewayObservation>>,
            image: usize,
            audio: usize,
            cancel: CancellationToken,
        }

        #[async_trait]
        impl ModelAdapter for Probe {
            async fn propose(
                &self,
                sample: &Observation,
                _: &str,
            ) -> Result<(ProposedAction, String), String> {
                assert_eq!(sample.jpeg.as_ptr() as usize, self.image);
                assert_eq!(
                    sample.audio_wav.as_ref().unwrap().as_ptr() as usize,
                    self.audio
                );
                assert_eq!(sample.observation_id, 42);
                Ok((ProposedAction::Click { x: 1, y: 1 }, String::new()))
            }
        }

        #[async_trait]
        impl GatewayTransport for Probe {
            async fn observe(&self, _: bool) -> Result<GatewayObservation, String> {
                Ok(self.sample.lock().unwrap().take().unwrap())
            }

            async fn act(
                &self,
                _: &WindowId,
                sample: &GatewayObservation,
                _: &ProposedAction,
            ) -> Result<GatewayActOutcome, String> {
                assert_eq!(sample.image.as_ptr() as usize, self.image);
                assert_eq!(
                    sample.audio_wav.as_ref().unwrap().as_ptr() as usize,
                    self.audio
                );
                assert_eq!(sample.observation_id, "0042");
                self.cancel.cancel();
                Ok(GatewayActOutcome::ok())
            }
        }

        let sample = GatewayObservation::from_mcp_json(&json!({
            "observation_id": "0042", "width": 320, "height": 200,
            "image_base64": "AAEC", "audio_base64": "UklGRg==",
        }))
        .unwrap();
        let probe = Arc::new(Probe {
            image: sample.image.as_ptr() as usize,
            audio: sample.audio_wav.as_ref().unwrap().as_ptr() as usize,
            sample: Mutex::new(Some(sample)),
            cancel: CancellationToken::new(),
        });
        let window = WindowId::parse("opaque-window".into()).unwrap();
        let mut gateway = GatewayLoop::new(probe.clone(), probe.clone(), window, "click");
        let (_, mut interrupt) = watch::channel(0);
        let report = gateway.run(&probe.cancel, &mut interrupt, |_| {}).await;
        assert_eq!(report.actions_ok, 1);
    }

    #[test]
    fn gateway_observation_decodes_mcp_json_and_scales_coordinates() {
        let value = json!({
            "observation_id": "42",
            "width": 320,
            "height": 200,
            "source_width": 640,
            "source_height": 360,
            "media_type": "image/jpeg",
            "image_base64": "AAEC",
            "audio_media_type": "audio/wav",
            "audio_base64": "UklGRg==",
        });
        let observation = GatewayObservation::from_mcp_json(&value).unwrap();
        assert_eq!(observation.observation_id, "42");
        assert_eq!(observation.image, vec![0, 1, 2]);
        assert_eq!(observation.audio_wav.as_deref(), Some(&b"RIFF"[..]));
        assert_eq!(observation.scale_to_source(100, 100), (200, 180));

        // The one-pass text parser must agree with the DOM path on the same payload.
        let text = serde_json::to_string(&value).unwrap();
        let direct = GatewayObservation::from_mcp_json_str(&text).unwrap();
        assert_eq!(direct.observation_id, observation.observation_id);
        assert_eq!(direct.image, observation.image);
        assert_eq!(direct.audio_wav, observation.audio_wav);
        assert_eq!(direct.scale_to_source(100, 100), (200, 180));
        let unsupported = r#"{"observation_id":"1","width":1,"height":1,"media_type":"image/png","image_base64":"AA=="}"#;
        assert!(GatewayObservation::from_mcp_json_str(unsupported).is_err());
    }

    #[tokio::test]
    async fn speculative_pre_observe_is_opt_in() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct HookProbe {
            pre_observe_calls: AtomicUsize,
            cancel: CancellationToken,
        }

        #[async_trait]
        impl ModelAdapter for HookProbe {
            async fn propose(
                &self,
                _: &Observation,
                _: &str,
            ) -> Result<(ProposedAction, String), String> {
                self.cancel.cancel();
                Ok((ProposedAction::Noop, String::new()))
            }
        }

        #[async_trait]
        impl GatewayTransport for HookProbe {
            async fn observe(&self, _: bool) -> Result<GatewayObservation, String> {
                GatewayObservation::from_mcp_json(&json!({
                    "observation_id": "1",
                    "width": 16,
                    "height": 16,
                    "image_base64": "AA==",
                }))
            }

            async fn act(
                &self,
                _: &WindowId,
                _: &GatewayObservation,
                _: &ProposedAction,
            ) -> Result<GatewayActOutcome, String> {
                Ok(GatewayActOutcome::ok())
            }

            fn pre_observe(&self, _: bool) {
                self.pre_observe_calls.fetch_add(1, Ordering::Relaxed);
            }
        }

        let window = WindowId::parse("opaque-window".into()).unwrap();

        let off = Arc::new(HookProbe {
            pre_observe_calls: AtomicUsize::new(0),
            cancel: CancellationToken::new(),
        });
        let mut gw_off = GatewayLoop::new(off.clone(), off.clone(), window.clone(), "wait");
        let (_, mut interrupt) = watch::channel(0);
        gw_off.run(&off.cancel, &mut interrupt, |_| {}).await;
        assert_eq!(off.pre_observe_calls.load(Ordering::Relaxed), 0);

        let on = Arc::new(HookProbe {
            pre_observe_calls: AtomicUsize::new(0),
            cancel: CancellationToken::new(),
        });
        let mut gw_on = GatewayLoop::new(on.clone(), on.clone(), window, "wait")
            .with_speculative_pre_observe(true);
        let (_, mut interrupt) = watch::channel(0);
        gw_on.run(&on.cancel, &mut interrupt, |_| {}).await;
        assert_eq!(on.pre_observe_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn ring1_hd_budget_and_base64_passthrough() {
        let budget = InferenceBudget::ring1_hd();
        assert_eq!(budget.target, (1024, 576));
        assert_eq!(budget.min_target, (576, 324));

        let mut gw_obs = GatewayObservation::from_mcp_json_str(
            r#"{"observation_id":"7","width":1024,"height":576,"image_base64":"AAEC","audio_base64":"UklGRg==","audio_source":"loopback"}"#,
        )
        .unwrap();
        let obs = gw_obs.take_adapter_observation();
        assert_eq!(obs.image_base64.as_deref(), Some("AAEC"));
        assert_eq!(obs.audio_base64.as_deref(), Some("UklGRg=="));
        assert_eq!(obs.audio_source.as_deref(), Some("loopback"));
    }
}
