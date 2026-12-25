#![cfg(feature = "realtime")]

//! Gateway-side closed loop tests: `computer.stream.observe` -> model adapter
//! -> `computer.batch`, multi-session supervisor and interruption.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use multicu_computer_use::{
    application::ComputerUseApplication,
    backend::{
        Availability, BackendError, Capability, ComputerBackend, DeliverySemantics, ExecutionPath,
        Frame, Operation, SideEffect, TouchContact, WindowId, WindowInfo,
    },
    control::ControlRegistry,
    media::observation::Observation,
    realtime::{
        gateway::{
            GatewayActOutcome, GatewayEvent, GatewayLoop, GatewayObservation, GatewaySupervisor,
            GatewayTransport, McpGatewayTransport,
        },
        model_adapter::{InferenceBudget, ModelAdapter, ProposedAction},
    },
    server::ComputerServer,
};
use rmcp::{
    ClientHandler, RoleClient, ServiceExt,
    model::{CallToolRequestParams, ClientConfig},
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

fn observation(id: u64) -> GatewayObservation {
    GatewayObservation {
        observation_id: id.to_string(),
        image: vec![0xFF, 0xD8, 0xFF, 0xD9],
        width: 320,
        height: 200,
        source_width: 640,
        source_height: 360,
        audio_wav: None,
        diff: None,
        received_at: Instant::now(),
        image_base64: None,
        audio_base64: None,
        audio_source: None,
    }
}

struct FakeTransport {
    observe_calls: Mutex<Vec<bool>>,
    acts: Mutex<Vec<(String, ProposedAction)>>,
    observations: Mutex<usize>,
}

impl FakeTransport {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            observe_calls: Mutex::new(Vec::new()),
            acts: Mutex::new(Vec::new()),
            observations: Mutex::new(0),
        })
    }
}

#[async_trait]
impl GatewayTransport for FakeTransport {
    async fn observe(&self, force: bool) -> Result<GatewayObservation, String> {
        self.observe_calls.lock().unwrap().push(force);
        let id = {
            let mut counter = self.observations.lock().unwrap();
            *counter += 1;
            *counter as u64
        };
        Ok(observation(id))
    }

    async fn act(
        &self,
        _window_id: &WindowId,
        observation: &GatewayObservation,
        action: &ProposedAction,
    ) -> Result<GatewayActOutcome, String> {
        self.acts
            .lock()
            .unwrap()
            .push((observation.observation_id.clone(), action.clone()));
        Ok(GatewayActOutcome {
            ok: true,
            category: None,
            message: None,
        })
    }
}

struct FakeAdapter {
    delay: Duration,
    proposals: Mutex<VecDeque<ProposedAction>>,
    calls: AtomicUsize,
}

impl FakeAdapter {
    fn new(delay: Duration, proposals: Vec<ProposedAction>) -> Arc<Self> {
        Arc::new(Self {
            delay,
            proposals: Mutex::new(proposals.into()),
            calls: AtomicUsize::new(0),
        })
    }
}

#[async_trait]
impl ModelAdapter for FakeAdapter {
    async fn propose(
        &self,
        _observation: &Observation,
        _instruction: &str,
    ) -> Result<(ProposedAction, String), String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        let action = self
            .proposals
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(ProposedAction::Noop);
        Ok((action, "ok".into()))
    }
}

fn window_id() -> WindowId {
    WindowId::parse("opaque-window".into()).unwrap()
}

fn fast_budget() -> InferenceBudget {
    InferenceBudget::new(Duration::from_millis(10), (320, 200), (160, 100))
}

async fn wait_for(condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for condition");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

#[tokio::test]
async fn gateway_loop_observes_proposes_acts_and_refreshes_after_action() {
    let transport = FakeTransport::new();
    let adapter = FakeAdapter::new(
        Duration::from_millis(2),
        vec![
            ProposedAction::Click { x: 100, y: 100 },
            ProposedAction::Noop,
        ],
    );
    let mut gateway = GatewayLoop::new(
        Arc::clone(&transport) as Arc<dyn GatewayTransport>,
        Arc::clone(&adapter) as Arc<dyn ModelAdapter>,
        window_id(),
        "click the button",
    )
    .with_budget(fast_budget());
    let cancel = CancellationToken::new();
    let (_, mut interrupt) = tokio::sync::watch::channel(0u64);
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&events);
    let task_cancel = cancel.clone();
    let events_wait = Arc::clone(&events);
    let task = tokio::spawn(async move {
        gateway
            .run(&task_cancel, &mut interrupt, move |event| {
                recorder.lock().unwrap().push(event)
            })
            .await
    });
    // Wait for the click action, at least two proposals (click + noop) and the
    // third observation (the normal-paced one after the noop).
    wait_for(|| {
        let proposed = events_wait
            .lock()
            .unwrap()
            .iter()
            .filter(|event| matches!(event, GatewayEvent::Proposed(_)))
            .count();
        proposed >= 2 && transport.observe_calls.lock().unwrap().len() >= 3
    })
    .await;
    cancel.cancel();
    let report = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("gateway loop exits on cancel")
        .unwrap();

    assert!(report.proposals >= 2, "report={report:?}");
    assert_eq!(report.actions_attempted, 1, "report={report:?}");
    assert_eq!(report.actions_ok, 1, "report={report:?}");
    assert!(report.noops >= 1, "report={report:?}");
    assert!(report.cycles >= report.proposals, "report={report:?}");

    let acts = transport.acts.lock().unwrap().clone();
    assert_eq!(acts[0].1, ProposedAction::Click { x: 100, y: 100 });
    // First observation is forced; a successful action forces the next one too.
    let calls = transport.observe_calls.lock().unwrap().clone();
    assert!(calls[0], "initial observation must be forced");
    assert!(calls[1], "post-action observation must be forced");
    if calls.len() > 2 {
        assert!(!calls[2], "noop keeps normal pacing");
    }
    let events = events.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GatewayEvent::Observed { .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GatewayEvent::Proposed(_)))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GatewayEvent::Acted { .. }))
    );
}

#[tokio::test(start_paused = true)]
async fn gateway_loop_paces_from_cycle_start_not_after_inference() {
    // 150 ms inference against a 100 ms target interval: a cycle must be
    // max(target, inference) = 150 ms, not inference + interval = 250 ms.
    let transport = FakeTransport::new();
    let adapter = FakeAdapter::new(
        Duration::from_millis(150),
        vec![ProposedAction::Noop, ProposedAction::Noop],
    );
    let mut gateway = GatewayLoop::new(
        Arc::clone(&transport) as Arc<dyn GatewayTransport>,
        Arc::clone(&adapter) as Arc<dyn ModelAdapter>,
        window_id(),
        "wait",
    )
    .with_budget(InferenceBudget::new(
        Duration::from_millis(100),
        (320, 200),
        (160, 100),
    ));
    let cancel = CancellationToken::new();
    let (_, mut interrupt) = tokio::sync::watch::channel(0u64);
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&events);
    let task_cancel = cancel.clone();
    let events_wait = Arc::clone(&events);
    let started = tokio::time::Instant::now();
    let task = tokio::spawn(async move {
        gateway
            .run(&task_cancel, &mut interrupt, move |event| {
                recorder.lock().unwrap().push(event)
            })
            .await
    });
    wait_for(|| {
        events_wait
            .lock()
            .unwrap()
            .iter()
            .filter(|event| matches!(event, GatewayEvent::Proposed(_)))
            .count()
            >= 2
    })
    .await;
    let elapsed = started.elapsed();
    cancel.cancel();
    let report = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("gateway loop exits on cancel")
        .unwrap();
    assert!(report.proposals >= 2, "report={report:?}");
    // Two 150 ms model calls: 300 ms new vs 400 ms if `next_interval` were
    // slept unconditionally after each cycle.
    assert!(
        elapsed < Duration::from_millis(360),
        "two cycles took {elapsed:?} (double pacing regression)"
    );
}

#[tokio::test]
async fn supervisor_runs_sessions_concurrently_and_interrupts_in_flight_inference() {
    let supervisor = GatewaySupervisor::new();

    // Two concurrent sessions with a 60 ms model each.
    let started = Instant::now();
    let done = Arc::new(AtomicUsize::new(0));
    let mut transports = Vec::new();
    for index in 0..2 {
        let transport = FakeTransport::new();
        transports.push(Arc::clone(&transport));
        let adapter = FakeAdapter::new(
            Duration::from_millis(60),
            vec![ProposedAction::Noop, ProposedAction::Noop],
        );
        let gateway = GatewayLoop::new(
            Arc::clone(&transport) as Arc<dyn GatewayTransport>,
            adapter as Arc<dyn ModelAdapter>,
            window_id(),
            "wait",
        )
        .with_budget(fast_budget());
        let done = Arc::clone(&done);
        supervisor
            .spawn(format!("session-{index}"), gateway, move |event| {
                if matches!(event, GatewayEvent::Proposed(_)) {
                    done.fetch_add(1, Ordering::SeqCst);
                }
            })
            .unwrap();
    }
    wait_for(|| done.load(Ordering::SeqCst) >= 2).await;
    let concurrent_elapsed = started.elapsed();
    assert!(
        concurrent_elapsed < Duration::from_millis(115),
        "sessions did not run concurrently: {concurrent_elapsed:?}"
    );
    assert_eq!(supervisor.active_sessions().len(), 2);

    // Interrupt an in-flight model call: the slow session restarts from a
    // forced observation instead of waiting for its 5 s model.
    let slow_transport = FakeTransport::new();
    let slow_adapter = FakeAdapter::new(
        Duration::from_secs(5),
        vec![ProposedAction::Click { x: 1, y: 1 }],
    );
    let slow_gateway = GatewayLoop::new(
        Arc::clone(&slow_transport) as Arc<dyn GatewayTransport>,
        Arc::clone(&slow_adapter) as Arc<dyn ModelAdapter>,
        window_id(),
        "slow",
    )
    .with_budget(fast_budget());
    let slow_events = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&slow_events);
    supervisor
        .spawn("slow", slow_gateway, move |event| {
            recorder.lock().unwrap().push(event)
        })
        .unwrap();
    // Wait until the slow session is inside its propose call.
    wait_for(|| slow_adapter.calls.load(Ordering::SeqCst) >= 1).await;
    // Give the loop a moment to enter the 5 s propose future.
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(supervisor.interrupt("slow"));
    // The interrupted loop must issue a fresh observation promptly.
    let interrupted_at = Instant::now();
    wait_for(|| slow_transport.observe_calls.lock().unwrap().len() >= 2).await;
    assert!(
        interrupted_at.elapsed() < Duration::from_millis(500),
        "interrupt was not prompt: {:?}",
        interrupted_at.elapsed()
    );
    assert!(
        slow_transport
            .observe_calls
            .lock()
            .unwrap()
            .iter()
            .all(|&force| force),
        "interrupted restart must force a fresh observation"
    );
    assert!(!supervisor.interrupt("missing"));

    let reports = supervisor.shutdown().await;
    assert_eq!(reports.len(), 3, "reports={reports:?}");
    let slow_report = reports
        .iter()
        .find(|(id, _)| id == "slow")
        .map(|(_, report)| report)
        .unwrap();
    assert!(slow_report.interrupts >= 1, "slow report={slow_report:?}");
    let events = slow_events.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GatewayEvent::Interrupted))
    );
}

// --- MCP transport against the real in-process MCP server ------------------

#[derive(Default)]
struct ClickBackend {
    clicks: Mutex<Vec<(String, i32, i32)>>,
}

impl ComputerBackend for ClickBackend {
    fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        let capabilities: Vec<Capability> = [Operation::ClickWindow, Operation::TypeText]
            .into_iter()
            .map(|operation| Capability {
                operation,
                availability: Availability::Supported,
                execution_path: ExecutionPath::WindowMessages,
                effects: vec![SideEffect::EnqueuesWindowMessages],
                delivery: DeliverySemantics::MessagesQueued,
                limits: None,
            })
            .collect();
        capabilities.into()
    }
    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Ok(Vec::new())
    }
    fn capture_window(&self, _window_id: &WindowId) -> Result<Frame, BackendError> {
        Ok(Frame {
            width: 1,
            height: 1,
            bgra: vec![0; 4],
        })
    }
    fn click_window(&self, window_id: &WindowId, x: i32, y: i32) -> Result<(), BackendError> {
        self.clicks
            .lock()
            .unwrap()
            .push((window_id.as_str().to_owned(), x, y));
        Ok(())
    }
    fn type_text(&self, _window_id: &WindowId, _text: &str) -> Result<(), BackendError> {
        Ok(())
    }
    fn inject_touch_frame(&self, _contacts: &[TouchContact]) -> Result<usize, BackendError> {
        Err(BackendError::new(
            multicu_computer_use::backend::BackendErrorKind::Unsupported,
            "touch unsupported in test backend",
        ))
    }
    fn active_touch_count(&self) -> usize {
        0
    }
    fn release_touches(&self) -> Result<(), BackendError> {
        Ok(())
    }
    fn reset_touch_device(&self) {}
}

struct Client;
impl ClientHandler for Client {
    fn get_info(&self) -> ClientConfig {
        ClientConfig::default()
    }
}

async fn call(
    client: &rmcp::service::RunningService<RoleClient, Client>,
    name: &str,
    arguments: Value,
) -> Result<Value, String> {
    let result = client
        .call_tool(
            CallToolRequestParams::new(name.to_owned())
                .with_arguments(arguments.as_object().cloned().unwrap()),
        )
        .await
        .map_err(|error| format!("MCP call failed: {error}"))?;
    let text = result.content[0].as_text().unwrap().text.clone();
    let value: Value = serde_json::from_str(&text).unwrap();
    if result.is_error == Some(true) {
        return Err(format!(
            "{}: {}",
            value["category"].as_str().unwrap_or("error"),
            value["message"].as_str().unwrap_or("tool error")
        ));
    }
    Ok(value)
}

#[tokio::test]
async fn mcp_gateway_transport_scales_click_and_round_trips_computer_batch() {
    let backend = Arc::new(ClickBackend::default());
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("gateway").unwrap();
    let application = Arc::new(ComputerUseApplication::new(
        controls.clone(),
        backend.clone(),
    ));
    let manager = Arc::new(
        multicu_computer_use::realtime::session::RealtimeSessionManager::new(
            controls,
            Arc::new(|_| Ok(())),
        ),
    );
    let (server_io, client_io) = tokio::io::duplex(65536);
    let server = tokio::spawn(async move {
        ComputerServer::with_realtime(application, manager)
            .serve(server_io)
            .await
    });
    let client = Client.serve(client_io).await.unwrap();
    let server = server.await.unwrap().unwrap();

    let transport = McpGatewayTransport::new(
        client.peer().clone(),
        lease.lease_id.clone(),
        lease.lease_epoch,
        "session-1",
    );
    let observation = GatewayObservation {
        observation_id: "7".into(),
        image: vec![0xFF, 0xD8, 0xFF, 0xD9],
        width: 320,
        height: 200,
        source_width: 640,
        source_height: 360,
        audio_wav: None,
        diff: None,
        received_at: Instant::now(),
        image_base64: None,
        audio_base64: None,
        audio_source: None,
    };
    let outcome = transport
        .act(
            &window_id(),
            &observation,
            &ProposedAction::Click { x: 100, y: 100 },
        )
        .await
        .unwrap();
    assert!(outcome.ok, "outcome={outcome:?}");
    let clicks = backend.clicks.lock().unwrap().clone();
    assert_eq!(clicks, vec![("opaque-window".to_owned(), 200, 180)]);

    // No session exists for this client: observe surfaces the MCP error.
    let error = transport.observe(false).await.unwrap_err();
    assert!(
        error.contains("session_unavailable") || error.contains("media_failed"),
        "error={error}"
    );

    let batch = call(
        &client,
        "computer.batch",
        json!({"lease_id": lease.lease_id, "actions": [{"action":"click","window_id":"opaque-window","x":1,"y":2}]}),
    )
    .await
    .unwrap();
    assert_eq!(batch["results"][0]["ok"], true);

    let _ = client.cancel().await;
    let _ = server.cancel().await;
}

#[tokio::test]
async fn gateway_loop_with_tiered_adapter_and_trace_recorder_persists_steps() {
    use multicu_computer_use::realtime::{
        tiered_adapter::{
            FastReflexAdapter, FastReflexProposal, TierRouterConfig, TieredModelAdapter,
        },
        trace::{TraceRecorder, TraceRecorderConfig, TraceStep},
    };

    struct StaticFast;

    #[async_trait]
    impl FastReflexAdapter for StaticFast {
        async fn propose_fast(
            &self,
            _observation: &Observation,
            _instruction: &str,
            _subgoal_hint: Option<&str>,
        ) -> Result<FastReflexProposal, String> {
            Ok(FastReflexProposal {
                action: ProposedAction::Click { x: 80, y: 50 },
                confidence: 0.92,
                escalate_reason: None,
                raw_text: "c 251 251".into(),
            })
        }
    }

    struct StaticSlow;

    #[async_trait]
    impl ModelAdapter for StaticSlow {
        async fn propose(
            &self,
            _observation: &Observation,
            _instruction: &str,
        ) -> Result<(ProposedAction, String), String> {
            Ok((ProposedAction::Click { x: 160, y: 100 }, "c 502 503".into()))
        }
    }

    let root = std::env::temp_dir().join(format!("multicu-gateway-trace-{}", uuid::Uuid::new_v4()));
    let recorder = Arc::new(
        TraceRecorder::create(TraceRecorderConfig::new(&root, "tiered-demo")).expect("recorder"),
    );
    let slow = Arc::new(StaticSlow);
    let tiered = Arc::new(TieredModelAdapter::new(
        Arc::new(StaticFast),
        Arc::clone(&slow) as Arc<dyn ModelAdapter>,
        TierRouterConfig {
            down_streak_required: 1,
            skip_static_frames: false,
            ..Default::default()
        },
    ));
    let transport = FakeTransport::new();
    let stop = CancellationToken::new();
    let (_tx, mut rx) = tokio::sync::watch::channel(0u64);
    let mut gateway = GatewayLoop::new(
        Arc::clone(&transport) as Arc<dyn GatewayTransport>,
        Arc::clone(&tiered) as Arc<dyn ModelAdapter>,
        window_id(),
        "click ok",
    )
    .with_budget(InferenceBudget::new(
        Duration::from_millis(1),
        (320, 200),
        (160, 100),
    ))
    .with_trace_recorder(Arc::clone(&recorder));

    let stop_clone = stop.clone();
    let mut seen_proposals = 0usize;
    let report = gateway
        .run(&stop, &mut rx, |event| {
            if matches!(event, GatewayEvent::Proposed(_)) {
                seen_proposals += 1;
                if seen_proposals >= 2 {
                    stop_clone.cancel();
                }
            }
        })
        .await;

    assert_eq!(report.proposals, 2);
    let stats = tiered.stats();
    assert_eq!(stats.t2_slow_calls, 1);
    assert_eq!(stats.t1_fast_calls, 1);
    recorder.flush().expect("flush trace");

    let events_path = recorder.session_dir().join("events.jsonl");
    let lines: Vec<TraceStep> = std::fs::read_to_string(&events_path)
        .expect("read events.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("parse step"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert!(
        recorder
            .session_dir()
            .join(&lines[0].obs.frame_path)
            .exists()
    );
    assert!(
        recorder
            .session_dir()
            .join(&lines[1].obs.frame_path)
            .exists()
    );

    let _ = std::fs::remove_dir_all(&root);
}
