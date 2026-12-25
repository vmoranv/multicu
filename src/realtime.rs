//! Experimental WebRTC transport contract.
//!
//! This module proves bounded command admission and correlation metadata. It does
//! not capture or encode the Windows desktop; WGC/WASAPI adapters remain separate.

pub mod action;
#[cfg(all(windows, feature = "media-codecs"))]
pub mod desktop;
pub mod gateway;
pub mod inproc;
pub mod model_adapter;
pub mod session;
pub mod tiered_adapter;
pub mod trace;

use serde::de::DeserializeOwned;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering, fence},
    mpsc::{SyncSender, TrySendError, sync_channel},
};
use tokio::{sync::mpsc, task::JoinHandle};
use webrtc::data_channel::{DataChannel, DataChannelEvent};

use serde::{Deserialize, Serialize};

use crate::control::ControlRegistry;

/// Peer connection contract used by realtime session adapters.
pub use webrtc::peer_connection::PeerConnection as WebRtcPeerConnection;

pub const DEFAULT_COMMAND_QUEUE_CAPACITY: usize = 32;
pub const DEFAULT_COMMAND_MESSAGE_LIMIT_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeEnvelope<T> {
    pub session_id: String,
    pub lease_epoch: u64,
    pub observation_id: String,
    pub command_id: String,
    pub payload: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    StaleLeaseEpoch,
    SessionMismatch,
    QueueFull,
    QueueClosed,
}

pub struct CommandQueue<T> {
    session_id: String,
    current_lease_epoch: u64,
    controls: Arc<ControlRegistry>,
    execution_open: Arc<AtomicBool>,
    tx: SyncSender<Option<RealtimeEnvelope<T>>>,
}

/// Receiver that dispatches dequeued commands only through the lease fence.
pub struct CommandReceiver<T> {
    session_id: String,
    current_lease_epoch: u64,
    controls: Arc<ControlRegistry>,
    execution_open: Arc<AtomicBool>,
    rx: std::sync::mpsc::Receiver<Option<RealtimeEnvelope<T>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchError {
    Empty,
    Closed,
    StaleLeaseEpoch,
    SessionMismatch,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CommandChannelResponse {
    Accepted {
        command_id: String,
    },
    Executed {
        command_id: String,
    },
    Rejected {
        command_id: Option<String>,
        reason: String,
    },
    ExecutionFailed {
        command_id: String,
        reason: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandChannelStartError {
    InvalidMessageLimit,
}

/// Optional behavior toggles for [`spawn_data_channel_command_session_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataChannelSessionOptions {
    /// Emit `CommandChannelResponse::Accepted` before the terminal
    /// `Executed` / `ExecutionFailed` response. Defaults to `true` for full
    /// backward compatibility; gateways that only consume terminal outcomes can
    /// set this to `false` to send a single DataChannel reply per command.
    pub emit_accepted: bool,
}

impl Default for DataChannelSessionOptions {
    fn default() -> Self {
        Self {
            emit_accepted: true,
        }
    }
}

/// Parse a DataChannel command envelope directly into the caller's typed
/// payload without an intermediate `serde_json::Value` DOM allocation.
pub fn parse_envelope_bytes<T: DeserializeOwned>(
    bytes: &[u8],
) -> Result<RealtimeEnvelope<T>, serde_json::Error> {
    serde_json::from_slice(bytes)
}

/// Owns the DataChannel reader and the lease-fenced command dispatcher.
/// Closing the session stops admission, fences queued commands from execution,
/// and lets the dispatcher exit without holding the peer connection open.
pub struct DataChannelCommandSession<T> {
    channel: Arc<dyn DataChannel>,
    queue: Arc<CommandQueue<T>>,
    reader: Option<JoinHandle<()>>,
    dispatcher: Option<JoinHandle<()>>,
    writer: Option<JoinHandle<()>>,
}

impl<T> DataChannelCommandSession<T> {
    pub async fn close(self) -> CommandCloseReport {
        self.close_with_timeout(std::time::Duration::from_millis(500))
            .await
    }

    pub async fn close_with_timeout(mut self, limit: std::time::Duration) -> CommandCloseReport {
        self.queue.shutdown();
        if let Some(reader) = self.reader.take() {
            reader.abort();
        }
        if let Some(writer) = self.writer.take() {
            writer.abort();
        }
        let dispatcher = self.dispatcher.take();
        let channel = Arc::clone(&self.channel);
        let drained = tokio::time::timeout(limit, async move {
            let _ = channel.close().await;
            if let Some(dispatcher) = dispatcher {
                let _ = dispatcher.await;
            }
        })
        .await
        .is_ok();
        CommandCloseReport {
            drained,
            execution_outcome_unknown: !drained,
        }
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CommandCloseReport {
    pub drained: bool,
    /// A synchronous callback may still be running; it was not force-cancelled.
    pub execution_outcome_unknown: bool,
}

impl<T> Drop for DataChannelCommandSession<T> {
    fn drop(&mut self) {
        self.queue.shutdown();
        if let Some(reader) = self.reader.take() {
            reader.abort();
        }
        // The blocking dispatcher drains admitted messages and exits after the
        // queue sender is dropped; dropping its JoinHandle detaches that cleanup.
        self.dispatcher.take();
        if let Some(writer) = self.writer.take() {
            writer.abort();
        }
    }
}

/// Attach a remote DataChannel to a bounded, lease-fenced command queue.
/// `execute` runs serially on a blocking worker because a Win32 submission may
/// block; it must not perform async work. Error events use a bounded side queue.
pub fn spawn_data_channel_command_session<T, F>(
    channel: Arc<dyn DataChannel>,
    queue: Arc<CommandQueue<T>>,
    receiver: CommandReceiver<T>,
    message_limit_bytes: usize,
    execute: F,
) -> Result<DataChannelCommandSession<T>, CommandChannelStartError>
where
    T: DeserializeOwned + Send + 'static,
    F: Fn(RealtimeEnvelope<T>) -> Result<(), String> + Send + 'static,
{
    spawn_data_channel_command_session_with_options(
        channel,
        queue,
        receiver,
        message_limit_bytes,
        DataChannelSessionOptions::default(),
        execute,
    )
}

/// Same as [`spawn_data_channel_command_session`], with explicit response
/// framing options (such as single terminal response mode).
pub fn spawn_data_channel_command_session_with_options<T, F>(
    channel: Arc<dyn DataChannel>,
    queue: Arc<CommandQueue<T>>,
    receiver: CommandReceiver<T>,
    message_limit_bytes: usize,
    options: DataChannelSessionOptions,
    execute: F,
) -> Result<DataChannelCommandSession<T>, CommandChannelStartError>
where
    T: DeserializeOwned + Send + 'static,
    F: Fn(RealtimeEnvelope<T>) -> Result<(), String> + Send + 'static,
{
    if message_limit_bytes == 0 || message_limit_bytes > DEFAULT_COMMAND_MESSAGE_LIMIT_BYTES {
        return Err(CommandChannelStartError::InvalidMessageLimit);
    }
    let (response_tx, mut response_rx) = mpsc::channel(DEFAULT_COMMAND_QUEUE_CAPACITY);
    let writer_channel = Arc::clone(&channel);
    let writer_queue = Arc::clone(&queue);
    let writer = tokio::spawn(async move {
        let mut buf = Vec::with_capacity(128);
        while let Some(response) = response_rx.recv().await {
            buf.clear();
            if serde_json::to_writer(&mut buf, &response).is_err() {
                continue;
            }
            let Ok(response) = std::str::from_utf8(&buf) else {
                continue;
            };
            if !matches!(
                tokio::time::timeout(
                    std::time::Duration::from_secs(2),
                    writer_channel.send_text(response)
                )
                .await,
                Ok(Ok(_))
            ) {
                writer_queue.shutdown();
                break;
            }
        }
    });

    let dispatch_responses = response_tx.clone();
    let dispatcher = tokio::task::spawn_blocking(move || {
        loop {
            let mut outcome = None;
            match receiver.execute_next_with_rejection(
                |command| {
                    let command_id = command.command_id.clone();
                    let result = execute(command);
                    outcome = Some((command_id, result));
                },
                |command_id, error| {
                    if error == DispatchError::StaleLeaseEpoch {
                        let _ =
                            dispatch_responses.blocking_send(CommandChannelResponse::Rejected {
                                command_id: Some(command_id),
                                reason: admission_reason(AdmissionError::StaleLeaseEpoch).into(),
                            });
                    }
                },
            ) {
                Ok(()) => {
                    // One producer emits acceptance (when enabled) then terminal
                    // outcome, after releasing the operation fence. Slow consumers
                    // cannot hold it.
                    if options.emit_accepted
                        && let Some((command_id, _)) = outcome.as_ref()
                    {
                        let _ =
                            dispatch_responses.blocking_send(CommandChannelResponse::Accepted {
                                command_id: command_id.clone(),
                            });
                    }
                    if let Some((command_id, Ok(()))) = outcome {
                        let _ = dispatch_responses
                            .blocking_send(CommandChannelResponse::Executed { command_id });
                    } else if let Some((command_id, Err(reason))) = outcome {
                        let _ = dispatch_responses.blocking_send(
                            CommandChannelResponse::ExecutionFailed { command_id, reason },
                        );
                    }
                }
                Err(DispatchError::StaleLeaseEpoch) => {}
                Err(DispatchError::Closed) => break,
                Err(DispatchError::Empty | DispatchError::SessionMismatch) => {
                    unreachable!("blocking receiver only returns Closed or a dispatched command")
                }
            }
        }
    });

    let read_queue = Arc::clone(&queue);
    let close_channel = Arc::clone(&channel);
    let reader_responses = response_tx;
    let reader = tokio::spawn(async move {
        while let Some(event) = channel.poll().await {
            let DataChannelEvent::OnMessage(message) = event else {
                continue;
            };
            if message.data.len() > message_limit_bytes {
                if reader_responses
                    .send(CommandChannelResponse::Rejected {
                        command_id: None,
                        reason: "message_too_large".into(),
                    })
                    .await
                    .is_err()
                {
                    break;
                }
                continue;
            }
            let command: RealtimeEnvelope<T> = match parse_envelope_bytes(&message.data) {
                Ok(command) => command,
                Err(_) => {
                    if reader_responses
                        .send(CommandChannelResponse::Rejected {
                            command_id: None,
                            reason: "malformed_envelope".into(),
                        })
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
            };
            if let Err((error, command)) = read_queue.admit_or_return(command)
                && reader_responses
                    .send(CommandChannelResponse::Rejected {
                        command_id: Some(command.command_id),
                        reason: admission_reason(error).into(),
                    })
                    .await
                    .is_err()
            {
                break;
            }
        }
        read_queue.shutdown();
    });

    Ok(DataChannelCommandSession {
        channel: close_channel,
        queue,
        reader: Some(reader),
        dispatcher: Some(dispatcher),
        writer: Some(writer),
    })
}

fn admission_reason(error: AdmissionError) -> &'static str {
    match error {
        AdmissionError::StaleLeaseEpoch => "stale_lease_epoch",
        AdmissionError::SessionMismatch => "session_mismatch",
        AdmissionError::QueueFull => "queue_full",
        AdmissionError::QueueClosed => "queue_closed",
    }
}

impl<T> CommandQueue<T> {
    pub fn bounded(
        controls: Arc<ControlRegistry>,
        session_id: impl Into<String>,
        capacity: usize,
        current_lease_epoch: u64,
    ) -> (Self, CommandReceiver<T>) {
        assert!(capacity > 0, "command queue capacity must be positive");
        let session_id = session_id.into();
        let (tx, rx) = sync_channel(capacity);
        let execution_open = Arc::new(AtomicBool::new(true));
        (
            Self {
                session_id: session_id.clone(),
                current_lease_epoch,
                controls: Arc::clone(&controls),
                execution_open: Arc::clone(&execution_open),
                tx,
            },
            CommandReceiver {
                session_id,
                current_lease_epoch,
                controls,
                execution_open,
                rx,
            },
        )
    }

    pub fn admit(&self, command: RealtimeEnvelope<T>) -> Result<(), AdmissionError> {
        self.admit_or_return(command).map_err(|(error, _)| error)
    }

    pub fn admit_or_return(
        &self,
        command: RealtimeEnvelope<T>,
    ) -> Result<(), (AdmissionError, RealtimeEnvelope<T>)> {
        if command.session_id != self.session_id {
            return Err((AdmissionError::SessionMismatch, command));
        }
        if command.lease_epoch != self.current_lease_epoch {
            return Err((AdmissionError::StaleLeaseEpoch, command));
        }
        if self.controls.authorize_epoch(command.lease_epoch).is_err() {
            return Err((AdmissionError::StaleLeaseEpoch, command));
        }
        if !self.execution_open.load(Ordering::Acquire) {
            return Err((AdmissionError::QueueClosed, command));
        }
        self.tx.try_send(Some(command)).map_err(|error| match error {
            TrySendError::Full(Some(cmd)) => {
                if !self.execution_open.load(Ordering::Acquire) {
                    (AdmissionError::QueueClosed, cmd)
                } else {
                    (AdmissionError::QueueFull, cmd)
                }
            }
            TrySendError::Disconnected(Some(cmd)) => (AdmissionError::QueueClosed, cmd),
            TrySendError::Full(None) | TrySendError::Disconnected(None) => {
                unreachable!("admit_or_return only sends Some(command)")
            }
        })
    }

    /// Close this session's command admission and disconnect its receiver.
    pub fn shutdown(&self) {
        // SeqCst store pairs with the SeqCst fence+load in `execute_next_with_rejection`
        // so `try_send(None)` returning `Full` can never be reordered ahead of making
        // `execution_open == false` visible to a consumer draining the last item.
        self.execution_open.store(false, Ordering::SeqCst);
        let _ = self.tx.try_send(None);
    }
}

impl<T> CommandReceiver<T> {
    /// Block until a command is dequeued, then validate and submit it while
    /// holding the registry operation fence. Stale commands are consumed and
    /// rejected without invoking the callback.
    pub fn execute_next<R>(
        &self,
        submit: impl FnOnce(RealtimeEnvelope<T>) -> R,
    ) -> Result<R, DispatchError> {
        self.execute_next_with_rejection(submit, |_, _| {})
    }

    /// Block for a command and report commit-time rejection after releasing
    /// the operation fence.
    pub fn execute_next_with_rejection<R>(
        &self,
        submit: impl FnOnce(RealtimeEnvelope<T>) -> R,
        rejected: impl FnOnce(String, DispatchError),
    ) -> Result<R, DispatchError> {
        match self.rx.try_recv() {
            Ok(Some(command)) => return self.execute(command, submit, rejected),
            Ok(None) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(DispatchError::Closed);
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                fence(Ordering::SeqCst);
                if !self.execution_open.load(Ordering::SeqCst) {
                    return Err(DispatchError::Closed);
                }
            }
        }
        match self.rx.recv() {
            Ok(Some(command)) => self.execute(command, submit, rejected),
            Ok(None) | Err(_) => Err(DispatchError::Closed),
        }
    }

    /// Dequeue and submit one command without waiting. Validation happens after
    /// dequeue and before invoking the callback.
    pub fn try_execute_next<R>(
        &self,
        submit: impl FnOnce(RealtimeEnvelope<T>) -> R,
    ) -> Result<R, DispatchError> {
        match self.rx.try_recv() {
            Ok(Some(command)) => self.execute(command, submit, |_, _| {}),
            Ok(None) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(DispatchError::Closed)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                if !self.execution_open.load(Ordering::Acquire) {
                    Err(DispatchError::Closed)
                } else {
                    Err(DispatchError::Empty)
                }
            }
        }
    }

    fn execute<R>(
        &self,
        command: RealtimeEnvelope<T>,
        submit: impl FnOnce(RealtimeEnvelope<T>) -> R,
        rejected: impl FnOnce(String, DispatchError),
    ) -> Result<R, DispatchError> {
        if command.session_id != self.session_id {
            rejected(command.command_id, DispatchError::SessionMismatch);
            return Err(DispatchError::SessionMismatch);
        }
        if command.lease_epoch != self.current_lease_epoch {
            rejected(command.command_id, DispatchError::StaleLeaseEpoch);
            return Err(DispatchError::StaleLeaseEpoch);
        }
        let lease_epoch = command.lease_epoch;
        let mut command = Some(command);
        let result = self.controls.run_if_epoch_authorized(lease_epoch, || {
            if !self.execution_open.load(Ordering::Acquire) {
                return None;
            }
            Some(submit(command.take().expect("command present")))
        });
        match result {
            Ok(Some(result)) => Ok(result),
            Ok(None) => {
                let command_id = command.map(|c| c.command_id).unwrap_or_default();
                rejected(command_id, DispatchError::Closed);
                Err(DispatchError::Closed)
            }
            Err(_) => {
                let command_id = command.map(|c| c.command_id).unwrap_or_default();
                rejected(command_id, DispatchError::StaleLeaseEpoch);
                Err(DispatchError::StaleLeaseEpoch)
            }
        }
    }
}

#[cfg(test)]
mod command_queue_tests {
    use super::*;
    use std::sync::Barrier;

    fn sample_envelope(epoch: u64, id: &str) -> RealtimeEnvelope<u64> {
        RealtimeEnvelope {
            session_id: "sess".into(),
            lease_epoch: epoch,
            observation_id: "1".into(),
            command_id: id.into(),
            payload: 7,
        }
    }

    #[test]
    fn shutdown_on_full_queue_never_blocks_receiver_or_returns_empty() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("test").unwrap();
        let (queue, receiver) =
            CommandQueue::bounded(Arc::clone(&controls), "sess", 1, lease.lease_epoch);
        queue.admit(sample_envelope(lease.lease_epoch, "c1")).unwrap();
        assert_eq!(
            queue.admit(sample_envelope(lease.lease_epoch, "c2")),
            Err(AdmissionError::QueueFull)
        );
        queue.shutdown();
        assert_eq!(
            queue.admit(sample_envelope(lease.lease_epoch, "c3")),
            Err(AdmissionError::QueueClosed)
        );
        // Draining the queued item sees Closed, and subsequent blocking recv also returns Closed.
        let mut rejected_ids = Vec::new();
        assert_eq!(
            receiver.execute_next_with_rejection(
                |_| unreachable!("shutdown must fence queued command"),
                |id, err| rejected_ids.push((id, err)),
            ),
            Err(DispatchError::Closed)
        );
        assert_eq!(rejected_ids, vec![("c1".to_owned(), DispatchError::Closed)]);
        assert_eq!(receiver.try_execute_next(|_| ()), Err(DispatchError::Closed));
        assert_eq!(receiver.execute_next(|_| ()), Err(DispatchError::Closed));
    }

    #[test]
    fn concurrent_admit_shutdown_and_execute_next_always_terminates() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("stress").unwrap();
        for round in 0..64u32 {
            let cap = if round % 2 == 0 { 1 } else { 4 };
            let (queue, receiver) =
                CommandQueue::bounded(Arc::clone(&controls), "sess", cap, lease.lease_epoch);
            let queue = Arc::new(queue);
            let barrier = Arc::new(Barrier::new(3));

            let q_prod = Arc::clone(&queue);
            let b_prod = Arc::clone(&barrier);
            let epoch = lease.lease_epoch;
            let producer = std::thread::spawn(move || {
                b_prod.wait();
                for i in 0..200 {
                    match q_prod.admit(sample_envelope(epoch, &format!("c-{i}"))) {
                        Ok(()) | Err(AdmissionError::QueueFull) => {}
                        Err(AdmissionError::QueueClosed) => break,
                        Err(other) => panic!("unexpected admission error: {other:?}"),
                    }
                }
            });

            let q_shut = Arc::clone(&queue);
            let b_shut = Arc::clone(&barrier);
            let closer = std::thread::spawn(move || {
                b_shut.wait();
                if round % 3 == 0 {
                    std::thread::yield_now();
                }
                q_shut.shutdown();
            });

            barrier.wait();
            loop {
                match receiver.execute_next(|env| env.payload) {
                    Ok(7) => {}
                    Err(DispatchError::Closed) => break,
                    other => panic!("unexpected dispatch outcome: {other:?}"),
                }
            }
            producer.join().unwrap();
            closer.join().unwrap();
        }
    }
}
