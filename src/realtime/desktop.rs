//! Production assembly of lease-bound capture, codecs, device audio and input.

use super::{
    RealtimeEnvelope,
    action::{RealtimeAction, RealtimeActionExecutor},
    session::{
        AudioCaptureSource, RealtimeSessionConfig, RealtimeSessionManager, SessionError,
        SessionMediaContext, SessionMediaFactory, SessionMediaTask,
    },
};
use crate::{
    application::ComputerUseApplication,
    media::{
        realtime_audio::RealtimeAudioSenderMetrics,
        realtime_video::RealtimeVideoSender,
        session_audio::{AudioSenderBinding, attach_audio_with_metrics},
    },
};
use rtc::rtp_transceiver::rtp_sender::RtpCodecKind;
use std::{future::Future, sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;
use webrtc::peer_connection::PeerConnection;

/// Zero-`Value` fast path that deserializes raw DataChannel JSON bytes straight
/// into `RealtimeEnvelope<RealtimeAction>`.
pub fn parse_action_envelope_bytes(
    bytes: &[u8],
) -> Result<RealtimeEnvelope<RealtimeAction>, serde_json::Error> {
    super::parse_envelope_bytes(bytes)
}

/// Zero-`Value` fast path that parses raw DataChannel JSON bytes straight into
/// `RealtimeEnvelope<RealtimeAction>` and dispatches it through `executor`.
pub fn execute_realtime_envelope_bytes(
    executor: &RealtimeActionExecutor,
    bytes: &[u8],
) -> Result<(), String> {
    let command = parse_action_envelope_bytes(bytes).map_err(|_| "invalid_action")?;
    executor.execute(command)
}

/// Only the command dispatcher owns the lease commit fence. This callback calls
/// the backend executor directly and never re-enters application authorization.
pub fn manager(
    application: Arc<ComputerUseApplication>,
) -> Result<RealtimeSessionManager, SessionError> {
    manager_with_config(application, RealtimeSessionConfig::default())
}

/// Build the production session manager with an explicit network/codec
/// configuration (for example non-loopback ICE addresses for cross-machine
/// clients). `manager` uses `RealtimeSessionConfig::default()`, which stays
/// loopback-only.
pub fn manager_with_config(
    application: Arc<ComputerUseApplication>,
    config: RealtimeSessionConfig,
) -> Result<RealtimeSessionManager, SessionError> {
    build_manager(application, config)
}

fn build_manager(
    application: Arc<ComputerUseApplication>,
    config: RealtimeSessionConfig,
) -> Result<RealtimeSessionManager, SessionError> {
    let controls = application.control_registry();
    let factory: SessionMediaFactory =
        Arc::new(move |context| Box::pin(start(Arc::clone(&application), context)));
    RealtimeSessionManager::with_desktop_factory(controls, factory, config)
}

/// Cancels workers already started if subsequent initialization fails or the
/// signaling future is dropped. Successful assembly disarms this guard.
struct StartupGuard(Option<CancellationToken>);
impl Drop for StartupGuard {
    fn drop(&mut self) {
        if let Some(token) = self.0.take() {
            token.cancel();
        }
    }
}

fn supervised<F>(cancellation: CancellationToken, work: F) -> SessionMediaTask
where
    F: Future<Output = Result<(), String>> + Send + 'static,
{
    tokio::spawn(async move {
        let result = work.await;
        if let Err(error) = &result {
            tracing::warn!(%error, "realtime media worker stopped");
        }
        cancellation.cancel();
        result
    })
}

async fn codec(
    connection: &Arc<dyn PeerConnection>,
    kind: RtpCodecKind,
    mime: &str,
) -> Result<(u32, u8), String> {
    for sender in connection.get_senders().await {
        if sender.track().kind().await != kind {
            continue;
        }
        let parameters = sender.get_parameters().await.map_err(|e| e.to_string())?;
        let codec = parameters
            .rtp_parameters
            .codecs
            .iter()
            .find(|codec| codec.rtp_codec.mime_type.eq_ignore_ascii_case(mime))
            .ok_or_else(|| format!("required codec {mime} was not negotiated"))?;
        let ssrc = parameters
            .encodings
            .first()
            .and_then(|e| e.rtp_coding_parameters.ssrc)
            .ok_or("sender has no SSRC")?;
        return Ok((ssrc, codec.payload_type));
    }
    Err(format!("no negotiated {mime} sender"))
}

async fn start(
    application: Arc<ComputerUseApplication>,
    context: SessionMediaContext,
) -> Result<Vec<SessionMediaTask>, String> {
    let cancellation = context.cancellation.clone();
    let mut startup = StartupGuard(Some(cancellation.clone()));
    let (video_ssrc, video_pt) =
        codec(&context.connection, RtpCodecKind::Video, "video/H264").await?;
    let window_id = context.options.window_id.clone();
    let capture_app = Arc::clone(&application);
    let mut capture =
        tokio::task::spawn_blocking(move || capture_app.start_capture(&window_id, 8_294_400))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
    let mailbox = capture.mailbox();
    // Publish the latest capture sequence directly through the mailbox so
    // there is no per-frame observer task wakeup.
    mailbox.attach_sequence_observer(Arc::clone(&context.latest_observation_id));
    let video = RealtimeVideoSender::new(
        Arc::clone(&mailbox),
        context.video_track,
        video_ssrc,
        video_pt,
        8_294_400,
        Duration::from_micros(16_667),
        Duration::from_millis(150),
    )
    .map_err(|e| e.to_string())?;
    let video_control = video.control();
    context.telemetry.set_video(video.statistics());
    // Audio observations are only attached when capture is enabled; the tap
    // collects the newest 500 ms of capture PCM (16 kHz mono WAV) for the
    // model loop. Silence is filtered by the tap's energy VAD.
    let audio_tap = (context.options.audio_capture != AudioCaptureSource::Disabled)
        .then(|| Arc::new(crate::media::observation::AudioObservationTap::new(500)));
    let mut sampler = crate::media::observation::ObservationSampler::new(
        Arc::clone(&mailbox),
        crate::media::observation::SamplerConfig::default(),
    );
    if let Some(tap) = &audio_tap {
        sampler = sampler.with_audio(Arc::clone(tap));
    }
    context.telemetry.set_observation(Arc::new(sampler));
    let execute = Arc::new(application.realtime_action_executor(
        context.options.window_id.clone(),
        Arc::clone(&mailbox),
        Some(video_control),
    ));
    let _ = context.action_executor.set(execute);
    let capture_token = cancellation.clone();
    let capture_mailbox = Arc::clone(&mailbox);
    let capture_worker = tokio::task::spawn_blocking(move || {
        while !capture_token.is_cancelled() && !capture_mailbox.is_closed() {
            capture_mailbox.wait_closed_timeout(Duration::from_secs(3600));
        }
        capture_token.cancel();
        capture_mailbox.close();
        capture.stop().map_err(|e| e.to_string())
    });
    let close_token = cancellation.clone();
    let close_mailbox = Arc::clone(&mailbox);
    let close_worker = tokio::spawn(async move {
        close_token.cancelled().await;
        close_mailbox.close();
        Ok(())
    });
    let mut tasks = vec![
        tokio::spawn(async move { capture_worker.await.map_err(|e| e.to_string())? }),
        close_worker,
    ];
    let video_token = cancellation.clone();
    tasks.push(supervised(cancellation.clone(), async move {
        video.run(video_token).await.map_err(|e| e.to_string())
    }));

    let binding = if context.options.audio_capture != AudioCaptureSource::Disabled {
        let (ssrc, payload_type) =
            codec(&context.connection, RtpCodecKind::Audio, "audio/opus").await?;
        Some(AudioSenderBinding { ssrc, payload_type })
    } else {
        None
    };
    let audio_metrics = RealtimeAudioSenderMetrics::default();
    context.telemetry.set_audio(audio_metrics.clone());
    let audio_tasks = attach_audio_with_metrics(
        context.options.clone(),
        context.audio_track,
        context.remote_tracks,
        cancellation.clone(),
        binding,
        (),
        Some(audio_metrics),
        audio_tap,
    )
    .await?;
    for task in audio_tasks {
        tasks.push(supervised(cancellation.clone(), async move {
            task.await.map_err(|e| e.to_string())?
        }));
    }
    startup.0.take();
    Ok(tasks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime::action::DesktopAction;

    #[test]
    fn parse_action_envelope_bytes_avoids_intermediate_value() {
        let raw = br#"{
            "session_id": "sess-1",
            "lease_epoch": 7,
            "observation_id": "42",
            "command_id": "cmd-1",
            "payload": {
                "deadline_unix_ms": 9999999999,
                "action": { "kind": "click", "x": 120, "y": 45 }
            }
        }"#;
        let envelope = parse_action_envelope_bytes(raw).expect("valid typed envelope");
        assert_eq!(envelope.session_id, "sess-1");
        assert_eq!(envelope.lease_epoch, 7);
        assert_eq!(envelope.observation_id, "42");
        assert_eq!(envelope.command_id, "cmd-1");
        assert!(matches!(
            envelope.payload.action,
            DesktopAction::Click { x: 120, y: 45 }
        ));

        let bad_payload = br#"{
            "session_id": "sess-1",
            "lease_epoch": 7,
            "observation_id": "42",
            "command_id": "cmd-2",
            "payload": { "action": { "kind": "teleport" } }
        }"#;
        assert!(parse_action_envelope_bytes(bad_payload).is_err());
    }
}
