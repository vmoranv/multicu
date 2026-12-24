//! Typed desktop commands. The dispatcher owns the single lease commit fence.

use super::RealtimeEnvelope;
use crate::{
    backend::{ComputerBackend, TouchAction, TouchContact, WindowId},
    media::{LatestFrameMailbox, realtime_video::VideoSenderControl},
};
use serde::{Deserialize, Deserializer, Serialize, de};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const SEEN_COMMAND_CAPACITY: usize = 4096;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RealtimeAction {
    pub deadline_unix_ms: u64,
    pub action: DesktopAction,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DesktopAction {
    /// Coordinates are target client pixels, not WGC outer-window pixels.
    Click {
        x: i32,
        y: i32,
    },
    TypeText {
        text: String,
    },
    Touch {
        contacts: Vec<RealtimeTouchContact>,
    },
}

impl<'de> Deserialize<'de> for DesktopAction {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Kind {
            Click,
            TypeText,
            Touch,
        }
        impl<'de> Deserialize<'de> for Kind {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct KindVisitor;
                impl de::Visitor<'_> for KindVisitor {
                    type Value = Kind;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("\"click\", \"type_text\", or \"touch\"")
                    }
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Kind, E> {
                        match value {
                            "click" => Ok(Kind::Click),
                            "type_text" => Ok(Kind::TypeText),
                            "touch" => Ok(Kind::Touch),
                            other => Err(de::Error::unknown_variant(
                                other,
                                &["click", "type_text", "touch"],
                            )),
                        }
                    }
                }
                deserializer.deserialize_str(KindVisitor)
            }
        }
        enum Field {
            Kind,
            X,
            Y,
            Text,
            Contacts,
        }
        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;
                impl de::Visitor<'_> for FieldVisitor {
                    type Value = Field;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("\"kind\", \"x\", \"y\", \"text\", or \"contacts\"")
                    }
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Field, E> {
                        match value {
                            "kind" => Ok(Field::Kind),
                            "x" => Ok(Field::X),
                            "y" => Ok(Field::Y),
                            "text" => Ok(Field::Text),
                            "contacts" => Ok(Field::Contacts),
                            other => Err(de::Error::unknown_field(
                                other,
                                &["kind", "x", "y", "text", "contacts"],
                            )),
                        }
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }
        struct DesktopActionVisitor;
        impl<'de> de::Visitor<'de> for DesktopActionVisitor {
            type Value = DesktopAction;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a tagged DesktopAction object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut kind: Option<Kind> = None;
                let mut x: Option<i32> = None;
                let mut y: Option<i32> = None;
                let mut text: Option<String> = None;
                let mut contacts: Option<Vec<RealtimeTouchContact>> = None;

                while let Some(field) = map.next_key::<Field>()? {
                    match field {
                        Field::Kind => {
                            if kind.is_some() {
                                return Err(de::Error::duplicate_field("kind"));
                            }
                            kind = Some(map.next_value::<Kind>()?);
                        }
                        Field::X => {
                            if x.is_some() {
                                return Err(de::Error::duplicate_field("x"));
                            }
                            x = Some(map.next_value()?);
                        }
                        Field::Y => {
                            if y.is_some() {
                                return Err(de::Error::duplicate_field("y"));
                            }
                            y = Some(map.next_value()?);
                        }
                        Field::Text => {
                            if text.is_some() {
                                return Err(de::Error::duplicate_field("text"));
                            }
                            text = Some(map.next_value()?);
                        }
                        Field::Contacts => {
                            if contacts.is_some() {
                                return Err(de::Error::duplicate_field("contacts"));
                            }
                            contacts = Some(map.next_value()?);
                        }
                    }
                }

                match kind.ok_or_else(|| de::Error::missing_field("kind"))? {
                    Kind::Click => {
                        if text.is_some() {
                            return Err(de::Error::unknown_field("text", &["kind", "x", "y"]));
                        }
                        if contacts.is_some() {
                            return Err(de::Error::unknown_field("contacts", &["kind", "x", "y"]));
                        }
                        Ok(DesktopAction::Click {
                            x: x.ok_or_else(|| de::Error::missing_field("x"))?,
                            y: y.ok_or_else(|| de::Error::missing_field("y"))?,
                        })
                    }
                    Kind::TypeText => {
                        if x.is_some() {
                            return Err(de::Error::unknown_field("x", &["kind", "text"]));
                        }
                        if y.is_some() {
                            return Err(de::Error::unknown_field("y", &["kind", "text"]));
                        }
                        if contacts.is_some() {
                            return Err(de::Error::unknown_field("contacts", &["kind", "text"]));
                        }
                        Ok(DesktopAction::TypeText {
                            text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                        })
                    }
                    Kind::Touch => {
                        if x.is_some() {
                            return Err(de::Error::unknown_field("x", &["kind", "contacts"]));
                        }
                        if y.is_some() {
                            return Err(de::Error::unknown_field("y", &["kind", "contacts"]));
                        }
                        if text.is_some() {
                            return Err(de::Error::unknown_field("text", &["kind", "contacts"]));
                        }
                        Ok(DesktopAction::Touch {
                            contacts: contacts
                                .ok_or_else(|| de::Error::missing_field("contacts"))?,
                        })
                    }
                }
            }
        }
        deserializer.deserialize_map(DesktopActionVisitor)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTouchAction {
    Down,
    Move,
    Up,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RealtimeTouchContact {
    pub pointer_id: u32,
    pub action: RealtimeTouchAction,
    /// Virtual desktop pixels, unlike client-directed clicks.
    pub x: i32,
    pub y: i32,
}

pub struct RealtimeActionExecutor {
    backend: Arc<dyn ComputerBackend>,
    window_id: WindowId,
    mailbox: Arc<LatestFrameMailbox>,
    video_control: Option<VideoSenderControl>,
    seen: Mutex<SeenCommands>,
}

#[derive(Default)]
struct SeenCommands {
    // One `Arc<str>` allocation per command is shared by both indexes instead
    // of cloning a `String` for each.
    expires: BinaryHeap<Reverse<(u64, Arc<str>)>>,
    ids: HashMap<Arc<str>, u64>,
}

impl SeenCommands {
    fn insert(
        &mut self,
        command_id: &str,
        expires_at_ms: u64,
        now_ms: u64,
    ) -> Result<(), &'static str> {
        while let Some(Reverse((expires, _))) = self.expires.peek() {
            if *expires > now_ms {
                break;
            }
            let Reverse((expires, id)) = self.expires.pop().expect("peeked expiration exists");
            if self.ids.get(&id) == Some(&expires) {
                self.ids.remove(&id);
            }
        }
        if self.ids.contains_key(command_id) {
            return Err("duplicate_command");
        }
        if self.ids.len() >= SEEN_COMMAND_CAPACITY {
            return Err("command_history_exhausted_recreate_session");
        }
        let id: Arc<str> = Arc::from(command_id);
        self.ids.insert(Arc::clone(&id), expires_at_ms);
        self.expires.push(Reverse((expires_at_ms, id)));
        Ok(())
    }
}

impl RealtimeActionExecutor {
    pub(crate) fn new(
        backend: Arc<dyn ComputerBackend>,
        window_id: WindowId,
        mailbox: Arc<LatestFrameMailbox>,
        video_control: Option<VideoSenderControl>,
    ) -> Self {
        Self {
            backend,
            window_id,
            mailbox,
            video_control,
            seen: Mutex::new(SeenCommands::default()),
        }
    }

    /// Call only inside CommandReceiver commit fencing; never acquire it twice.
    pub fn execute(&self, command: RealtimeEnvelope<RealtimeAction>) -> Result<(), String> {
        if command.command_id.is_empty() || command.command_id.len() > 128 {
            return Err("invalid_command_id".into());
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "clock_unavailable")?
            .as_millis();
        let deadline = u128::from(command.payload.deadline_unix_ms);
        if deadline <= now {
            return Err("deadline_exceeded".into());
        }
        if deadline - now > 10_000 {
            return Err("deadline_too_distant".into());
        }
        let observed: u64 = command
            .observation_id
            .parse()
            .map_err(|_| "invalid_observation")?;
        let Some((sequence, captured_at)) = self.mailbox.latest_freshness() else {
            return Err(if self.mailbox.is_closed() {
                "capture_closed"
            } else {
                "observation_unavailable"
            }
            .into());
        };
        if observed == 0
            || observed > sequence
            || sequence - observed > 30
            || Instant::now().saturating_duration_since(captured_at) > Duration::from_millis(500)
        {
            return Err("stale_observation".into());
        }
        self.seen
            .lock()
            .map_err(|_| "executor_unavailable")?
            .insert(
                &command.command_id,
                command.payload.deadline_unix_ms,
                now as u64,
            )?;
        let result = match command.payload.action {
            DesktopAction::Click { x, y } => self.backend.click_window(&self.window_id, x, y),
            DesktopAction::TypeText { text } => self.backend.type_text(&self.window_id, &text),
            DesktopAction::Touch { contacts } => {
                const INLINE_TOUCH_CAP: usize = 16;
                let map_contact = |contact: RealtimeTouchContact| TouchContact {
                    pointer_id: contact.pointer_id,
                    x: contact.x,
                    y: contact.y,
                    action: match contact.action {
                        RealtimeTouchAction::Down => TouchAction::Down,
                        RealtimeTouchAction::Move => TouchAction::Move,
                        RealtimeTouchAction::Up => TouchAction::Up,
                    },
                };
                if contacts.len() <= INLINE_TOUCH_CAP {
                    let mut stack = [TouchContact {
                        pointer_id: 0,
                        x: 0,
                        y: 0,
                        action: TouchAction::Up,
                    }; INLINE_TOUCH_CAP];
                    let count = contacts.len();
                    for (slot, contact) in stack.iter_mut().zip(contacts) {
                        *slot = map_contact(contact);
                    }
                    self.backend.inject_touch_frame(&stack[..count]).map(|_| ())
                } else {
                    let mapped: Vec<TouchContact> = contacts.into_iter().map(map_contact).collect();
                    self.backend.inject_touch_frame(&mapped).map(|_| ())
                }
            }
        };
        let result = result.map_err(|error| match error.execution {
            Some(progress) => format!(
                "{:?}: submitted={}, attempted={}, outcome={:?}",
                error.kind, progress.submitted, progress.attempted, progress.outcome
            ),
            None => format!("{:?}", error.kind),
        });
        if result.is_ok()
            && let Some(control) = &self.video_control
        {
            // Deliver the post-action observation on the next captured frame
            // instead of waiting for the sender's pacing deadline, and stamp
            // the injection so that frame also yields an act-to-change sample.
            control.request_immediate_frame();
            control.record_act_injection();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::{RealtimeAction, RealtimeActionExecutor, SEEN_COMMAND_CAPACITY, SeenCommands};
    use crate::{
        backend::{
            BackendError, Capability, ComputerBackend, Frame, TouchContact, WindowId, WindowInfo,
        },
        media::{LatestFrameMailbox, realtime_video::VideoSenderControl},
        realtime::RealtimeEnvelope,
    };
    use std::{sync::Arc, time::Instant};

    struct ClickBackend;

    impl ComputerBackend for ClickBackend {
        fn capabilities(&self) -> std::sync::Arc<[Capability]> {
            let capabilities: Vec<Capability> = Vec::new();
            capabilities.into()
        }
        fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
            Ok(Vec::new())
        }
        fn capture_window(&self, _window_id: &WindowId) -> Result<Frame, BackendError> {
            Err(BackendError::new(
                crate::backend::BackendErrorKind::Unsupported,
                "test",
            ))
        }
        fn click_window(
            &self,
            _window_id: &WindowId,
            _x: i32,
            _y: i32,
        ) -> Result<(), BackendError> {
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

    fn command(observation_id: &str, deadline_unix_ms: u64) -> RealtimeEnvelope<RealtimeAction> {
        RealtimeEnvelope {
            session_id: "s".into(),
            lease_epoch: 1,
            command_id: "click-1".into(),
            observation_id: observation_id.into(),
            payload: RealtimeAction {
                deadline_unix_ms,
                action: super::DesktopAction::Click { x: 4, y: 6 },
            },
        }
    }

    #[test]
    fn successful_action_requests_immediate_observation() {
        let mailbox = Arc::new(LatestFrameMailbox::new(16));
        let sequence = mailbox
            .publish(
                Frame {
                    width: 2,
                    height: 2,
                    bgra: vec![0u8; 16],
                },
                Instant::now(),
            )
            .unwrap();
        let control = VideoSenderControl::default();
        let executor = RealtimeActionExecutor::new(
            Arc::new(ClickBackend),
            WindowId::parse("w".into()).unwrap(),
            mailbox,
            Some(control.clone()),
        );
        let deadline = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + 5_000;
        executor
            .execute(command(&sequence.to_string(), deadline))
            .unwrap();
        assert!(control.immediate_pending());
    }

    #[test]
    fn rejected_action_does_not_request_immediate_observation() {
        let mailbox = Arc::new(LatestFrameMailbox::new(16));
        let sequence = mailbox
            .publish(
                Frame {
                    width: 2,
                    height: 2,
                    bgra: vec![0u8; 16],
                },
                Instant::now(),
            )
            .unwrap();
        let control = VideoSenderControl::default();
        let executor = RealtimeActionExecutor::new(
            Arc::new(ClickBackend),
            WindowId::parse("w".into()).unwrap(),
            mailbox,
            Some(control.clone()),
        );
        let deadline = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + 5_000;
        assert_eq!(
            executor.execute(command(&(sequence + 1).to_string(), deadline)),
            Err("stale_observation".into())
        );
        assert!(!control.immediate_pending());
    }

    #[test]
    fn duplicate_ids_are_retained_until_the_action_deadline() {
        let mut seen = SeenCommands::default();
        seen.insert("click-1", 2_000, 1_000).unwrap();
        assert_eq!(
            seen.insert("click-1", 2_500, 1_500),
            Err("duplicate_command")
        );
        seen.insert("click-1", 3_000, 2_001).unwrap();
    }

    #[test]
    fn expired_ids_release_bounded_session_capacity() {
        let mut seen = SeenCommands::default();
        for index in 0..SEEN_COMMAND_CAPACITY {
            seen.insert(&format!("command-{index}"), 2_000, 1_000)
                .unwrap();
        }
        assert_eq!(
            seen.insert("next-command", 2_000, 1_000),
            Err("command_history_exhausted_recreate_session")
        );
        seen.insert("next-command", 3_001, 3_000).unwrap();
        assert_eq!(seen.ids.len(), 1);
    }

    #[test]
    fn desktop_action_manual_deserialize_handles_order_escapes_and_strict_fields() {
        use super::DesktopAction;

        // Tag last (out-of-order keys).
        let click: DesktopAction =
            serde_json::from_str(r#"{"y":45,"x":120,"kind":"click"}"#).unwrap();
        assert!(matches!(click, DesktopAction::Click { x: 120, y: 45 }));

        // Escaped text string and escaped key/value.
        let typed: DesktopAction =
            serde_json::from_str(r#"{"text":"hi\n\"world\" \u0041","kind":"type_text"}"#).unwrap();
        assert!(matches!(typed, DesktopAction::TypeText { ref text } if text == "hi\n\"world\" A"));

        // Unknown field rejected (deny_unknown_fields).
        assert!(serde_json::from_str::<DesktopAction>(
            r#"{"kind":"click","x":1,"y":2,"extra":true}"#
        )
        .is_err());
        // Cross-variant field rejected.
        assert!(serde_json::from_str::<DesktopAction>(
            r#"{"kind":"click","x":1,"y":2,"text":"nope"}"#
        )
        .is_err());
        // Duplicate field rejected.
        assert!(serde_json::from_str::<DesktopAction>(
            r#"{"kind":"click","x":1,"x":2,"y":3}"#
        )
        .is_err());
        // Missing required field rejected.
        assert!(serde_json::from_str::<DesktopAction>(r#"{"kind":"click","x":1}"#).is_err());
    }

    #[test]
    fn touch_execution_handles_0_1_16_and_20_contacts() {
        use std::sync::Mutex;

        struct RecordingTouchBackend {
            seen_counts: Mutex<Vec<Vec<(u32, i32, i32)>>>,
        }
        impl ComputerBackend for RecordingTouchBackend {
            fn capabilities(&self) -> std::sync::Arc<[Capability]> {
                Vec::new().into()
            }
            fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
                Ok(Vec::new())
            }
            fn capture_window(&self, _: &WindowId) -> Result<Frame, BackendError> {
                Err(BackendError::new(
                    crate::backend::BackendErrorKind::Unsupported,
                    "test",
                ))
            }
            fn click_window(&self, _: &WindowId, _: i32, _: i32) -> Result<(), BackendError> {
                Ok(())
            }
            fn type_text(&self, _: &WindowId, _: &str) -> Result<(), BackendError> {
                Ok(())
            }
            fn inject_touch_frame(&self, contacts: &[TouchContact]) -> Result<usize, BackendError> {
                let recorded = contacts
                    .iter()
                    .map(|c| (c.pointer_id, c.x, c.y))
                    .collect::<Vec<_>>();
                self.seen_counts.lock().unwrap().push(recorded);
                Ok(contacts.len())
            }
            fn active_touch_count(&self) -> usize {
                0
            }
            fn release_touches(&self) -> Result<(), BackendError> {
                Ok(())
            }
            fn reset_touch_device(&self) {}
        }

        let mailbox = Arc::new(LatestFrameMailbox::new(16));
        let sequence = mailbox
            .publish(
                Frame {
                    width: 2,
                    height: 2,
                    bgra: vec![0u8; 16],
                },
                Instant::now(),
            )
            .unwrap();
        let backend = Arc::new(RecordingTouchBackend {
            seen_counts: Mutex::new(Vec::new()),
        });
        let executor = RealtimeActionExecutor::new(
            Arc::clone(&backend) as Arc<dyn ComputerBackend>,
            WindowId::parse("w".into()).unwrap(),
            mailbox,
            None,
        );
        let deadline = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + 5_000;

        for (idx, count) in [0usize, 1, 16, 20].into_iter().enumerate() {
            let contacts = (0..count)
                .map(|i| super::RealtimeTouchContact {
                    pointer_id: i as u32,
                    action: super::RealtimeTouchAction::Move,
                    x: (i as i32) * 10,
                    y: (i as i32) * 20,
                })
                .collect();
            let env = RealtimeEnvelope {
                session_id: "s".into(),
                lease_epoch: 1,
                command_id: format!("touch-{idx}"),
                observation_id: sequence.to_string(),
                payload: RealtimeAction {
                    deadline_unix_ms: deadline,
                    action: super::DesktopAction::Touch { contacts },
                },
            };
            executor.execute(env).unwrap();
        }
        let recorded = backend.seen_counts.lock().unwrap();
        assert_eq!(recorded.len(), 4);
        assert_eq!(recorded[0].len(), 0);
        assert_eq!(recorded[1], vec![(0, 0, 0)]);
        assert_eq!(recorded[2].len(), 16);
        assert_eq!(recorded[2][15], (15, 150, 300));
        assert_eq!(recorded[3].len(), 20);
        assert_eq!(recorded[3][19], (19, 190, 380));
    }
}
