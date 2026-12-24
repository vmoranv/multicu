//! Model-side adapter contract for low-latency desktop loops.
//!
//! The endpoint stays model-neutral (see `docs/architecture.md`): it exports
//! sampled observations (`ObservationSampler` + `computer.stream.observe`) and
//! accepts actions over the existing DataChannel. This module is the
//! `Agent/Model Gateway` side of that contract: it fetches an observation,
//! asks a model for one action, and paces inference to the configured budget.
//!
//! Included OpenAI-compatible HTTP adapter works with local `llama.cpp`
//! (`llama-server`) multimodal models (for example Qwen2.5-Omni-3B at
//! `http://127.0.0.1:18080/v1`) and any compatible endpoint.

use std::time::{Duration, Instant};

use serde::{Deserialize, Deserializer, Serialize, de};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tokio_util::sync::CancellationToken;

use crate::media::observation::{Observation, ObservationSampler};

/// A single action proposed from an observation. `observation_id` is the
/// capture sequence the proposal was derived from and must be cited verbatim
/// in the realtime command envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProposedAction {
    Noop,
    Click { x: i32, y: i32 },
    TypeText { text: String },
}

impl<'de> Deserialize<'de> for ProposedAction {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Kind {
            Noop,
            Click,
            TypeText,
        }
        impl<'de> Deserialize<'de> for Kind {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct KindVisitor;
                impl de::Visitor<'_> for KindVisitor {
                    type Value = Kind;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("\"noop\", \"click\", or \"type_text\"")
                    }
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Kind, E> {
                        match value {
                            "noop" => Ok(Kind::Noop),
                            "click" => Ok(Kind::Click),
                            "type_text" => Ok(Kind::TypeText),
                            other => Err(de::Error::unknown_variant(
                                other,
                                &["noop", "click", "type_text"],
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
        }
        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;
                impl de::Visitor<'_> for FieldVisitor {
                    type Value = Field;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("\"kind\", \"x\", \"y\", or \"text\"")
                    }
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Field, E> {
                        match value {
                            "kind" => Ok(Field::Kind),
                            "x" => Ok(Field::X),
                            "y" => Ok(Field::Y),
                            "text" => Ok(Field::Text),
                            other => Err(de::Error::unknown_field(
                                other,
                                &["kind", "x", "y", "text"],
                            )),
                        }
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }
        struct ProposedActionVisitor;
        impl<'de> de::Visitor<'de> for ProposedActionVisitor {
            type Value = ProposedAction;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a tagged ProposedAction object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut kind: Option<Kind> = None;
                let mut x: Option<i32> = None;
                let mut y: Option<i32> = None;
                let mut text: Option<String> = None;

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
                    }
                }

                match kind.ok_or_else(|| de::Error::missing_field("kind"))? {
                    Kind::Noop => {
                        if x.is_some() {
                            return Err(de::Error::unknown_field("x", &["kind"]));
                        }
                        if y.is_some() {
                            return Err(de::Error::unknown_field("y", &["kind"]));
                        }
                        if text.is_some() {
                            return Err(de::Error::unknown_field("text", &["kind"]));
                        }
                        Ok(ProposedAction::Noop)
                    }
                    Kind::Click => {
                        if text.is_some() {
                            return Err(de::Error::unknown_field("text", &["kind", "x", "y"]));
                        }
                        Ok(ProposedAction::Click {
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
                        Ok(ProposedAction::TypeText {
                            text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                        })
                    }
                }
            }
        }
        deserializer.deserialize_map(ProposedActionVisitor)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelProposal {
    pub observation_id: u64,
    pub action: ProposedAction,
    pub inference: Duration,
    pub model_text: String,
}

/// Abstraction over any model API. Implementations must be cancellation-safe:
/// the caller stops on cancellation without corrupting the connection.
#[async_trait::async_trait]
pub trait ModelAdapter: Send + Sync {
    /// Ask for one action derived from `observation` and `instruction`.
    async fn propose(
        &self,
        observation: &Observation,
        instruction: &str,
    ) -> Result<(ProposedAction, String), String>;
}

/// Action reply format negotiated with the model server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActionFormat {
    /// JSON object (`{"action":...}`). With `json_schema` enabled the request
    /// carries an OpenAI-compatible `response_format` so replies always
    /// satisfy the action schema (works with llama.cpp and cloud providers).
    #[default]
    Json,
    /// Compact llama.cpp GBNF grammar (`c <x> <y>` in 0-99 percent image
    /// coordinates, `t <text>`, `n`). Cuts decode from ~23 JSON tokens to
    /// ~8 tokens on local llama.cpp servers.
    Compact,
    /// Normalized 0..=1000 compact grammar (`c <x> <y>`, `t <text>`, `n`)
    /// shared by Route A (System-2 QLoRA) and Route B (System-1) traces.
    CompactNorm1000,
}

#[derive(Clone, Debug)]
pub struct OpenAiCompatibleConfig {
    /// Host:port of the OpenAI-compatible server (must be loopback unless
    /// explicitly enabled by the caller).
    pub address: String,
    pub model: String,
    pub api_key: Option<String>,
    /// Maximum generated tokens for the JSON action proposal.
    pub max_tokens: u32,
    /// Total request deadline including connection setup. Keep it generous
    /// relative to the pacing target: an occasional slow frame is dropped by
    /// the adaptive budget instead of failing the loop.
    pub timeout: Duration,
    /// JPEG quality for the image payload (must match sampler output).
    pub max_image_bytes: usize,
    /// Action reply format (see [`ActionFormat`]).
    pub format: ActionFormat,
    /// In `Json` mode, send a strict `response_format: json_schema`.
    pub json_schema: bool,
    /// Request server-sent-event streaming (`"stream": true`) and return as
    /// soon as a complete action is parsed. Servers that answer with a plain
    /// JSON body (ignoring `stream`) are still accepted.
    pub stream: bool,
    /// Optional bounded drain timeout after an early SSE action is parsed.
    ///
    /// - `None` (default): abort reading immediately so local `llama-server`
    ///   frees its slot right away (connection is closed, not reused).
    /// - `Some(limit)`: drain the remaining HTTP body up to `limit` so the
    ///   keep-alive TCP connection can be reused; if the timeout expires or the
    ///   stream exceeds the drain safety limit, the connection is closed.
    pub sse_early_exit_drain_timeout: Option<Duration>,
}

impl Default for OpenAiCompatibleConfig {
    fn default() -> Self {
        Self {
            address: "127.0.0.1:18080".into(),
            model: "qwen2.5-omni-3b".into(),
            api_key: None,
            max_tokens: 24,
            timeout: Duration::from_millis(2000),
            max_image_bytes: 2 * 1024 * 1024,
            format: ActionFormat::Json,
            json_schema: true,
            stream: true,
            sse_early_exit_drain_timeout: None,
        }
    }
}

const JSON_SYSTEM_PROMPT: &str = "You are a desktop control model. Reply with ONE compact JSON object only: {\"action\":\"click\",\"x\":<int>,\"y\":<int>} or {\"action\":\"type\",\"text\":\"...\"} or {\"action\":\"noop\"}. Coordinates are in the image pixel space.";
const COMPACT_SYSTEM_PROMPT: &str = "You control a desktop. Reply with exactly one of: `c <x> <y>` (click at image pixel in 0-99 percent), `t <text>` (type text), or `n` (no-op). No punctuation or explanation.";
const COMPACT_NORM1000_SYSTEM_PROMPT: &str = "You control a desktop. Reply with exactly one of: `c <x> <y>` (click in 0-1000 normalized coordinates), `t <text>` (type text), or `n` (no-op). No punctuation or explanation.";
const COMPACT_GRAMMAR: &str = "root ::= noop | click | type\nnoop ::= \"n\"\nclick ::= \"c \" x \" \" y\nx ::= [0-9] | [1-9][0-9]\ny ::= [0-9] | [1-9][0-9]\ntype ::= \"t \" [a-zA-Z0-9 .,!?-]{1,120}\n";
const COMPACT_NORM1000_GRAMMAR: &str = "root ::= noop | click | type\nnoop ::= \"n\"\nclick ::= \"c \" coord \" \" coord\ncoord ::= \"1000\" | [1-9][0-9][0-9] | [1-9][0-9] | [0-9]\ntype ::= \"t \" [a-zA-Z0-9 .,!?-]{1,120}\n";
const JSON_RESPONSE_FORMAT: &str = r#"{"type":"json_schema","json_schema":{"name":"computer_realtime_action","strict":true,"schema":{"anyOf":[{"type":"object","properties":{"action":{"const":"click"},"x":{"type":"integer"},"y":{"type":"integer"}},"required":["action","x","y"],"additionalProperties":false},{"type":"object","properties":{"action":{"const":"type"},"text":{"type":"string"}},"required":["action","text"],"additionalProperties":false},{"type":"object","properties":{"action":{"const":"noop"}},"required":["action"],"additionalProperties":false}]}}}"#;

/// Reusable single-flight connection and scratch buffers for
/// [`OpenAiCompatibleAdapter`].
struct OpenAiConnState {
    stream: Option<TcpStream>,
    req_body: String,
    read_buf: Vec<u8>,
    raw_body: Vec<u8>,
    sse_line: Vec<u8>,
    sse_data: Vec<u8>,
}

const MAX_RETAINED_SCRATCH_BYTES: usize = 512 * 1024;

impl OpenAiConnState {
    fn new() -> Self {
        Self {
            stream: None,
            req_body: String::new(),
            read_buf: Vec::with_capacity(4096),
            raw_body: Vec::with_capacity(4096),
            sse_line: Vec::with_capacity(256),
            sse_data: Vec::with_capacity(512),
        }
    }

    fn trim_oversized(&mut self) {
        if self.req_body.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            self.req_body = String::new();
        }
        if self.read_buf.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            self.read_buf = Vec::with_capacity(4096);
        }
        if self.raw_body.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            self.raw_body = Vec::with_capacity(4096);
        }
        if self.sse_data.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            self.sse_data = Vec::with_capacity(512);
        }
    }
}

/// Reusable HTTP/1.1 connection to an OpenAI-compatible server. One request
/// in flight at a time (single-flight inference); the connection is kept
/// alive across observations to avoid TCP setup on every frame.
pub struct OpenAiCompatibleAdapter {
    config: OpenAiCompatibleConfig,
    connection: tokio::sync::Mutex<OpenAiConnState>,
    static_http_header_prefix: String,
    static_prefix: String,
    static_suffix_tail: String,
}

const MAX_MODEL_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const MAX_SSE_LINE_BYTES: usize = 64 * 1024;
const MAX_SSE_CONTENT_BYTES: usize = 256 * 1024;

/// Append `text` as a JSON string literal into `out`, avoiding any temporary
/// heap allocation in the common unescaped case.
#[inline]
fn append_json_string(out: &mut String, text: &str) {
    if !text.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push('"');
        out.push_str(text);
        out.push('"');
    } else if let Ok(escaped) = serde_json::to_string(text) {
        out.push_str(&escaped);
    } else {
        out.push_str("\"\"");
    }
}

impl OpenAiCompatibleAdapter {
    pub fn new(config: OpenAiCompatibleConfig) -> Self {
        let system = match config.format {
            ActionFormat::Json => JSON_SYSTEM_PROMPT,
            ActionFormat::Compact => COMPACT_SYSTEM_PROMPT,
            ActionFormat::CompactNorm1000 => COMPACT_NORM1000_SYSTEM_PROMPT,
        };
        let auth = config
            .api_key
            .as_ref()
            .map(|key| format!("Authorization: Bearer {key}\r\n"))
            .unwrap_or_default();
        let static_http_header_prefix = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n{auth}Content-Length: ",
            config.address
        );
        let static_prefix = format!(
            "{{\"model\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,",
            serde_json::to_string(&config.model).unwrap_or_else(|_| "\"\"".into()),
            serde_json::to_string(system).unwrap_or_else(|_| "\"\"".into()),
        );
        let extra = match config.format {
            ActionFormat::Json if config.json_schema => {
                format!(",\"response_format\":{JSON_RESPONSE_FORMAT}")
            }
            ActionFormat::Json => String::new(),
            ActionFormat::Compact => format!(
                ",\"grammar\":{}",
                serde_json::to_string(COMPACT_GRAMMAR).unwrap_or_else(|_| "\"\"".into())
            ),
            ActionFormat::CompactNorm1000 => format!(
                ",\"grammar\":{}",
                serde_json::to_string(COMPACT_NORM1000_GRAMMAR).unwrap_or_else(|_| "\"\"".into())
            ),
        };
        let static_suffix_tail = format!(
            "}}]}}],\"max_tokens\":{},\"temperature\":0,\"stream\":{},\"cache_prompt\":true{extra}}}",
            config.max_tokens, config.stream
        );
        Self {
            config,
            connection: tokio::sync::Mutex::new(OpenAiConnState::new()),
            static_http_header_prefix,
            static_prefix,
            static_suffix_tail,
        }
    }

    fn append_request_suffix(&self, body: &mut String, instruction: &str) {
        let instruction = if instruction.trim().is_empty() {
            "Choose the next minimal action."
        } else {
            instruction
        };
        body.push_str(",{\"type\":\"text\",\"text\":");
        append_json_string(body, instruction);
        body.push_str(&self.static_suffix_tail);
    }

    pub fn config(&self) -> &OpenAiCompatibleConfig {
        &self.config
    }

    async fn send_in_state(&self, state: &mut OpenAiConnState) -> Result<AdapterReply, String> {
        let body = state.req_body.as_bytes();
        if body.len() > self.config.max_image_bytes {
            return Err("observation image exceeds adapter limit".into());
        }
        let deadline = tokio::time::Instant::now() + self.config.timeout;
        let mut len_buf = [0u8; 24];
        let len_bytes = format_content_length_crlf(body.len(), &mut len_buf);
        let header_prefix = self.static_http_header_prefix.as_bytes();

        for attempt in 0..2 {
            if state.stream.is_none() {
                let stream =
                    tokio::time::timeout_at(deadline, TcpStream::connect(&self.config.address))
                        .await
                        .map_err(|_| "model server connect timeout".to_owned())?
                        .map_err(|error| format!("model server connect: {error}"))?;
                stream
                    .set_nodelay(true)
                    .map_err(|error| format!("model socket: {error}"))?;
                state.stream = Some(stream);
            }
            let Some(stream) = state.stream.as_mut() else {
                return Err("model connection unavailable".into());
            };
            let exchange = tokio::time::timeout_at(deadline, async {
                write_all_three(stream, header_prefix, len_bytes, body)
                    .await
                    .map_err(|_| ExchangeError::Write)?;
                read_reply_with_buffers(
                    stream,
                    self.config.format,
                    self.config.sse_early_exit_drain_timeout,
                    &mut state.read_buf,
                    &mut state.raw_body,
                    &mut state.sse_line,
                    &mut state.sse_data,
                )
                .await
                .map_err(ExchangeError::Read)
            })
            .await;

            match exchange {
                Ok(Ok((reply, reusable))) => {
                    if !reusable {
                        state.stream = None;
                    }
                    return Ok(reply);
                }
                Ok(Err(ExchangeError::Write)) => {
                    state.stream = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err("model request write failed".into());
                }
                Ok(Err(ExchangeError::Read(error))) => {
                    state.stream = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(error);
                }
                Err(_) => {
                    state.stream = None;
                    return Err("model inference timeout".into());
                }
            }
        }
        Err("model request failed".into())
    }
}

enum ExchangeError {
    Write,
    Read(String),
}

#[inline]
fn format_content_length_crlf(len: usize, buf: &mut [u8; 24]) -> &[u8] {
    let mut digits = [0u8; 20];
    let mut n = len;
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digit_len = digits.len() - pos;
    buf[..digit_len].copy_from_slice(&digits[pos..]);
    buf[digit_len..digit_len + 4].copy_from_slice(b"\r\n\r\n");
    &buf[..digit_len + 4]
}

async fn write_all_three(
    stream: &mut TcpStream,
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
) -> std::io::Result<()> {
    use std::io::IoSlice;
    let parts = [p0, p1, p2];
    let mut idx = 0usize;
    let mut off = 0usize;
    while idx < parts.len() {
        let slices = [
            IoSlice::new(if idx == 0 { &parts[0][off..] } else { &[] }),
            IoSlice::new(if idx == 0 {
                parts[1]
            } else if idx == 1 {
                &parts[1][off..]
            } else {
                &[]
            }),
            IoSlice::new(if idx <= 1 { parts[2] } else { &parts[2][off..] }),
        ];
        let n = stream.write_vectored(&slices).await?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "write returned 0 bytes",
            ));
        }
        let mut left = n;
        while idx < parts.len() && left > 0 {
            let avail = parts[idx].len() - off;
            if left < avail {
                off += left;
                left = 0;
            } else {
                left -= avail;
                idx += 1;
                off = 0;
            }
        }
    }
    Ok(())
}

/// Result of one chat-completions request.
enum AdapterReply {
    /// Complete model text (plain JSON body or a fully drained SSE stream).
    Text(String),
    /// An SSE stream delivered a complete action before the stream ended.
    Early {
        action: ProposedAction,
        text: String,
    },
}

/// Zero-allocation deserialization helper that appends OpenAI `content`
/// (either a JSON string or an array of `{text: ...}` parts) straight into
/// `out` without allocating intermediate `Vec`s or `String`s.
struct ContentAppendSeed<'a> {
    out: &'a mut String,
    max_bytes: usize,
    wrote_any: &'a mut bool,
    saw_close_brace: &'a mut bool,
}

impl<'de> de::DeserializeSeed<'de> for ContentAppendSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for ContentAppendSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("null, string, or array of content parts")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        if self.out.len().saturating_add(v.len()) > self.max_bytes {
            return Err(E::custom("model content exceeds limit"));
        }
        if v.as_bytes().contains(&b'}') {
            *self.saw_close_brace = true;
        }
        self.out.push_str(v);
        *self.wrote_any = true;
        Ok(())
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        *self.wrote_any = true;
        while seq
            .next_element_seed(PartTextAppendSeed {
                out: self.out,
                max_bytes: self.max_bytes,
                saw_close_brace: self.saw_close_brace,
            })?
            .is_some()
        {}
        Ok(())
    }
}

struct PartTextAppendSeed<'a> {
    out: &'a mut String,
    max_bytes: usize,
    saw_close_brace: &'a mut bool,
}

impl<'de> de::DeserializeSeed<'de> for PartTextAppendSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> de::Visitor<'de> for PartTextAppendSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a content part object")
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        enum PartField {
            Text,
            Ignore,
        }
        impl<'de> Deserialize<'de> for PartField {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct V;
                impl de::Visitor<'_> for V {
                    type Value = PartField;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a content part key")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<PartField, E> {
                        Ok(if v == "text" {
                            PartField::Text
                        } else {
                            PartField::Ignore
                        })
                    }
                }
                deserializer.deserialize_identifier(V)
            }
        }
        let mut dummy = false;
        while let Some(key) = map.next_key::<PartField>()? {
            match key {
                PartField::Text => {
                    map.next_value_seed(ContentAppendSeed {
                        out: self.out,
                        max_bytes: self.max_bytes,
                        wrote_any: &mut dummy,
                        saw_close_brace: self.saw_close_brace,
                    })?;
                }
                PartField::Ignore => {
                    let _: de::IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(())
    }
}

struct MessageContentSeed<'a> {
    out: &'a mut String,
    max_bytes: usize,
    wrote_any: &'a mut bool,
    saw_close_brace: &'a mut bool,
}

impl<'de> de::DeserializeSeed<'de> for MessageContentSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for MessageContentSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a message/delta object or null")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        enum MsgField {
            Content,
            Ignore,
        }
        impl<'de> Deserialize<'de> for MsgField {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct V;
                impl de::Visitor<'_> for V {
                    type Value = MsgField;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a message/delta key")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<MsgField, E> {
                        Ok(if v == "content" {
                            MsgField::Content
                        } else {
                            MsgField::Ignore
                        })
                    }
                }
                deserializer.deserialize_identifier(V)
            }
        }
        while let Some(key) = map.next_key::<MsgField>()? {
            match key {
                MsgField::Content => {
                    map.next_value_seed(ContentAppendSeed {
                        out: self.out,
                        max_bytes: self.max_bytes,
                        wrote_any: self.wrote_any,
                        saw_close_brace: self.saw_close_brace,
                    })?;
                }
                MsgField::Ignore => {
                    let _: de::IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(())
    }
}

struct ChoiceContentSeed<'a> {
    out: &'a mut String,
    max_bytes: usize,
    wrote_any: &'a mut bool,
    saw_close_brace: &'a mut bool,
    stream_mode: bool,
}

impl<'de> de::DeserializeSeed<'de> for ChoiceContentSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> de::Visitor<'de> for ChoiceContentSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a chat choice object")
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        enum ChoiceField {
            Delta,
            Message,
            Ignore,
        }
        impl<'de> Deserialize<'de> for ChoiceField {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct V;
                impl de::Visitor<'_> for V {
                    type Value = ChoiceField;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a choice key")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<ChoiceField, E> {
                        Ok(match v {
                            "delta" => ChoiceField::Delta,
                            "message" => ChoiceField::Message,
                            _ => ChoiceField::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(V)
            }
        }
        let mut wrote_delta = false;
        while let Some(key) = map.next_key::<ChoiceField>()? {
            match key {
                ChoiceField::Delta if self.stream_mode => {
                    map.next_value_seed(MessageContentSeed {
                        out: self.out,
                        max_bytes: self.max_bytes,
                        wrote_any: &mut wrote_delta,
                        saw_close_brace: self.saw_close_brace,
                    })?;
                    if wrote_delta {
                        *self.wrote_any = true;
                    }
                }
                ChoiceField::Message if !self.stream_mode || !wrote_delta => {
                    map.next_value_seed(MessageContentSeed {
                        out: self.out,
                        max_bytes: self.max_bytes,
                        wrote_any: self.wrote_any,
                        saw_close_brace: self.saw_close_brace,
                    })?;
                }
                _ => {
                    let _: de::IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(())
    }
}

struct ChoicesSeqSeed<'a> {
    out: &'a mut String,
    max_bytes: usize,
    wrote_any: &'a mut bool,
    saw_close_brace: &'a mut bool,
    stream_mode: bool,
}

impl<'de> de::DeserializeSeed<'de> for ChoicesSeqSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> de::Visitor<'de> for ChoicesSeqSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a choices array")
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut first = true;
        while if first || self.stream_mode {
            seq.next_element_seed(ChoiceContentSeed {
                out: self.out,
                max_bytes: self.max_bytes,
                wrote_any: self.wrote_any,
                saw_close_brace: self.saw_close_brace,
                stream_mode: self.stream_mode,
            })?
            .is_some()
        } else {
            seq.next_element::<de::IgnoredAny>()?.is_some()
        } {
            first = false;
        }
        Ok(())
    }
}

struct CompletionRootSeed<'a> {
    out: &'a mut String,
    max_bytes: usize,
    wrote_any: &'a mut bool,
    saw_close_brace: &'a mut bool,
    stream_mode: bool,
}

impl<'de> de::DeserializeSeed<'de> for CompletionRootSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> de::Visitor<'de> for CompletionRootSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("an OpenAI chat completion JSON object")
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        enum RootField {
            Choices,
            Ignore,
        }
        impl<'de> Deserialize<'de> for RootField {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct V;
                impl de::Visitor<'_> for V {
                    type Value = RootField;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a completion root key")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<RootField, E> {
                        Ok(if v == "choices" {
                            RootField::Choices
                        } else {
                            RootField::Ignore
                        })
                    }
                }
                deserializer.deserialize_identifier(V)
            }
        }
        while let Some(key) = map.next_key::<RootField>()? {
            match key {
                RootField::Choices => {
                    map.next_value_seed(ChoicesSeqSeed {
                        out: self.out,
                        max_bytes: self.max_bytes,
                        wrote_any: self.wrote_any,
                        saw_close_brace: self.saw_close_brace,
                        stream_mode: self.stream_mode,
                    })?;
                }
                RootField::Ignore => {
                    let _: de::IgnoredAny = map.next_value()?;
                }
            }
        }
        Ok(())
    }
}

fn extract_chat_completion_content(raw: &[u8]) -> Result<String, String> {
    let mut content = String::new();
    let mut wrote_any = false;
    let mut saw_close_brace = false;
    let mut deserializer = serde_json::Deserializer::from_slice(raw);
    de::DeserializeSeed::deserialize(
        CompletionRootSeed {
            out: &mut content,
            max_bytes: MAX_MODEL_RESPONSE_BYTES,
            wrote_any: &mut wrote_any,
            saw_close_brace: &mut saw_close_brace,
            stream_mode: false,
        },
        &mut deserializer,
    )
    .map_err(|e| format!("model json: {e}"))?;
    deserializer.end().map_err(|e| format!("model json: {e}"))?;
    if !wrote_any {
        return Err("model response has no content".into());
    }
    Ok(content)
}

/// Append one SSE JSON chunk's delta/message content directly into `content`.
/// Returns `Ok(true)` if any `}` byte was appended, `Err` only on content
/// limit violation (malformed SSE chunks are skipped, matching prior behavior).
fn append_sse_chunk_content(payload: &[u8], content: &mut String) -> Result<bool, String> {
    let before_len = content.len();
    let mut wrote_any = false;
    let mut saw_close_brace = false;
    let mut deserializer = serde_json::Deserializer::from_slice(payload);
    match de::DeserializeSeed::deserialize(
        CompletionRootSeed {
            out: content,
            max_bytes: MAX_SSE_CONTENT_BYTES,
            wrote_any: &mut wrote_any,
            saw_close_brace: &mut saw_close_brace,
            stream_mode: true,
        },
        &mut deserializer,
    ) {
        Ok(()) => Ok(saw_close_brace),
        Err(err) => {
            if err.to_string().contains("model content exceeds limit") {
                return Err("model SSE content exceeds limit".into());
            }
            content.truncate(before_len);
            Ok(false)
        }
    }
}

/// Return the action if `text` already contains a complete reply for the
/// configured format. `Json` is complete once the first balanced object
/// closes; `Compact` only for the single-token `n` (click/type coordinates
/// are variable-length under the grammar and complete at stream end).
fn try_parse_action(text: &str, format: ActionFormat) -> Option<ProposedAction> {
    match format {
        ActionFormat::Json => {
            if !has_balanced_object(text) {
                return None;
            }
            parse_action(text).ok()
        }
        ActionFormat::Compact | ActionFormat::CompactNorm1000 => {
            // Click/type coordinates are variable-length under the grammar and
            // only complete when the server ends the stream; `n` is final.
            if text.trim() == "n" {
                Some(ProposedAction::Noop)
            } else {
                None
            }
        }
    }
}

fn has_balanced_object(text: &str) -> bool {
    let bytes = text.as_bytes();
    let Some(start) = bytes.iter().position(|&b| b == b'{') else {
        return false;
    };
    let mut depth = 0usize;
    for &byte in &bytes[start..] {
        if byte == b'{' {
            depth += 1;
        } else if byte == b'}' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return true;
            }
        }
    }
    false
}

#[async_trait::async_trait]
impl ModelAdapter for OpenAiCompatibleAdapter {
    async fn propose(
        &self,
        observation: &Observation,
        instruction: &str,
    ) -> Result<(ProposedAction, String), String> {
        use base64::Engine as _;
        let pre_image = observation
            .image_base64
            .as_deref()
            .filter(|s| !s.is_empty());
        let pre_audio = observation
            .audio_base64
            .as_deref()
            .filter(|s| !s.is_empty());
        let image_len_est = pre_image.map_or_else(|| observation.jpeg.len().div_ceil(3) * 4, str::len);
        let audio_extra = if let Some(b64) = pre_audio {
            b64.len() + 96
        } else {
            observation
                .audio_wav
                .as_ref()
                .map_or(0, |wav| wav.len().div_ceil(3) * 4 + 96)
        };
        let estimated = self.static_prefix.len()
            + image_len_est
            + audio_extra
            + instruction.len()
            + 32
            + self.static_suffix_tail.len();

        let mut state = self.connection.lock().await;
        state.req_body.clear();
        if state.req_body.capacity() < estimated {
            state.req_body.reserve(estimated);
        }
        {
            let body = &mut state.req_body;
            body.push_str(&self.static_prefix);
            if let Some(b64) = pre_image {
                body.push_str(b64);
            } else if let Some(cached) = super::tiered_adapter::try_get_cached_jpeg_b64(observation)
            {
                body.push_str(&cached);
            } else {
                base64::engine::general_purpose::STANDARD.encode_string(&observation.jpeg, body);
            }
            body.push_str("\"}}");
            if pre_audio.is_some() || observation.audio_wav.is_some() {
                body.push_str(",{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"");
                if let Some(b64) = pre_audio {
                    body.push_str(b64);
                } else if let Some(cached) =
                    super::tiered_adapter::try_get_cached_audio_b64(observation)
                {
                    body.push_str(&cached);
                } else if let Some(audio) = &observation.audio_wav {
                    base64::engine::general_purpose::STANDARD.encode_string(audio, body);
                }
                body.push_str("\",\"format\":\"wav\"}}");
            }
            self.append_request_suffix(body, instruction);
        }
        let reply = self.send_in_state(&mut state).await;
        state.trim_oversized();
        drop(state);

        let reply = reply?;
        let (action, content) = match reply {
            AdapterReply::Early { action, text } => (action, text),
            AdapterReply::Text(content) => {
                let action = match self.config.format {
                    ActionFormat::Json => parse_action(&content)?,
                    ActionFormat::Compact => {
                        parse_compact_action(&content, observation.width, observation.height)?
                    }
                    ActionFormat::CompactNorm1000 => parse_compact_norm1000_action(
                        &content,
                        observation.width,
                        observation.height,
                    )?,
                };
                (action, content)
            }
        };
        Ok((action, content))
    }
}

#[inline]
fn find_crlf(haystack: &[u8]) -> Option<usize> {
    let mut offset = 0usize;
    while let Some(pos) = haystack[offset..].iter().position(|&b| b == b'\n') {
        let nl = offset + pos;
        if nl > 0 && haystack[nl - 1] == b'\r' {
            return Some(nl - 1);
        }
        offset = nl + 1;
    }
    None
}

#[inline]
fn find_crlf_crlf(haystack: &[u8]) -> Option<usize> {
    let mut offset = 0usize;
    while let Some(pos) = haystack[offset..].iter().position(|&b| b == b'\n') {
        let nl = offset + pos;
        if nl >= 3 && &haystack[nl - 3..=nl] == b"\r\n\r\n" {
            return Some(nl - 3);
        }
        offset = nl + 1;
    }
    None
}

#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
    })
}

/// Buffered body reader over a keep-alive `TcpStream`. Reuses the caller's
/// `read_buf` directly via `read_buf` (zero stack array zero-init and zero
/// leftover copy).
struct BodyReader<'a> {
    stream: &'a mut TcpStream,
    buffer: &'a mut Vec<u8>,
    start: usize,
}

impl<'a> BodyReader<'a> {
    fn new(stream: &'a mut TcpStream, buffer: &'a mut Vec<u8>, start: usize) -> Self {
        Self {
            stream,
            buffer,
            start,
        }
    }

    #[inline]
    fn available(&self) -> usize {
        self.buffer.len() - self.start
    }

    async fn fill(&mut self) -> Result<usize, String> {
        if self.start == self.buffer.len() {
            self.buffer.clear();
            self.start = 0;
        } else if self.start > 0 {
            let rem = self.buffer.len() - self.start;
            self.buffer.copy_within(self.start.., 0);
            self.buffer.truncate(rem);
            self.start = 0;
        }
        if self.buffer.capacity() - self.buffer.len() < 4096 {
            self.buffer.reserve(4096);
        }
        self.stream
            .read_buf(self.buffer)
            .await
            .map_err(|error| format!("model body: {error}"))
    }

    async fn copy_into(&mut self, out: &mut [u8]) -> Result<(), String> {
        let mut filled = 0usize;
        while filled < out.len() {
            if self.available() == 0 && self.fill().await? == 0 {
                return Err("model response body truncated".into());
            }
            let take = (out.len() - filled).min(self.available());
            out[filled..filled + take].copy_from_slice(&self.buffer[self.start..self.start + take]);
            self.start += take;
            filled += take;
        }
        Ok(())
    }

    /// Parse one hex chunk-size line directly from the read buffer without
    /// heap allocation.
    async fn read_chunk_size(&mut self) -> Result<usize, String> {
        loop {
            if let Some(position) = find_crlf(&self.buffer[self.start..]) {
                let raw = &self.buffer[self.start..self.start + position];
                let hex_part = raw.split(|&b| b == b';').next().unwrap_or(raw).trim_ascii();
                let hex_str =
                    std::str::from_utf8(hex_part).map_err(|_| "invalid chunk size".to_owned())?;
                let size = usize::from_str_radix(hex_str, 16)
                    .map_err(|_| "invalid chunk size".to_owned())?;
                self.start += position + 2;
                return Ok(size);
            }
            if self.available() > 64 * 1024 {
                return Err("model chunk line too long".into());
            }
            if self.fill().await? == 0 {
                return Err("model response body truncated".into());
            }
        }
    }

    /// Consume optional HTTP chunked trailer lines up to the terminating CRLF
    /// without heap allocation.
    async fn consume_chunk_trailers(&mut self) -> Result<(), String> {
        loop {
            if let Some(position) = find_crlf(&self.buffer[self.start..]) {
                self.start += position + 2;
                if position == 0 {
                    return Ok(());
                }
                continue;
            }
            if self.available() > 64 * 1024 {
                return Err("model chunk line too long".into());
            }
            if self.fill().await? == 0 {
                return Err("model response body truncated".into());
            }
        }
    }

    async fn read_some(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.available() == 0 && self.fill().await? == 0 {
            return Ok(0);
        }
        let take = out.len().min(self.available());
        out[..take].copy_from_slice(&self.buffer[self.start..self.start + take]);
        self.start += take;
        Ok(take)
    }
}

#[derive(Debug, Clone, Copy)]
struct ResponseHead {
    content_length: Option<usize>,
    chunked: bool,
    event_stream: bool,
    close: bool,
}

async fn read_response_head(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
) -> Result<(ResponseHead, usize), String> {
    buffer.clear();
    if buffer.capacity() < 4096 {
        buffer.reserve(4096);
    }
    let header_end;
    loop {
        let scan_from = buffer.len().saturating_sub(3);
        let read = stream
            .read_buf(buffer)
            .await
            .map_err(|error| format!("model read: {error}"))?;
        if read == 0 {
            return Err("model connection closed before response headers".into());
        }
        if let Some(position) = find_crlf_crlf(&buffer[scan_from..]) {
            header_end = scan_from + position + 4;
            break;
        }
        if buffer.len() > 16 * 1024 {
            return Err("model response headers too large".into());
        }
        if buffer.capacity() == buffer.len() {
            buffer.reserve(4096);
        }
    }
    let text =
        std::str::from_utf8(&buffer[..header_end]).map_err(|e| format!("model headers: {e}"))?;
    let mut lines = text.split("\r\n");
    let status = lines.next().unwrap_or_default();
    if !status.contains(" 200") {
        return Err(format!("model server status: {status}"));
    }
    let mut head = ResponseHead {
        content_length: None,
        chunked: false,
        event_stream: false,
        close: false,
    };
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            head.content_length = value.trim().parse::<usize>().ok();
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && contains_ascii_ignore_case(value, "chunked")
        {
            head.chunked = true;
        } else if name.eq_ignore_ascii_case("content-type")
            && contains_ascii_ignore_case(value, "text/event-stream")
        {
            head.event_stream = true;
        } else if name.eq_ignore_ascii_case("connection")
            && contains_ascii_ignore_case(value, "close")
        {
            head.close = true;
        }
    }
    Ok((head, header_end))
}

enum Framing {
    Length { remaining: usize },
    Chunked { remaining: usize, done: bool },
    Close,
}

/// Decoded HTTP response body: strips `Transfer-Encoding: chunked` framing
/// and enforces `Content-Length` while yielding bytes progressively for SSE.
struct BodyStream<'a> {
    reader: BodyReader<'a>,
    framing: Framing,
}

impl<'a> BodyStream<'a> {
    fn new(reader: BodyReader<'a>, head: ResponseHead) -> Self {
        let framing = if head.chunked {
            Framing::Chunked {
                remaining: 0,
                done: false,
            }
        } else if let Some(remaining) = head.content_length {
            Framing::Length { remaining }
        } else {
            Framing::Close
        };
        Self { reader, framing }
    }

    async fn read(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        match &mut self.framing {
            Framing::Length { remaining } => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let want = out.len().min(*remaining);
                let read = self.reader.read_some(&mut out[..want]).await?;
                if read == 0 {
                    return Err("model response body truncated".into());
                }
                *remaining -= read;
                Ok(read)
            }
            Framing::Close => self.reader.read_some(out).await,
            Framing::Chunked { remaining, done } => {
                if *done {
                    return Ok(0);
                }
                if *remaining == 0 {
                    let size = self.reader.read_chunk_size().await?;
                    if size == 0 {
                        self.reader.consume_chunk_trailers().await?;
                        *done = true;
                        return Ok(0);
                    }
                    *remaining = size;
                }
                let want = out.len().min(*remaining);
                let read = self.reader.read_some(&mut out[..want]).await?;
                if read == 0 {
                    return Err("model response body truncated".into());
                }
                *remaining -= read;
                if *remaining == 0 {
                    let mut crlf = [0u8; 2];
                    self.reader.copy_into(&mut crlf).await?;
                }
                Ok(read)
            }
        }
    }
}

/// Read one response: either a plain JSON body or an SSE stream (parsed and
/// completed early when possible). Returns the reply and whether the
/// keep-alive connection can be reused.
#[cfg(test)]
async fn read_reply(
    stream: &mut TcpStream,
    format: ActionFormat,
    sse_early_exit_drain_timeout: Option<Duration>,
) -> Result<(AdapterReply, bool), String> {
    let mut read_buf = Vec::with_capacity(4096);
    let mut raw_body = Vec::with_capacity(4096);
    let mut sse_line = Vec::with_capacity(256);
    let mut sse_data = Vec::with_capacity(512);
    read_reply_with_buffers(
        stream,
        format,
        sse_early_exit_drain_timeout,
        &mut read_buf,
        &mut raw_body,
        &mut sse_line,
        &mut sse_data,
    )
    .await
}

async fn read_reply_with_buffers(
    stream: &mut TcpStream,
    format: ActionFormat,
    sse_early_exit_drain_timeout: Option<Duration>,
    read_buf: &mut Vec<u8>,
    raw_body: &mut Vec<u8>,
    sse_line: &mut Vec<u8>,
    sse_data: &mut Vec<u8>,
) -> Result<(AdapterReply, bool), String> {
    let (head, header_end) = read_response_head(stream, read_buf).await?;
    let reader = BodyReader::new(stream, read_buf, header_end);
    let mut body = BodyStream::new(reader, head);
    if head.event_stream {
        return read_sse_reply(
            &mut body,
            head,
            format,
            sse_early_exit_drain_timeout,
            raw_body,
            sse_line,
            sse_data,
        )
        .await;
    }
    if head
        .content_length
        .is_some_and(|n| n > MAX_MODEL_RESPONSE_BYTES)
    {
        return Err("model response exceeds limit".into());
    }
    let reusable = !head.close && (head.chunked || head.content_length.is_some());
    // Fast path: full fixed-length response already sits in `read_buf`.
    if let Framing::Length { remaining } = body.framing
        && body.reader.available() >= remaining
    {
        let start = body.reader.start;
        let content =
            extract_chat_completion_content(&body.reader.buffer[start..start + remaining])?;
        return Ok((AdapterReply::Text(content), reusable));
    }

    raw_body.clear();
    if let Some(len) = head.content_length
        && raw_body.capacity() < len
    {
        raw_body.reserve(len);
    }
    if let Framing::Length { remaining } = body.framing {
        raw_body.resize(remaining, 0);
        body.reader.copy_into(raw_body).await?;
    } else {
        let mut chunk = [0u8; 4096];
        loop {
            let read = body.read(&mut chunk).await?;
            if read == 0 {
                break;
            }
            if raw_body.len().saturating_add(read) > MAX_MODEL_RESPONSE_BYTES {
                return Err("model response exceeds limit".into());
            }
            raw_body.extend_from_slice(&chunk[..read]);
        }
    }
    let content = extract_chat_completion_content(raw_body)?;
    Ok((AdapterReply::Text(content), reusable))
}

async fn read_sse_reply(
    body: &mut BodyStream<'_>,
    head: ResponseHead,
    format: ActionFormat,
    sse_early_exit_drain_timeout: Option<Duration>,
    scratch: &mut Vec<u8>,
    line: &mut Vec<u8>,
    data: &mut Vec<u8>,
) -> Result<(AdapterReply, bool), String> {
    let reusable = !head.close && (head.chunked || head.content_length.is_some());
    line.clear();
    data.clear();
    if scratch.len() < 4096 {
        scratch.resize(4096, 0);
    }
    let buffer = &mut scratch[..4096];
    let mut content = String::new();
    loop {
        let read = body.read(buffer).await?;
        if read == 0 {
            let reusable = reusable && !matches!(body.framing, Framing::Close);
            if let Some(action) = try_parse_action(&content, format) {
                return Ok((
                    AdapterReply::Early {
                        action,
                        text: content,
                    },
                    reusable,
                ));
            }
            if content.is_empty() {
                return Err("model stream ended without content".into());
            }
            return Ok((AdapterReply::Text(content), reusable));
        }
        let mut pos = 0usize;
        while pos < read {
            let remaining = &buffer[pos..read];
            let Some(nl_rel) = remaining.iter().position(|&b| b == b'\n') else {
                if line.len().saturating_add(remaining.len()) > MAX_SSE_LINE_BYTES {
                    return Err("model SSE line exceeds limit".into());
                }
                line.extend_from_slice(remaining);
                break;
            };
            let segment = &remaining[..nl_rel];
            pos += nl_rel + 1;

            let full_line: &[u8] = if line.is_empty() {
                segment.strip_suffix(b"\r").unwrap_or(segment)
            } else {
                if line.len().saturating_add(segment.len()) > MAX_SSE_LINE_BYTES {
                    return Err("model SSE line exceeds limit".into());
                }
                line.extend_from_slice(segment);
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                line.as_slice()
            };

            if full_line.is_empty() {
                if !data.is_empty() {
                    let payload = data.trim_ascii();
                    if payload == b"[DONE]" {
                        data.clear();
                        return Ok((AdapterReply::Text(content), reusable));
                    }
                    let saw_close = append_sse_chunk_content(payload, &mut content)?;
                    data.clear();
                    let should_try = match format {
                        ActionFormat::Json => saw_close,
                        ActionFormat::Compact | ActionFormat::CompactNorm1000 => true,
                    };
                    if should_try && let Some(action) = try_parse_action(&content, format) {
                        let keep_alive = if reusable
                            && let Some(limit) = sse_early_exit_drain_timeout
                            && !limit.is_zero()
                        {
                            drain_sse_body(body, buffer, limit).await
                        } else {
                            // The action is complete; stop reading immediately.
                            // The unread stream tail makes this connection
                            // non-reusable.
                            false
                        };
                        return Ok((
                            AdapterReply::Early {
                                action,
                                text: content,
                            },
                            keep_alive,
                        ));
                    }
                }
            } else if let Some(rest) = full_line.strip_prefix(b"data:") {
                let rest = rest.strip_prefix(b" ").unwrap_or(rest);
                if data.len().saturating_add(rest.len()).saturating_add(1)
                    > MAX_MODEL_RESPONSE_BYTES
                {
                    return Err("model SSE data exceeds limit".into());
                }
                if !data.is_empty() {
                    data.push(b'\n');
                }
                data.extend_from_slice(rest);
                if data == b"[DONE]" {
                    return Ok((AdapterReply::Text(content), reusable));
                }
            }
            line.clear();
        }
    }
}

/// Drain the remainder of a framed SSE HTTP body up to `limit` so a keep-alive
/// connection can be reused cleanly after an early action parse. Returns `true`
/// only when EOF/chunk terminator is reached within `limit` and size bounds.
async fn drain_sse_body(body: &mut BodyStream<'_>, buffer: &mut [u8], limit: Duration) -> bool {
    let drained = tokio::time::timeout(limit, async {
        let mut total = 0usize;
        loop {
            match body.read(buffer).await {
                Ok(0) => return true,
                Ok(n) => {
                    total = total.saturating_add(n);
                    if total > MAX_MODEL_RESPONSE_BYTES {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
    })
    .await;
    matches!(drained, Ok(true))
}

/// Extract one action JSON object from model text. Tolerates prose around
/// the first balanced `{...}` block and rejects unknown action kinds.
pub fn parse_action(text: &str) -> Result<ProposedAction, String> {
    let bytes = text.as_bytes();
    let start = bytes
        .iter()
        .position(|&b| b == b'{')
        .ok_or("no JSON action object in model reply")?;
    let mut depth = 0usize;
    let mut end = None;
    for (index, &byte) in bytes[start..].iter().enumerate() {
        if byte == b'{' {
            depth += 1;
        } else if byte == b'}' {
            depth -= 1;
            if depth == 0 {
                end = Some(start + index + 1);
                break;
            }
        }
    }
    let slice = &text[start..end.ok_or("unbalanced JSON action object")?];

    struct RawAction(ProposedAction);
    impl<'de> Deserialize<'de> for RawAction {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            enum Tag {
                Noop,
                Click,
                Type,
            }
            impl<'de> Deserialize<'de> for Tag {
                fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                    struct TagVisitor;
                    impl de::Visitor<'_> for TagVisitor {
                        type Value = Tag;
                        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                            f.write_str("\"noop\", \"click\", or \"type\"")
                        }
                        fn visit_str<E: de::Error>(self, value: &str) -> Result<Tag, E> {
                            match value {
                                "noop" => Ok(Tag::Noop),
                                "click" => Ok(Tag::Click),
                                "type" => Ok(Tag::Type),
                                other => Err(de::Error::unknown_variant(
                                    other,
                                    &["noop", "click", "type"],
                                )),
                            }
                        }
                    }
                    deserializer.deserialize_str(TagVisitor)
                }
            }
            enum RawField {
                Action,
                X,
                Y,
                Text,
                Ignore,
            }
            impl<'de> Deserialize<'de> for RawField {
                fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                    struct FieldVisitor;
                    impl de::Visitor<'_> for FieldVisitor {
                        type Value = RawField;
                        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                            f.write_str("a model action field name")
                        }
                        fn visit_str<E: de::Error>(self, value: &str) -> Result<RawField, E> {
                            Ok(match value {
                                "action" => RawField::Action,
                                "x" => RawField::X,
                                "y" => RawField::Y,
                                "text" => RawField::Text,
                                _ => RawField::Ignore,
                            })
                        }
                    }
                    deserializer.deserialize_identifier(FieldVisitor)
                }
            }
            struct Visitor;
            impl<'de> de::Visitor<'de> for Visitor {
                type Value = RawAction;

                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a model action JSON object")
                }

                fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
                where
                    A: de::MapAccess<'de>,
                {
                    let mut tag: Option<Tag> = None;
                    let mut x: Option<i32> = None;
                    let mut y: Option<i32> = None;
                    let mut text: Option<String> = None;

                    while let Some(field) = map.next_key::<RawField>()? {
                        match field {
                            RawField::Action => {
                                if tag.is_some() {
                                    return Err(de::Error::duplicate_field("action"));
                                }
                                tag = Some(map.next_value::<Tag>()?);
                            }
                            RawField::X => {
                                if x.is_some() {
                                    return Err(de::Error::duplicate_field("x"));
                                }
                                x = Some(map.next_value()?);
                            }
                            RawField::Y => {
                                if y.is_some() {
                                    return Err(de::Error::duplicate_field("y"));
                                }
                                y = Some(map.next_value()?);
                            }
                            RawField::Text => {
                                if text.is_some() {
                                    return Err(de::Error::duplicate_field("text"));
                                }
                                text = Some(map.next_value()?);
                            }
                            RawField::Ignore => {
                                let _: de::IgnoredAny = map.next_value()?;
                            }
                        }
                    }

                    let action = match tag.ok_or_else(|| de::Error::missing_field("action"))? {
                        Tag::Noop => ProposedAction::Noop,
                        Tag::Click => ProposedAction::Click {
                            x: x.ok_or_else(|| de::Error::missing_field("x"))?,
                            y: y.ok_or_else(|| de::Error::missing_field("y"))?,
                        },
                        Tag::Type => ProposedAction::TypeText {
                            text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                        },
                    };
                    Ok(RawAction(action))
                }
            }
            deserializer.deserialize_map(Visitor)
        }
    }

    let raw: RawAction = serde_json::from_str(slice).map_err(|e| format!("action json: {e}"))?;
    Ok(raw.0)
}

/// Convert a pixel coordinate in `0..extent` to normalized `0..=1000`.
pub fn pixel_to_norm1000(coord: i32, extent: u32) -> u16 {
    if extent <= 1 {
        return 0;
    }
    let clamped = coord.clamp(0, (extent - 1) as i32) as u64;
    ((clamped * 1000 + u64::from(extent - 1) / 2) / u64::from(extent - 1)).min(1000) as u16
}

/// Convert a normalized `0..=1000` coordinate to a pixel coordinate in `0..extent`.
pub fn norm1000_to_pixel(coord: u16, extent: u32) -> i32 {
    if extent == 0 {
        return 0;
    }
    let max_px = extent.saturating_sub(1);
    ((u64::from(coord.min(1000)) * u64::from(max_px) + 500) / 1000).min(u64::from(max_px)) as i32
}

/// Format a [`ProposedAction`] into the canonical `CompactNorm1000` string
/// shared by Route A (System-2) SFT targets and trace records.
pub fn format_compact_norm1000(action: &ProposedAction, width: u32, height: u32) -> String {
    match action {
        ProposedAction::Noop => "n".into(),
        ProposedAction::Click { x, y } => format!(
            "c {} {}",
            pixel_to_norm1000(*x, width),
            pixel_to_norm1000(*y, height)
        ),
        ProposedAction::TypeText { text } => format!("t {text}"),
    }
}

/// Parse the [`ActionFormat::CompactNorm1000`] reply: `c <x> <y>` in `0..=1000`
/// normalized coordinates, `t <text>`, or `n`.
pub fn parse_compact_norm1000_action(
    text: &str,
    width: u32,
    height: u32,
) -> Result<ProposedAction, String> {
    let trimmed = text.trim();
    if trimmed == "n" {
        return Ok(ProposedAction::Noop);
    }
    if let Some(rest) = trimmed.strip_prefix("c ") {
        let mut coordinates = rest.split_whitespace();
        let x_norm = coordinates
            .next()
            .ok_or("click x missing")?
            .parse::<u16>()
            .map_err(|_| "click x not an integer".to_owned())?;
        let y_norm = coordinates
            .next()
            .ok_or("click y missing")?
            .parse::<u16>()
            .map_err(|_| "click y not an integer".to_owned())?;
        if coordinates.next().is_some() {
            return Err("click has extra fields".into());
        }
        if x_norm > 1000 || y_norm > 1000 {
            return Err("click coordinate out of range".into());
        }
        return Ok(ProposedAction::Click {
            x: norm1000_to_pixel(x_norm, width),
            y: norm1000_to_pixel(y_norm, height),
        });
    }
    if let Some(rest) = trimmed.strip_prefix("t ") {
        return Ok(ProposedAction::TypeText {
            text: rest.to_owned(),
        });
    }
    Err(format!("unrecognized compact norm1000 action: {trimmed}"))
}

/// Parse the compact [`ActionFormat::Compact`] reply: `c <x> <y>` (click at
/// 0-99 percent image coordinates), `t <text>`, or `n`.
pub fn parse_compact_action(text: &str, width: u32, height: u32) -> Result<ProposedAction, String> {
    let trimmed = text.trim();
    if trimmed == "n" {
        return Ok(ProposedAction::Noop);
    }
    if let Some(rest) = trimmed.strip_prefix("c ") {
        let mut coordinates = rest.split_whitespace();
        let x_percent = coordinates
            .next()
            .ok_or("click x missing")?
            .parse::<u32>()
            .map_err(|_| "click x not an integer".to_owned())?;
        let y_percent = coordinates
            .next()
            .ok_or("click y missing")?
            .parse::<u32>()
            .map_err(|_| "click y not an integer".to_owned())?;
        if coordinates.next().is_some() {
            return Err("click has extra fields".into());
        }
        if x_percent > 100 || y_percent > 100 {
            return Err("click coordinate out of range".into());
        }
        let x = (u64::from(x_percent) * u64::from(width) / 100) as i32;
        let y = (u64::from(y_percent) * u64::from(height) / 100) as i32;
        return Ok(ProposedAction::Click {
            x: x.min(width.saturating_sub(1) as i32),
            y: y.min(height.saturating_sub(1) as i32),
        });
    }
    if let Some(rest) = trimmed.strip_prefix("t ") {
        return Ok(ProposedAction::TypeText {
            text: rest.to_owned(),
        });
    }
    Err(format!("unrecognized compact action: {trimmed}"))
}

/// Inference-side adaptive pacing: keeps total loop latency inside the
/// configured budget (for example 100 ms = 10 Hz) by lowering the sampling
/// frequency and, when still too slow, the image resolution.
#[derive(Clone, Debug)]
pub struct InferenceBudget {
    /// Target frame period (100 ms for 10 Hz).
    pub target_interval: Duration,
    /// Slowest allowed pacing interval after back-off.
    pub max_interval: Duration,
    /// Fastest allowed pacing interval.
    pub min_interval: Duration,
    /// Current target (width, height) used by the sampler.
    pub target: (u32, u32),
    /// Highest target to restore once inference is fast again.
    pub start_target: (u32, u32),
    pub min_target: (u32, u32),
    /// Exponential moving average of loop latency (inference + encode).
    pub mean_latency: Duration,
    pub adjustments: u32,
}

impl InferenceBudget {
    pub fn new(target_interval: Duration, target: (u32, u32), min_target: (u32, u32)) -> Self {
        Self {
            target_interval,
            max_interval: target_interval * 4,
            min_interval: target_interval / 4,
            target,
            start_target: target,
            min_target,
            mean_latency: target_interval / 2,
            adjustments: 0,
        }
    }

    /// Feed one measured inference (or loop) latency and decide whether the
    /// pacing interval / resolution should change. Hysteresis avoids
    /// oscillation: back off when EMA exceeds 85% of budget, speed up only
    /// below 55%.
    pub fn observe_latency(&mut self, latency: Duration) -> Option<BudgetChange> {
        // EMA with 1/4 weight.
        let mean = (self.mean_latency * 3 + latency) / 4;
        self.mean_latency = mean;
        let budget = self.target_interval;
        let high = budget.mul_f64(0.85);
        let low = budget.mul_f64(0.55);
        if mean > high {
            if self.target > self.min_target {
                self.target = (
                    (self.target.0 * 3 / 4).max(self.min_target.0),
                    (self.target.1 * 3 / 4).max(self.min_target.1),
                );
                self.adjustments += 1;
                return Some(BudgetChange::Resolution(self.target));
            }
            return None;
        }
        if mean < low && self.target < self.start_target {
            let next = (
                (self.target.0 * 4 / 3).min(self.start_target.0),
                (self.target.1 * 4 / 3).min(self.start_target.1),
            );
            if next != self.target {
                self.target = next;
                self.adjustments += 1;
                return Some(BudgetChange::Resolution(self.target));
            }
        }
        None
    }

    /// Choose the pacing interval for the next loop iteration so that
    /// `interval >= latency` while never exceeding `max_interval`.
    pub fn next_interval(&self) -> Duration {
        self.target_interval
            .max(self.mean_latency)
            .clamp(self.min_interval, self.max_interval)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetChange {
    Resolution((u32, u32)),
}

/// Runs observations through a `ModelAdapter` with single-flight inference.
pub struct ModelLoop<A: ModelAdapter> {
    sampler: ObservationSampler,
    adapter: A,
    budget: InferenceBudget,
    instruction: String,
}

impl<A: ModelAdapter> ModelLoop<A> {
    pub fn new(
        sampler: ObservationSampler,
        adapter: A,
        budget: InferenceBudget,
        instruction: impl Into<String>,
    ) -> Self {
        Self {
            sampler,
            adapter,
            budget,
            instruction: instruction.into(),
        }
    }

    pub fn budget(&self) -> &InferenceBudget {
        &self.budget
    }

    pub fn budget_mut(&mut self) -> &mut InferenceBudget {
        &mut self.budget
    }

    /// Run until cancelled; returns the number of proposals produced. This is
    /// the inference-side loop: sample newest frame -> one model call ->
    /// proposal. There is no concurrent request, so a slow model never builds
    /// a backlog beyond the single latest frame.
    pub async fn run(
        &mut self,
        cancellation: &CancellationToken,
        mut on_proposal: impl FnMut(ModelProposal),
    ) -> u64 {
        let mut proposals = 0u64;
        let mut last_interval: Option<Duration> = None;
        while !cancellation.is_cancelled() {
            let interval = self.budget.next_interval();
            if last_interval != Some(interval) {
                self.sampler.set_pacing(Some(interval), None);
                last_interval = Some(interval);
            }
            let Some(observation) = self.sampler.next_sample(cancellation).await else {
                break;
            };
            let started = Instant::now();
            let result = tokio::select! {
                _ = cancellation.cancelled() => break,
                result = self.adapter.propose(&observation, &self.instruction) => result,
            };
            let inference = started.elapsed();
            if let Some(BudgetChange::Resolution(target)) = self.budget.observe_latency(inference) {
                self.sampler.set_pacing(None, Some(target));
            }
            if let Ok((action, text)) = result {
                proposals += 1;
                on_proposal(ModelProposal {
                    observation_id: observation.observation_id,
                    action,
                    inference,
                    model_text: text,
                });
            }
        }
        proposals
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_action_extracts_first_balanced_object() {
        assert_eq!(
            parse_action("好的 {\"action\":\"click\",\"x\":120,\"y\":45} 继续").unwrap(),
            ProposedAction::Click { x: 120, y: 45 }
        );
        assert_eq!(
            parse_action("{\"action\":\"noop\"}").unwrap(),
            ProposedAction::Noop
        );
        assert_eq!(
            parse_action("{\"action\":\"type\",\"text\":\"hello {world}\"}").unwrap(),
            ProposedAction::TypeText {
                text: "hello {world}".into()
            }
        );
        assert!(parse_action("no braces here").is_err());
        assert!(parse_action("{\"action\":\"teleport\"}").is_err());
    }

    #[test]
    fn parse_compact_action_maps_percent_coordinates_to_pixels() {
        assert_eq!(
            parse_compact_action("n", 320, 200).unwrap(),
            ProposedAction::Noop
        );
        assert_eq!(
            parse_compact_action("c 50 25", 320, 200).unwrap(),
            ProposedAction::Click { x: 160, y: 50 }
        );
        assert_eq!(
            parse_compact_action("c 100 100", 320, 200).unwrap(),
            ProposedAction::Click { x: 319, y: 199 }
        );
        assert_eq!(
            parse_compact_action("t hello world", 320, 200).unwrap(),
            ProposedAction::TypeText {
                text: "hello world".into()
            }
        );
        assert!(parse_compact_action("c 101 50", 320, 200).is_err());
        assert!(parse_compact_action("c 5", 320, 200).is_err());
        assert!(parse_compact_action("click", 320, 200).is_err());
    }

    #[test]
    fn compact_norm1000_roundtrips_and_validates_bounds() {
        assert_eq!(
            parse_compact_norm1000_action("n", 320, 200).unwrap(),
            ProposedAction::Noop
        );
        assert_eq!(
            parse_compact_norm1000_action("c 500 250", 320, 200).unwrap(),
            ProposedAction::Click { x: 160, y: 50 }
        );
        assert_eq!(
            parse_compact_norm1000_action("c 1000 1000", 1920, 1080).unwrap(),
            ProposedAction::Click { x: 1919, y: 1079 }
        );
        assert_eq!(
            format_compact_norm1000(&ProposedAction::Click { x: 160, y: 50 }, 320, 200),
            "c 502 251"
        );
        assert_eq!(
            parse_compact_norm1000_action("t hello world", 320, 200).unwrap(),
            ProposedAction::TypeText {
                text: "hello world".into()
            }
        );
        assert!(parse_compact_norm1000_action("c 1001 500", 320, 200).is_err());
        assert!(parse_compact_norm1000_action("c 500", 320, 200).is_err());
    }

    #[test]
    fn budget_backs_off_resolution_and_pacing_inside_bounds() {
        let mut budget = InferenceBudget::new(Duration::from_millis(100), (640, 400), (320, 200));
        assert_eq!(budget.next_interval(), Duration::from_millis(100));
        // Slow inference should shrink resolution twice then stop at min.
        let change = budget.observe_latency(Duration::from_millis(240));
        assert_eq!(change, Some(BudgetChange::Resolution((480, 300))));
        assert_eq!(
            budget.observe_latency(Duration::from_millis(240)),
            Some(BudgetChange::Resolution((360, 225)))
        );
        assert_eq!(
            budget.observe_latency(Duration::from_millis(240)),
            Some(BudgetChange::Resolution((320, 200)))
        );
        assert_eq!(budget.observe_latency(Duration::from_millis(240)), None);
        assert!(budget.next_interval() <= Duration::from_millis(400));
        assert!(budget.next_interval() >= Duration::from_millis(100));
    }

    #[tokio::test]
    async fn sse_early_exit_drain_timeout_controls_keep_alive_reuse() {
        use tokio::net::TcpListener;

        async fn serve_once(body: &'static [u8], delay_tail: bool) -> std::net::SocketAddr {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req = [0u8; 256];
                let _ = sock.read(&mut req).await;
                let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                sock.write_all(head).await.unwrap();
                let first = b"data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"action\\\":\\\"noop\\\"}\"}}]}\n\n";
                let first_chunk = format!("{:x}\r\n", first.len());
                sock.write_all(first_chunk.as_bytes()).await.unwrap();
                sock.write_all(first).await.unwrap();
                sock.write_all(b"\r\n").await.unwrap();
                if delay_tail {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                let tail_chunk = format!("{:x}\r\n", body.len());
                let _ = sock.write_all(tail_chunk.as_bytes()).await;
                let _ = sock.write_all(body).await;
                let _ = sock.write_all(b"\r\n0\r\n\r\n").await;
            });
            addr
        }

        // Default None: immediate abort, connection not reused.
        let addr = serve_once(b"data: [DONE]\n\n", false).await;
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let (reply, reusable) = read_reply(&mut sock, ActionFormat::Json, None)
            .await
            .unwrap();
        assert!(!reusable);
        assert!(matches!(
            reply,
            AdapterReply::Early {
                action: ProposedAction::Noop,
                ..
            }
        ));

        // Some(limit) with fast tail: drains cleanly, connection reusable.
        let addr = serve_once(b"data: [DONE]\n\n", false).await;
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let (reply, reusable) = read_reply(
            &mut sock,
            ActionFormat::Json,
            Some(Duration::from_millis(200)),
        )
        .await
        .unwrap();
        assert!(reusable);
        assert!(matches!(
            reply,
            AdapterReply::Early {
                action: ProposedAction::Noop,
                ..
            }
        ));

        // Some(limit) with stalled tail: hits timeout, closes connection.
        let addr = serve_once(b"data: [DONE]\n\n", true).await;
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let (reply, reusable) = read_reply(
            &mut sock,
            ActionFormat::Json,
            Some(Duration::from_millis(30)),
        )
        .await
        .unwrap();
        assert!(!reusable);
        assert!(matches!(
            reply,
            AdapterReply::Early {
                action: ProposedAction::Noop,
                ..
            }
        ));
    }

    #[test]
    fn parse_action_and_proposed_action_handle_out_of_order_keys_escapes_and_duplicates() {
        // Out-of-order keys (tag last).
        assert_eq!(
            parse_action(r#"prefix {"y":45,"x":120,"action":"click"} suffix"#).unwrap(),
            ProposedAction::Click { x: 120, y: 45 }
        );
        // Escaped text string.
        assert_eq!(
            parse_action(r#"{"text":"line1\n\"ok\" \u0042","action":"type"}"#).unwrap(),
            ProposedAction::TypeText {
                text: "line1\n\"ok\" B".into()
            }
        );
        // Duplicate field rejected.
        assert!(parse_action(r#"{"action":"click","x":1,"x":2,"y":3}"#).is_err());

        // ProposedAction strict deny_unknown_fields + out-of-order keys.
        let click: ProposedAction =
            serde_json::from_str(r#"{"y":7,"kind":"click","x":5}"#).unwrap();
        assert_eq!(click, ProposedAction::Click { x: 5, y: 7 });
        assert!(
            serde_json::from_str::<ProposedAction>(r#"{"kind":"noop","extra":1}"#).is_err()
        );
        assert!(
            serde_json::from_str::<ProposedAction>(r#"{"kind":"click","x":1,"y":2,"text":"a"}"#)
                .is_err()
        );
    }

    #[tokio::test]
    async fn openai_adapter_passthrough_preencoded_b64_and_handles_split_chunks_and_stale_retry() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let server = tokio::spawn(async move {
            // Connection 1: serve request 1 with split HTTP headers + split chunked SSE,
            // then close the socket so request 2 exercises stale keep-alive retry.
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let n = sock.read(&mut req_buf).await.unwrap();
            let req_str = std::str::from_utf8(&req_buf[..n]).unwrap();
            assert!(req_str.contains("data:image/jpeg;base64,PRE_IMG_B64"));
            assert!(req_str.contains("PRE_WAV_B64"));
            assert!(req_str.contains("\"say \\\"hi\\\"\""));

            let sse1 = "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"y\\\":90,\\\"x\\\":120,\"}}]}\n\n";
            let sse2 = "data: {\"choices\":[{\"delta\":{\"content\":\"\\\"action\\\":\\\"click\\\"}\"}}]}\n\n";
            let sse3 = "data: [DONE]\n\n";
            let full_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                sse1.len(),
                sse1,
                sse2.len(),
                sse2,
                sse3.len(),
                sse3,
            );
            // Drip-feed 5 bytes at a time to stress split header / chunk boundaries.
            for piece in full_resp.as_bytes().chunks(5) {
                sock.write_all(piece).await.unwrap();
            }
            // Drop socket abruptly so client's cached keep-alive connection is stale.
            drop(sock);

            // Connection 2: fresh reconnect retry serves plain JSON keep-alive.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let n2 = sock2.read(&mut req_buf).await.unwrap();
            assert!(n2 > 0);
            let body = r#"{"choices":[{"message":{"content":"{\"action\":\"noop\"}"}}]}"#;
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                body.len(),
                body
            );
            sock2.write_all(resp2.as_bytes()).await.unwrap();
        });

        let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
            address: addr,
            model: "test-model".into(),
            stream: true,
            format: ActionFormat::Json,
            sse_early_exit_drain_timeout: Some(Duration::from_millis(200)),
            timeout: Duration::from_secs(2),
            ..Default::default()
        });
        let obs = Observation {
            observation_id: 1,
            jpeg: Vec::new(), // empty raw bytes proves pre-encoded image_base64 passthrough
            width: 320,
            height: 200,
            source_width: 320,
            source_height: 200,
            captured_at: Instant::now(),
            audio_wav: None,
            diff: None,
            image_base64: Some("PRE_IMG_B64".into()),
            audio_base64: Some("PRE_WAV_B64".into()),
            audio_source: Some("mic".into()),
        };

        let (act1, _) = adapter.propose(&obs, "say \"hi\"").await.unwrap();
        assert_eq!(act1, ProposedAction::Click { x: 120, y: 90 });

        let (act2, _) = adapter.propose(&obs, "next").await.unwrap();
        assert_eq!(act2, ProposedAction::Noop);
        server.await.unwrap();
    }
}
