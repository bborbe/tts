//! The operations of the server, as JSON in and out. REST and MCP are two ways to call them.

use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::config::Config;
use crate::jump::{JumpClient, JumpError};
use crate::message::Message;
use crate::queue::{Affected, NewMessage, Queue, Stopping, Target, UnknownMessage};
use crate::sessions::Panes;
use crate::text;

pub struct Api {
    pub config: Arc<Config>,
    pub queue: Arc<Queue>,
    pub panes: Panes,
    pub jump: Box<dyn JumpClient>,
}

/// An error answer: HTTP status and body.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub body: Value,
}

pub type ApiResult = Result<Value, ApiError>;

impl ApiError {
    pub fn new(status: u16, detail: impl Into<Value>) -> Self {
        let detail: Value = detail.into();
        Self {
            status,
            body: json!({ "detail": detail }),
        }
    }
}

impl From<UnknownMessage> for ApiError {
    fn from(UnknownMessage(id): UnknownMessage) -> Self {
        Self::new(404, format!("Unknown message ID: {id}"))
    }
}

impl From<Stopping> for ApiError {
    fn from(_: Stopping) -> Self {
        Self::new(503, "The server is stopping")
    }
}

/// Parses a request body. An empty one counts as `{}` where the body may be missing.
pub fn parse_body(bytes: &[u8], may_be_missing: bool) -> ApiResult {
    if bytes.trim_ascii().is_empty() {
        return if may_be_missing {
            Ok(json!({}))
        } else {
            Err(invalid(vec![problem("missing", &[], "Field required")]))
        };
    }
    serde_json::from_slice(bytes).map_err(|error| {
        let message = format!("JSON decode error: {error}");
        invalid(vec![problem("json_invalid", &[], &message)])
    })
}

fn invalid(problems: Vec<Value>) -> ApiError {
    ApiError::new(422, problems)
}

fn problem(kind: &str, field: &[&str], message: &str) -> Value {
    let location: Vec<&str> = ["body"].iter().chain(field).copied().collect();
    json!({ "type": kind, "loc": location, "msg": message })
}

/// Reads the fields of a request and collects everything that is wrong with them.
struct Fields<'a> {
    map: &'a Map<String, Value>,
    problems: Vec<Value>,
}

impl<'a> Fields<'a> {
    fn new(body: &'a Value) -> Result<Self, ApiError> {
        let map = body.as_object().ok_or_else(|| {
            invalid(vec![problem(
                "object_type",
                &[],
                "Input should be a valid object",
            )])
        })?;
        Ok(Self {
            map,
            problems: Vec::new(),
        })
    }

    fn text(&mut self, name: &str) -> Option<String> {
        match self.map.get(name) {
            None | Some(Value::Null) => None,
            Some(value) => self.string(name, value),
        }
    }

    fn required_text(&mut self, name: &str) -> String {
        let text = match self.map.get(name) {
            None => {
                self.report("missing", name, "Field required");
                None
            }
            Some(value) => self.string(name, value),
        };
        text.unwrap_or_default()
    }

    fn string(&mut self, name: &str, value: &Value) -> Option<String> {
        if !value.is_string() {
            self.report("string_type", name, "Input should be a valid string");
        }
        value.as_str().map(str::to_owned)
    }

    fn flag(&mut self, name: &str) -> bool {
        match self.map.get(name) {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                self.report("bool_type", name, "Input should be a valid boolean");
                false
            }
        }
    }

    fn report(&mut self, kind: &str, name: &str, message: &str) {
        self.problems.push(problem(kind, &[name], message));
    }

    fn check(self) -> Result<(), ApiError> {
        if self.problems.is_empty() {
            Ok(())
        } else {
            Err(invalid(self.problems))
        }
    }
}

/// Reports missing or mistyped texts, for callers that require more than the operation itself.
pub fn require_texts(body: &Value, names: &[&str]) -> Result<(), ApiError> {
    let mut fields = Fields::new(body)?;
    for name in names {
        fields.required_text(name);
    }
    fields.check()
}

impl Api {
    pub fn say(&self, body: &Value) -> ApiResult {
        let mut fields = Fields::new(body)?;
        let text = fields.required_text("text");
        let voice = fields.text("voice");
        let instruct = fields.text("instruct");
        let engine = fields.text("engine");
        let sender = fields.text("sender");
        let session_id = fields.text("session_id");
        let replay = fields.flag("replay");
        fields.check()?;

        let spoken = text::prepare(&text, self.config.simplify_punctuation);
        if text::is_empty(&spoken) {
            return Err(ApiError::new(422, "Text is empty after cleaning"));
        }
        let settings = &self.config.engine;
        if let Some(unknown) = engine.filter(|e| *e != settings.name) {
            let detail = format!(
                "Unknown engine '{unknown}'. Configured engines: {}",
                settings.name
            );
            return Err(ApiError::new(400, detail));
        }
        if let Some(reason) = self.queue.engine().error {
            return Err(ApiError::new(400, reason));
        }
        let voice = self.choose_voice(voice)?;

        let (id, position) = self.queue.accept(NewMessage {
            text,
            spoken,
            engine: settings.name.clone(),
            voice,
            instruct: instruct.filter(|i| !i.trim().is_empty()),
            sender,
            session_id,
            replay,
        })?;
        log::info!("{id} accepted, {position} ahead");
        Ok(json!({ "message_id": id, "status": "queued", "queue_position": position }))
    }

    fn choose_voice(&self, requested: Option<String>) -> Result<String, ApiError> {
        let engine = &self.config.engine;
        let mut voice =
            requested.map_or_else(|| engine.default_voice.clone(), |v| v.to_lowercase());
        if let Some(first) = engine.allowed_voices.first() {
            if !engine.allowed_voices.contains(&voice) {
                let refused = shorten(&voice);
                log::error!("voice '{refused}' is not allowed, using '{first}' instead");
                voice.clone_from(first);
            }
        }
        if !engine.info.voices.contains(&voice) {
            let detail = format!(
                "Unknown voice '{voice}' for engine '{}'. Available voices: {}",
                engine.name,
                engine.info.voices.join(", ")
            );
            return Err(ApiError::new(400, detail));
        }
        Ok(voice)
    }

    pub fn cancel(&self, body: &Value) -> ApiResult {
        let mut fields = Fields::new(body)?;
        let id = fields.text("message_id");
        let all = fields.flag("all");
        fields.check()?;
        let target = match id {
            Some(id) => Target::Message(id),
            None if all => Target::All,
            None => Target::Current,
        };
        Ok(affected("cancelled", self.queue.cancel(&target)?))
    }

    pub fn pause(&self, body: &Value) -> ApiResult {
        let id = message_id(body)?;
        Ok(affected("paused", self.queue.pause(id.as_deref())?))
    }

    pub fn resume(&self, body: &Value) -> ApiResult {
        let id = message_id(body)?;
        Ok(affected("paused", self.queue.resume(id.as_deref())?))
    }

    pub fn status(&self, id: &str) -> ApiResult {
        Ok(self.queue.message(id)?.to_json(None))
    }

    pub fn voices(&self) -> Value {
        let engine = &self.config.engine;
        let state = self.queue.engine();
        json!({
            "voices": engine.info.voices,
            "default_voice": engine.default_voice,
            "default_engine": engine.name,
            "engines": [{
                "engine": engine.name,
                "voices": engine.info.voices,
                "default_voice": engine.default_voice,
                "language": engine.language,
                "supports_instruct": true,
                "loaded": state.loaded,
                "available": state.error.is_none(),
                "error": state.error,
            }],
        })
    }

    /// Blocks while it looks for panes.
    pub fn state(&self) -> Value {
        let snapshot = self.queue.snapshot();
        let sessions: Vec<&str> = snapshot
            .current
            .iter()
            .chain(&snapshot.pending)
            .chain(&snapshot.recent)
            .filter_map(|m| m.session_id.as_deref())
            .collect();
        let panes = self.panes.find_all(&sessions);
        let row = |message: &Message| {
            let pane = message.session_id.as_ref().and_then(|s| panes.get(s));
            message.to_json(pane.copied())
        };
        json!({
            "current": snapshot.current.as_ref().map(row),
            "pending": snapshot.pending.iter().map(row).collect::<Vec<_>>(),
            "recent": snapshot.recent.iter().map(row).collect::<Vec<_>>(),
            "queued": snapshot.queued,
            "paused": snapshot.hold,
        })
    }

    /// Blocks while it looks for the pane and talks to the jump server.
    pub fn jump(&self, id: &str) -> ApiResult {
        let message = self.queue.message(id)?;
        let Some(session) = message.session_id else {
            return Err(ApiError::new(409, "The message belongs to no session"));
        };
        let Some(pane) = self.panes.find(&session) else {
            return Err(ApiError::new(409, "No pane found for the session"));
        };
        match self.jump.activate(pane) {
            Ok(()) => Ok(json!({ "message_id": id, "pane": pane.to_string() })),
            Err(JumpError::NoToken) => Err(ApiError::new(503, "The jump token is missing")),
            Err(JumpError::Failed(reason)) => {
                log::warn!("jump server failed: {reason}");
                Err(ApiError::new(502, format!("Jump server failed: {reason}")))
            }
        }
    }
}

/// For the log: a value from a request, on one line and of limited length.
pub fn shorten(value: &str) -> String {
    const LIMIT: usize = 60;
    let mut short: String = value.chars().take(LIMIT).collect();
    if short.len() < value.len() {
        short.push('…');
    }
    short.escape_debug().to_string()
}

fn message_id(body: &Value) -> Result<Option<String>, ApiError> {
    let mut fields = Fields::new(body)?;
    let id = fields.text("message_id");
    fields.check()?;
    Ok(id)
}

fn affected(key: &str, result: Affected) -> Value {
    json!({ key: result.ids, "queued": result.queued })
}
