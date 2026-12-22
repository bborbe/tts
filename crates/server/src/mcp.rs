//! MCP over streamable HTTP, without sessions and without server-sent events: every request gets one
//! JSON answer, so a client does not notice a restart of the server.

use axum::http::{header, HeaderMap};
use serde_json::{json, Value};

use crate::api::{require_texts, Api, ApiError, ApiResult};

/// Protocol versions this server can speak, newest first.
const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const SESSION_HEADER: &str = "X-Claude-Code-Session-Id";

const PARSE_ERROR: i32 = -32700;
const INVALID_REQUEST: i32 = -32600;
const METHOD_NOT_FOUND: i32 = -32601;
const INVALID_PARAMS: i32 = -32602;

pub enum Reply {
    /// For notifications.
    Nothing,
    Json {
        status: u16,
        body: Value,
    },
}

/// Protects against web pages that reach the server through DNS rebinding.
pub fn check_host(headers: &HeaderMap) -> Result<(), ApiError> {
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
    if !host.is_some_and(is_local) {
        return Err(ApiError::new(421, "Invalid Host header"));
    }
    Ok(())
}

/// Keeps foreign web pages from controlling the server. Only browsers send this header.
pub fn check_origin(headers: &HeaderMap) -> Result<(), ApiError> {
    if let Some(origin) = headers.get(header::ORIGIN) {
        let parts = origin.to_str().ok().and_then(|o| o.split_once("://"));
        if !parts.is_some_and(|(_, host)| is_local(host)) {
            return Err(ApiError::new(403, "Invalid Origin header"));
        }
    }
    Ok(())
}

/// `host` or `host:port` of this machine.
fn is_local(authority: &str) -> bool {
    let authority = authority.to_ascii_lowercase();
    ["127.0.0.1", "localhost", "[::1]"].iter().any(|host| {
        authority.strip_prefix(host).is_some_and(|rest| {
            let port = rest.strip_prefix(':').map(str::parse::<u16>);
            rest.is_empty() || matches!(port, Some(Ok(_)))
        })
    })
}

/// Answers one JSON-RPC message.
pub fn handle(api: &Api, headers: &HeaderMap, body: &[u8]) -> Reply {
    let Ok(message) = serde_json::from_slice::<Value>(body) else {
        return failure(400, &Value::Null, PARSE_ERROR, "Parse error");
    };
    let method = message.get("method").and_then(Value::as_str);
    let id = message.get("id").filter(|id| !id.is_null());
    let is_answer = message.get("result").or(message.get("error")).is_some();
    let (method, id) = match (method, id) {
        (Some(method), Some(id)) => (method, id),
        (Some(_), None) => return Reply::Nothing,
        (None, _) if is_answer => return Reply::Nothing,
        (None, _) => return failure(400, &Value::Null, INVALID_REQUEST, "Invalid Request"),
    };
    let params = message.get("params").unwrap_or(&Value::Null);
    match method {
        "initialize" => success(id, &initialize(params)),
        "ping" => success(id, &json!({})),
        "tools/list" => success(id, &json!({ "tools": tools() })),
        "tools/call" => match params.get("name").and_then(Value::as_str) {
            Some(name) => success(id, &call(api, headers, name, params.get("arguments"))),
            None => failure(200, id, INVALID_PARAMS, "Invalid params: 'name' is missing"),
        },
        _ => failure(200, id, METHOD_NOT_FOUND, "Method not found"),
    }
}

fn success(id: &Value, result: &Value) -> Reply {
    Reply::Json {
        status: 200,
        body: json!({ "jsonrpc": "2.0", "id": id, "result": result }),
    }
}

fn failure(status: u16, id: &Value, code: i32, message: &str) -> Reply {
    let error = json!({ "code": code, "message": message });
    Reply::Json {
        status,
        body: json!({ "jsonrpc": "2.0", "id": id, "error": error }),
    }
}

fn initialize(params: &Value) -> Value {
    let requested = params.get("protocolVersion").and_then(Value::as_str);
    let version = VERSIONS
        .into_iter()
        .find(|v| Some(*v) == requested)
        .unwrap_or(VERSIONS[0]);
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": {} },
        "serverInfo": { "name": "tts", "version": env!("CARGO_PKG_VERSION") },
    })
}

fn call(api: &Api, headers: &HeaderMap, name: &str, arguments: Option<&Value>) -> Value {
    let empty = json!({});
    let arguments = arguments.filter(|a| !a.is_null()).unwrap_or(&empty);
    let result = match name {
        "say" => say(api, headers, arguments),
        "pause" => api.pause(arguments),
        "resume" => api.resume(arguments),
        "cancel" => api.cancel(arguments),
        "get_voices" => Ok(api.voices()),
        "get_status" => require_texts(arguments, &["message_id"]).and_then(|()| {
            let id = arguments.get("message_id").and_then(Value::as_str);
            api.status(id.unwrap_or_default())
        }),
        _ => return tool_result(&format!("Unknown tool: {name}"), true),
    };
    match result {
        Ok(answer) => tool_result(&format!("{answer:#}"), false),
        Err(error) => {
            let report = json!({
                "error": "http_error",
                "status_code": error.status,
                "response": error.body,
            });
            tool_result(&report.to_string(), true)
        }
    }
}

fn tool_result(text: &str, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
}

fn say(api: &Api, headers: &HeaderMap, arguments: &Value) -> ApiResult {
    require_texts(arguments, &["voice", "text"])?;
    let mut body = json!({});
    for name in ["text", "voice", "instruct", "engine", "sender"] {
        if let Some(value) = arguments.get(name) {
            body[name] = value.clone();
        }
    }
    let session = headers
        .get(SESSION_HEADER)
        .and_then(|s| s.to_str().ok())
        .filter(|s| !s.is_empty());
    match session.map(|s| (s, api.panes.session_name(s))) {
        Some((session, Some(name))) => {
            body["sender"] = name.into();
            body["session_id"] = session.into();
        }
        Some((session, None)) => {
            log::warn!("no name found for session {session}, using the sender argument");
        }
        None => log::warn!("no {SESSION_HEADER} header, using the sender argument"),
    }
    api.say(&body)
}

fn tools() -> Value {
    let text = |description: &str| json!({ "type": "string", "description": description });
    let message_id = text(
        "Id of the message, as returned by `say`. Leave it out to address the message that is \
         being spoken right now.",
    );
    json!([
        {
            "name": "say",
            "description": "Speak a text aloud to the user through the computer's speakers. Use \
                it when the user wants to be told something by voice. Returns at once with a \
                message_id; the text is spoken after all messages that are already waiting. Keep \
                the text short and in plain sentences, without markup, code or URLs.",
            "inputSchema": schema(&json!({
                "text": text("What to say, as plain text."),
                "voice": text("Name of the voice. Call `get_voices` for the available names."),
                "instruct": text("How to say it, in a few words, for example 'Calm and friendly.'"),
                "engine": text("Speech engine. Leave it out to use the default one."),
                "sender": text("Who is speaking, shown to the user next to the message. Only \
                    used if the server cannot find out by itself."),
            }), &["voice", "text"]),
        },
        {
            "name": "pause",
            "description": "Pause speech when the user asks for silence for a while. Without a \
                message_id, it also holds back all messages that follow until `resume` is called.",
            "inputSchema": schema(&json!({ "message_id": message_id }), &[]),
        },
        {
            "name": "resume",
            "description": "Continue paused speech exactly where it stopped. Without a \
                message_id, messages held back by `pause` are spoken, too.",
            "inputSchema": schema(&json!({ "message_id": message_id }), &[]),
        },
        {
            "name": "cancel",
            "description": "Stop speech for good. Use it when a message is out of date or the \
                user does not want to hear it. The next waiting message starts afterwards.",
            "inputSchema": schema(&json!({
                "message_id": message_id,
                "all": {
                    "type": "boolean",
                    "description": "True stops the current message and drops all waiting ones.",
                },
            }), &[]),
        },
        {
            "name": "get_voices",
            "description": "List the available voices and the default voice. Use it before `say` \
                when you do not know a valid voice name.",
            "inputSchema": schema(&json!({}), &[]),
        },
        {
            "name": "get_status",
            "description": "Look up what became of a message: queued, loading, playing, paused, \
                completed, cancelled or error. Use it to find out whether the user has heard it.",
            "inputSchema": schema(&json!({
                "message_id": text("Id of the message, as returned by `say`."),
            }), &["message_id"]),
        },
    ])
}

fn schema(properties: &Value, required: &[&str]) -> Value {
    json!({ "type": "object", "properties": properties, "required": required })
}
