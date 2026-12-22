//! Section 10.

use log::Level;
use serde_json::{json, Value};

use crate::support::{log_lines, request, Response, Setup, TestServer};

fn send(server: &TestServer, headers: &[(&str, &str)], message: &Value) -> Response {
    let mut all = vec![("Accept", "application/json, text/event-stream")];
    all.extend(headers);
    request(server.address, "POST", "/mcp", &all, &message.to_string())
}

fn rpc(server: &TestServer, method: &str, params: &Value) -> Value {
    let message = json!({ "jsonrpc": "2.0", "id": 5, "method": method, "params": params });
    let response = send(server, &[], &message);
    assert_eq!(response.status, 200, "{}", response.body);
    let answer = response.json();
    assert_eq!(
        (&answer["jsonrpc"], &answer["id"]),
        (&json!("2.0"), &json!(5))
    );
    answer
}

/// Calls a tool and returns whether it failed, and the text of its result.
fn call_from(
    server: &TestServer,
    headers: &[(&str, &str)],
    tool: &str,
    arguments: &Value,
) -> (bool, String) {
    let params = json!({ "name": tool, "arguments": arguments });
    let message = json!({ "jsonrpc": "2.0", "id": "x", "method": "tools/call", "params": params });
    let answer = send(server, headers, &message).json();
    let result = &answer["result"];
    let content = result["content"].as_array().unwrap();
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    let text = content[0]["text"].as_str().unwrap().to_owned();
    (result["isError"].as_bool().unwrap(), text)
}

fn call(server: &TestServer, tool: &str, arguments: &Value) -> (bool, String) {
    call_from(server, &[], tool, arguments)
}

fn parse(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn a_client_can_connect() {
    let server = Setup::new().start();
    let params = json!({
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": { "name": "claude-code", "version": "1" },
    });
    let result = rpc(&server, "initialize", &params)["result"].clone();
    assert_eq!(result["protocolVersion"], "2025-06-18");
    assert_eq!(result["serverInfo"]["name"], "tts");
    assert!(result["capabilities"]["tools"].is_object());

    let note = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
    let response = send(&server, &[], &note);
    assert_eq!((response.status, response.body.as_str()), (202, ""));
    assert_eq!(rpc(&server, "ping", &json!({}))["result"], json!({}));
    let error = &rpc(&server, "resources/list", &json!({}))["error"];
    assert_eq!(error["code"], -32601);

    let newer = json!({ "protocolVersion": "2099-01-01" });
    let result = &rpc(&server, "initialize", &newer)["result"];
    assert_eq!(result["protocolVersion"], "2025-11-25");
}

#[test]
fn any_session_id_works_and_none_is_given_out() {
    let server = Setup::new().start();
    let ping = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" });
    let old = "a-session-id-from-before-the-restart";
    for headers in [vec![], vec![("Mcp-Session-Id", old)]] {
        let response = send(&server, &headers, &ping);
        assert_eq!(response.status, 200);
        assert!(!response.head.to_lowercase().contains("mcp-session-id"));
    }
    let server = server.restart();
    let response = send(&server, &[("Mcp-Session-Id", old)], &ping);
    assert_eq!(response.status, 200);
}

#[test]
fn only_post_is_allowed() {
    let server = Setup::new().start();
    for method in ["GET", "DELETE"] {
        let response = request(server.address, method, "/mcp", &[], "");
        assert_eq!(response.status, 405);
        assert!(response.has_header("allow: POST"));
    }
}

#[test]
fn malformed_messages_are_protocol_errors() {
    let server = Setup::new().start();
    for (body, code) in [("{", -32700), ("[]", -32600), (r#"{"id": 1}"#, -32600)] {
        let response = request(server.address, "POST", "/mcp", &[], body);
        assert_eq!(response.status, 400);
        assert_eq!(response.json()["error"]["code"], code);
    }
    let error = &rpc(&server, "tools/call", &json!({}))["error"];
    assert_eq!(error["code"], -32602);
}

#[test]
fn foreign_hosts_and_origins_are_refused() {
    let server = Setup::new().start();
    let ping = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" });
    let status = |headers: &[(&str, &str)]| send(&server, headers, &ping).status;
    for host in ["127.0.0.1", "localhost:12001", "[::1]:80", "LOCALHOST"] {
        assert_eq!(status(&[("Host", host)]), 200, "{host}");
    }
    for host in [
        "evil.example",
        "localhost.evil.example",
        "127.0.0.1.nip.io:80",
        "",
    ] {
        let response = send(&server, &[("Host", host)], &ping);
        assert_eq!(response.status, 421, "{host}");
        assert_eq!(response.detail(), "Invalid Host header");
    }
    for origin in [
        "http://localhost:3000",
        "http://127.0.0.1",
        "https://[::1]:1",
    ] {
        assert_eq!(status(&[("Origin", origin)]), 200, "{origin}");
    }
    for origin in [
        "https://evil.example",
        "null",
        "http://localhost.evil.example",
    ] {
        assert_eq!(status(&[("Origin", origin)]), 403, "{origin}");
    }
    let foreign = [("Host", "evil.example")];
    let response = request(server.address, "GET", "/mcp", &foreign, "");
    assert_eq!(response.status, 421, "before the method is looked at");
    let response = request(server.address, "GET", "/health", &foreign, "");
    assert_eq!(response.status, 200, "only /mcp is protected");
}

#[test]
fn describes_every_tool_and_argument() {
    let server = Setup::new().start();
    let tools = rpc(&server, "tools/list", &json!({}))["result"]["tools"].clone();
    let mut found = Vec::new();
    for tool in tools.as_array().unwrap() {
        assert!(tool["description"].as_str().unwrap().len() > 20);
        let schema = &tool["inputSchema"];
        assert_eq!(schema["type"], "object");
        let properties = schema["properties"].as_object().unwrap();
        for argument in properties.values() {
            assert!(argument["description"].as_str().unwrap().len() > 10);
        }
        let mut arguments: Vec<&str> = properties.keys().map(String::as_str).collect();
        arguments.sort_unstable();
        let name = tool["name"].as_str().unwrap();
        found.push(json!([name, arguments, schema["required"]]));
    }
    assert_eq!(
        found,
        [
            json!([
                "say",
                ["engine", "instruct", "sender", "text", "voice"],
                ["voice", "text"]
            ]),
            json!(["pause", ["message_id"], []]),
            json!(["resume", ["message_id"], []]),
            json!(["cancel", ["all", "message_id"], []]),
            json!(["get_voices", [], []]),
            json!(["get_status", ["message_id"], ["message_id"]]),
        ]
    );
}

#[test]
fn tools_do_the_same_as_rest() {
    let server = Setup::new().text("long", 30.0).start();
    let (failed, text) = call(&server, "say", &json!({ "voice": "ryan", "text": "long" }));
    assert!(!failed);
    assert!(text.starts_with("{\n  \""), "indented: {text}");
    let answer = parse(&text);
    let id = answer["message_id"].as_str().unwrap().to_owned();
    assert_eq!(
        (&answer["status"], &answer["queue_position"]),
        (&json!("queued"), &json!(0))
    );
    server.wait_for(&id, "playing");

    let target = json!({ "message_id": id });
    let (_, text) = call(&server, "get_status", &target);
    assert_eq!(parse(&text), server.message(&id));
    for (tool, arguments, answer) in [
        ("pause", &json!({}), json!({ "paused": [id], "queued": 0 })),
        ("resume", &target, json!({ "paused": [id], "queued": 0 })),
        (
            "cancel",
            &json!({ "all": true }),
            json!({ "cancelled": [id], "queued": 0 }),
        ),
        ("get_voices", &json!({}), server.get("/voices").json()),
        (
            "cancel",
            &Value::Null,
            json!({ "cancelled": [], "queued": 0 }),
        ),
    ] {
        let (failed, text) = call(&server, tool, arguments);
        assert_eq!((failed, parse(&text)), (false, answer), "{tool}");
    }
}

#[test]
fn failures_are_results_with_the_http_error() {
    let server = Setup::new().start();
    let (failed, text) = call(&server, "get_status", &json!({ "message_id": "msg_x" }));
    assert!(failed);
    assert_eq!(
        parse(&text),
        json!({
            "error": "http_error", "status_code": 404,
            "response": { "detail": "Unknown message ID: msg_x" },
        })
    );
    for (tool, arguments, status) in [
        ("say", json!({ "voice": "ryan", "text": "..." }), 422),
        ("say", json!({ "text": "no voice" }), 422),
        ("say", json!({ "voice": "nobody", "text": "a" }), 400),
        ("say", json!([]), 422),
        ("cancel", json!({ "all": "yes" }), 422),
        ("pause", json!({ "message_id": "msg_x" }), 404),
        ("get_status", json!({}), 422),
    ] {
        let (failed, text) = call(&server, tool, &arguments);
        assert!(failed, "{tool} {arguments}");
        assert_eq!(parse(&text)["status_code"], status, "{tool} {arguments}");
    }
    let (failed, text) = call(&server, "shout", &json!({}));
    assert_eq!((failed, text.as_str()), (true, "Unknown tool: shout"));
}

#[test]
fn a_known_session_is_the_sender() {
    let server = Setup::new().start();
    server.session("known-1", "Fix build");
    let say = json!({ "voice": "ryan", "text": "a", "sender": "argument", "session_id": "no" });
    let sent = |headers: &[(&str, &str)]| {
        let (failed, text) = call_from(&server, headers, "say", &say);
        assert!(!failed, "{text}");
        let id = parse(&text)["message_id"].as_str().unwrap().to_owned();
        let message = server.message(&id);
        (message["sender"].clone(), message["session_id"].clone())
    };
    let header = "X-Claude-Code-Session-Id";
    assert_eq!(
        sent(&[(header, "known-1")]),
        (json!("Fix build"), json!("known-1"))
    );
    assert_eq!(
        sent(&[(header, "stale-9")]),
        (json!("argument"), json!(null))
    );
    let warnings = log_lines("stale-9");
    assert_eq!((warnings.len(), warnings[0].0), (1, Level::Warn));
    assert_eq!(sent(&[]), (json!("argument"), json!(null)));

    // REST takes the body as it is, whatever the header says.
    let response = request(
        server.address,
        "POST",
        "/say",
        &[(header, "known-1")],
        r#"{"text": "a", "sender": "me", "session_id": "mine"}"#,
    );
    let id = response.json()["message_id"].as_str().unwrap().to_owned();
    let message = server.message(&id);
    assert_eq!(
        (&message["sender"], &message["session_id"]),
        (&json!("me"), &json!("mine"))
    );
}
