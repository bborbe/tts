//! Section 5, apart from sound.

use serde_json::{json, Value};

use crate::support::{eventually, ids, log_lines, request, Setup, TestServer};

const ENGINE: &str = "engines";

fn refused(server: &TestServer, body: &Value) -> (u16, Value) {
    let response = server.post("/say", body);
    (response.status, response.json()["detail"].clone())
}

#[test]
fn serves_the_page() {
    let server = Setup::new().start();
    let page = server.get("/");
    assert_eq!(page.status, 200);
    assert!(page.has_header("content-type: text/html; charset=utf-8"));
    assert_eq!(page.body, tts_server::identity::CURRENT.page());
}

#[test]
fn unknown_paths_and_wrong_methods_are_not_found() {
    let server = Setup::new().start();
    for (method, path) in [
        ("GET", "/nothing"),
        ("GET", "/docs"),
        ("GET", "/say"),
        ("POST", "/state"),
        ("DELETE", "/health"),
        ("PUT", "/status/x"),
        ("GET", "/status/"),
    ] {
        let response = request(server.address, method, path, &[], "");
        assert_eq!(
            (response.status, response.body.as_str()),
            (404, "Not Found")
        );
        assert!(response.has_header("content-type: text/plain; charset=utf-8"));
    }
}

#[test]
fn health_does_not_wait_for_the_model() {
    let setup = Setup::new();
    let engine = setup.engine.clone();
    engine.load_gate.close();
    let server = setup.start_loading();
    let health = server.get("/health");
    assert_eq!(
        (health.status, health.body.as_str()),
        (200, r#"{"status":"ok"}"#)
    );
    let voices = server.get("/voices").json();
    assert_eq!(voices["engines"][0]["loaded"], false);
    assert_eq!(voices["engines"][0]["available"], true);
    assert_eq!(voices["voices"], json!(["aiden", "ryan", "serena"]));
    engine.load_gate.open();
}

#[test]
fn lists_voices() {
    let server = Setup::new().start();
    let voices = json!(["aiden", "ryan", "serena"]);
    assert_eq!(
        server.get("/voices").json(),
        json!({
            "voices": voices, "default_voice": "serena", "default_engine": "qwen3",
            "engines": [{
                "engine": "qwen3", "voices": voices, "default_voice": "serena",
                "language": "english", "supports_instruct": true, "loaded": true,
                "available": true, "error": null,
            }],
        })
    );
}

#[test]
fn say_reports_what_it_accepted() {
    let server = Setup::new().text("first", 30.0).start();
    let response = server.post("/say", &json!({ "text": "first", "unknown": [1] }));
    assert_eq!(response.status, 202);
    let answer = response.json();
    let id = answer["message_id"].as_str().unwrap();
    assert_eq!(
        answer,
        json!({ "message_id": id, "status": "queued", "queue_position": 0 })
    );
    server.wait_for(id, "playing");
    for position in 1..3 {
        let answer = server.post("/say", &json!({ "text": "next" })).json();
        assert_eq!(answer["queue_position"], position);
    }
}

#[test]
fn a_message_shows_all_fields() {
    let server = Setup::new().start();
    let id = server.say_with(&json!({
        "text": "Hi", "voice": "RYAN", "instruct": "Calm.", "engine": "qwen3",
        "sender": "me", "session_id": "s1",
    }));
    server.wait_for(&id, "completed");
    let accepted_at = server.message(&id)["accepted_at"].clone();
    assert_eq!(
        server.message(&id),
        json!({
            "message_id": id, "status": "completed", "text": "Hi", "audio_file": null,
            "error": null, "engine": "qwen3", "sender": "me", "voice": "ryan",
            "session_id": "s1", "accepted_at": accepted_at, "jump_pane": null,
        })
    );
    let spoken = server.engine.spoken.lock()[0].clone();
    assert_eq!(
        (spoken.voice.as_str(), spoken.language.as_str()),
        ("ryan", "english")
    );
    assert_eq!(spoken.instruct.as_deref(), Some("Calm."));
    assert_eq!((spoken.temperature, spoken.seed), (0.9, Some(7)));
    assert_eq!(spoken.chunk_seconds, 0.1);

    let nulls = json!({
        "text": "Hi", "voice": null, "instruct": null, "engine": null, "sender": null,
        "session_id": null,
    });
    let plain = server.message(&server.say_with(&nulls));
    assert_eq!(plain["voice"], "serena");
    assert_eq!(
        (&plain["sender"], &plain["session_id"]),
        (&Value::Null, &Value::Null)
    );
}

#[test]
fn malformed_requests_are_422_with_a_list() {
    let server = Setup::new().start();
    let field = |kind: &str, name: &str| json!({ "type": kind, "loc": ["body", name] });
    for (body, expected) in [
        ("{}", vec![field("missing", "text")]),
        (r#"{"text": null}"#, vec![field("string_type", "text")]),
        (
            r#"{"text": 1, "voice": [], "replay": "yes"}"#,
            vec![
                field("string_type", "text"),
                field("string_type", "voice"),
                field("bool_type", "replay"),
            ],
        ),
        (
            "{",
            vec![json!({ "type": "json_invalid", "loc": ["body"] })],
        ),
        (
            "[]",
            vec![json!({ "type": "object_type", "loc": ["body"] })],
        ),
        ("", vec![json!({ "type": "missing", "loc": ["body"] })]),
    ] {
        let response = server.post_raw("/say", body);
        assert_eq!(response.status, 422, "{body}");
        let mut detail = response.json()["detail"].clone();
        for problem in detail.as_array_mut().unwrap() {
            let message = problem.as_object_mut().unwrap().remove("msg").unwrap();
            assert!(message.is_string());
        }
        assert_eq!(detail, Value::Array(expected), "{body}");
    }
    for path in ["/cancel", "/pause", "/resume"] {
        for body in ["{", "[]", r#"{"message_id": 1}"#] {
            assert_eq!(server.post_raw(path, body).status, 422, "{path} {body}");
        }
    }
    assert_eq!(server.post_raw("/cancel", r#"{"all": 1}"#).status, 422);
}

#[test]
fn say_checks_in_the_documented_order() {
    // Everything is wrong at first; each step repairs what was reported.
    let server = Setup::new().set("idle_unload_seconds", "5").start();
    *server.engine.load_error.lock() = Some("no memory".into());
    server.clock.advance(std::time::Duration::from_secs(6));
    eventually("the model is released", || {
        server.get("/voices").json()["engines"][0]["loaded"] == false
    });
    let trigger = server.say("load it");
    server.wait_for(&trigger, "error");

    let mut body = json!({ "text": " ?! ", "engine": "voxtral", "voice": "nobody" });
    let empty = (422, json!("Text is empty after cleaning"));
    assert_eq!(refused(&server, &body), empty);
    body["text"] = "words".into();
    let unknown = "Unknown engine 'voxtral'. Configured engines: qwen3";
    assert_eq!(refused(&server, &body), (400, json!(unknown)));
    body["engine"] = "qwen3".into();
    let failed = "cannot load the model: no memory";
    assert_eq!(refused(&server, &body), (400, json!(failed)));

    let server = Setup::new().start();
    let (status, detail) = refused(&server, &body);
    assert_eq!(status, 400);
    for part in ["nobody", "qwen3", "aiden, ryan, serena"] {
        assert!(detail.as_str().unwrap().contains(part), "{detail}");
    }
    body["voice"] = "Aiden".into();
    assert_eq!(server.post("/say", &body).status, 202);
}

#[test]
fn voices_that_are_not_allowed_are_replaced() {
    let engine = "{qwen3: {model: m, language: auto, allowed_voices: [Ryan, aiden]}}";
    let server = Setup::new().set(ENGINE, engine).start();
    for (requested, used) in [
        (json!("aiden"), "aiden"),
        (json!("serena"), "ryan"),
        (json!("nobody-xyz\n2026 ERROR forged"), "ryan"),
        (json!("x".repeat(5_000)), "ryan"),
        // The default voice is not in the list either.
        (Value::Null, "ryan"),
    ] {
        let id = server.say_with(&json!({ "text": "a", "voice": requested }));
        assert_eq!(server.message(&id)["voice"], used, "{requested}");
    }
    let logged = log_lines("nobody-xyz");
    assert_eq!(logged.len(), 1);
    assert_eq!(logged[0].0, log::Level::Error);
    assert!(logged[0].1.contains(r"nobody-xyz\n2026"), "{}", logged[0].1);
    let long = log_lines(&"x".repeat(50));
    assert_eq!(long.len(), 1);
    assert!(long[0].1.len() < 200);
}

#[test]
fn unknown_ids_are_404() {
    let server = Setup::new().start();
    let detail = "Unknown message ID: msg_x";
    let response = server.get("/status/msg_x");
    assert_eq!((response.status, response.detail().as_str()), (404, detail));
    for path in ["/cancel", "/pause", "/resume"] {
        let response = server.post(path, &json!({ "message_id": "msg_x" }));
        assert_eq!((response.status, response.detail().as_str()), (404, detail));
    }
    let response = server.post("/jump/msg_x", &json!({}));
    assert_eq!((response.status, response.detail().as_str()), (404, detail));
    assert_eq!(server.state()["paused"], false);
}

#[test]
fn control_requests_work_without_a_body_and_without_a_message() {
    let server = Setup::new().text("done", 0.05).start();
    let done = server.say("done");
    server.wait_for(&done, "completed");
    let target = json!({ "message_id": done });
    for (path, key) in [
        ("/cancel", "cancelled"),
        ("/pause", "paused"),
        ("/resume", "paused"),
    ] {
        let nothing = json!({ key: [], "queued": 0 });
        let response = server.post_raw(path, "");
        assert_eq!((response.status, response.json()), (200, nothing.clone()));
        let response = server.post(path, &target);
        assert_eq!((response.status, response.json()), (200, nothing));
    }
}

#[test]
fn state_lists_current_pending_and_recent() {
    let server = Setup::new().text("a", 0.05).text("long", 30.0).start();
    let finished: Vec<String> = (0..2).map(|_| server.say("a")).collect();
    server.wait_for(&finished[1], "completed");
    let current = server.say("long");
    server.wait_for(&current, "playing");
    let waiting: Vec<String> = (0..30).map(|_| server.say("a")).collect();

    let state = server.state();
    assert_eq!(state["current"]["message_id"], current.as_str());
    assert_eq!(ids(&state["pending"]), waiting[..25]);
    assert_eq!(ids(&state["recent"]), [&*finished[1], &*finished[0]]);
    assert_eq!(state["queued"], 30);
    assert_eq!(state["paused"], false);

    let response = server.post("/cancel", &json!({ "all": true }));
    let mut all = vec![current];
    all.extend(waiting);
    assert_eq!(response.json(), json!({ "cancelled": all, "queued": 0 }));
    let state = server.state();
    let newest: Vec<String> = all.iter().rev().take(25).cloned().collect();
    assert_eq!(ids(&state["recent"]), newest);
    assert_eq!(state["pending"], json!([]));
    assert_eq!(state["queued"], 0);
}

#[test]
fn replays_show_up_only_as_current() {
    let server = Setup::new().text("again", 30.0).start();
    let replay = json!({ "text": "again", "replay": true });
    let first = server.say_with(&replay);
    let second = server.say_with(&replay);
    server.wait_for(&first, "playing");
    let state = server.state();
    assert_eq!(state["current"]["message_id"], first.as_str());
    assert_eq!(state["pending"], json!([]));
    assert_eq!(state["queued"], 1);
    server.post("/cancel", &json!({ "all": true }));
    assert_eq!(server.state()["recent"], json!([]));
    assert_eq!(server.status(&second), "cancelled");
}

#[test]
fn too_large_bodies_are_refused_as_json() {
    let server = Setup::new().start();
    // Just above the limit, so that the server has read everything when it answers.
    let text = "a".repeat(2 * 1024 * 1024);
    let response = server.post("/say", &json!({ "text": text }));
    assert_eq!(response.status, 413);
    assert!(!response.detail().is_empty());
}

#[test]
fn posts_from_foreign_pages_are_refused() {
    let server = Setup::new().start();
    let own = format!("http://{}", server.address);
    let post = |path: &str, headers: &[(&str, &str)]| {
        request(server.address, "POST", path, headers, r#"{"text": "a"}"#)
    };
    for (path, success) in [("/say", 202), ("/pause", 200), ("/cancel", 200)] {
        for origin in [
            "https://evil.example",
            "http://localhost.evil.example",
            "null",
            "",
        ] {
            let response = post(path, &[("Origin", origin)]);
            assert_eq!(response.status, 403, "{path} from '{origin}'");
            assert_eq!(response.detail(), "Invalid Origin header");
        }
        assert_eq!(server.state()["paused"], false, "{path} had an effect");
        for origin in [&*own, "http://localhost:3000", "http://[::1]:80"] {
            let response = post(path, &[("Origin", origin)]);
            assert_eq!(response.status, success, "{path} from {origin}");
        }
        assert_eq!(post(path, &[]).status, success);
        post("/resume", &[]);
    }
    eventually("only the accepted messages are saved", || {
        let history = server.history();
        history["messages"].as_array().is_some_and(|m| m.len() == 4)
    });
    let foreign = [("Origin", "https://evil.example")];
    let response = request(server.address, "GET", "/state", &foreign, "");
    assert_eq!(response.status, 200, "reading is not affected");
}

#[test]
fn a_foreign_host_can_read_nothing() {
    let server = Setup::new().start();
    let id = server.say("private");
    let port = server.address.port();
    for path in ["/", "/state", "/voices", "/version", "/health", "/nothing"]
        .map(String::from)
        .into_iter()
        .chain([format!("/status/{id}")])
    {
        let answer = |host: &str| {
            let host = format!("{host}:{port}");
            request(server.address, "GET", &path, &[("Host", &host)], "")
        };
        let refused = answer("evil.example");
        assert_eq!(refused.status, 421, "{path}");
        assert_eq!(refused.body, r#"{"detail":"Invalid Host header"}"#);
        assert_ne!(answer("localhost").status, 421, "{path}");
    }
}

#[test]
fn on_all_addresses_the_page_works_under_an_ip_address_only() {
    let server = Setup::new().set("host", "0.0.0.0").start();
    let post = |host: &str, origin: &str| {
        let headers = [("Host", host), ("Origin", origin)];
        request(server.address, "POST", "/pause", &headers, "").status
    };
    assert_eq!(post("192.168.1.5:12000", "http://192.168.1.5:12000"), 200);
    assert_eq!(post("192.168.1.5:12000", "http://6.6.6.6:12000"), 403);
    assert_eq!(post("127.0.0.1", "http://6.6.6.6"), 403);
    assert_eq!(post("mac.local:12000", "http://mac.local:12000"), 421);
}
