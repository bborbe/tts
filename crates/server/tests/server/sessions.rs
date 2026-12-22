//! Section 9, and `jump_pane` and `/jump` of section 5.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::atomic::Ordering;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{json, Value};
use tts_server::jump::{JumpClient, JumpError, JumpServer};
use tts_server::sessions::Pane;

use crate::support::{init_log, log_lines, Setup, TestServer};

fn show_panes(server: &TestServer, panes: &[(u64, &str)]) {
    *server.panes.panes.lock() = panes
        .iter()
        .map(|(id, title)| Pane {
            id: *id,
            title: (*title).into(),
        })
        .collect();
}

fn say_from(server: &TestServer, session: &str) -> String {
    let id = server.say_with(&json!({ "text": "a", "session_id": session }));
    server.wait_for(&id, "completed");
    id
}

#[test]
fn state_resolves_panes_with_one_call() {
    let server = Setup::new().start();
    server.session("s1", "✳ Fix build");
    server.session("s2", "Twin");
    server.session("s3", "Gone");
    show_panes(&server, &[(7, "⠂ Fix build"), (8, "Twin"), (9, "* Twin")]);
    for session in ["s1", "s2", "s3", "s4", "s1"] {
        say_from(&server, session);
    }
    server.panes.calls.store(0, Ordering::SeqCst);
    server.clock.advance(Duration::from_secs(3));
    let panes = |state: Value| -> Vec<Value> {
        let rows = state["recent"].as_array().unwrap();
        rows.iter().map(|m| m["jump_pane"].clone()).collect()
    };
    let expected = [
        json!("7"),
        json!(null),
        json!(null),
        json!(null),
        json!("7"),
    ];
    assert_eq!(panes(server.state()), expected);
    assert_eq!(panes(server.state()), expected);
    assert_eq!(server.panes.calls.load(Ordering::SeqCst), 1, "cached");

    show_panes(&server, &[]);
    server.clock.advance(Duration::from_secs(2));
    assert_eq!(panes(server.state()), vec![Value::Null; 5]);
    assert_eq!(server.panes.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn wezterm_is_not_called_without_a_known_session() {
    let server = Setup::new().start();
    server.session("s1", "Known");
    say_from(&server, "unknown");
    let id = server.say("no session");
    server.wait_for(&id, "completed");
    server.state();
    assert_eq!(server.panes.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn jump_activates_the_pane() {
    let server = Setup::new().start();
    server.session("s1", "Fix build");
    let id = say_from(&server, "s1");
    let path = format!("/jump/{id}");
    show_panes(&server, &[(3, "Fix build")]);
    server.state();

    // It must not trust the list that `/state` has just cached.
    show_panes(&server, &[(12, "Fix build")]);
    let response = server.post_raw(&path, "");
    let expected = json!({ "message_id": id, "pane": "12" });
    assert_eq!((response.status, response.json()), (200, expected));
    assert_eq!(*server.jump.panes.lock(), [12]);
    assert_eq!(server.message(&id)["jump_pane"], Value::Null);
}

#[test]
fn pane_0_is_a_pane() {
    let server = Setup::new().start();
    server.session("s1", "First");
    show_panes(&server, &[(0, "First")]);
    let id = say_from(&server, "s1");
    assert_eq!(server.state()["recent"][0]["jump_pane"], json!("0"));
    let response = server.post_raw(&format!("/jump/{id}"), "");
    let expected = json!({ "message_id": id, "pane": "0" });
    assert_eq!((response.status, response.json()), (200, expected));
    assert_eq!(*server.jump.panes.lock(), [0]);
}

#[test]
fn jump_reports_what_is_missing() {
    let server = Setup::new().start();
    server.session("s1", "Fix build");
    let with_session = format!("/jump/{}", say_from(&server, "s1"));
    let without = server.say("a");

    let response = server.post_raw(&format!("/jump/{without}"), "");
    assert_eq!(response.status, 409);
    assert_eq!(server.post_raw(&with_session, "").status, 409);
    assert!(server.jump.panes.lock().is_empty());

    show_panes(&server, &[(1, "Fix build")]);
    *server.jump.result.lock() = Err(JumpError::NoToken);
    assert_eq!(server.post_raw(&with_session, "").status, 503);
    *server.jump.result.lock() = Err(JumpError::Failed("refused".into()));
    let response = server.post_raw(&with_session, "");
    assert_eq!(response.status, 502);
    assert!(response.detail().contains("refused"));
}

/// Answers one request and returns its first line.
fn jump_server(answer: &'static str) -> (JumpServer, tempfile::TempDir, JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let client = JumpServer {
        address: listener.local_addr().unwrap(),
        token_file: dir.path().join("jump-token"),
    };
    let thread = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut lines = BufReader::new(&stream).lines().map(Result::unwrap);
        let request = lines.next().unwrap();
        while lines.next().is_some_and(|l| !l.is_empty()) {}
        stream.write_all(answer.as_bytes()).unwrap();
        request
    });
    (client, dir, thread)
}

const TOKEN: &str = "s3cr3t+tok/en&x=1";

#[test]
fn the_token_is_encoded_and_never_shown() {
    init_log();
    let answers = [
        ("HTTP/1.1 200 OK\r\n\r\n", true),
        ("HTTP/1.1 403 bad token s3cr3t+tok/en&x=1\r\n\r\n", false),
        ("nonsense s3cr3t+tok/en&x=1\r\n", false),
        ("", false),
    ];
    for (answer, works) in answers {
        let (client, _dir, server) = jump_server(answer);
        std::fs::write(&client.token_file, format!("{TOKEN}\n")).unwrap();
        let result = client.activate(12);
        assert_eq!(result.is_ok(), works, "{answer:?}");
        assert!(!format!("{result:?}").contains("s3cr3t"), "{result:?}");
        assert_eq!(
            server.join().unwrap(),
            "GET /jump?pane=12&t=s3cr3t%2Btok%2Fen%26x%3D1 HTTP/1.1"
        );
    }
    assert!(log_lines("s3cr3t").is_empty());
}

#[test]
fn no_answer_of_the_server_shows_the_token() {
    for (answer, status) in [
        ("HTTP/1.1 200 s3cr3t+tok/en&x=1\r\n\r\n", 200),
        ("HTTP/1.1 401 s3cr3t+tok/en&x=1\r\n\r\n", 502),
    ] {
        let (client, _dir, requests) = jump_server(answer);
        std::fs::write(&client.token_file, TOKEN).unwrap();
        let mut setup = Setup::new();
        setup.jump = Some(client);
        let server = setup.start();
        server.session("s1", "Fix build");
        show_panes(&server, &[(4, "Fix build")]);
        let id = say_from(&server, "s1");
        let response = server.post_raw(&format!("/jump/{id}"), "");
        assert_eq!(response.status, status);
        assert!(!response.body.contains("s3cr3t"), "{}", response.body);
        assert!(requests.join().unwrap().starts_with("GET /jump?pane=4&t="));
    }
    assert!(log_lines("s3cr3t").is_empty());
}

#[test]
fn a_missing_or_empty_token_is_its_own_error() {
    let (client, _dir, _server) = jump_server("");
    assert_eq!(client.activate(1), Err(JumpError::NoToken));
    std::fs::write(&client.token_file, " \n").unwrap();
    assert_eq!(client.activate(1), Err(JumpError::NoToken));
}

#[test]
fn an_unreachable_jump_server_is_a_failure() {
    let dir = tempfile::tempdir().unwrap();
    let token_file = dir.path().join("token");
    std::fs::write(&token_file, TOKEN).unwrap();
    let unused = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = unused.local_addr().unwrap();
    drop(unused);
    let client = JumpServer {
        address,
        token_file,
    };
    assert!(matches!(client.activate(1), Err(JumpError::Failed(_))));
}
