//! Section 6, and the `loading` status.

use std::sync::atomic::Ordering;
use std::time::Duration;

use serde_json::json;

use crate::support::{eventually, Setup, TestServer};

fn engine(server: &TestServer) -> serde_json::Value {
    server.get("/voices").json()["engines"][0].clone()
}

fn wait_until_released(server: &TestServer) {
    eventually("the model is released", || {
        engine(server)["loaded"] == false && server.engine.alive.load(Ordering::SeqCst) == 0
    });
}

#[test]
fn a_failing_load_at_the_start_is_fatal() {
    let setup = Setup::new();
    *setup.engine.load_error.lock() = Some("no such file".into());
    let mut server = setup.start_loading();
    assert_eq!(server.failure(), "cannot load the model: no such file");
}

#[test]
fn the_oldest_message_shows_that_the_model_is_loading() {
    let setup = Setup::new();
    setup.engine.load_gate.close();
    let server = setup.start_loading();
    let response = server.post("/say", &json!({ "text": "one" })).json();
    assert_eq!(response["status"], "queued");
    let first = response["message_id"].as_str().unwrap().to_owned();
    let second = server.say("two");
    assert_eq!(server.status(&first), "loading");
    assert_eq!(server.status(&second), "queued");
    let state = server.state();
    assert_eq!(state["queued"], 2);
    assert_eq!(state["pending"][0]["status"], "loading");
    assert_eq!(state["current"], json!(null));

    // The next one takes its place.
    let cancelled = server.post("/cancel", &json!({ "message_id": first }));
    assert_eq!(
        cancelled.json(),
        json!({ "cancelled": [first], "queued": 1 })
    );
    assert_eq!(server.status(&second), "loading");
    server.engine.load_gate.open();
    server.wait_for(&second, "completed");
    assert_eq!(server.engine.spoken.lock().len(), 1);
}

#[test]
fn an_idle_model_is_released_and_loaded_again() {
    let server = Setup::new().text("long", 30.0).start();
    let id = server.say("long");
    server.wait_for(&id, "playing");
    server.post("/pause", &json!({ "message_id": id }));
    server.clock.advance(Duration::from_secs(1_000));
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(
        engine(&server)["loaded"],
        true,
        "a paused message is current"
    );

    server.post("/cancel", &json!({ "message_id": id }));
    server.clock.advance(Duration::from_secs(590));
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(engine(&server)["loaded"], true);
    server.clock.advance(Duration::from_secs(11));
    wait_until_released(&server);
    assert_eq!(engine(&server)["available"], true);

    server.engine.load_gate.close();
    let id = server.say("wake up");
    server.wait_for(&id, "loading");
    server.engine.load_gate.open();
    server.wait_for(&id, "completed");
    assert_eq!(server.engine.loads.load(Ordering::SeqCst), 2);
    assert_eq!(engine(&server)["loaded"], true);
}

#[test]
fn zero_keeps_the_model() {
    let server = Setup::new().set("idle_unload_seconds", "0").start();
    server.clock.advance(Duration::from_secs(1_000_000));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(engine(&server)["loaded"], true);
}

#[test]
fn a_failing_reload_ends_the_message_and_refuses_later_ones() {
    let server = Setup::new().start();
    server.clock.advance(Duration::from_secs(601));
    wait_until_released(&server);
    *server.engine.load_error.lock() = Some("disk gone".into());
    server.engine.load_gate.close();
    let first = server.say("one");
    let second = server.say("two");
    server.engine.load_gate.open();
    let reason = "cannot load the model: disk gone";
    for id in [&first, &second] {
        server.wait_for(id, "error");
        assert_eq!(server.message(id)["error"], reason);
    }
    let engine = engine(&server);
    assert_eq!(engine["available"], false);
    assert_eq!(engine["loaded"], false);
    assert_eq!(engine["error"], reason);

    // Even if a load would work again.
    *server.engine.load_error.lock() = None;
    let response = server.post("/say", &json!({ "text": "three" }));
    assert_eq!((response.status, response.detail().as_str()), (400, reason));
    assert_eq!(server.engine.loads.load(Ordering::SeqCst), 2);
    assert_eq!(server.get("/health").status, 200);

    let server = server.restart();
    eventually("the model is back", || {
        server.get("/voices").json()["engines"][0]["loaded"] == true
    });
    let id = server.say("four");
    server.wait_for(&id, "completed");
}

#[test]
fn a_stuck_engine_does_not_delay_the_shutdown() {
    let setup = Setup::new();
    setup.engine.load_gate.close();
    let mut server = setup.start_loading();
    let id = server.say("never spoken");
    let time = server.stop_with_stuck_engine();
    assert!(time < Duration::from_millis(2_800), "{time:?}");
    let message = &server.history()["messages"][0];
    assert_eq!(message["id"], id.as_str());
    assert_eq!(message["status"], "cancelled");
}

#[test]
fn a_stop_for_an_upgrade_loses_no_message() {
    let server = Setup::new().text("long", 30.0).start();
    let first = server.say("long");
    let second = server.say("a");
    server.wait_for(&first, "playing");
    // Long enough to make everything but the reason in question irrelevant.
    let wait = || server.clock.advance(Duration::from_secs(10));
    wait();
    assert!(!server.begin_stop_if_idle());
    server.post("/pause", &json!({}));
    server.post("/cancel", &json!({}));
    wait();
    assert!(!server.begin_stop_if_idle(), "one message waits");
    server.post("/cancel", &json!({ "all": true }));
    wait();
    assert!(!server.begin_stop_if_idle(), "the hold would be lost");
    server.post("/resume", &json!({}));
    assert_eq!(server.status(&second), "cancelled");
    let third = server.say("a");
    server.wait_for(&third, "completed");
    assert!(!server.begin_stop_if_idle(), "its end may not be heard yet");

    wait();
    assert!(server.begin_stop_if_idle());
    let response = server.post("/say", &json!({ "text": "too late" }));
    assert_eq!(response.status, 503);
    assert_eq!(response.detail(), "The server is stopping");
}
