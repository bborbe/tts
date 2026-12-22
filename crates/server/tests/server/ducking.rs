//! Section 8, against a helper on a real Unix socket.

use std::os::unix::net::UnixListener;
use std::thread;
use std::time::{Duration, Instant};

use log::Level;
use serde_json::json;
use tts_server::duck::{DuckLink, SocketLink};
use tts_server::fake::{FakeAudio, RATE};

use crate::support::{eventually, log_lines, Helper, Setup};

#[test]
fn ducks_for_each_message_and_releases_after_the_hold() {
    let (setup, helper) = Setup::new().text("speech", 0.2).ducking(400);
    let server = setup.start();
    let id = server.say("speech");
    server.wait_for(&id, "completed");
    let completed = Instant::now();
    helper.wait_for(&["duck", "unduck"]);

    let lines = helper.lines();
    let expected = format!("duck 0.25 100 400 {}", std::process::id());
    assert_eq!(lines[0].1, expected);
    assert_eq!(lines[1].1, "unduck");
    let hold = lines[1].0.saturating_duration_since(completed);
    assert!(hold > Duration::from_millis(300), "released after {hold:?}");
}

#[test]
fn a_message_within_the_hold_keeps_the_others_low() {
    let (setup, helper) = Setup::new().text("a", 0.1).ducking(500);
    let server = setup.start();
    for _ in 0..3 {
        let id = server.say("a");
        server.wait_for(&id, "completed");
    }
    helper.wait_for(&["duck", "duck", "duck", "unduck"]);
}

#[test]
fn ducks_only_when_sound_begins() {
    let (setup, helper) = Setup::new().text("speech", 0.2).ducking(0);
    let server = setup
        .audio(FakeAudio::new(RATE, 1, 1.0))
        .set("lead_silence_ms", "300")
        .start();
    server.engine.chunk_gate.close();
    let id = server.say("speech");
    thread::sleep(Duration::from_millis(50));
    server.engine.chunk_gate.open();
    // The stream is open now and plays its lead silence.
    eventually("the device opens", || !server.audio.recordings().is_empty());
    thread::sleep(Duration::from_millis(150));
    assert!(helper.commands().is_empty());
    server.wait_for(&id, "completed");
    helper.wait_for(&["duck", "unduck"]);
}

#[test]
fn pause_releases_and_resume_ducks_again() {
    let (setup, helper) = Setup::new().text("long", 30.0).ducking(60_000);
    let server = setup.start();
    let id = server.say("long");
    helper.wait_for(&["duck"]);
    server.post("/pause", &json!({}));
    helper.wait_for(&["duck", "unduck"]);
    server.post("/resume", &json!({}));
    helper.wait_for(&["duck", "unduck", "duck"]);
    server.post("/cancel", &json!({ "message_id": id }));
    thread::sleep(Duration::from_millis(50));
    helper.wait_for(&["duck", "unduck", "duck"]);
    server.clock.advance(Duration::from_secs(60));
    helper.wait_for(&["duck", "unduck", "duck", "unduck"]);
}

#[test]
fn cancelling_a_paused_message_does_not_duck() {
    let (setup, helper) = Setup::new().text("long", 30.0).ducking(0);
    let server = setup.start();
    let id = server.say("long");
    helper.wait_for(&["duck"]);
    server.post("/pause", &json!({ "message_id": id }));
    helper.wait_for(&["duck", "unduck"]);
    server.post("/cancel", &json!({}));
    thread::sleep(Duration::from_millis(100));
    helper.wait_for(&["duck", "unduck"]);
}

#[test]
fn a_message_without_sound_does_not_duck() {
    let (setup, helper) = Setup::new().ducking(0);
    let server = setup.start();
    server.engine.chunk_gate.close();
    let id = server.say("never heard");
    server.post("/cancel", &json!({ "message_id": id }));
    server.engine.chunk_gate.open();
    thread::sleep(Duration::from_millis(100));
    helper.wait_for(&[]);
}

#[test]
fn a_clean_shutdown_releases() {
    let (setup, helper) = Setup::new().text("long", 30.0).ducking(60_000);
    let mut server = setup.start();
    server.say("long");
    helper.wait_for(&["duck"]);
    let start = Instant::now();
    server.stop();
    assert!(start.elapsed() < Duration::from_secs(3));
    helper.wait_for(&["duck", "unduck"]);
}

#[test]
fn a_missing_helper_is_reported_once_and_delays_nothing() {
    let (setup, helper) = Setup::new().text("a", 0.1).ducking(0);
    std::fs::remove_file(&helper.path).unwrap();
    let server = setup.start();
    let warnings = || {
        let lines = log_lines(&helper.path.display().to_string());
        lines.iter().filter(|(l, _)| *l == Level::Warn).count()
    };
    for _ in 0..3 {
        let id = server.say("a");
        server.wait_for(&id, "completed");
    }
    eventually("there is a warning", || warnings() > 0);
    assert_eq!(warnings(), 1);
}

#[test]
fn a_helper_that_does_not_answer_times_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("duck.sock");
    let _silent = UnixListener::bind(&path).unwrap();
    let mut link = SocketLink {
        path,
        fade_up: Duration::from_millis(1_000),
    };
    for (line, expected) in [("duck 0.2 0 1000 1", 2_000), ("unduck", 3_000)] {
        let start = Instant::now();
        assert!(link.send(line).is_err());
        let time = start.elapsed().as_millis();
        let range = expected - 100..expected + 500;
        assert!(range.contains(&time), "{line}: {time} ms");
    }
}

#[test]
fn an_answer_counts_even_if_the_helper_closes_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let helper = Helper::start(&dir.path().join("duck.sock"));
    let mut link = SocketLink {
        path: helper.path.clone(),
        fade_up: Duration::ZERO,
    };
    for _ in 0..500 {
        assert_eq!(link.send("unduck"), Ok(()));
    }
}

/// A server whose helper fades for `fade_ms` before it answers `unduck`.
fn slow_fade(fade_ms: u64) -> (Setup, Helper) {
    let setup = Setup::new().text("a", 0.1).text("long", 30.0);
    let path = setup.dir.path().join("duck.sock");
    let helper = Helper::fading(&path, Duration::from_millis(fade_ms));
    let duck = format!(
        "{{enabled: true, socket: duck.sock, level: 0.2, fade_down_ms: 0, \
         fade_up_ms: {fade_ms}, hold_ms: 0}}"
    );
    (setup.set("duck", &duck), helper)
}

#[test]
fn a_long_fade_is_no_failure() {
    let (setup, helper) = slow_fade(2_500);
    let server = setup.start();
    let id = server.say("a");
    server.wait_for(&id, "completed");
    helper.wait_for(&["duck", "unduck"]);
    // Longer than the fade, so that the answer has arrived.
    thread::sleep(Duration::from_millis(2_800));
    let path = helper.path.display().to_string();
    assert_eq!(log_lines(&path), []);
}

#[test]
fn a_long_fade_does_not_delay_the_shutdown() {
    let (setup, helper) = slow_fade(5_000);
    let mut server = setup.start();
    server.say("long");
    helper.wait_for(&["duck"]);
    let start = Instant::now();
    server.stop();
    let time = start.elapsed();
    assert!(time < Duration::from_millis(2_800), "{time:?}");
    helper.wait_for(&["duck", "unduck"]);
    assert_eq!(server.history()["messages"][0]["status"], "cancelled");
}
