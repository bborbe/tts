//! Sections 3 and 4.

use std::fs;
use std::time::Duration;

use log::Level;
use serde_json::{json, Value};
use tts_server::fake::{FakeAudio, RATE};

use crate::support::{eventually, ids, log_lines, Setup};

const HOUR: Duration = Duration::from_secs(3_600);

fn stored(id: &str, status: &str) -> Value {
    json!({
        "id": id, "status": status, "text": "old", "engine": "qwen3", "voice": "ryan",
        "instruct": null, "sender": "me", "session_id": null, "replay": false,
        "audio_file": null, "error": null, "completed_at": null,
    })
}

#[test]
fn ids_hold_the_local_time_and_a_counter() {
    let server = Setup::new().start();
    let before = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
    let first = server.say("one");
    let second = server.say("two");
    let after = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
    for (id, counter) in [(&first, "001"), (&second, "002")] {
        let rest = id.strip_prefix("msg_").unwrap();
        let (time, number) = rest.rsplit_once('_').unwrap();
        assert!(before.as_str() <= time && time <= after.as_str(), "{id}");
        assert_eq!(number, counter);
    }
}

#[test]
fn messages_keep_their_arrival_time_over_a_restart() {
    let server = Setup::new().text("done", 0.1).start();
    let before = chrono::Local::now().timestamp();
    let id = server.say("done");
    let after = chrono::Local::now().timestamp();
    server.wait_for(&id, "completed");
    let shown = server.state()["recent"][0]["accepted_at"].clone();
    let time = chrono::DateTime::parse_from_rfc3339(shown.as_str().unwrap()).unwrap();
    assert!((before..=after).contains(&time.timestamp()), "{shown}");
    assert_eq!(time.offset(), chrono::Local::now().fixed_offset().offset());
    assert_eq!(time.timestamp_subsec_nanos(), 0);

    let server = server.restart();
    assert_eq!(server.message(&id)["accepted_at"], shown);
}

#[test]
fn history_follows_every_status_change() {
    // Long enough to be seen in every state, even on a slow computer.
    let setup = Setup::new().audio(FakeAudio::new(RATE, 1, 1.0));
    let server = setup.text("long", 120.0).text("short", 0.1).start();
    let saved = |id: &str, status: &str| {
        eventually(&format!("{status} is saved"), || {
            let history = server.history();
            let messages = history["messages"].as_array().cloned();
            let mut messages = messages.unwrap_or_default().into_iter();
            messages.any(|m| m["id"] == id && m["status"] == status)
        });
    };
    server.engine.chunk_gate.close();
    let long = server.say("long");
    saved(&long, "queued");
    server.engine.chunk_gate.open();
    saved(&long, "playing");
    server.post("/pause", &json!({}));
    saved(&long, "paused");
    server.post("/resume", &json!({}));
    saved(&long, "playing");
    server.post("/cancel", &json!({}));
    saved(&long, "cancelled");
    let short = server.say("short");
    saved(&short, "completed");
    server.wait_for(&short, "completed");
    assert!(!server.dir.path().join("data/history.json.tmp").exists());
}

#[test]
fn a_restart_keeps_finished_and_cancels_unfinished_messages() {
    let server = Setup::new().text("done", 0.1).text("current", 30.0).start();
    let done = server.say("done");
    server.wait_for(&done, "completed");
    let current = server.say("current");
    let waiting = server.say("waiting");
    server.wait_for(&current, "playing");

    let server = server.restart();
    assert_eq!(server.status(&done), "completed");
    assert_eq!(server.status(&current), "cancelled");
    assert_eq!(server.status(&waiting), "cancelled");
    let state = server.state();
    assert_eq!(state["queued"], 0);
    assert_eq!(state["current"], Value::Null);
}

#[test]
fn unfinished_messages_of_a_crash_become_cancelled() {
    let all = ["queued", "loading", "playing", "paused"];
    let messages: Vec<Value> = all.iter().map(|s| stored(s, s)).collect();
    let history = json!({ "messages": messages }).to_string();
    let server = Setup::new().history(&history).start();
    for id in all {
        assert_eq!(server.status(id), "cancelled");
        // Files of versions up to 0.2.1 have no arrival time.
        assert_eq!(server.message(id)["accepted_at"], Value::Null);
    }
    eventually("the new states are saved", || {
        let history = server.history();
        let messages = history["messages"].as_array().unwrap();
        messages.iter().all(|m| m["status"] == "cancelled")
    });
}

#[test]
fn a_corrupt_history_is_set_aside() {
    let server = Setup::new().history("{\"messages\": [{]").start();
    assert_eq!(server.state()["recent"], json!([]));
    let kept = server.dir.path().join("data/history.json.corrupt");
    assert_eq!(fs::read_to_string(kept).unwrap(), "{\"messages\": [{]");
    let path = server.dir.path().display().to_string();
    assert!(log_lines(&path).iter().any(|(l, _)| *l == Level::Error));

    let id = server.say("goes on");
    server.wait_for(&id, "completed");
}

#[test]
fn finished_messages_expire_after_24_hours() {
    let server = Setup::new().text("old", 0.05).start();
    let id = server.say("old");
    server.wait_for(&id, "completed");
    server.clock.advance(24 * HOUR - Duration::from_secs(20));
    assert_eq!(server.status(&id), "completed");
    server.clock.advance(Duration::from_secs(21));
    let response = server.get(&format!("/status/{id}"));
    assert_eq!(response.status, 404);
    assert_eq!(response.detail(), format!("Unknown message ID: {id}"));
    assert_eq!(server.state()["recent"], json!([]));
}

#[test]
fn unfinished_messages_do_not_expire() {
    let server = Setup::new().start();
    server.post("/pause", &json!({}));
    let id = server.say("waits long");
    server.clock.advance(48 * HOUR);
    assert_eq!(server.status(&id), "queued");
    assert_eq!(ids(&server.state()["pending"]), [id]);
}

#[test]
fn only_the_synthesized_text_is_prepared() {
    let server = Setup::new().set("simplify_punctuation", "true").start();
    let text = " Well,\n this:  works!\u{7} ";
    let id = server.say(text);
    server.wait_for(&id, "completed");
    assert_eq!(server.message(&id)["text"], text);
    assert_eq!(server.engine.spoken.lock()[0].text, "Well this. works.");
}

#[test]
fn text_is_logged_only_at_debug_level() {
    let server = Setup::new().start();
    let id = server.say("Xylophone secret");
    server.wait_for(&id, "completed");
    let lines = log_lines("Xylophone");
    assert!(!lines.is_empty());
    assert!(lines.iter().all(|(level, _)| *level == Level::Debug));
}
