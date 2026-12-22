//! Section 7, and what cancel, pause and resume do to the sound.

use std::f64::consts::TAU;
use std::fs;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};
use tts_server::fake::{Breakdown, Defect, FakeAudio, Script, RATE};
use tts_server::loudness;

use crate::support::{eventually, log_lines, pattern, Setup, TestServer};

/// 150 ms at the model's rate.
const REACTION: usize = RATE as usize * 150 / 1_000;

fn real_time() -> FakeAudio {
    FakeAudio::new(RATE, 1, 1.0)
}

fn sine(frequency: f64, level: f64) -> impl Fn(usize) -> f32 {
    move |i| (level * (TAU * frequency * i as f64 / f64::from(RATE)).sin()) as f32
}

fn wait_for_sound(server: &TestServer, samples: usize) {
    eventually("there is sound", || server.sound().len() >= samples);
}

fn read_wav(path: &Path) -> Vec<i16> {
    let mut reader = hound::WavReader::open(path).unwrap();
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.bits_per_sample, spec.sample_rate),
        (1, 16, RATE)
    );
    reader.samples().map(Result::unwrap).collect()
}

fn to_i16(samples: &[f32]) -> Vec<i16> {
    let scale = |s: &f32| (s * 32_767.0).round() as i16;
    samples.iter().map(scale).collect()
}

fn wav_files(server: &TestServer) -> usize {
    let dir = server.dir.path().join("data/output");
    fs::read_dir(dir).unwrap().count()
}

/// Of a tone. Gaps do not count: a debug build cannot always keep up with a fast device.
fn duration_and_pitch(server: &TestServer, rate: u32) -> (f64, f64) {
    let sound = server.sound();
    let seconds = sound.len() as f64 / f64::from(rate);
    let rising = sound.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0);
    (seconds, rising.count() as f64 / seconds)
}

fn db(factor: f64) -> f64 {
    20.0 * factor.log10()
}

#[test]
fn plays_messages_in_order_and_completely() {
    for stream in ["true", "false"] {
        let texts = ["one", "two", "three"];
        let server = texts
            .iter()
            .fold(Setup::new(), |setup, text| setup.text(text, 0.35))
            .set("stream", stream)
            .start();
        let ids = texts.map(|text| server.say(text));
        for id in &ids {
            server.wait_for(id, "completed");
        }
        let expected: Vec<f32> = texts
            .iter()
            .flat_map(|text| pattern(text, 0.35).samples())
            .collect();
        assert!(server.sound() == expected, "stream: {stream}");
        assert_eq!(server.audio.recordings().len(), 1, "the stream stays open");
    }
}

#[test]
fn cancel_stops_sound_and_generation_and_goes_on() {
    let server = Setup::new()
        .audio(real_time())
        .set("save_wav", "true")
        .text("long", 60.0)
        .text("next", 0.2)
        .start();
    server
        .engine
        .scripts
        .lock()
        .get_mut("long")
        .unwrap()
        .chunk_delay = Duration::from_millis(20);
    let long = server.say("long");
    server.wait_for(&long, "playing");
    wait_for_sound(&server, 2_400);

    let answer = server.post("/cancel", &json!({}));
    assert_eq!(answer.json(), json!({ "cancelled": [long], "queued": 0 }));
    let recording = &server.audio.recordings()[0];
    let at = recording.len();
    thread::sleep(Duration::from_millis(400));
    let late = recording.sound_after(at).len();
    assert!(late <= REACTION, "{late} samples after the cancel");
    let chunks = server.engine.chunks.load(Ordering::SeqCst);
    thread::sleep(Duration::from_millis(100));
    assert_eq!(server.engine.chunks.load(Ordering::SeqCst), chunks);

    let heard = server.sound().len();
    let next = server.say("next");
    server.wait_for(&next, "completed");
    assert!(server.sound()[heard..] == pattern("next", 0.2).samples());
    assert_eq!(server.message(&long)["audio_file"], Value::Null);
    assert_eq!(wav_files(&server), 1);
}

#[test]
fn a_cancelled_waiting_message_is_never_synthesized() {
    let server = Setup::new()
        .text("a", 30.0)
        .text("b", 0.1)
        .text("c", 0.1)
        .start();
    let a = server.say("a");
    server.wait_for(&a, "playing");
    let b = server.say("b");
    let c = server.say("c");
    let answer = server.post("/cancel", &json!({ "message_id": b }));
    assert_eq!(answer.json(), json!({ "cancelled": [b], "queued": 1 }));
    server.post("/cancel", &json!({}));
    server.wait_for(&c, "completed");
    let spoken: Vec<String> = server
        .engine
        .spoken
        .lock()
        .iter()
        .map(|s| s.text.clone())
        .collect();
    assert_eq!(spoken, ["a", "c"]);
}

#[test]
fn pause_holds_and_resume_continues_at_the_same_sample() {
    for stream in ["true", "false"] {
        let server = Setup::new()
            .audio(real_time())
            .set("stream", stream)
            .text("speech", 0.8)
            .start();
        let id = server.say("speech");
        for heard in [2_000, 9_000] {
            wait_for_sound(&server, heard);
            let answer = server.post("/pause", &json!({}));
            assert_eq!(answer.json(), json!({ "paused": [id], "queued": 0 }));
            let recording = &server.audio.recordings()[0];
            let at = recording.len();
            assert_eq!(server.status(&id), "paused");
            assert_eq!(server.state()["current"]["status"], "paused");
            thread::sleep(Duration::from_millis(250));
            let late = recording.sound_after(at).len();
            assert!(late <= REACTION, "{late} samples after the pause");
            let answer = server.post("/pause", &json!({ "message_id": id }));
            assert_eq!(answer.json()["paused"], json!([]), "it is paused already");

            let answer = server.post("/resume", &json!({}));
            assert_eq!(answer.json(), json!({ "paused": [id], "queued": 0 }));
        }
        server.wait_for(&id, "completed");
        assert!(server.sound() == pattern("speech", 0.8).samples());
    }
}

#[test]
fn a_paused_message_can_be_cancelled() {
    let server = Setup::new().text("long", 30.0).text("next", 0.2).start();
    let long = server.say("long");
    server.wait_for(&long, "playing");
    server.post("/pause", &json!({ "message_id": long }));
    let next = server.say("next");
    let answer = server.post("/cancel", &json!({}));
    assert_eq!(answer.json(), json!({ "cancelled": [long], "queued": 1 }));
    // The pause named the message, so it does not hold back the next one.
    server.wait_for(&next, "completed");
    assert!(server.sound().ends_with(&pattern("next", 0.2).samples()));
}

#[test]
fn pause_without_a_target_holds_the_queue() {
    let server = Setup::new().text("held", 0.2).text("long", 30.0).start();
    let answer = server.post("/pause", &json!({}));
    assert_eq!(answer.json(), json!({ "paused": [], "queued": 0 }));
    assert_eq!(server.state()["paused"], true);
    let held = server.say("held");
    thread::sleep(Duration::from_millis(100));
    assert_eq!(server.status(&held), "queued");
    assert!(server.sound().is_empty());

    let answer = server.post("/resume", &json!({}));
    assert_eq!(answer.json()["paused"], json!([]));
    assert_eq!(server.state()["paused"], false);
    server.wait_for(&held, "completed");

    // The hold outlives the message that was paused with it.
    let long = server.say("long");
    server.wait_for(&long, "playing");
    server.post("/pause", &json!({}));
    let held = server.say("held");
    server.post("/cancel", &json!({}));
    thread::sleep(Duration::from_millis(100));
    assert_eq!(server.status(&held), "queued");
    server.post("/resume", &json!({}));
    server.wait_for(&held, "completed");
}

#[test]
fn a_hold_also_stops_a_message_that_is_being_generated() {
    let server = Setup::new().text("held", 0.3).start();
    server.engine.chunk_gate.close();
    let held = server.say("held");
    eventually("generation starts", || {
        !server.engine.spoken.lock().is_empty()
    });
    server.post("/pause", &json!({}));
    server.engine.chunk_gate.open();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(server.status(&held), "queued");
    assert!(server.sound().is_empty());
    server.post("/resume", &json!({}));
    server.wait_for(&held, "completed");
    assert!(server.sound() == pattern("held", 0.3).samples());
}

#[test]
fn resuming_one_message_keeps_the_hold() {
    let server = Setup::new().audio(real_time()).text("first", 0.3).start();
    let first = server.say("first");
    server.post("/pause", &json!({}));
    let second = server.say("second");
    server.post("/resume", &json!({}));
    server.wait_for(&first, "playing");
    server.post("/pause", &json!({}));
    let answer = server.post("/resume", &json!({ "message_id": first }));
    assert_eq!(answer.json(), json!({ "paused": [first], "queued": 1 }));
    server.wait_for(&first, "completed");
    thread::sleep(Duration::from_millis(50));
    assert_eq!(server.status(&second), "queued");
    let answer = server.post("/pause", &json!({ "message_id": second }));
    assert_eq!(answer.json(), json!({ "paused": [], "queued": 1 }));
}

#[test]
fn slow_generation_causes_gaps_but_loses_nothing() {
    let setup = Setup::new();
    let mut script = pattern("slow", 1.0);
    script.chunk_delay = Duration::from_millis(40);
    setup.engine.script("slow", script.clone());
    let server = setup.start();
    let id = server.say("slow");
    server.wait_for(&id, "completed");
    assert!(server.sound() == script.samples());
    let recording = server.audio.recordings()[0].samples();
    let start = recording.iter().position(|s| *s != 0.0).unwrap();
    let end = recording.iter().rposition(|s| *s != 0.0).unwrap();
    assert!(recording[start..end].contains(&0.0), "there was no gap");
}

#[test]
fn without_streaming_nothing_is_heard_before_everything_is_generated() {
    let server = Setup::new()
        .audio(real_time())
        .set("stream", "false")
        .text("one", 0.5)
        .text("two", 0.5)
        .start();
    server.engine.chunk_gate.close();
    let one = server.say("one");
    let two = server.say("two");
    let three = server.say("three");
    server.engine.chunk_gate.open();
    server.wait_for(&one, "playing");
    let chunks = server.engine.chunks.load(Ordering::SeqCst);
    assert!(chunks >= 5, "only {chunks} chunks");

    // The next message is prepared during playback, but not the one after it.
    server.post("/pause", &json!({ "message_id": one }));
    eventually("the second message is generated", || {
        server.engine.chunks.load(Ordering::SeqCst) == 10
    });
    thread::sleep(Duration::from_millis(50));
    assert_eq!(server.engine.spoken.lock().len(), 2);
    assert_eq!(server.status(&two), "queued");
    server.post("/resume", &json!({ "message_id": one }));
    server.wait_for(&three, "completed");
}

#[test]
fn cancelling_a_prepared_message_lets_the_next_one_be_prepared() {
    let server = Setup::new()
        .set("stream", "false")
        .text("one", 30.0)
        .start();
    let one = server.say("one");
    let two = server.say("two");
    let three = server.say("three");
    server.wait_for(&one, "playing");
    let spoken = |count| {
        eventually(&format!("{count} messages are generated"), || {
            server.engine.spoken.lock().len() == count
        });
    };
    spoken(2);
    server.post("/cancel", &json!({ "message_id": two }));
    spoken(3);
    assert_eq!(server.status(&one), "playing");
    server.post("/cancel", &json!({}));
    server.wait_for(&three, "completed");
}

#[test]
fn the_lead_silence_comes_once_per_stream() {
    const LEAD: usize = RATE as usize * 3 / 2;
    let server = Setup::new()
        .audio(real_time())
        // Far longer than a gap on a slow computer.
        .set("lead_silence_ms", "1500")
        .set("save_wav", "true")
        .text("one", 0.2)
        .text("two", 0.2)
        .start();
    let one = server.say("one");
    let two = server.say("two");
    server.wait_for(&two, "completed");
    let recording = server.audio.recordings()[0].samples();
    let start = recording.iter().position(|s| *s != 0.0).unwrap();
    assert!(start >= LEAD, "only {start} silent samples");
    let gap = recording[start + 4_800..]
        .iter()
        .position(|s| *s != 0.0)
        .unwrap();
    assert!(gap < LEAD, "{gap} silent samples between the messages");
    let file = server.message(&one)["audio_file"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        read_wav(Path::new(&file)),
        to_i16(&pattern("one", 0.2).samples())
    );
}

#[test]
fn other_rates_and_channel_counts_keep_pitch_and_duration() {
    for (rate, channels) in [(44_100, 2), (48_000, 1), (96_000, 6), (16_000, 2)] {
        let setup = Setup::new().audio(FakeAudio::new(rate, channels, 10.0));
        setup
            .engine
            .script("tone", Script::new(1.0, sine(440.0, 0.5)));
        let server = setup.start();
        let id = server.say("tone");
        server.wait_for(&id, "completed");
        let (seconds, pitch) = duration_and_pitch(&server, rate);
        assert!((seconds - 1.0).abs() < 0.01, "{rate} Hz: {seconds} s");
        assert!((pitch - 440.0).abs() < 4.0, "{rate} Hz: {pitch} Hz");
    }
}

#[test]
fn follows_a_stable_change_of_the_default_device() {
    let server = Setup::new().audio(real_time()).text("speech", 1.5).start();
    server.audio.add_device("second", RATE, 2);
    let id = server.say("speech");
    wait_for_sound(&server, 2_000);

    // Too short to count.
    server.clock.freeze();
    server.audio.set_default(Some("second"));
    thread::sleep(Duration::from_millis(50));
    server.clock.advance(Duration::from_secs(1));
    thread::sleep(Duration::from_millis(50));
    server.audio.set_default(Some("first"));
    server.clock.advance(Duration::from_secs(1));
    thread::sleep(Duration::from_millis(50));
    server.clock.advance(Duration::from_secs(5));
    thread::sleep(Duration::from_millis(50));
    assert_eq!(server.audio.recordings().len(), 1);

    server.clock.thaw();
    server.audio.set_default(Some("second"));
    server.clock.advance(Duration::from_secs(1));
    thread::sleep(Duration::from_millis(50));
    server.clock.advance(Duration::from_secs(3));
    eventually("the stream is reopened", || {
        server.audio.recordings().len() == 2
    });
    server.wait_for(&id, "completed");
    let recordings = server.audio.recordings();
    assert_eq!(recordings[1].device, "second");
    assert!(!recordings[1].sound().is_empty());
    assert!(server.sound() == pattern("speech", 1.5).samples());
}

#[test]
fn follows_the_default_device_while_idle_or_paused() {
    let server = Setup::new()
        .audio(real_time())
        .set("lead_silence_ms", "100")
        .text("speech", 0.5)
        .start();
    let id = server.say("speech");
    server.wait_for(&id, "playing");
    server.post("/pause", &json!({ "message_id": id }));
    for (count, name) in [(2, "second"), (3, "third")] {
        server.audio.add_device(name, RATE, 1);
        server.audio.set_default(Some(name));
        thread::sleep(Duration::from_millis(30));
        server.clock.advance(Duration::from_secs(1));
        thread::sleep(Duration::from_millis(30));
        server.clock.advance(Duration::from_secs(3));
        eventually("the stream is reopened", || {
            server.audio.recordings().len() == count
        });
        if count == 2 {
            thread::sleep(Duration::from_millis(50));
            assert!(server.audio.recordings()[1].sound().is_empty());
            server.post("/resume", &json!({ "message_id": id }));
            server.wait_for(&id, "completed");
            assert!(server.sound() == pattern("speech", 0.5).samples());
            let recording = server.audio.recordings()[1].samples();
            let start = recording.iter().position(|s| *s != 0.0).unwrap();
            assert!(start >= 2_400, "a new stream needs lead silence, too");
        }
    }
}

#[test]
fn survives_the_loss_of_a_device() {
    let server = Setup::new().audio(real_time()).text("speech", 0.6).start();
    let id = server.say("speech");
    wait_for_sound(&server, 2_000);
    server.audio.set_default(None);
    server.audio.remove_device("first");
    thread::sleep(Duration::from_millis(50));
    server.clock.advance(Duration::from_secs(5));
    thread::sleep(Duration::from_millis(50));
    assert_eq!(server.status(&id), "playing");
    server.audio.add_device("second", RATE, 1);
    server.audio.set_default(Some("second"));
    server.clock.advance(Duration::from_secs(1));
    server.wait_for(&id, "completed");
    assert!(server.sound() == pattern("speech", 0.6).samples());
}

#[test]
fn gives_up_on_a_message_after_10_seconds_without_a_device() {
    let server = Setup::new().start();
    server.clock.freeze();
    server.audio.set_default(None);
    let first = server.say("one");
    let second = server.say("two");
    thread::sleep(Duration::from_millis(50));
    server.clock.advance(Duration::from_secs(9));
    thread::sleep(Duration::from_millis(50));
    assert_eq!(server.status(&first), "queued");
    server.advance_until_error(&first);
    let error = server.message(&first)["error"].to_string();
    assert!(error.contains("no audio output device"), "{error}");

    // The next message gets its own 10 seconds.
    thread::sleep(Duration::from_millis(50));
    assert_eq!(server.status(&second), "queued");
    server.audio.set_default(Some("first"));
    server.clock.thaw();
    server.wait_for(&second, "completed");
}

#[test]
fn replaces_a_stream_that_has_stalled() {
    let server = Setup::new().text("speech", 5.0).start();
    let id = server.say("speech");
    wait_for_sound(&server, 2_000);
    server.audio.recordings()[0].stall();
    server.wait_for(&id, "completed");
    assert_eq!(server.audio.recordings().len(), 2);
    assert!(server.sound() == pattern("speech", 5.0).samples());
}

#[test]
fn a_device_that_opens_but_does_not_play_counts_as_none() {
    for defect in [Defect::Silent, Defect::Failing] {
        let (setup, helper) = Setup::new().text("long", 60.0).ducking(0);
        let server = setup.start();
        let first = server.say("long");
        let second = server.say("next");
        wait_for_sound(&server, 2_000);
        server.clock.freeze();
        // The stream has been open for long enough to be opened again.
        server.clock.advance(Duration::from_secs(1));
        server.audio.set_defect("first", Some(defect));
        server.audio.recordings()[0].stall();
        eventually("the stream is opened again", || {
            server.audio.recordings().len() > 1
        });
        thread::sleep(Duration::from_millis(50));
        server.clock.advance(Duration::from_secs(9));
        thread::sleep(Duration::from_millis(50));
        assert_eq!(server.status(&first), "playing");
        server.advance_until_error(&first);
        helper.wait_for(&["duck", "unduck"]);

        server.audio.set_defect("first", None);
        server.clock.thaw();
        server.wait_for(&second, "completed");
    }
}

#[test]
fn a_failing_stream_is_not_reopened_all_the_time() {
    let server = Setup::new().start();
    server.audio.add_device("flapping", RATE, 1);
    server.audio.set_defect("flapping", Some(Defect::Failing));
    server.audio.set_default(Some("flapping"));
    server.clock.freeze();
    server.say("a");
    // One attempt per second on the clock of the server, however often the player looks meanwhile.
    for attempts in 1..=3 {
        eventually(&format!("attempt {attempts}"), || {
            server.audio.recordings().len() == attempts
        });
        eventually("the failure is logged", || {
            log_lines("output flapping failed").len() == attempts
        });
        thread::sleep(Duration::from_millis(100));
        assert_eq!(server.audio.recordings().len(), attempts);
        server.clock.advance(Duration::from_secs(1));
    }
    // One line for the opening and one for the failure; the repetitions are for debugging only.
    let lines = log_lines("output flapping");
    let loud = lines.iter().filter(|(l, _)| *l < log::Level::Debug);
    assert_eq!(loud.count(), 2, "{lines:?}");
}

#[test]
fn failures_of_the_engine_end_only_their_message() {
    let setup = Setup::new().set("save_wav", "true").text("good", 0.1);
    for (text, breakdown) in [
        ("fails", Breakdown::Error),
        ("panics", Breakdown::Panic),
        ("too long", Breakdown::LengthLimit),
    ] {
        let mut script = pattern(text, 1.0);
        script.breakdown = Some((3, breakdown));
        setup.engine.script(text, script);
    }
    setup.engine.script("silent", Script::new(0.0, |_| 0.0));
    let server = setup.start();
    for (text, reason) in [
        ("fails", "cannot synthesize: out of memory"),
        ("panics", "the engine panicked: fake engine panic"),
        ("silent", "the model generated no sound"),
    ] {
        let id = server.say(text);
        server.wait_for(&id, "error");
        assert_eq!(server.message(&id)["error"], reason);
        assert_eq!(server.message(&id)["audio_file"], Value::Null);
        let id = server.say("good");
        server.wait_for(&id, "completed");
    }
    assert_eq!(wav_files(&server), 3);
    assert_eq!(
        server.engine.loads.load(Ordering::SeqCst),
        2,
        "one reload after the panic"
    );

    let id = server.say("too long");
    server.wait_for(&id, "completed");
    let expected = &pattern("too long", 1.0).samples()[..7_200];
    assert!(server.sound().ends_with(expected));
}

#[test]
fn saves_what_was_sent_to_the_device() {
    let server = Setup::new()
        .set("save_wav", "true")
        .set("speed", "1.5")
        .text("a", 0.3)
        .text("b", 0.3)
        .start();
    let ids = ["a", "b"].map(|text| server.say(text));
    server.wait_for(&ids[1], "completed");
    let paths = ids.map(|id| {
        let path = server.message(&id)["audio_file"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(Path::new(&path).is_absolute());
        assert!(path.contains("/data/output/speech_"), "{path}");
        path
    });
    assert_ne!(paths[0], paths[1]);
    let saved: Vec<i16> = paths.iter().flat_map(|p| read_wav(Path::new(p))).collect();
    assert_eq!(saved.len(), 2 * 4_800);
    assert!(saved == to_i16(&server.sound()));
}

#[test]
fn a_failed_write_does_not_fail_the_message() {
    let server = Setup::new().set("save_wav", "true").start();
    let output = server.dir.path().join("data/output");
    fs::remove_dir(&output).unwrap();
    let id = server.say("a");
    server.wait_for(&id, "completed");
    assert_eq!(server.message(&id)["audio_file"], Value::Null);
    let lines = log_lines("cannot save the sound");
    assert!(lines.iter().any(|(level, _)| *level == log::Level::Error));
}

fn normalizing(warmup: &str, stream: &str) -> Setup {
    Setup::new()
        .set("normalize_audio", "true")
        .set("target_lufs", "-20")
        .set("true_peak_ceiling_db", "-1")
        .set("min_duration_seconds", "0.5")
        .set("streaming_warmup_seconds", warmup)
        .set("stream", stream)
        .set("save_wav", "true")
}

/// Speaks a script and returns the loudness and the true peak, both in dB, and the saved samples.
fn speak(server: &TestServer, script: Script) -> (f64, f64, Vec<f32>) {
    server.engine.script("sound", script);
    let id = server.say("sound");
    server.wait_for(&id, "completed");
    let path = server.message(&id)["audio_file"]
        .as_str()
        .unwrap()
        .to_owned();
    let samples: Vec<f32> = read_wav(Path::new(&path))
        .iter()
        .map(|s| f32::from(*s) / 32_767.0)
        .collect();
    let (loudness, peak) = loudness::measure(&samples, RATE).unwrap();
    (loudness, db(peak), samples)
}

#[test]
fn raises_quiet_speech_and_leaves_the_rest_alone() {
    for stream in ["true", "false"] {
        let server = normalizing("1.0", stream).start();
        let quiet = Script::new(2.0, sine(997.0, 0.02));
        let (loudness, _, samples) = speak(&server, quiet);
        assert!((loudness + 20.0).abs() < 0.1, "stream {stream}: {loudness}");
        assert_eq!(samples.len(), 48_000);

        let loud = Script::new(2.0, sine(997.0, 0.5));
        let (_, _, samples) = speak(&server, loud.clone());
        assert_eq!(to_i16(&samples), to_i16(&loud.samples()), "stream {stream}");

        // Shorter than `min_duration_seconds`, also for a message below the warm-up.
        let short = Script::new(0.45, sine(997.0, 0.02));
        let (_, _, samples) = speak(&server, short.clone());
        assert_eq!(to_i16(&samples), to_i16(&short.samples()));

        // Shorter than the warm-up, but long enough to be measured as a whole.
        let (loudness, _, _) = speak(&server, Script::new(0.8, sine(997.0, 0.02)));
        assert!((loudness + 20.0).abs() < 0.1, "stream {stream}: {loudness}");
    }
}

#[test]
fn never_exceeds_the_ceiling() {
    // Quiet at first, so that streaming chooses a high gain, then 30 times as loud.
    let grows = |i: usize| sine(997.0, if i < 36_000 { 0.03 } else { 0.9 })(i);
    let server = normalizing("1.0", "true").start();
    let (_, peak, samples) = speak(&server, Script::new(3.0, grows));
    assert!((-1.6..=-1.0).contains(&peak), "{peak}");
    let start = to_i16(&samples[..24_000]);
    let gain = f64::from(*start.iter().max().unwrap()) / 32_767.0 / 0.03;
    assert!(
        (db(gain) - 13.4).abs() < 0.3,
        "one gain for all: {}",
        db(gain)
    );

    // Buffered: a single peak limits the gain for the whole message.
    let spike = |i: usize| {
        if i == 40_000 {
            0.4
        } else {
            sine(997.0, 0.01)(i)
        }
    };
    let server = normalizing("1.0", "false").start();
    let (loudness, peak, _) = speak(&server, Script::new(3.0, spike));
    assert!((peak + 1.0).abs() < 0.05, "{peak}");
    assert!(loudness < -30.0, "{loudness}");
}

#[test]
fn playback_waits_for_the_warm_up() {
    let server = normalizing("0.5", "true").audio(real_time()).start();
    server.engine.chunk_gate.close();
    let mut script = Script::new(2.0, sine(997.0, 0.02));
    script.chunk_delay = Duration::from_millis(20);
    server.engine.script("tone", script);
    let id = server.say("tone");
    server.engine.chunk_gate.open();
    server.wait_for(&id, "playing");
    let chunks = server.engine.chunks.load(Ordering::SeqCst);
    assert!((5..15).contains(&chunks), "started after {chunks} chunks");
}

#[test]
fn speed_changes_duration_but_not_pitch() {
    for stream in ["true", "false"] {
        let setup = Setup::new().set("speed", "1.6").set("stream", stream);
        setup
            .engine
            .script("tone", Script::new(2.0, sine(330.0, 0.5)));
        let server = setup.start();
        let id = server.say("tone");
        server.wait_for(&id, "completed");
        let (seconds, pitch) = duration_and_pitch(&server, RATE);
        assert!((seconds - 1.25).abs() < 0.01, "{seconds} s");
        assert!((pitch - 330.0).abs() < 5.0, "{pitch} Hz");
    }
}
