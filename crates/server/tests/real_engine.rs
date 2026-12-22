//! The whole server with the real speech model and a silent fake device. Opt-in, because it needs
//! the model and the GPU: `make test-model MODEL=<directory>`.

#[path = "server/support.rs"]
#[allow(dead_code)] // The other tests use the rest of it.
mod support;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use support::{eventually, Setup, TestServer};
use tts_server::fake::{FakeAudio, RATE};

/// 15 words.
const SENTENCE: &str = "The nightly backup has finished, and all three servers are running again \
                        without any known problems.";

fn variable(name: &str) -> PathBuf {
    let value = env::var_os(name);
    value.unwrap_or_else(|| panic!("{name} is not set")).into()
}

/// The model as a directory of links, so that a test can take a file away.
fn link_model(directory: &Path) {
    fs::create_dir(directory).unwrap();
    for entry in fs::read_dir(variable("TTS_TEST_MODEL")).unwrap() {
        let entry = entry.unwrap();
        symlink(entry.path(), directory.join(entry.file_name())).unwrap();
    }
}

/// The kernels have to lie next to the test program, whose directory only cargo knows.
fn link_metallib() {
    let link = env::current_exe().unwrap().with_file_name("mlx.metallib");
    if !link.exists() {
        symlink(variable("TTS_TEST_METALLIB"), link).unwrap();
    }
}

fn engine(server: &TestServer) -> Value {
    server.get("/voices").json()["engines"][0].clone()
}

/// Speaks a text and returns the seconds until its first sound.
fn time_to_first_sound(server: &TestServer, text: &str) -> f32 {
    let before = server.sound().len();
    let start = Instant::now();
    let id = server.say(text);
    eventually("there is sound", || server.sound().len() > before);
    let time = start.elapsed().as_secs_f32();
    server.wait_for(&id, "completed");
    time
}

fn release(server: &TestServer) {
    server.clock.advance(Duration::from_secs(601));
    eventually("the model is released", || {
        engine(server)["loaded"] == false
    });
    // The state changes right before the memory is freed.
    eventually("the memory is free", || {
        engine::active_memory() < 10_000_000
    });
}

/// One test, because MLX wants to be used by one thread only, and each server has its own.
#[test]
#[ignore = "needs a model and the GPU"]
fn speaks_with_the_real_model() {
    link_metallib();
    let mut setup = Setup::new()
        .audio(FakeAudio::new(48_000, 2, 1.0))
        .set(
            "engines",
            "{qwen3: {model: model, language: english, seed: 1}}",
        )
        .set("default_voice", "ryan")
        .set("save_wav", "true")
        .set("streaming_interval", "0.5");
    setup.loader = Some(Arc::new(engine::Qwen3Loader));
    let model = setup.dir.path().join("model");
    link_model(&model);
    let server = setup.start();
    let loaded = engine::active_memory();
    assert!(loaded > 1_000_000_000, "{loaded}");

    let cold = time_to_first_sound(&server, "Good morning.");
    let warm = time_to_first_sound(&server, "Good morning.");

    let id = server.say(SENTENCE);
    server.wait_for(&id, "completed");
    let file = server.message(&id)["audio_file"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut wav = hound::WavReader::open(file).unwrap();
    let samples: Vec<f64> = wav
        .samples::<i16>()
        .map(|s| f64::from(s.unwrap()) / 32_768.0)
        .collect();
    let seconds = samples.len() as f64 / f64::from(RATE);
    assert!((3.0..=12.0).contains(&seconds), "{seconds} s");
    let power = samples.iter().map(|s| s * s).sum::<f64>() / samples.len() as f64;
    let level = 10.0 * power.log10();
    assert!(level > -40.0, "{level} dBFS");

    // Cancelled while the rest is still being generated; the next message is not held up by it.
    let long = server.say(&[SENTENCE; 20].join(" "));
    server.wait_for(&long, "playing");
    server.post("/cancel", &json!({}));
    let next = Instant::now();
    let id = server.say("Next.");
    server.wait_for(&id, "completed");
    assert!(next.elapsed() < Duration::from_secs(10));
    assert_eq!(server.status(&long), "cancelled");
    assert_eq!(server.message(&long)["audio_file"], Value::Null);

    release(&server);
    let released = engine::active_memory();
    let reload = time_to_first_sound(&server, "Good morning.");
    println!(
        "first sound: {cold:.2} s after a load, {warm:.2} s warm, {reload:.2} s with a reload\n\
         memory: {:.2} GB loaded, {:.2} GB peak, {:.3} GB released\n\
         sentence: {seconds:.1} s at {level:.0} dBFS",
        loaded as f64 / 1e9,
        engine::peak_memory() as f64 / 1e9,
        released as f64 / 1e9,
    );

    release(&server);
    damage(&model.join("model.safetensors"));
    let id = server.say("This cannot work.");
    server.wait_for(&id, "error");
    let engine = engine(&server);
    assert_eq!(engine["available"], false);
    let reason = engine["error"].as_str().unwrap();
    assert!(reason.contains("model.safetensors"), "{reason}");
    assert_eq!(server.message(&id)["error"], reason);
    assert_eq!(server.post("/say", &json!({ "text": "a" })).status, 400);
    assert_eq!(server.get("/health").status, 200);
}

/// Replaces a link by a file with only the beginning of the original.
fn damage(link: &Path) {
    let mut start = fs::File::open(link).unwrap().take(10_000_000);
    fs::remove_file(link).unwrap();
    io::copy(&mut start, &mut fs::File::create(link).unwrap()).unwrap();
}
