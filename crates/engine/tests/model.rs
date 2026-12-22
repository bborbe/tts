//! Tests with a real model. They need the directory of a Qwen3-TTS CustomVoice model in
//! `TTS_TEST_MODEL` and the GPU kernels in `TTS_TEST_METALLIB`. MLX must not be used by two threads
//! at the same time, so the tests have to run one after the other:
//!
//! ```sh
//! scripts/fetch-metallib.sh target/release
//! TTS_TEST_METALLIB=$PWD/target/release/mlx.metallib TTS_TEST_MODEL=... \
//!     cargo test --release -p engine --test model -- --ignored --test-threads=1
//! ```

use engine::{active_memory, Qwen3Loader};
use speech::{Engine, EngineError, EngineLoader, Outcome, Request};
use std::ops::ControlFlow;
use std::path::PathBuf;

fn model_dir() -> PathBuf {
    std::env::var_os("TTS_TEST_MODEL")
        .expect("TTS_TEST_MODEL is not set")
        .into()
}

/// Puts a link to the kernels next to the test program, whose directory only cargo knows.
fn link_metallib() {
    let program = std::env::current_exe().unwrap();
    let link = program.with_file_name("mlx.metallib");
    if !link.exists() {
        let source = std::env::var_os("TTS_TEST_METALLIB").expect("TTS_TEST_METALLIB is not set");
        std::os::unix::fs::symlink(source, link).unwrap();
    }
}

fn load() -> Box<dyn Engine> {
    link_metallib();
    Qwen3Loader.load(&model_dir()).unwrap()
}

fn request(text: &str) -> Request<'_> {
    Request {
        text,
        voice: "ryan",
        language: "english",
        instruct: None,
        temperature: 0.6,
        seed: Some(1),
        chunk_seconds: 1.0,
    }
}

fn speak(engine: &dyn Engine, request: &Request<'_>) -> Vec<f32> {
    let mut samples = Vec::new();
    let outcome = engine.synthesize(request, &mut |chunk| {
        samples.extend_from_slice(chunk);
        ControlFlow::Continue(())
    });
    assert_eq!(outcome.unwrap(), Outcome::Finished);
    assert!(samples.iter().all(|s| (-1.0..=1.0).contains(s)));
    samples
}

fn is_loud(samples: &[f32]) -> bool {
    let energy: f32 = samples.iter().map(|s| s * s).sum();
    (energy / samples.len() as f32).sqrt() > 0.01
}

#[test]
#[ignore = "needs a model"]
fn the_seed_decides_the_audio() {
    let engine = load();
    let first = request("The backup is complete.");
    let mut other = first;
    other.seed = Some(2);
    let audio = speak(&*engine, &first);
    assert!(is_loud(&audio));
    assert!(audio == speak(&*engine, &first));
    assert!(audio != speak(&*engine, &other));

    let mut random = first;
    random.seed = None;
    assert!(speak(&*engine, &random) != speak(&*engine, &random));
}

#[test]
#[ignore = "needs a model"]
fn chunks_have_the_requested_length() {
    let engine = load();
    let mut lengths = Vec::new();
    let result = engine.synthesize(
        &request("Good morning. Three tasks are waiting for you today."),
        &mut |chunk| {
            lengths.push(chunk.len());
            ControlFlow::Continue(())
        },
    );
    assert_eq!(result.unwrap(), Outcome::Finished);
    let last = lengths.pop().unwrap();
    assert!(lengths.len() > 1);
    // 12 frames of 80 ms.
    assert!(lengths.iter().all(|&n| n == 12 * 1920), "{lengths:?}");
    assert!(last <= 12 * 1920 && last % 1920 == 0, "{last}");
}

#[test]
#[ignore = "needs a model"]
fn the_callback_stops_the_synthesis() {
    let engine = load();
    let long = "This is a long text that takes quite a while to speak. ".repeat(20);
    let mut chunks = 0;
    let start = std::time::Instant::now();
    let outcome = engine.synthesize(&request(&long), &mut |_| {
        chunks += 1;
        ControlFlow::Break(())
    });
    assert_eq!(outcome.unwrap(), Outcome::Stopped);
    assert_eq!(chunks, 1);
    // The whole text takes about 60 seconds of audio.
    assert!(start.elapsed().as_secs() < 10);
    assert!(is_loud(&speak(&*engine, &request("Still alive."))));
}

#[test]
#[ignore = "needs a model"]
fn dropping_frees_the_memory() {
    for _ in 0..2 {
        let engine = load();
        assert!(active_memory() > 1_000_000_000);
        assert!(is_loud(&speak(&*engine, &request("Hello there."))));
        drop(engine);
        assert!(active_memory() < 10_000_000, "{}", active_memory());
    }
}

/// Texts whose speech is long for the number of their tokens.
#[test]
#[ignore = "needs a model"]
fn normal_speech_stays_below_the_length_limit() {
    let engine = load();
    let slow = Some("Speak extremely slowly, with long pauses between the words.");
    for (language, instruct, text) in [
        ("english", None, "PR 17 is green."),
        ("english", slow, "Call 0171 555 0199 88 now."),
        (
            "english",
            None,
            "Open https://github.com/bborbe/tts/pull/12 and check it.",
        ),
        (
            "german",
            None,
            "Die Donaudampfschifffahrtsgesellschaft kostet 1.234,56 Euro.",
        ),
        (
            "chinese",
            slow,
            "你好，今天的天气非常好，我们一起去公园散步吧。",
        ),
    ] {
        let mut request = request(text);
        request.language = language;
        request.instruct = instruct;
        request.temperature = 0.9;
        assert!(is_loud(&speak(&*engine, &request)), "{text}");
    }
}

#[test]
#[ignore = "needs a model"]
fn endless_speech_is_cut_off() {
    let engine = load();
    // Without randomness, the model never ends this sentence.
    let mut endless = request("Build is green, and the pull request is merged.");
    endless.temperature = 0.0;
    let mut samples = 0;
    let outcome = engine.synthesize(&endless, &mut |chunk| {
        samples += chunk.len();
        ControlFlow::Continue(())
    });
    assert_eq!(outcome.unwrap(), Outcome::Truncated);
    // 11 tokens: 250 + 12 * 11 frames of 80 ms.
    assert_eq!(samples, 382 * 1920);
}

#[test]
#[ignore = "needs a model"]
fn huge_requests_are_errors() {
    let engine = load();
    let good = request("Hello.");
    let (long, huge) = ("green ".repeat(5000), "green ".repeat(1_000_000));
    for wrong in [
        Request {
            text: &long,
            ..good
        },
        Request {
            text: &huge,
            ..good
        },
        Request {
            instruct: Some(&long),
            ..good
        },
    ] {
        let start = std::time::Instant::now();
        let result = engine.synthesize(&wrong, &mut |_| ControlFlow::Continue(()));
        let error = result.unwrap_err().to_string();
        assert!(error.contains("too long"), "{error}");
        assert!(start.elapsed().as_millis() < 500);
    }
    // A chunk is never longer than two seconds.
    let mut endless_chunk = request("Good morning. Three tasks are waiting for you today.");
    endless_chunk.chunk_seconds = f32::INFINITY;
    let outcome = engine.synthesize(&endless_chunk, &mut |chunk| {
        assert!(chunk.len() <= 25 * 1920);
        ControlFlow::Continue(())
    });
    assert_eq!(outcome.unwrap(), Outcome::Finished);
}

#[test]
#[ignore = "needs a model"]
fn only_one_thread_has_engines() {
    let load_elsewhere = || {
        let thread = std::thread::spawn(|| Qwen3Loader.load(&model_dir()).map(drop));
        thread.join().unwrap()
    };
    let engine = load();
    let second = load();
    drop(engine);
    let error = load_elsewhere().unwrap_err().to_string();
    assert!(error.contains("another thread"), "{error}");
    assert!(is_loud(&speak(&*second, &request("Still alive."))));
    drop(second);
    load_elsewhere().unwrap();
}

#[test]
#[ignore = "needs a model"]
fn speaks_with_style_and_automatic_language() {
    let engine = load();
    for voice in ["ryan", "eric"] {
        let mut styled = request("What a wonderful day.");
        styled.voice = voice;
        styled.language = "auto";
        styled.instruct = Some("Very happy and excited.");
        let audio = speak(&*engine, &styled);
        assert!(is_loud(&audio));
        styled.instruct = None;
        assert!(audio != speak(&*engine, &styled));
    }
}

#[test]
#[ignore = "needs a model"]
fn a_wrong_request_is_an_error_and_harmless() {
    let engine = load();
    let good = request("Hello.");
    for wrong in [
        Request { text: "", ..good },
        Request {
            voice: "nobody",
            ..good
        },
        Request {
            language: "klingon",
            ..good
        },
    ] {
        let result = engine.synthesize(&wrong, &mut |_| ControlFlow::Continue(()));
        assert!(
            matches!(result, Err(EngineError::Synthesis(_))),
            "{result:?}"
        );
    }
    assert!(is_loud(&speak(&*engine, &good)));
}

#[test]
#[ignore = "needs a model"]
fn incomplete_weights_are_an_error() {
    link_metallib();
    let model = model_dir();
    let dir = tempfile::tempdir().unwrap();
    let link = |name: &str| {
        std::os::unix::fs::symlink(model.join(name), dir.path().join(name)).unwrap();
    };
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "speech_tokenizer",
    ] {
        link(name);
    }
    let load_error = || match Qwen3Loader.load(dir.path()) {
        Err(EngineError::Load(reason)) => reason,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("loaded"),
    };
    assert!(load_error().contains("model.safetensors"));

    let weights = dir.path().join("model.safetensors");
    let mut source = std::fs::File::open(model.join("model.safetensors")).unwrap();
    let mut part = std::io::Read::take(&mut source, 10_000_000);
    std::io::copy(&mut part, &mut std::fs::File::create(&weights).unwrap()).unwrap();
    let error = load_error();
    assert!(error.contains("incomplete"), "{error}");
}
