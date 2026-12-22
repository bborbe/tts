//! What the loader does without a model in memory. Needs neither weights nor GPU kernels.

use engine::Qwen3Loader;
use speech::{EngineError, EngineLoader};
use std::path::Path;

/// The configuration files of Qwen3-TTS-12Hz-1.7B-CustomVoice, reduced to the keys in use.
const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/model");
const FILES: [&str; 3] = [
    "config.json",
    "generation_config.json",
    "speech_tokenizer/config.json",
];

/// The fixture with one text replaced in one file.
fn changed(file: &str, from: &str, to: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("speech_tokenizer")).unwrap();
    for name in FILES {
        let mut text = std::fs::read_to_string(Path::new(FIXTURE).join(name)).unwrap();
        if name == file {
            assert!(text.contains(from), "{from}");
            text = text.replace(from, to);
        }
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    dir
}

fn info_error(dir: &Path) -> String {
    match Qwen3Loader.info(dir) {
        Err(EngineError::Load(reason)) => reason,
        other => panic!("{other:?}"),
    }
}

#[test]
fn lists_voices_and_languages() {
    let info = Qwen3Loader.info(Path::new(FIXTURE)).unwrap();
    assert_eq!(
        info.voices,
        ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]
    );
    assert_eq!(
        info.languages,
        [
            "chinese",
            "english",
            "french",
            "german",
            "italian",
            "japanese",
            "korean",
            "portuguese",
            "russian",
            "spanish"
        ]
    );
    assert_eq!(info.sample_rate, 24000);
}

#[test]
fn names_are_reported_in_lower_case() {
    let dir = changed("config.json", "\"ryan\"", "\"Ryan\"");
    let info = Qwen3Loader.info(dir.path()).unwrap();
    assert!(info.voices.contains(&"ryan".to_owned()));
}

#[test]
fn names_the_missing_file() {
    for file in FILES {
        let dir = changed(file, "", "");
        std::fs::remove_file(dir.path().join(file)).unwrap();
        assert!(info_error(dir.path()).contains(file), "{file}");
    }
}

#[test]
fn rejects_unsupported_models() {
    for (file, from, to, expected) in [
        ("config.json", "custom_voice", "base", "tts_model_type"),
        ("config.json", "\"silu\"", "\"gelu\"", "hidden_act"),
        (
            "config.json",
            "\"hidden_size\": 2048",
            "\"hidden_size\": 1024",
            "0.6B",
        ),
        ("config.json", "affine", "mxfp8", "quantization mode"),
        (
            "config.json",
            "codec_eos_token_id",
            "x",
            "codec_eos_token_id",
        ),
        (
            "speech_tokenizer/config.json",
            "1920",
            "960",
            "sample rates",
        ),
    ] {
        let dir = changed(file, from, to);
        let error = info_error(dir.path());
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn load_fails_without_tokenizer() {
    let result = Qwen3Loader.load(Path::new(FIXTURE));
    assert!(matches!(result, Err(EngineError::Load(_))));
}
