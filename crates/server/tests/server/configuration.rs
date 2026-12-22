//! Section 2.

use std::fs;
use std::path::Path;
use std::time::Duration;

use tts_server::config::{Config, Environment};
use tts_server::fake::FakeLoader;

use crate::support::yaml;

const ENGINE: &str = "engines";
const DUCK: &str = "duck";

fn parse(changes: &[(&str, &str)]) -> Result<Config, String> {
    let environment = Environment {
        home: Some("/home/me".into()),
        ..Environment::default()
    };
    Config::parse(
        &yaml(changes),
        Path::new("/etc/tts"),
        &environment,
        &FakeLoader::default(),
    )
    .map_err(|e| e.to_string())
}

/// The error must contain every given part.
#[track_caller]
fn assert_error(changes: &[(&str, &str)], parts: &[&str]) {
    let error = parse(changes).expect_err(&format!("{changes:?} should be refused"));
    for part in parts {
        assert!(
            error.contains(part),
            "{changes:?}: '{part}' not in: {error}"
        );
    }
}

#[test]
fn reads_all_values() {
    let config = parse(&[
        (
            ENGINE,
            "{qwen3: {model: ~/models/q, language: GERMAN, default_voice: Ryan, \
             allowed_voices: [Ryan, serena], temperature: 0.7, seed: 42}}",
        ),
        ("default_engine", "qwen3"),
        ("lead_silence_ms", "250"),
        ("idle_unload_seconds", "30"),
        ("normalize_audio", "true"),
        ("target_lufs", "-18"),
        ("true_peak_ceiling_db", "-1.5"),
        ("min_duration_seconds", "0.5"),
        ("speed", "1.25"),
        (
            DUCK,
            "{enabled: true, socket: ~/duck.sock, level: 0.2, fade_down_ms: 100, \
             fade_up_ms: 400, hold_ms: 800}",
        ),
    ])
    .unwrap();
    assert_eq!((config.host.as_str(), config.port), ("127.0.0.1", 0));
    assert_eq!(config.data_dir, Path::new("/etc/tts/data"));
    assert_eq!(config.engine.model, Path::new("/home/me/models/q"));
    assert_eq!(config.engine.language, "german");
    assert_eq!(config.engine.default_voice, "ryan");
    assert_eq!(config.engine.allowed_voices, ["ryan", "serena"]);
    assert_eq!(config.engine.temperature, 0.7);
    assert_eq!(config.engine.seed, Some(42));
    assert_eq!(config.lead_silence, Duration::from_millis(250));
    assert_eq!(config.idle_unload, Some(Duration::from_secs(30)));
    assert_eq!(config.normalize.unwrap().true_peak_ceiling_db, -1.5);
    assert_eq!(config.speed, 1.25);
    let duck = config.duck.unwrap();
    assert_eq!(duck.socket, Path::new("/home/me/duck.sock"));
    assert_eq!(duck.hold, Duration::from_millis(800));
}

#[test]
fn applies_the_documented_defaults() {
    let config = parse(&[
        (ENGINE, "{qwen3: {model: /m, language: auto}}"),
        ("speed", ""),
    ])
    .unwrap();
    assert_eq!(config.engine.default_voice, "serena");
    assert_eq!(config.engine.temperature, 0.9);
    assert_eq!(config.engine.seed, None);
    assert!(config.engine.allowed_voices.is_empty());
    assert_eq!(config.idle_unload, Some(Duration::from_secs(600)));
    assert_eq!(config.speed, 1.0);
    assert!(config.duck.is_none());
    assert!(config.normalize.is_none());
    let forever = parse(&[("idle_unload_seconds", "0")]).unwrap();
    assert_eq!(forever.idle_unload, None);
}

#[test]
fn names_every_missing_key() {
    for key in [
        "host",
        "port",
        "data_dir",
        "engines",
        "default_voice",
        "sample_rate",
        "lead_silence_ms",
        "save_wav",
        "simplify_punctuation",
        "stream",
        "streaming_interval",
        "streaming_warmup_seconds",
        "normalize_audio",
    ] {
        assert_error(&[(key, "")], &["missing required key", &format!("'{key}'")]);
    }
    assert_error(
        &[(ENGINE, "{qwen3: {language: auto}}")],
        &["engines.qwen3.model"],
    );
    assert_error(
        &[(ENGINE, "{qwen3: {model: m}}")],
        &["engines.qwen3.language"],
    );
}

#[test]
fn some_keys_are_required_only_in_context() {
    let normalize = [
        ("normalize_audio", "true"),
        ("target_lufs", "-20"),
        ("true_peak_ceiling_db", "-1"),
        ("min_duration_seconds", "1"),
    ];
    assert!(parse(&normalize).unwrap().normalize.is_some());
    for missing in 1..normalize.len() {
        let mut changes = normalize.to_vec();
        let (key, _) = changes.remove(missing);
        assert_error(&changes, &["missing required key", key]);
    }

    assert!(parse(&[(DUCK, "{enabled: false}")]).unwrap().duck.is_none());
    assert_error(&[(DUCK, "{level: 0.2}")], &["duck.enabled"]);
    let settings = [
        "socket: s",
        "level: 0.2",
        "fade_down_ms: 1",
        "fade_up_ms: 1",
        "hold_ms: 1",
    ];
    for missing in 0..settings.len() {
        let mut given = settings.to_vec();
        let key = given.remove(missing).split(':').next().unwrap();
        let section = format!("{{enabled: true, {}}}", given.join(", "));
        assert_error(&[(DUCK, &section)], &[&format!("duck.{key}")]);
    }
}

#[test]
fn refuses_unknown_keys() {
    assert_error(&[("prot", "1")], &["unknown key", "'prot'"]);
    assert_error(
        &[(ENGINE, "{qwen3: {model: m, language: auto, speed: 2}}")],
        &["unknown key", "engines.qwen3.speed"],
    );
    assert_error(&[(DUCK, "{enabled: false, lvl: 1}")], &["duck.lvl"]);
    assert_error(
        &[("allowed_voices", "[serena]")],
        &["allowed_voices", "inside an engine"],
    );
}

#[test]
fn refuses_invalid_values() {
    for (key, value) in [
        ("host", "7"),
        ("port", "70000"),
        ("port", "'80'"),
        ("sample_rate", "48000"),
        ("lead_silence_ms", "-1"),
        ("save_wav", "1"),
        ("simplify_punctuation", "'yes'"),
        ("stream", "maybe"),
        ("streaming_interval", "0"),
        ("streaming_interval", ".nan"),
        ("streaming_warmup_seconds", "-0.1"),
        ("idle_unload_seconds", "-5"),
        ("normalize_audio", "on please"),
        ("target_lufs", "0"),
        ("true_peak_ceiling_db", "0.1"),
        ("min_duration_seconds", "-1"),
        ("speed", "0.2"),
        ("speed", "4.1"),
        ("duck", "yes"),
    ] {
        assert_error(&[(key, value)], &[&format!("'{key}'")]);
    }
    for (setting, value) in [
        ("temperature", "0"),
        ("temperature", "2.1"),
        ("seed", "-1"),
        ("seed", "1.5"),
        ("allowed_voices", "serena"),
    ] {
        let engine = format!("{{qwen3: {{model: m, language: auto, {setting}: {value}}}}}");
        assert_error(&[(ENGINE, &engine)], &[&format!("engines.qwen3.{setting}")]);
    }
    for (setting, value) in [
        ("level", "1.1"),
        ("fade_down_ms", "5001"),
        ("fade_up_ms", "-1"),
        ("hold_ms", "60001"),
    ] {
        let duck = format!("{{enabled: false, {setting}: {value}}}");
        assert_error(&[(DUCK, &duck)], &[&format!("duck.{setting}")]);
    }
}

#[test]
fn errors_list_the_accepted_names() {
    assert_error(
        &[(ENGINE, "{qwen3: {model: m, language: auto}, voxtral: {}}")],
        &["voxtral", "Supported engines: qwen3"],
    );
    assert_error(&[(ENGINE, "{}")], &["Supported engines: qwen3"]);
    assert_error(&[("default_engine", "other")], &["default_engine", "qwen3"]);
    assert_error(
        &[(ENGINE, "{qwen3: {model: m, language: klingon}}")],
        &["klingon", "auto, english, german"],
    );
    assert_error(
        &[("default_voice", "nobody")],
        &["'default_voice'", "nobody", "aiden, ryan, serena"],
    );
    assert_error(
        &[(
            ENGINE,
            "{qwen3: {model: m, language: auto, default_voice: x}}",
        )],
        &["engines.qwen3.default_voice", "aiden, ryan, serena"],
    );
    assert_error(
        &[(
            ENGINE,
            "{qwen3: {model: m, language: auto, allowed_voices: [ryan, x]}}",
        )],
        &["engines.qwen3.allowed_voices", "'x'"],
    );
}

#[test]
fn refuses_files_that_are_no_map() {
    for source in ["", "- a", "a: [", "a: 1\na: 2"] {
        let result = Config::parse(
            source,
            Path::new("/"),
            &Environment::default(),
            &FakeLoader::default(),
        );
        assert!(result.is_err(), "{source:?}");
    }
}

#[test]
fn takes_the_first_file_that_exists() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "").unwrap();
        path
    };
    let mut environment = Environment {
        home: Some(dir.path().join("home")),
        current_dir: dir.path().join("work"),
        ..Environment::default()
    };
    let error = environment.locate().unwrap_err().to_string();
    assert!(error.contains("home/.config/tts/config.yaml"), "{error}");
    assert!(error.contains("work/config.yaml"), "{error}");

    let local = file("work/config.yaml");
    assert_eq!(environment.locate().unwrap(), local);
    let home = file("home/.config/tts/config.yaml");
    assert_eq!(environment.locate().unwrap(), home);
    let xdg = file("xdg/tts/config.yaml");
    environment.xdg_config_home = Some(dir.path().join("xdg"));
    assert_eq!(environment.locate().unwrap(), xdg);

    environment.tts_config = Some(dir.path().join("missing.yaml"));
    let error = environment.locate().unwrap_err().to_string();
    assert!(error.contains("missing.yaml"), "{error}");
    let named = file("home/named.yaml");
    environment.tts_config = Some("~/named.yaml".into());
    assert_eq!(environment.locate().unwrap(), named);
}

#[test]
fn the_example_is_valid_and_shows_every_key() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.example.yaml");
    let source = fs::read_to_string(&path).unwrap();
    let environment = Environment {
        home: Some("/home/me".into()),
        ..Environment::default()
    };
    let config = Config::load(&path, &environment, &FakeLoader::default()).unwrap();
    assert_eq!((config.host.as_str(), config.port), ("127.0.0.1", 12001));

    let spec = include_str!("../../../../docs/spec.md");
    let documented = spec
        .lines()
        .filter(|l| l.starts_with("| `"))
        .take_while(|l| !l.contains("`queued`"))
        .flat_map(|l| l.split('|').nth(1).unwrap().split('`').skip(1).step_by(2));
    for key in documented {
        let name = key.rsplit('.').next().unwrap();
        assert!(
            source.contains(&format!("{name}:")),
            "{key} is not in the example"
        );
    }
}
