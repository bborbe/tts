//! The configuration file. Every problem is reported with the key it concerns.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use speech::{EngineLoader, ModelInfo};
use yaml_rust2::yaml::Hash;
use yaml_rust2::{Yaml, YamlLoader};

/// The only supported engine.
pub const ENGINE: &str = "qwen3";

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub data_dir: PathBuf,
    pub engine: EngineConfig,
    pub sample_rate: u32,
    pub lead_silence: Duration,
    pub save_wav: bool,
    pub simplify_punctuation: bool,
    pub stream: bool,
    pub streaming_interval: f32,
    pub streaming_warmup_seconds: f64,
    /// `None` keeps the model in memory.
    pub idle_unload: Option<Duration>,
    pub normalize: Option<Normalize>,
    pub speed: f64,
    pub duck: Option<DuckConfig>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    pub name: String,
    pub model: PathBuf,
    pub info: ModelInfo,
    pub language: String,
    pub default_voice: String,
    /// Empty means no restriction.
    pub allowed_voices: Vec<String>,
    pub temperature: f32,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normalize {
    pub target_lufs: f64,
    pub true_peak_ceiling_db: f64,
    pub min_duration_seconds: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DuckConfig {
    pub socket: PathBuf,
    pub level: f64,
    pub fade_down_ms: u64,
    pub fade_up_ms: u64,
    pub hold: Duration,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ConfigError(String);

type Result<T> = std::result::Result<T, ConfigError>;

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(ConfigError(message.into()))
}

/// The parts of the environment that decide where the configuration comes from.
#[derive(Debug, Clone, Default)]
pub struct Environment {
    pub tts_config: Option<PathBuf>,
    pub xdg_config_home: Option<PathBuf>,
    pub home: Option<PathBuf>,
    pub current_dir: PathBuf,
}

impl Environment {
    pub fn from_process() -> std::io::Result<Self> {
        let var = |name| {
            env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        Ok(Self {
            tts_config: var("TTS_CONFIG"),
            xdg_config_home: var("XDG_CONFIG_HOME"),
            home: var("HOME"),
            current_dir: env::current_dir()?,
        })
    }

    /// Finds the configuration file.
    pub fn locate(&self) -> Result<PathBuf> {
        if let Some(path) = &self.tts_config {
            let path = self.current_dir.join(self.expand(path)?);
            return if path.is_file() {
                Ok(path)
            } else {
                err(format!(
                    "TTS_CONFIG names a missing file: {}",
                    path.display()
                ))
            };
        }
        let base = self
            .xdg_config_home
            .clone()
            .or_else(|| self.home.as_ref().map(|h| h.join(".config")));
        let candidates: Vec<PathBuf> = base
            .map(|b| b.join("tts/config.yaml"))
            .into_iter()
            .chain([PathBuf::from("config.yaml")])
            .map(|p| self.current_dir.join(p))
            .collect();
        match candidates.iter().find(|p| p.is_file()) {
            Some(path) => Ok(path.clone()),
            None => {
                let searched: Vec<_> = candidates.iter().map(|p| p.display().to_string()).collect();
                err(format!(
                    "no configuration file found, searched: {}",
                    searched.join(", ")
                ))
            }
        }
    }

    fn expand(&self, path: &Path) -> Result<PathBuf> {
        match (path.strip_prefix("~"), &self.home) {
            (Ok(rest), Some(home)) => Ok(home.join(rest)),
            (Ok(_), None) => err(format!(
                "cannot expand '{}': HOME is not set",
                path.display()
            )),
            (Err(_), _) => Ok(path.to_owned()),
        }
    }
}

impl Config {
    pub fn load(path: &Path, environment: &Environment, loader: &dyn EngineLoader) -> Result<Self> {
        let in_file = |message: String| ConfigError(format!("{}: {message}", path.display()));
        let source = fs::read_to_string(path).map_err(|e| in_file(e.to_string()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        Self::parse(&source, base, environment, loader).map_err(|e| in_file(e.0))
    }

    /// `base` is the directory relative paths belong to.
    pub fn parse(
        source: &str,
        base: &Path,
        environment: &Environment,
        loader: &dyn EngineLoader,
    ) -> Result<Self> {
        let documents = YamlLoader::load_from_str(source)
            .map_err(|e| ConfigError(format!("not valid YAML: {e}")))?;
        let [Yaml::Hash(root)] = documents.as_slice() else {
            return err("the file must hold one YAML map");
        };
        if root.contains_key(&Yaml::String("allowed_voices".into())) {
            return err(format!(
                "'allowed_voices' belongs inside an engine, as 'engines.{ENGINE}.allowed_voices'"
            ));
        }
        let root = Section::new(root, "", &ROOT_KEYS)?;
        let path = |value: &Yaml| {
            let expanded = environment
                .expand(Path::new(&string(value)?))
                .map_err(|e| e.0)?;
            Ok(base.join(expanded))
        };

        let host = root.required("host", string)?;
        let port = root.required("port", integer(0..=u16::MAX.into()))? as u16;
        let data_dir = root.required("data_dir", path)?;
        let default_voice = root.required("default_voice", string)?.to_lowercase();
        let engine = parse_engine(&root, &default_voice, path, loader)?;
        let sample_rate = root.required("sample_rate", integer(1..=u32::MAX.into()))? as u32;
        if sample_rate != engine.info.sample_rate {
            return err(format!(
                "'sample_rate' must be {}, the rate of the model, not {sample_rate}",
                engine.info.sample_rate
            ));
        }
        let warmup = root.required(
            "streaming_warmup_seconds",
            number("0 or more", |n| n >= 0.0),
        )?;

        Ok(Self {
            host,
            port,
            data_dir,
            engine,
            sample_rate,
            lead_silence: Duration::from_millis(
                root.required("lead_silence_ms", integer(0..=60_000))?,
            ),
            save_wav: root.required("save_wav", boolean)?,
            simplify_punctuation: root.required("simplify_punctuation", boolean)?,
            stream: root.required("stream", boolean)?,
            streaming_interval: root
                .required("streaming_interval", number("greater than 0", |n| n > 0.0))?
                as f32,
            streaming_warmup_seconds: warmup,
            idle_unload: match root.optional("idle_unload_seconds", integer(0..=MAX_SECONDS))? {
                Some(0) => None,
                seconds => Some(Duration::from_secs(seconds.unwrap_or(600))),
            },
            normalize: parse_normalize(&root)?,
            speed: root
                .optional(
                    "speed",
                    number("0.25 to 4.0", |n| (0.25..=4.0).contains(&n)),
                )?
                .unwrap_or(1.0),
            duck: parse_duck(&root, path)?,
        })
    }
}

/// Large enough for everyone, small enough to add to a clock reading.
const MAX_SECONDS: u64 = u32::MAX as u64;

const ROOT_KEYS: [&str; 20] = [
    "host",
    "port",
    "data_dir",
    "default_engine",
    "engines",
    "default_voice",
    "sample_rate",
    "lead_silence_ms",
    "save_wav",
    "simplify_punctuation",
    "stream",
    "streaming_interval",
    "streaming_warmup_seconds",
    "idle_unload_seconds",
    "normalize_audio",
    "target_lufs",
    "true_peak_ceiling_db",
    "min_duration_seconds",
    "speed",
    "duck",
];

fn parse_engine(
    root: &Section<'_>,
    default_voice: &str,
    path: impl Fn(&Yaml) -> Parsed<PathBuf>,
    loader: &dyn EngineLoader,
) -> Result<EngineConfig> {
    let engines = root.required("engines", map)?;
    if let Some(name) = engines.keys().find(|k| k.as_str() != Some(ENGINE)) {
        return err(format!(
            "unknown engine {} in 'engines'. Supported engines: {ENGINE}",
            show(name)
        ));
    }
    let Some(settings) = engines.get(&Yaml::String(ENGINE.into())) else {
        return err(format!("'engines' is empty. Supported engines: {ENGINE}"));
    };
    if let Some(name) = root.optional("default_engine", string)? {
        if name != ENGINE {
            return err(format!(
                "'default_engine' is '{name}', which is not in 'engines'. Configured engines: {ENGINE}"
            ));
        }
    }

    let prefix = format!("engines.{ENGINE}.");
    let settings = map(settings).map_err(|e| ConfigError(format!("'engines.{ENGINE}' {e}")))?;
    let section = Section::new(
        &settings,
        &prefix,
        &[
            "model",
            "language",
            "default_voice",
            "allowed_voices",
            "temperature",
            "seed",
        ],
    )?;
    let model = section.required("model", path)?;
    let info = loader.info(&model).map_err(|e| {
        ConfigError(format!(
            "'{prefix}model' is not usable ({}): {e}",
            model.display()
        ))
    })?;
    let check_voice = |key: &str, voice: &str| {
        if info.voices.iter().any(|v| v == voice) {
            return Ok(());
        }
        err(format!(
            "'{key}' holds the unknown voice '{voice}'. Available voices: {}",
            info.voices.join(", ")
        ))
    };

    let language = section.required("language", string)?.to_lowercase();
    if language != "auto" && !info.languages.contains(&language) {
        return err(format!(
            "'{prefix}language' does not accept '{language}'. Accepted values: auto, {}",
            info.languages.join(", ")
        ));
    }
    check_voice("default_voice", default_voice)?;
    let own_default = section
        .optional("default_voice", string)?
        .map(|v| v.to_lowercase());
    if let Some(voice) = &own_default {
        check_voice(&format!("{prefix}default_voice"), voice)?;
    }
    let allowed_voices: Vec<String> = section
        .optional("allowed_voices", strings)?
        .unwrap_or_default()
        .iter()
        .map(|v| v.to_lowercase())
        .collect();
    for voice in &allowed_voices {
        check_voice(&format!("{prefix}allowed_voices"), voice)?;
    }
    let temperature = section
        .optional(
            "temperature",
            number("greater than 0 and at most 2", |n| n > 0.0 && n <= 2.0),
        )?
        .unwrap_or(0.9) as f32;
    let seed = section.optional("seed", integer(0..=u64::MAX))?;

    Ok(EngineConfig {
        name: ENGINE.into(),
        model,
        language,
        default_voice: own_default.unwrap_or_else(|| default_voice.to_owned()),
        allowed_voices,
        temperature,
        seed,
        info,
    })
}

fn parse_normalize(root: &Section<'_>) -> Result<Option<Normalize>> {
    let enabled = root.required("normalize_audio", boolean)?;
    let target_lufs = root.when(enabled, "target_lufs", number("negative", |n| n < 0.0))?;
    let ceiling = root.when(
        enabled,
        "true_peak_ceiling_db",
        number("0 or less", |n| n <= 0.0),
    )?;
    let min_duration = root.when(
        enabled,
        "min_duration_seconds",
        number("0 or more", |n| n >= 0.0),
    )?;
    Ok(match (enabled, target_lufs, ceiling, min_duration) {
        (true, Some(target_lufs), Some(true_peak_ceiling_db), Some(min_duration_seconds)) => {
            Some(Normalize {
                target_lufs,
                true_peak_ceiling_db,
                min_duration_seconds,
            })
        }
        _ => None,
    })
}

fn parse_duck(
    root: &Section<'_>,
    path: impl Fn(&Yaml) -> Parsed<PathBuf>,
) -> Result<Option<DuckConfig>> {
    let Some(settings) = root.optional("duck", map)? else {
        return Ok(None);
    };
    let section = Section::new(
        &settings,
        "duck.",
        &[
            "enabled",
            "socket",
            "level",
            "fade_down_ms",
            "fade_up_ms",
            "hold_ms",
        ],
    )?;
    let enabled = section.required("enabled", boolean)?;
    let socket = section.when(enabled, "socket", path)?;
    let level = section.when(
        enabled,
        "level",
        number("0.0 to 1.0", |n| (0.0..=1.0).contains(&n)),
    )?;
    let fade_down = section.when(enabled, "fade_down_ms", integer(0..=5000))?;
    let fade_up = section.when(enabled, "fade_up_ms", integer(0..=5000))?;
    let hold = section.when(enabled, "hold_ms", integer(0..=60_000))?;
    Ok(match (enabled, socket, level, fade_down, fade_up, hold) {
        (true, Some(socket), Some(level), Some(fade_down_ms), Some(fade_up_ms), Some(hold)) => {
            Some(DuckConfig {
                socket,
                level,
                fade_down_ms,
                fade_up_ms,
                hold: Duration::from_millis(hold),
            })
        }
        _ => None,
    })
}

/// One map of the file. Only known keys are allowed in it.
struct Section<'a> {
    map: &'a Hash,
    prefix: &'a str,
}

impl<'a> Section<'a> {
    fn new(map: &'a Hash, prefix: &'a str, keys: &[&str]) -> Result<Self> {
        for key in map.keys() {
            if !key.as_str().is_some_and(|k| keys.contains(&k)) {
                let name = key.as_str().map_or_else(|| show(key), str::to_owned);
                return err(format!("unknown key '{prefix}{name}'"));
            }
        }
        Ok(Self { map, prefix })
    }

    /// A key without a value counts as absent.
    fn optional<T>(&self, key: &str, parse: impl Fn(&Yaml) -> Parsed<T>) -> Result<Option<T>> {
        match self.map.get(&Yaml::String(key.into())) {
            None | Some(Yaml::Null) => Ok(None),
            Some(value) => parse(value)
                .map(Some)
                .map_err(|problem| ConfigError(format!("'{}{key}' {problem}", self.prefix))),
        }
    }

    fn required<T>(&self, key: &str, parse: impl Fn(&Yaml) -> Parsed<T>) -> Result<T> {
        match self.optional(key, parse)? {
            Some(value) => Ok(value),
            None => err(format!("missing required key '{}{key}'", self.prefix)),
        }
    }

    /// Required if `needed`, but checked in any case.
    fn when<T>(
        &self,
        needed: bool,
        key: &str,
        parse: impl Fn(&Yaml) -> Parsed<T>,
    ) -> Result<Option<T>> {
        if needed {
            self.required(key, parse).map(Some)
        } else {
            self.optional(key, parse)
        }
    }
}

/// The error continues a sentence that starts with the key.
type Parsed<T> = std::result::Result<T, String>;

fn string(value: &Yaml) -> Parsed<String> {
    match value.as_str() {
        Some(text) if !text.trim().is_empty() => Ok(text.to_owned()),
        _ => Err(format!("must be a text, not {}", show(value))),
    }
}

fn strings(value: &Yaml) -> Parsed<Vec<String>> {
    match value {
        Yaml::Array(items) => items.iter().map(string).collect(),
        _ => Err(format!("must be a list, not {}", show(value))),
    }
}

fn boolean(value: &Yaml) -> Parsed<bool> {
    value
        .as_bool()
        .ok_or_else(|| format!("must be true or false, not {}", show(value)))
}

fn map(value: &Yaml) -> Parsed<Hash> {
    value
        .as_hash()
        .cloned()
        .ok_or_else(|| format!("must be a map, not {}", show(value)))
}

fn integer(range: std::ops::RangeInclusive<u64>) -> impl Fn(&Yaml) -> Parsed<u64> {
    move |value| {
        value
            .as_i64()
            .and_then(|n| u64::try_from(n).ok())
            .filter(|n| range.contains(n))
            .ok_or_else(|| {
                let limit = if *range.end() == u64::MAX {
                    format!("a whole number, {} or more", range.start())
                } else {
                    format!("a whole number from {} to {}", range.start(), range.end())
                };
                format!("must be {limit}, not {}", show(value))
            })
    }
}

fn number(rule: &'static str, valid: impl Fn(f64) -> bool) -> impl Fn(&Yaml) -> Parsed<f64> {
    move |value| {
        let number = match value {
            Yaml::Integer(n) => Some(*n as f64),
            Yaml::Real(_) => value.as_f64(),
            _ => None,
        };
        number
            .filter(|n| n.is_finite() && valid(*n))
            .ok_or_else(|| format!("must be a number, {rule}, not {}", show(value)))
    }
}

fn show(value: &Yaml) -> String {
    match value {
        Yaml::String(text) | Yaml::Real(text) => format!("'{text}'"),
        Yaml::Integer(n) => n.to_string(),
        Yaml::Boolean(b) => b.to_string(),
        Yaml::Null => "nothing".into(),
        Yaml::Array(_) => "a list".into(),
        Yaml::Hash(_) => "a map".into(),
        Yaml::Alias(_) | Yaml::BadValue => "an unreadable value".into(),
    }
}
