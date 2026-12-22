//! Log lines on stderr: timestamp, level, message.

use chrono::{Local, SecondsFormat};
use log::{LevelFilter, Log, Metadata, Record};

struct Stderr;

impl Log for Stderr {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        let target = metadata.target();
        target.starts_with("tts") || target.starts_with("engine")
    }

    fn log(&self, record: &Record<'_>) {
        if self.enabled(record.metadata()) {
            let time = Local::now().to_rfc3339_opts(SecondsFormat::Millis, false);
            eprintln!("{time} {:<5} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

/// `level` is a name such as `debug`; anything else means `info`.
pub fn init(level: Option<&str>) {
    let level = level
        .and_then(|l| l.parse().ok())
        .unwrap_or(LevelFilter::Info);
    if log::set_logger(&Stderr).is_ok() {
        log::set_max_level(level);
    }
}
