//! Lowers other applications through the helper while speech plays.

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use crate::config::DuckConfig;

const TIMEOUT: Duration = Duration::from_secs(2);
const UNDUCK: &str = "unduck";

/// Delivers one command line to the helper.
pub trait DuckLink: Send {
    fn send(&mut self, line: &str) -> Result<(), String>;
}

pub struct SocketLink {
    pub path: PathBuf,
    /// The helper answers `unduck` only after this time.
    pub fade_up: Duration,
}

impl DuckLink for SocketLink {
    fn send(&mut self, line: &str) -> Result<(), String> {
        let failed = |reason: &str| Err(format!("{}: {reason}", self.path.display()));
        let timeout = match line {
            UNDUCK => TIMEOUT + self.fade_up,
            _ => TIMEOUT,
        };
        match exchange(&self.path, line, timeout) {
            Err(error) => failed(&error.to_string()),
            Ok(reply) if reply.is_empty() || reply.starts_with("error") => {
                failed(&format!("unexpected answer '{reply}'"))
            }
            Ok(_) => Ok(()),
        }
    }
}

fn exchange(path: &Path, line: &str, timeout: Duration) -> io::Result<String> {
    let deadline = Instant::now() + timeout;
    let mut stream = UnixStream::connect(path)?;
    stream.set_write_timeout(Some(timeout))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.write_all(format!("{line}\n").as_bytes())?;
    let mut reply = Vec::new();
    let mut buffer = [0; 256];
    while !reply.contains(&b'\n') && reply.len() < 4096 {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        // macOS refuses this once the other side has closed. Then nothing can block any more, and
        // what it sent before can still be read.
        let _ = stream.set_read_timeout(Some(left));
        match stream.read(&mut buffer)? {
            0 => break,
            count => reply.extend_from_slice(&buffer[..count]),
        }
    }
    Ok(String::from_utf8_lossy(&reply).trim().to_owned())
}

/// Sends the lines in order until the player is gone.
pub fn run(lines: &Receiver<String>, link: &mut dyn DuckLink) {
    let mut failing = false;
    while let Ok(mut line) = lines.recv() {
        if failing {
            // Do not work off old commands one timeout at a time; only the last one matters.
            line = lines.try_iter().last().unwrap_or(line);
        }
        match link.send(&line) {
            Ok(()) => failing = false,
            Err(reason) if failing => log::debug!("ducking still fails: {reason}"),
            Err(reason) => {
                log::warn!("cannot duck other audio: {reason}");
                failing = true;
            }
        }
    }
}

/// Decides when to duck. Belongs to the player; never blocks.
pub struct Ducker {
    settings: Option<Settings>,
    unduck_at: Option<Duration>,
}

struct Settings {
    lines: Sender<String>,
    duck: String,
    hold: Duration,
}

impl Ducker {
    pub fn disabled() -> Self {
        Self {
            settings: None,
            unduck_at: None,
        }
    }

    pub fn new(config: &DuckConfig, lines: Sender<String>) -> Self {
        let duck = format!(
            "duck {} {} {} {}",
            config.level,
            config.fade_down_ms,
            config.fade_up_ms,
            std::process::id()
        );
        Self {
            settings: Some(Settings {
                lines,
                duck,
                hold: config.hold,
            }),
            unduck_at: None,
        }
    }

    /// Speech starts or goes on.
    pub fn duck(&mut self) {
        self.unduck_at = None;
        self.send(|s| s.duck.clone());
    }

    /// Speech is paused, or the server stops.
    pub fn unduck_now(&mut self) {
        self.unduck_at = None;
        self.send(|_| UNDUCK.into());
    }

    /// A message that was heard until now has ended.
    pub fn unduck_later(&mut self, now: Duration) {
        self.unduck_at = self.settings.as_ref().map(|s| now + s.hold);
        self.tick(now);
    }

    /// Does what has become due.
    pub fn tick(&mut self, now: Duration) {
        if self.unduck_at.is_some_and(|at| at <= now) {
            self.unduck_now();
        }
    }

    pub fn deadline(&self) -> Option<Duration> {
        self.unduck_at
    }

    fn send(&self, line: impl Fn(&Settings) -> String) {
        if let Some(settings) = &self.settings {
            // Fails only if the ducking thread is gone, and then nobody can be told.
            let _ = settings.lines.send(line(settings));
        }
    }
}
