//! The history file: written atomically, read back at startup.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local, TimeDelta};
use serde::{Deserialize, Serialize};

use crate::message::{Message, Status};

/// How long a finished message stays available.
pub const RETENTION: TimeDelta = TimeDelta::hours(24);

#[derive(Serialize, Deserialize)]
struct Document {
    messages: Vec<Message>,
}

pub struct History {
    path: PathBuf,
}

impl History {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            path: data_dir.join("history.json"),
        }
    }

    /// Reads the messages of the last run. Whatever was unfinished then is cancelled now.
    pub fn load(&self, now: DateTime<Local>) -> Vec<Message> {
        let mut messages = match self.read() {
            Ok(messages) => messages,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Vec::new(),
            Err(error) => {
                self.set_aside(&error);
                return Vec::new();
            }
        };
        for message in &mut messages {
            if !message.status.is_finished() {
                message.status = Status::Cancelled;
            }
            message.completed_at.get_or_insert(now);
        }
        messages.retain(|m| !is_expired(m, now));
        messages
    }

    pub fn save(&self, messages: Vec<Message>) -> io::Result<()> {
        let bytes = serde_json::to_vec(&Document { messages })?;
        let temporary = self.path.with_extension("json.tmp");
        let mut file = File::create(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, &self.path)
    }

    fn read(&self) -> io::Result<Vec<Message>> {
        let bytes = fs::read(&self.path)?;
        let document: Document = serde_json::from_slice(&bytes)?;
        Ok(document.messages)
    }

    fn set_aside(&self, reason: &io::Error) {
        let corrupt = self.path.with_extension("json.corrupt");
        log::error!(
            "cannot read {}, starting with an empty history and keeping the old file as {}: {reason}",
            self.path.display(),
            corrupt.display()
        );
        if let Err(error) = fs::rename(&self.path, &corrupt) {
            log::error!("cannot rename {}: {error}", self.path.display());
        }
    }
}

pub fn is_expired(message: &Message, now: DateTime<Local>) -> bool {
    message
        .completed_at
        .is_some_and(|completed| now - completed >= RETENTION)
}
