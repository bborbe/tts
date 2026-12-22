//! A message and its public form.

use std::path::PathBuf;

use chrono::{DateTime, Local, SecondsFormat};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Queued,
    Loading,
    Playing,
    Paused,
    Completed,
    Cancelled,
    Error,
}

impl Status {
    pub fn is_waiting(self) -> bool {
        matches!(self, Self::Queued | Self::Loading)
    }

    pub fn is_current(self) -> bool {
        matches!(self, Self::Playing | Self::Paused)
    }

    pub fn is_finished(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Error)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub status: Status,
    pub text: String,
    pub engine: String,
    pub voice: String,
    pub instruct: Option<String>,
    pub sender: Option<String>,
    pub session_id: Option<String>,
    pub replay: bool,
    pub audio_file: Option<PathBuf>,
    pub error: Option<String>,
    /// Absent in history files of versions up to 0.2.1.
    pub accepted_at: Option<DateTime<Local>>,
    pub completed_at: Option<DateTime<Local>>,
}

impl Message {
    /// The message object of the REST API.
    pub fn to_json(&self, jump_pane: Option<u64>) -> Value {
        json!({
            "message_id": self.id,
            "status": self.status,
            "text": self.text,
            "audio_file": self.audio_file.as_ref().map(|p| p.to_string_lossy()),
            "error": self.error,
            "engine": self.engine,
            "sender": self.sender,
            "voice": self.voice,
            "session_id": self.session_id,
            "accepted_at": self
                .accepted_at
                .map(|time| time.to_rfc3339_opts(SecondsFormat::Secs, false)),
            // A string, because clients of the previous server expect one.
            "jump_pane": jump_pane.map(|pane| pane.to_string()),
        })
    }
}
