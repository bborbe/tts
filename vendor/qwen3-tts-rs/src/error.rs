// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: reduced to the errors that can still happen.

//! Error type of the port.

use std::fmt::Display;
use std::path::{Path, PathBuf};

/// Everything that can go wrong while loading or running the model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file of the model is missing, damaged or not supported.
    #[error("{}: {reason}", path.display())]
    Load {
        /// The file.
        path: PathBuf,
        /// What is wrong with it.
        reason: String,
    },
    /// The request does not fit the model.
    #[error("{0}")]
    Input(String),
    /// MLX reported an error.
    #[error("MLX: {0}")]
    Mlx(String),
}

impl Error {
    pub(crate) fn load(path: &Path, reason: impl Display) -> Self {
        Self::Load {
            path: path.to_owned(),
            reason: reason.to_string(),
        }
    }
}

/// Result with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;
