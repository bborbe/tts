// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: reduced to speech with the preset voices on Apple MLX.

//! Inference for the Qwen3-TTS CustomVoice models on Apple MLX.
//!
//! This is a reduced and modified copy of <https://github.com/second-state/qwen3_tts_rs>. It works
//! on token ids; turning text into tokens is up to the caller.

#![warn(missing_docs)]

pub mod config;
mod error;
mod layers;
mod mlx;
mod synthesis;
mod talker;
mod vocoder;
mod weights;

pub use error::{Error, Result};
pub use mlx::memory;
pub use synthesis::{End, Model};
pub use talker::{Prompt, Sampling};
