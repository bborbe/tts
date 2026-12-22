// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: module list reduced.

//! Safe wrapper around the parts of Apple MLX that the model needs.
//!
//! All work runs on the GPU. Arrays are lazy: an operation only records what to compute, and
//! [`eval`] or reading the data runs it.

mod array;
mod ffi;
mod io;
pub mod memory;
mod runtime;

pub(crate) use array::{async_eval, eval, Array, Mask};
pub(crate) use ffi::mlx_dtype as Dtype;
pub(crate) use io::load_safetensors;
pub(crate) use runtime::{init, synchronize};
