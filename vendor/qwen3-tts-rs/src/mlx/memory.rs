// SPDX-License-Identifier: Apache-2.0
//
// Written for the `tts` project in 2026.

//! GPU memory held by MLX, in bytes. The numbers cover the whole process.

use super::ffi;
use super::runtime::set_error_handler;
use std::ffi::c_int;

fn read(get: unsafe extern "C" fn(*mut usize) -> c_int) -> usize {
    set_error_handler();
    let mut bytes = 0;
    // SAFETY: `bytes` outlives the call. It stays 0 if MLX cannot be used at all.
    unsafe { get(&mut bytes) };
    bytes
}

/// Memory in use by arrays.
pub fn active() -> usize {
    read(ffi::mlx_get_active_memory)
}

/// Highest value of [`active`] since the start of the process.
pub fn peak() -> usize {
    read(ffi::mlx_get_peak_memory)
}

/// Returns the cached memory to the system.
pub(crate) fn clear_cache() {
    set_error_handler();
    // SAFETY: takes no arguments; arrays in use are not touched.
    unsafe { ffi::mlx_clear_cache() };
}
