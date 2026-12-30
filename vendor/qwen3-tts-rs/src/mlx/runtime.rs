// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: no fallback to the CPU, errors of MLX calls are returned
// instead of ending the process.

//! Default GPU stream and error reporting.

use super::ffi;
use crate::error::{Error, Result};
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::marker::PhantomData;
use std::sync::{Mutex, Once, PoisonError};
use std::thread::ThreadId;

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static GPU: Stream = Stream::gpu();
}

/// Owned handle of one of MLX's default streams.
pub(super) struct Stream(ffi::mlx_stream);

impl Stream {
    fn gpu() -> Self {
        // SAFETY: takes no arguments; the returned handle is owned by `Self`.
        Self(unsafe { ffi::mlx_default_gpu_stream_new() })
    }

    pub(super) fn cpu() -> Self {
        // SAFETY: takes no arguments; the returned handle is owned by `Self`.
        Self(unsafe { ffi::mlx_default_cpu_stream_new() })
    }

    pub(super) fn raw(&self) -> ffi::mlx_stream {
        self.0
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: the handle came from MLX and is freed only here.
        unsafe { ffi::mlx_stream_free(self.0) };
    }
}

/// The stream every operation runs on. The handle is valid until the thread ends.
pub(super) fn gpu() -> ffi::mlx_stream {
    GPU.with(Stream::raw)
}

/// MLX reports an error on the thread that made the call, right before the call returns.
unsafe extern "C" fn record_error(msg: *const c_char, _data: *mut c_void) {
    let text = if msg.is_null() {
        String::new()
    } else {
        // SAFETY: MLX passes a NUL-terminated string that lives until this function returns.
        unsafe { CStr::from_ptr(msg) }
            .to_string_lossy()
            .into_owned()
    };
    // Fails only while the thread ends, when nobody asks for the error any more.
    let _ = LAST_ERROR.try_with(|last| *last.borrow_mut() = Some(text));
}

/// Without a handler, MLX ends the process when a call fails. With one, the call returns the error.
///
/// This does not cover errors while the GPU executes the work, such as a lack of memory or a
/// timeout. MLX throws those in the completion handler of Metal, on a thread where nobody can catch
/// them, and the process aborts.
pub(super) fn set_error_handler() {
    static HANDLER: Once = Once::new();
    // SAFETY: the handler is a static function and needs no data.
    HANDLER.call_once(|| unsafe {
        ffi::mlx_set_error_handler(Some(record_error), std::ptr::null_mut(), None)
    });
}

/// Thread that uses MLX and how many sessions it has.
static USER: Mutex<Option<(ThreadId, usize)>> = Mutex::new(None);

/// The right to use MLX. It belongs to one thread at a time, because MLX is not safe to use from
/// several; an array must not outlive the session. Starting one opens the GPU, dropping it waits
/// for the GPU and returns the cached memory to the system.
pub(crate) struct Session {
    _not_send: PhantomData<*const ()>,
}

impl Session {
    pub(crate) fn start() -> Result<Self> {
        let thread = std::thread::current().id();
        let mut user = USER.lock().unwrap_or_else(PoisonError::into_inner);
        let sessions = match *user {
            Some((other, _)) if other != thread => {
                return Err(Error::Mlx(
                    "another thread is using MLX, which works with one thread at a time".into(),
                ));
            }
            Some((_, sessions)) => sessions,
            None => 0,
        };
        *user = Some((thread, sessions + 1));
        drop(user);
        let session = Self {
            _not_send: PhantomData,
        };
        init()?;
        Ok(session)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // An error here means that the GPU is not working on anything any more.
        let _ = synchronize();
        super::memory::clear_cache();
        let mut user = USER.lock().unwrap_or_else(PoisonError::into_inner);
        *user = match *user {
            Some((thread, sessions)) if sessions > 1 => Some((thread, sessions - 1)),
            _ => None,
        };
    }
}

fn init() -> Result<()> {
    set_error_handler();
    let mut available = false;
    #[cfg(target_os = "macos")]
    // SAFETY: `available` outlives the call.
    check(unsafe { ffi::mlx_metal_is_available(&mut available) })?;
    #[cfg(not(target_os = "macos"))]
    // SAFETY: `available` outlives the call.
    check(unsafe { ffi::mlx_cuda_is_available(&mut available) })?;
    if !available {
        return Err(Error::Mlx("no GPU available".into()));
    }
    // Opens the device and loads the kernel library, so a problem with either is reported here.
    if gpu().ctx.is_null() {
        return Err(last_error());
    }
    synchronize()
}

/// Waits until the GPU has finished all work.
fn synchronize() -> Result<()> {
    // SAFETY: MLX reports a null stream as an error.
    check(unsafe { ffi::mlx_synchronize(gpu()) })
}

pub(super) fn check(status: c_int) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(last_error())
    }
}

pub(super) fn last_error() -> Error {
    let text = LAST_ERROR.with(|last| last.borrow_mut().take());
    Error::Mlx(text.unwrap_or_else(|| "unknown error".into()))
}
