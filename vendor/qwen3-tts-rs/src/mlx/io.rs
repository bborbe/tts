// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: checks the length of the file, reports read errors.

//! Loading of safetensors files.

use super::array::Array;
use super::ffi;
use super::runtime::{check, last_error, Stream};
use crate::error::{Error, Result};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Opens a file. The tensors are read when they are first computed.
pub(crate) fn load_safetensors(path: &Path) -> Result<HashMap<String, Array>> {
    check_length(path)?;
    let file = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| Error::load(path, "the path contains a NUL byte"))?;
    // MLX can only read files on the CPU.
    let cpu = Stream::cpu();
    let mut tensors = ffi::mlx_map_string_to_array::NULL;
    let mut metadata = ffi::mlx_map_string_to_string::NULL;
    // SAFETY: all pointers are valid during the call, which stores two owned handles.
    let status =
        unsafe { ffi::mlx_load_safetensors(&mut tensors, &mut metadata, file.as_ptr(), cpu.raw()) };
    let result = check(status).and_then(|()| collect(tensors));
    // SAFETY: both handles are owned here and not used afterwards; freeing null is a no-op.
    unsafe {
        ffi::mlx_map_string_to_array_free(tensors);
        ffi::mlx_map_string_to_string_free(metadata);
    }
    result.map_err(|e| Error::load(path, e))
}

fn collect(tensors: ffi::mlx_map_string_to_array) -> Result<HashMap<String, Array>> {
    // SAFETY: the map is valid and outlives the iterator.
    let iterator = unsafe { ffi::mlx_map_string_to_array_iterator_new(tensors) };
    if iterator.ctx.is_null() {
        return Err(last_error());
    }
    let mut result = HashMap::new();
    let status = loop {
        let mut key = std::ptr::null();
        let step = Array::receive(|value| {
            // SAFETY: the iterator and both result pointers are valid during the call.
            unsafe { ffi::mlx_map_string_to_array_iterator_next(&mut key, value, iterator) }
        });
        match step {
            // SAFETY: on success `key` is a NUL-terminated string owned by the map.
            (0, value) => result.insert(
                unsafe { CStr::from_ptr(key) }
                    .to_string_lossy()
                    .into_owned(),
                value,
            ),
            (2, _) => break 0,
            (error, _) => break error,
        };
    };
    // SAFETY: the iterator is owned here and not used afterwards.
    unsafe { ffi::mlx_map_string_to_array_iterator_free(iterator) };
    check(status)?;
    Ok(result)
}

/// MLX ignores a read past the end of the file and continues with undefined values, so a
/// truncated download has to be found here.
fn check_length(path: &Path) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Tensor {
        data_offsets: (u64, u64),
    }
    let read_header = || -> std::io::Result<(u64, Vec<u8>, u64)> {
        let mut file = std::fs::File::open(path)?;
        let length = file.metadata()?.len();
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        let mut header = Vec::new();
        file.take(size).read_to_end(&mut header)?;
        Ok((size, header, length))
    };
    let (size, header, length) = read_header().map_err(|e| Error::load(path, e))?;
    let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&header)
        .map_err(|e| Error::load(path, format!("invalid header: {e}")))?;
    let mut end = 0;
    for (name, value) in header {
        if name != "__metadata__" {
            let tensor: Tensor = serde_json::from_value(value)
                .map_err(|e| Error::load(path, format!("invalid header of {name}: {e}")))?;
            end = end.max(tensor.data_offsets.1);
        }
    }
    let expected = size.saturating_add(8).saturating_add(end);
    if length < expected {
        return Err(Error::load(
            path,
            format!("the file is incomplete: {length} of {expected} bytes"),
        ));
    }
    Ok(())
}
