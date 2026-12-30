// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: reduced to the functions in use, handles declared as
// structs like in C, memory functions corrected, quantization and error handler added.

//! Raw declarations for the vendored mlx-c 0.5.0 (`mlx-c/mlx/c/*.h`).
//!
//! Every function that returns `c_int` returns 0 on success. On failure it first calls the
//! handler set with [`mlx_set_error_handler`] on the calling thread.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_float, c_int, c_void};

macro_rules! handles {
    ($($name:ident),* $(,)?) => {$(
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name {
            pub ctx: *mut c_void,
        }

        impl $name {
            #[allow(dead_code)] // Not every type needs it.
            pub const NULL: Self = Self { ctx: std::ptr::null_mut() };
        }
    )*};
}

handles!(
    mlx_array,
    mlx_stream,
    mlx_vector_array,
    mlx_map_string_to_array,
    mlx_map_string_to_string,
);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_map_string_to_array_iterator {
    pub ctx: *mut c_void,
    pub map_ctx: *mut c_void,
}

/// The discriminants match `mlx_dtype_` in `array.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // MLX can return any of them.
#[allow(clippy::upper_case_acronyms)]
pub enum mlx_dtype {
    BOOL = 0,
    UINT8,
    UINT16,
    UINT32,
    UINT64,
    INT8,
    INT16,
    INT32,
    INT64,
    FLOAT16,
    FLOAT32,
    FLOAT64,
    BFLOAT16,
    COMPLEX64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_int {
    pub value: c_int,
    pub has_value: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_float {
    pub value: c_float,
    pub has_value: bool,
}

pub type mlx_error_handler_func = unsafe extern "C" fn(msg: *const c_char, data: *mut c_void);

type Res = *mut mlx_array;

extern "C" {
    // error.h
    pub fn mlx_set_error_handler(
        handler: Option<mlx_error_handler_func>,
        data: *mut c_void,
        dtor: Option<unsafe extern "C" fn(*mut c_void)>,
    );

    // metal.h, cuda.h, stream.h, memory.h
    #[cfg(target_os = "macos")]
    pub fn mlx_metal_is_available(res: *mut bool) -> c_int;
    #[cfg(not(target_os = "macos"))]
    pub fn mlx_cuda_is_available(res: *mut bool) -> c_int;
    pub fn mlx_default_gpu_stream_new() -> mlx_stream;
    pub fn mlx_default_cpu_stream_new() -> mlx_stream;
    pub fn mlx_stream_free(stream: mlx_stream) -> c_int;
    pub fn mlx_synchronize(stream: mlx_stream) -> c_int;
    pub fn mlx_clear_cache() -> c_int;
    pub fn mlx_get_active_memory(res: *mut usize) -> c_int;
    pub fn mlx_get_peak_memory(res: *mut usize) -> c_int;

    // array.h
    pub fn mlx_array_new_data(
        data: *const c_void,
        shape: *const c_int,
        dim: c_int,
        dtype: mlx_dtype,
    ) -> mlx_array;
    pub fn mlx_array_free(arr: mlx_array) -> c_int;
    pub fn mlx_array_set(arr: Res, src: mlx_array) -> c_int;
    pub fn mlx_array_ndim(arr: mlx_array) -> usize;
    pub fn mlx_array_shape(arr: mlx_array) -> *const c_int;
    pub fn mlx_array_size(arr: mlx_array) -> usize;
    pub fn mlx_array_dtype(arr: mlx_array) -> mlx_dtype;
    pub fn mlx_array_data_float32(arr: mlx_array) -> *const c_float;
    pub fn mlx_array_data_uint32(arr: mlx_array) -> *const u32;

    // vector.h
    pub fn mlx_vector_array_new_data(data: *const mlx_array, size: usize) -> mlx_vector_array;
    pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;

    // transforms.h
    pub fn mlx_eval(outputs: mlx_vector_array) -> c_int;
    pub fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;

    // io.h, map.h
    pub fn mlx_load_safetensors(
        res_0: *mut mlx_map_string_to_array,
        res_1: *mut mlx_map_string_to_string,
        file: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_map_string_to_array_free(map: mlx_map_string_to_array) -> c_int;
    pub fn mlx_map_string_to_string_free(map: mlx_map_string_to_string) -> c_int;
    pub fn mlx_map_string_to_array_iterator_new(
        map: mlx_map_string_to_array,
    ) -> mlx_map_string_to_array_iterator;
    pub fn mlx_map_string_to_array_iterator_free(it: mlx_map_string_to_array_iterator) -> c_int;
    /// Returns 2 at the end of the map.
    pub fn mlx_map_string_to_array_iterator_next(
        key: *mut *const c_char,
        value: Res,
        it: mlx_map_string_to_array_iterator,
    ) -> c_int;

    // random.h
    pub fn mlx_random_key(res: Res, seed: u64) -> c_int;
    pub fn mlx_random_categorical(
        res: Res,
        logits: mlx_array,
        axis: c_int,
        key: mlx_array,
        s: mlx_stream,
    ) -> c_int;

    // ops.h
    pub fn mlx_add(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_multiply(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_divide(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_matmul(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_maximum(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_less(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_equal(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_logical_or(res: Res, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_exp(res: Res, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sin(res: Res, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_erf(res: Res, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sigmoid(res: Res, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_square(res: Res, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_clip(
        res: Res,
        a: mlx_array,
        a_min: mlx_array,
        a_max: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_where(
        res: Res,
        condition: mlx_array,
        x: mlx_array,
        y: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_astype(res: Res, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) -> c_int;
    pub fn mlx_reshape(
        res: Res,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_transpose_axes(
        res: Res,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_contiguous(res: Res, a: mlx_array, allow_col_major: bool, s: mlx_stream) -> c_int;
    pub fn mlx_slice(
        res: Res,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_slice_update(
        res: Res,
        src: mlx_array,
        update: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_concatenate_axis(
        res: Res,
        arrays: mlx_vector_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_take_axis(
        res: Res,
        a: mlx_array,
        indices: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_zeros(
        res: Res,
        shape: *const c_int,
        shape_num: usize,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_arange(
        res: Res,
        start: f64,
        stop: f64,
        step: f64,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_topk_axis(res: Res, a: mlx_array, k: c_int, axis: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_min_axis(
        res: Res,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_argmax_axis(
        res: Res,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_quantized_matmul(
        res: Res,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_conv1d(
        res: Res,
        input: mlx_array,
        weight: mlx_array,
        stride: c_int,
        padding: c_int,
        dilation: c_int,
        groups: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_conv_transpose1d(
        res: Res,
        input: mlx_array,
        weight: mlx_array,
        stride: c_int,
        padding: c_int,
        dilation: c_int,
        output_padding: c_int,
        groups: c_int,
        s: mlx_stream,
    ) -> c_int;

    // fast.h
    pub fn mlx_fast_rms_norm(
        res: Res,
        x: mlx_array,
        weight: mlx_array,
        eps: c_float,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_layer_norm(
        res: Res,
        x: mlx_array,
        weight: mlx_array,
        bias: mlx_array,
        eps: c_float,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_rope(
        res: Res,
        x: mlx_array,
        dims: c_int,
        traditional: bool,
        base: mlx_optional_float,
        scale: c_float,
        offset: c_int,
        freqs: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_scaled_dot_product_attention(
        res: Res,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        scale: c_float,
        mask_mode: *const c_char,
        mask_arr: mlx_array,
        sinks: mlx_array,
        s: mlx_stream,
    ) -> c_int;
}
