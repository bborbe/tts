// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: operations are methods that return errors, unused ones
// were removed, quantized matrix product and slice updates added.

//! Lazy n-dimensional arrays.

use super::ffi::{self, mlx_array, mlx_dtype as Dtype};
use super::runtime::{check, gpu, last_error};
use crate::error::{Error, Result};
use std::ffi::c_int;

/// Reference-counted handle of an MLX array. A clone shares the data.
pub(crate) struct Array(mlx_array);

/// Which keys each query of an attention may see.
pub(crate) enum Mask<'a> {
    All,
    Causal,
    /// True where a query (row) may see a key (column).
    Allowed(&'a Array),
}

impl Drop for Array {
    fn drop(&mut self) {
        // SAFETY: `self` owns the handle; freeing a null handle is a no-op.
        unsafe { ffi::mlx_array_free(self.0) };
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        let mut copy = mlx_array::NULL;
        // SAFETY: both handles are valid for the call. It only copies a shared pointer.
        unsafe { ffi::mlx_array_set(&mut copy, self.0) };
        Self(copy)
    }
}

/// Runs an MLX call that writes its result to the given pointer.
fn build(call: impl FnOnce(*mut mlx_array) -> c_int) -> Result<Array> {
    let (status, out) = Array::receive(call);
    check(status).map(|()| out)
}

/// Runs `call` with a temporary vector of the given arrays.
fn with_vector<T>(arrays: &[&Array], call: impl FnOnce(ffi::mlx_vector_array) -> T) -> Result<T> {
    let handles: Vec<mlx_array> = arrays.iter().map(|a| a.0).collect();
    // SAFETY: MLX copies the `len` handles, which stay valid during the call.
    let vector = unsafe { ffi::mlx_vector_array_new_data(handles.as_ptr(), handles.len()) };
    if vector.ctx.is_null() {
        return Err(last_error());
    }
    let result = call(vector);
    // SAFETY: the vector was created above and is not used afterwards.
    unsafe { ffi::mlx_vector_array_free(vector) };
    Ok(result)
}

/// Computes the arrays and waits for the result.
pub(crate) fn eval(arrays: &[&Array]) -> Result<()> {
    // SAFETY: the vector is valid during the call.
    check(with_vector(arrays, |v| unsafe { ffi::mlx_eval(v) })?)
}

/// Starts to compute the arrays without waiting.
pub(crate) fn async_eval(arrays: &[&Array]) -> Result<()> {
    // SAFETY: the vector is valid during the call.
    check(with_vector(arrays, |v| unsafe { ffi::mlx_async_eval(v) })?)
}

// SAFETY, for every `unsafe` block below: `self` and all `&Array` arguments hold valid handles
// during the call, pointers to shapes and axes come with their length and are only read during the
// call, and `build` passes a valid result pointer. MLX checks shapes and types itself and reports
// a mismatch as an error.
impl Array {
    /// For calls with a status of their own: returns it together with the array they stored.
    pub(super) fn receive(call: impl FnOnce(*mut mlx_array) -> c_int) -> (c_int, Self) {
        let mut out = Self(mlx_array::NULL);
        let status = call(&mut out.0);
        (status, out)
    }

    fn from_data<T>(data: &[T], shape: &[i32], dtype: Dtype) -> Result<Self> {
        let len: usize = shape.iter().map(|&n| n as usize).product();
        if len != data.len() {
            return Err(Error::Mlx(format!(
                "shape {shape:?} does not fit {} values",
                data.len()
            )));
        }
        // SAFETY: `data` holds as many values as the shape describes, and MLX copies them. The
        // callers pair `T` with the matching `dtype`.
        let handle = unsafe {
            ffi::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                dtype,
            )
        };
        if handle.ctx.is_null() {
            return Err(last_error());
        }
        Ok(Self(handle))
    }

    pub(crate) fn from_f32(data: &[f32], shape: &[i32]) -> Result<Self> {
        Self::from_data(data, shape, Dtype::FLOAT32)
    }

    pub(crate) fn from_u32(data: &[u32], shape: &[i32]) -> Result<Self> {
        Self::from_data(data, shape, Dtype::UINT32)
    }

    pub(crate) fn from_bool(data: &[bool], shape: &[i32]) -> Result<Self> {
        Self::from_data(data, shape, Dtype::BOOL)
    }

    pub(crate) fn scalar(value: f32) -> Result<Self> {
        Self::from_f32(&[value], &[])
    }

    pub(crate) fn zeros(shape: &[i32], dtype: Dtype) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_zeros(r, shape.as_ptr(), shape.len(), dtype, gpu()) })
    }

    /// The integers from `start` up to but without `stop`.
    pub(crate) fn range(start: i32, stop: i32) -> Result<Self> {
        let (start, stop) = (f64::from(start), f64::from(stop));
        build(|r| unsafe { ffi::mlx_arange(r, start, stop, 1.0, Dtype::UINT32, gpu()) })
    }

    pub(crate) fn shape(&self) -> &[i32] {
        // SAFETY: MLX returns a pointer to `ndim` values owned by the array, which `self` keeps
        // alive and which never change.
        unsafe {
            let ndim = ffi::mlx_array_ndim(self.0);
            let shape = ffi::mlx_array_shape(self.0);
            if ndim == 0 || shape.is_null() {
                return &[];
            }
            std::slice::from_raw_parts(shape, ndim)
        }
    }

    /// Length of one dimension; 0 if the array has fewer dimensions.
    pub(crate) fn dim(&self, axis: usize) -> i32 {
        self.shape().get(axis).copied().unwrap_or(0)
    }

    pub(crate) fn dtype(&self) -> Dtype {
        // SAFETY: the handle is valid.
        unsafe { ffi::mlx_array_dtype(self.0) }
    }

    /// Computes the array and copies its values in row-major order.
    pub(crate) fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let rows = self.astype(Dtype::FLOAT32)?.contiguous()?;
        eval(&[&rows])?;
        rows.copy_data(|a| unsafe { ffi::mlx_array_data_float32(a) })
    }

    /// Like [`Self::to_vec_f32`] for token ids.
    pub(crate) fn to_vec_u32(&self) -> Result<Vec<u32>> {
        let rows = self.astype(Dtype::UINT32)?.contiguous()?;
        eval(&[&rows])?;
        rows.copy_data(|a| unsafe { ffi::mlx_array_data_uint32(a) })
    }

    /// `self` must be computed, contiguous and of type `T`.
    fn copy_data<T: Copy>(&self, data: impl FnOnce(mlx_array) -> *const T) -> Result<Vec<T>> {
        // SAFETY: the handle is valid.
        let len = unsafe { ffi::mlx_array_size(self.0) };
        if len == 0 {
            return Ok(Vec::new());
        }
        let data = data(self.0);
        if data.is_null() {
            return Err(last_error());
        }
        // SAFETY: a computed contiguous array holds `len` values, and `self` keeps them alive.
        Ok(unsafe { std::slice::from_raw_parts(data, len) }.to_vec())
    }

    fn contiguous(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_contiguous(r, self.0, false, gpu()) })
    }

    pub(crate) fn astype(&self, dtype: Dtype) -> Result<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        build(|r| unsafe { ffi::mlx_astype(r, self.0, dtype, gpu()) })
    }

    pub(crate) fn add(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_add(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn mul(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_multiply(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn div(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_divide(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn maximum(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_maximum(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn matmul(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_matmul(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn less(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_less(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn equal(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_equal(r, self.0, other.0, gpu()) })
    }

    pub(crate) fn logical_or(&self, other: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_logical_or(r, self.0, other.0, gpu()) })
    }

    /// `yes` where `self` is true, else `no`.
    pub(crate) fn select(&self, yes: &Self, no: &Self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_where(r, self.0, yes.0, no.0, gpu()) })
    }

    pub(crate) fn exp(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_exp(r, self.0, gpu()) })
    }

    pub(crate) fn sin(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_sin(r, self.0, gpu()) })
    }

    pub(crate) fn square(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_square(r, self.0, gpu()) })
    }

    pub(crate) fn silu(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_sigmoid(r, self.0, gpu()) })?.mul(self)
    }

    /// The exact form, `x / 2 * (1 + erf(x / sqrt(2)))`.
    pub(crate) fn gelu(&self) -> Result<Self> {
        let scaled = self.mul(&Self::scalar(std::f32::consts::FRAC_1_SQRT_2)?)?;
        let erf = build(|r| unsafe { ffi::mlx_erf(r, scaled.0, gpu()) })?;
        let half = self.mul(&Self::scalar(0.5)?)?;
        erf.mul(&half)?.add(&half)
    }

    pub(crate) fn clip(&self, min: f32, max: f32) -> Result<Self> {
        let (min, max) = (Self::scalar(min)?, Self::scalar(max)?);
        build(|r| unsafe { ffi::mlx_clip(r, self.0, min.0, max.0, gpu()) })
    }

    /// One dimension may be -1 and is then derived from the others.
    pub(crate) fn reshape(&self, shape: &[i32]) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_reshape(r, self.0, shape.as_ptr(), shape.len(), gpu()) })
    }

    pub(crate) fn transpose(&self, axes: &[i32]) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_transpose_axes(r, self.0, axes.as_ptr(), axes.len(), gpu()) })
    }

    /// First and last corner of the range `start..start + len` along `axis`.
    fn range_along(&self, axis: usize, start: i32, len: i32) -> Result<(Vec<i32>, Vec<i32>)> {
        // MLX would silently shorten a range that is too long.
        if start < 0 || len < 0 || start + len > self.dim(axis) {
            return Err(Error::Mlx(format!(
                "range {start}+{len} is outside of axis {axis} of {:?}",
                self.shape()
            )));
        }
        let mut first = vec![0; self.shape().len()];
        let mut last = self.shape().to_vec();
        first[axis] = start;
        last[axis] = start + len;
        Ok((first, last))
    }

    /// A view of `len` entries along `axis`. It keeps all data of `self` alive.
    pub(crate) fn slice(&self, axis: usize, start: i32, len: i32) -> Result<Self> {
        let (first, last) = self.range_along(axis, start, len)?;
        let (n, steps) = (first.len(), vec![1; first.len()]);
        build(|r| unsafe {
            ffi::mlx_slice(
                r,
                self.0,
                first.as_ptr(),
                n,
                last.as_ptr(),
                n,
                steps.as_ptr(),
                n,
                gpu(),
            )
        })
    }

    /// `self` with the entries from `start` along `axis` replaced by `update`. MLX writes in place
    /// if nothing else uses the data of `self`.
    pub(crate) fn update(&self, axis: usize, start: i32, update: &Self) -> Result<Self> {
        let (first, last) = self.range_along(axis, start, update.dim(axis))?;
        let (n, steps) = (first.len(), vec![1; first.len()]);
        build(|r| unsafe {
            ffi::mlx_slice_update(
                r,
                self.0,
                update.0,
                first.as_ptr(),
                n,
                last.as_ptr(),
                n,
                steps.as_ptr(),
                n,
                gpu(),
            )
        })
    }

    pub(crate) fn concat(arrays: &[&Self], axis: i32) -> Result<Self> {
        with_vector(arrays, |v| {
            build(|r| unsafe { ffi::mlx_concatenate_axis(r, v, axis, gpu()) })
        })?
    }

    /// The entries of `self` along `axis` at the given indices, always as a copy.
    pub(crate) fn take(&self, indices: &Self, axis: i32) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_take_axis(r, self.0, indices.0, axis, gpu()) })
    }

    /// The largest `k` values of the last axis, in no particular order.
    pub(crate) fn top_k(&self, k: i32) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_topk_axis(r, self.0, k, -1, gpu()) })
    }

    /// Minimum of the last axis, which stays with length 1.
    pub(crate) fn min_last(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_min_axis(r, self.0, -1, true, gpu()) })
    }

    /// Index of the maximum of the last axis, which is dropped.
    pub(crate) fn argmax_last(&self) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_argmax_axis(r, self.0, -1, false, gpu()) })
    }

    /// Draws an index of the last axis, with `self` as unnormalized log probabilities. The same
    /// seed gives the same draw.
    pub(crate) fn categorical(&self, seed: u64) -> Result<Self> {
        let key = build(|r| unsafe { ffi::mlx_random_key(r, seed) })?;
        build(|r| unsafe { ffi::mlx_random_categorical(r, self.0, -1, key.0, gpu()) })
    }

    /// `self @ weight^T` for an affine-quantized weight.
    pub(crate) fn quantized_matmul(
        &self,
        weight: &Self,
        scales: &Self,
        biases: &Self,
        group_size: i32,
        bits: i32,
    ) -> Result<Self> {
        let some = |value| ffi::mlx_optional_int {
            value,
            has_value: true,
        };
        build(|r| unsafe {
            ffi::mlx_quantized_matmul(
                r,
                self.0,
                weight.0,
                scales.0,
                biases.0,
                true,
                some(group_size),
                some(bits),
                c"affine".as_ptr(),
                gpu(),
            )
        })
    }

    /// `self` is `[batch, time, channels]`, `weight` is `[out, kernel, in / groups]`.
    pub(crate) fn conv1d(&self, weight: &Self, dilation: i32, groups: i32) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_conv1d(r, self.0, weight.0, 1, 0, dilation, groups, gpu()) })
    }

    /// `self` is `[batch, time, channels]`, `weight` is `[out, kernel, in]`.
    pub(crate) fn conv_transpose1d(&self, weight: &Self, stride: i32) -> Result<Self> {
        build(|r| unsafe {
            ffi::mlx_conv_transpose1d(r, self.0, weight.0, stride, 0, 1, 0, 1, gpu())
        })
    }

    pub(crate) fn rms_norm(&self, weight: &Self, eps: f32) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_fast_rms_norm(r, self.0, weight.0, eps, gpu()) })
    }

    pub(crate) fn layer_norm(&self, weight: &Self, bias: &Self, eps: f32) -> Result<Self> {
        build(|r| unsafe { ffi::mlx_fast_layer_norm(r, self.0, weight.0, bias.0, eps, gpu()) })
    }

    /// Rotary position embedding of `[batch, heads, time, dim]`, with time starting at `offset`.
    pub(crate) fn rope(&self, theta: f32, offset: i32) -> Result<Self> {
        let dims = self.dim(3);
        let base = ffi::mlx_optional_float {
            value: theta,
            has_value: true,
        };
        build(|r| unsafe {
            ffi::mlx_fast_rope(
                r,
                self.0,
                dims,
                false,
                base,
                1.0,
                offset,
                mlx_array::NULL,
                gpu(),
            )
        })
    }

    /// Scaled dot-product attention with `self` as queries, all `[batch, heads, time, dim]`. Keys
    /// and values may have fewer heads, which are then shared.
    pub(crate) fn attention(&self, keys: &Self, values: &Self, mask: &Mask<'_>) -> Result<Self> {
        let scale = (self.dim(3) as f32).sqrt().recip();
        let (mode, array) = match mask {
            Mask::All => (c"", mlx_array::NULL),
            Mask::Causal => (c"causal", mlx_array::NULL),
            Mask::Allowed(allowed) => (c"array", allowed.0),
        };
        build(|r| unsafe {
            ffi::mlx_fast_scaled_dot_product_attention(
                r,
                self.0,
                keys.0,
                values.0,
                scale,
                mode.as_ptr(),
                array,
                mlx_array::NULL,
                gpu(),
            )
        })
    }
}
