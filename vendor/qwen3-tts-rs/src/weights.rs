// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: rewritten for checkpoints that are already quantized.

//! Access to the tensors of a checkpoint.

use crate::config::Quantization;
use crate::error::{Error, Result};
use crate::layers::Linear;
use crate::mlx::{eval, load_safetensors, Array};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// An open checkpoint. Layers take their tensors out of it; what is left is never read.
pub(crate) struct Weights {
    path: PathBuf,
    tensors: HashMap<String, Array>,
    quantization: Option<Quantization>,
    taken: Vec<Array>,
}

impl Weights {
    pub(crate) fn open(path: &Path, quantization: Option<Quantization>) -> Result<Self> {
        Ok(Self {
            path: path.to_owned(),
            tensors: load_safetensors(path)?,
            quantization,
            taken: Vec::new(),
        })
    }

    pub(crate) fn error(&self, reason: impl std::fmt::Display) -> Error {
        Error::load(&self.path, reason)
    }

    fn remove(&mut self, name: &str) -> Result<Array> {
        self.tensors
            .remove(name)
            .ok_or_else(|| self.error(format!("tensor {name} is missing")))
    }

    /// A tensor with the given number of dimensions, converted by `prepare` once.
    pub(crate) fn take_with(
        &mut self,
        name: &str,
        ndim: usize,
        prepare: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        if let Some(module) = name.strip_suffix(".weight") {
            if self.tensors.contains_key(&format!("{module}.scales")) {
                return Err(self.error(format!("{name} must not be quantized")));
            }
        }
        let tensor = self.remove(name)?;
        if tensor.shape().len() != ndim {
            return Err(self.error(format!("{name} has the shape {:?}", tensor.shape())));
        }
        let tensor = prepare(tensor)?;
        self.taken.push(tensor.clone());
        Ok(tensor)
    }

    pub(crate) fn take(&mut self, name: &str, ndim: usize) -> Result<Array> {
        self.take_with(name, ndim, Ok)
    }

    /// The matrix `<module>.weight`, quantized or not, and `<module>.bias` if wanted.
    pub(crate) fn linear(&mut self, module: &str, bias: bool) -> Result<Linear> {
        let bias = match bias {
            true => Some(self.take(&format!("{module}.bias"), 1)?),
            false => None,
        };
        let name = format!("{module}.weight");
        if !self.tensors.contains_key(&format!("{module}.scales")) {
            // Multiplied from the right, so stored transposed.
            let weight = self.take_with(&name, 2, |w| w.transpose(&[1, 0]))?;
            return Ok(Linear::dense(weight, bias));
        }
        let Some(format) = self.quantization.clone() else {
            return Err(self.error(format!(
                "{name} is quantized, but config.json does not say how"
            )));
        };
        let weight = self.remove(&name)?;
        let scales = self.remove(&format!("{module}.scales"))?;
        let biases = self.remove(&format!("{module}.biases"))?;
        // Packed into 32-bit words: columns * bits / 32 = groups * group_size * bits / 32.
        if weight.dim(1) * 32 != scales.dim(1) * format.group_size * format.bits
            || scales.shape() != biases.shape()
        {
            return Err(self.error(format!(
                "{name} does not match {} bits in groups of {}",
                format.bits, format.group_size
            )));
        }
        self.taken
            .extend([weight.clone(), scales.clone(), biases.clone()]);
        Ok(Linear::quantized(weight, scales, biases, format, bias))
    }

    /// Reads everything that was taken into GPU memory and closes the file.
    pub(crate) fn finish(self) -> Result<()> {
        eval(&self.taken.iter().collect::<Vec<_>>()).map_err(|e| Error::load(&self.path, e))
    }
}
