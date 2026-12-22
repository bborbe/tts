// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: MLX only, layers for quantized weights, key-value cache
// that grows in steps, one type for the three transformers of the model.

//! Transformer layers.

use crate::config::{Quantization, TransformerConfig};
use crate::error::Result;
use crate::mlx::{Array, Mask};
use crate::weights::Weights;

/// Matrix product with optional bias.
pub(crate) struct Linear {
    weight: Weight,
    bias: Option<Array>,
}

enum Weight {
    /// `[in, out]`
    Dense(Array),
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        format: Quantization,
    },
}

impl Linear {
    /// `weight` is `[in, out]`.
    pub(crate) fn dense(weight: Array, bias: Option<Array>) -> Self {
        Self {
            weight: Weight::Dense(weight),
            bias,
        }
    }

    pub(crate) fn quantized(
        weight: Array,
        scales: Array,
        biases: Array,
        format: Quantization,
        bias: Option<Array>,
    ) -> Self {
        Self {
            weight: Weight::Quantized {
                weight,
                scales,
                biases,
                format,
            },
            bias,
        }
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        let y = match &self.weight {
            Weight::Dense(weight) => x.matmul(weight)?,
            Weight::Quantized {
                weight,
                scales,
                biases,
                format,
            } => x.quantized_matmul(weight, scales, biases, format.group_size, format.bits)?,
        };
        match &self.bias {
            Some(bias) => y.add(bias),
            None => Ok(y),
        }
    }
}

struct RmsNorm {
    weight: Array,
    eps: f32,
}

impl RmsNorm {
    fn load(weights: &mut Weights, module: &str, eps: f32) -> Result<Self> {
        let weight = weights.take(&format!("{module}.weight"), 1)?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        x.rms_norm(&self.weight, self.eps)
    }
}

/// Keys or values of the positions seen so far, `[batch, heads, time, dim]`.
enum History {
    /// All positions. The array is longer than its content, so that most steps write in place
    /// instead of copying everything.
    Full {
        data: Option<Array>,
        len: i32,
        /// By how many positions the array grows.
        step: i32,
    },
    /// The last `size` positions.
    Window { data: Option<Array>, size: i32 },
}

impl History {
    /// Adds new positions and returns them together with the earlier ones.
    fn append(&mut self, new: Array) -> Result<Array> {
        match self {
            Self::Full { data, len, step } => {
                let end = *len + new.dim(2);
                let capacity = data.as_ref().map_or(0, |d| d.dim(2));
                let space = match data.take() {
                    Some(old) if end <= capacity => old,
                    old => {
                        let mut shape = new.shape().to_vec();
                        shape[2] = (end + *step - 1) / *step * *step - capacity;
                        let added = Array::zeros(&shape, new.dtype())?;
                        match old {
                            Some(old) => Array::concat(&[&old, &added], 2)?,
                            None => added,
                        }
                    }
                };
                let filled = space.update(2, *len, &new)?;
                let all = filled.slice(2, 0, end)?;
                *data = Some(filled);
                *len = end;
                Ok(all)
            }
            Self::Window { data, size } => {
                let all = match data.take() {
                    Some(old) => Array::concat(&[&old, &new], 2)?,
                    None => new,
                };
                let keep = all.dim(2).min(*size);
                *data = Some(all.slice(2, all.dim(2) - keep, keep)?);
                Ok(all)
            }
        }
    }
}

struct LayerCache {
    keys: History,
    values: History,
}

/// What a transformer remembers of one sequence.
pub(crate) struct Cache {
    layers: Vec<LayerCache>,
    /// Positions seen so far.
    position: i32,
}

impl Cache {
    /// Remembers all positions. `step` is the expected length or a fraction of it.
    pub(crate) fn full(transformer: &Transformer, step: i32) -> Self {
        Self::new(transformer, || History::Full {
            data: None,
            len: 0,
            step,
        })
    }

    /// Remembers the last `size` positions.
    pub(crate) fn window(transformer: &Transformer, size: i32) -> Self {
        Self::new(transformer, || History::Window { data: None, size })
    }

    fn new(transformer: &Transformer, history: impl Fn() -> History) -> Self {
        let layer = |_| LayerCache {
            keys: history(),
            values: history(),
        };
        Self {
            layers: transformer.layers.iter().map(layer).collect(),
            position: 0,
        }
    }

    pub(crate) fn position(&self) -> i32 {
        self.position
    }
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    /// Normalization of queries and keys.
    norms: Option<(RmsNorm, RmsNorm)>,
    head_dim: i32,
    rope_theta: f32,
}

impl Attention {
    fn load(
        weights: &mut Weights,
        module: &str,
        config: &TransformerConfig,
        kind: Kind,
    ) -> Result<Self> {
        let norms = match kind {
            Kind::Language => Some((
                RmsNorm::load(weights, &format!("{module}.q_norm"), config.rms_norm_eps)?,
                RmsNorm::load(weights, &format!("{module}.k_norm"), config.rms_norm_eps)?,
            )),
            Kind::Speech => None,
        };
        Ok(Self {
            q_proj: weights.linear(&format!("{module}.q_proj"), false)?,
            k_proj: weights.linear(&format!("{module}.k_proj"), false)?,
            v_proj: weights.linear(&format!("{module}.v_proj"), false)?,
            o_proj: weights.linear(&format!("{module}.o_proj"), false)?,
            norms,
            head_dim: config.head_dim,
            rope_theta: config.rope_theta,
        })
    }

    fn forward(
        &self,
        x: &Array,
        mask: &Mask<'_>,
        position: i32,
        cache: &mut LayerCache,
    ) -> Result<Array> {
        let (batch, time) = (x.dim(0), x.dim(1));
        let split = |x: Array| x.reshape(&[batch, time, -1, self.head_dim]);
        let mut queries = split(self.q_proj.forward(x)?)?;
        let mut keys = split(self.k_proj.forward(x)?)?;
        let values = split(self.v_proj.forward(x)?)?;
        if let Some((q_norm, k_norm)) = &self.norms {
            queries = q_norm.forward(&queries)?;
            keys = k_norm.forward(&keys)?;
        }
        let heads_first = |x: Array| x.transpose(&[0, 2, 1, 3]);
        let queries = heads_first(queries)?.rope(self.rope_theta, position)?;
        let keys = heads_first(keys)?.rope(self.rope_theta, position)?;
        let keys = cache.keys.append(keys)?;
        let values = cache.values.append(heads_first(values)?)?;
        let y = queries.attention(&keys, &values, mask)?;
        let y = heads_first(y)?.reshape(&[batch, time, -1])?;
        self.o_proj.forward(&y)
    }
}

struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Mlp {
    fn load(weights: &mut Weights, module: &str) -> Result<Self> {
        Ok(Self {
            gate_proj: weights.linear(&format!("{module}.gate_proj"), false)?,
            up_proj: weights.linear(&format!("{module}.up_proj"), false)?,
            down_proj: weights.linear(&format!("{module}.down_proj"), false)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let gate = self.gate_proj.forward(x)?.silu()?;
        self.down_proj
            .forward(&gate.mul(&self.up_proj.forward(x)?)?)
    }
}

/// The two flavours of transformer layers in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Qwen3 layers, which normalize queries and keys.
    Language,
    /// Layers of the speech decoder, which scale what they add.
    Speech,
}

struct Layer {
    input_norm: RmsNorm,
    attention: Attention,
    mlp_norm: RmsNorm,
    mlp: Mlp,
    /// Factors for the output of attention and MLP.
    scales: Option<(Array, Array)>,
}

impl Layer {
    fn load(
        weights: &mut Weights,
        module: &str,
        config: &TransformerConfig,
        kind: Kind,
    ) -> Result<Self> {
        let eps = config.rms_norm_eps;
        let scales = match kind {
            Kind::Language => None,
            Kind::Speech => Some((
                weights.take(&format!("{module}.self_attn_layer_scale.scale"), 1)?,
                weights.take(&format!("{module}.mlp_layer_scale.scale"), 1)?,
            )),
        };
        Ok(Self {
            input_norm: RmsNorm::load(weights, &format!("{module}.input_layernorm"), eps)?,
            attention: Attention::load(weights, &format!("{module}.self_attn"), config, kind)?,
            mlp_norm: RmsNorm::load(weights, &format!("{module}.post_attention_layernorm"), eps)?,
            mlp: Mlp::load(weights, &format!("{module}.mlp"))?,
            scales,
        })
    }

    fn forward(
        &self,
        x: &Array,
        mask: &Mask<'_>,
        position: i32,
        cache: &mut LayerCache,
    ) -> Result<Array> {
        let normed = self.input_norm.forward(x)?;
        let mut attended = self.attention.forward(&normed, mask, position, cache)?;
        if let Some((scale, _)) = &self.scales {
            attended = attended.mul(scale)?;
        }
        let x = x.add(&attended)?;
        let mut transformed = self.mlp.forward(&self.mlp_norm.forward(&x)?)?;
        if let Some((_, scale)) = &self.scales {
            transformed = transformed.mul(scale)?;
        }
        x.add(&transformed)
    }
}

/// A stack of layers with a final normalization.
pub(crate) struct Transformer {
    layers: Vec<Layer>,
    norm: RmsNorm,
}

impl Transformer {
    pub(crate) fn load(
        weights: &mut Weights,
        module: &str,
        config: &TransformerConfig,
        kind: Kind,
    ) -> Result<Self> {
        let layers = (0..config.num_hidden_layers)
            .map(|i| Layer::load(weights, &format!("{module}.layers.{i}"), config, kind))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            norm: RmsNorm::load(weights, &format!("{module}.norm"), config.rms_norm_eps)?,
        })
    }

    /// Runs the next positions `[batch, time, hidden]` of a sequence.
    pub(crate) fn forward(&self, x: &Array, mask: &Mask<'_>, cache: &mut Cache) -> Result<Array> {
        let mut hidden = x.clone();
        for (layer, layer_cache) in self.layers.iter().zip(&mut cache.layers) {
            hidden = layer.forward(&hidden, mask, cache.position, layer_cache)?;
        }
        cache.position += x.dim(1);
        self.norm.forward(&hidden)
    }

    /// Like [`Self::forward`] with a causal mask, but returns only the last position.
    pub(crate) fn last_hidden(&self, x: &Array, cache: &mut Cache) -> Result<Array> {
        let time = x.dim(1);
        let mask = if time > 1 { Mask::Causal } else { Mask::All };
        self.forward(x, &mask, cache)?.slice(1, time - 1, 1)
    }
}
