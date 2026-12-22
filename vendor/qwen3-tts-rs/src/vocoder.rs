// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: decodes chunk by chunk only, arrays are laid out as
// `[batch, time, channels]`, shape taken from the configuration, exact GELU.

//! The speech decoder, which turns frames of audio codes into samples.
//!
//! All layers are causal: a sample depends only on earlier codes. Each layer that looks back keeps
//! the end of its previous input in a [`VocoderStream`], so that chunks join without a seam.

use crate::config::SpeechConfig;
use crate::error::Result;
use crate::layers::{Cache, Kind, Linear, Transformer};
use crate::mlx::{eval, Array, Mask};
use crate::weights::Weights;

/// Dilation of the three residual units in each upsampling block.
const DILATIONS: [i32; 3] = [1, 3, 9];

/// The input that the layers still need from earlier chunks, in the order in which they run.
#[derive(Default)]
struct Tails {
    tails: Vec<Array>,
    next: usize,
}

impl Tails {
    /// Puts the last `length` steps of the layer's previous input in front of `x`. In the first
    /// chunk these are zeros.
    fn extend(&mut self, x: &Array, length: i32) -> Result<Array> {
        if length == 0 {
            return Ok(x.clone());
        }
        let extended = match self.tails.get(self.next) {
            Some(tail) => Array::concat(&[tail, x], 1)?,
            None => {
                let zeros = Array::zeros(&[x.dim(0), length, x.dim(2)], x.dtype())?;
                Array::concat(&[&zeros, x], 1)?
            }
        };
        // A copy, because a slice would keep the whole input alive.
        let end = extended.dim(1);
        let tail = extended.take(&Array::range(end - length, end)?, 1)?;
        match self.tails.get_mut(self.next) {
            Some(old) => *old = tail,
            None => self.tails.push(tail),
        }
        self.next += 1;
        Ok(extended)
    }
}

/// Convolution that sees the current and earlier steps.
struct Conv {
    /// `[out, kernel, in / groups]`
    weight: Array,
    bias: Array,
    dilation: i32,
    groups: i32,
}

impl Conv {
    fn load(weights: &mut Weights, module: &str, dilation: i32) -> Result<Self> {
        let weight = weights.take_with(&format!("{module}.conv.weight"), 3, |w| {
            w.transpose(&[0, 2, 1])
        })?;
        let bias = weights.take(&format!("{module}.conv.bias"), 1)?;
        Ok(Self {
            weight,
            bias,
            dilation,
            groups: 1,
        })
    }

    /// Each channel has its own kernel.
    fn load_depthwise(weights: &mut Weights, module: &str) -> Result<Self> {
        let mut conv = Self::load(weights, module, 1)?;
        conv.groups = conv.weight.dim(0);
        Ok(conv)
    }

    fn forward(&self, x: &Array, tails: &mut Tails) -> Result<Array> {
        let x = tails.extend(x, (self.weight.dim(1) - 1) * self.dilation)?;
        x.conv1d(&self.weight, self.dilation, self.groups)?
            .add(&self.bias)
    }
}

/// Transposed convolution: every step becomes `stride` steps.
struct Upsample {
    /// `[out, kernel, in]`
    weight: Array,
    bias: Array,
    stride: i32,
}

impl Upsample {
    fn load(weights: &mut Weights, module: &str, stride: i32) -> Result<Self> {
        let weight = weights.take_with(&format!("{module}.conv.weight"), 3, |w| {
            w.transpose(&[1, 2, 0])
        })?;
        if weight.dim(1) < stride {
            return Err(weights.error(format!("the kernel of {module} is too short")));
        }
        let bias = weights.take(&format!("{module}.conv.bias"), 1)?;
        Ok(Self {
            weight,
            bias,
            stride,
        })
    }

    fn forward(&self, x: &Array, tails: &mut Tails) -> Result<Array> {
        let length = x.dim(1) * self.stride;
        // How many earlier steps reach into the output of the current ones.
        let overlap = (self.weight.dim(1) - 1) / self.stride;
        tails
            .extend(x, overlap)?
            .conv_transpose1d(&self.weight, self.stride)?
            .slice(1, overlap * self.stride, length)?
            .add(&self.bias)
    }
}

/// `x + sin(alpha * x)^2 / beta` with one alpha and beta per channel.
struct Snake {
    alpha: Array,
    inverse_beta: Array,
}

impl Snake {
    fn load(weights: &mut Weights, module: &str) -> Result<Self> {
        let one = Array::scalar(1.0)?;
        let epsilon = Array::scalar(1e-9)?;
        Ok(Self {
            alpha: weights.take_with(&format!("{module}.alpha"), 1, |a| a.exp())?,
            inverse_beta: weights.take_with(&format!("{module}.beta"), 1, |b| {
                one.div(&b.exp()?.add(&epsilon)?)
            })?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let wave = x.mul(&self.alpha)?.sin()?.square()?;
        x.add(&wave.mul(&self.inverse_beta)?)
    }
}

/// Upsampling followed by a ConvNeXt block.
struct FeatureBlock {
    upsample: Upsample,
    conv: Conv,
    norm_weight: Array,
    norm_bias: Array,
    expand: Linear,
    reduce: Linear,
    gamma: Array,
}

impl FeatureBlock {
    fn load(weights: &mut Weights, module: &str, stride: i32) -> Result<Self> {
        Ok(Self {
            upsample: Upsample::load(weights, &format!("{module}.0"), stride)?,
            conv: Conv::load_depthwise(weights, &format!("{module}.1.dwconv"))?,
            norm_weight: weights.take(&format!("{module}.1.norm.weight"), 1)?,
            norm_bias: weights.take(&format!("{module}.1.norm.bias"), 1)?,
            expand: weights.linear(&format!("{module}.1.pwconv1"), true)?,
            reduce: weights.linear(&format!("{module}.1.pwconv2"), true)?,
            gamma: weights.take(&format!("{module}.1.gamma"), 1)?,
        })
    }

    fn forward(&self, x: &Array, tails: &mut Tails) -> Result<Array> {
        let x = self.upsample.forward(x, tails)?;
        let y =
            self.conv
                .forward(&x, tails)?
                .layer_norm(&self.norm_weight, &self.norm_bias, 1e-6)?;
        let y = self.reduce.forward(&self.expand.forward(&y)?.gelu()?)?;
        x.add(&y.mul(&self.gamma)?)
    }
}

struct ResidualUnit {
    snake1: Snake,
    conv1: Conv,
    snake2: Snake,
    conv2: Conv,
}

impl ResidualUnit {
    fn load(weights: &mut Weights, module: &str, dilation: i32) -> Result<Self> {
        Ok(Self {
            snake1: Snake::load(weights, &format!("{module}.act1"))?,
            conv1: Conv::load(weights, &format!("{module}.conv1"), dilation)?,
            snake2: Snake::load(weights, &format!("{module}.act2"))?,
            conv2: Conv::load(weights, &format!("{module}.conv2"), 1)?,
        })
    }

    fn forward(&self, x: &Array, tails: &mut Tails) -> Result<Array> {
        let y = self.conv1.forward(&self.snake1.forward(x)?, tails)?;
        let y = self.conv2.forward(&self.snake2.forward(&y)?, tails)?;
        x.add(&y)
    }
}

/// Upsampling followed by residual units.
struct WaveBlock {
    snake: Snake,
    upsample: Upsample,
    units: Vec<ResidualUnit>,
}

impl WaveBlock {
    fn load(weights: &mut Weights, module: &str, stride: i32) -> Result<Self> {
        Ok(Self {
            snake: Snake::load(weights, &format!("{module}.block.0"))?,
            upsample: Upsample::load(weights, &format!("{module}.block.1"), stride)?,
            units: DILATIONS
                .iter()
                .zip(2..)
                .map(|(dilation, i)| {
                    ResidualUnit::load(weights, &format!("{module}.block.{i}"), *dilation)
                })
                .collect::<Result<_>>()?,
        })
    }

    fn forward(&self, x: &Array, tails: &mut Tails) -> Result<Array> {
        let mut y = self.upsample.forward(&self.snake.forward(x)?, tails)?;
        for unit in &self.units {
            y = unit.forward(&y, tails)?;
        }
        Ok(y)
    }
}

/// Codebooks whose entries are added up and then projected.
struct Quantizer {
    codebooks: Vec<Array>,
    projection: Linear,
}

impl Quantizer {
    fn load(weights: &mut Weights, module: &str, count: usize) -> Result<Self> {
        let codebooks = (0..count).map(|i| {
            let module = format!("{module}.vq.layers.{i}._codebook");
            // The file has the sum of all training vectors of an entry and their number.
            let usage = weights.take_with(&format!("{module}.cluster_usage"), 1, |usage| {
                usage.maximum(&Array::scalar(1e-5)?)?.reshape(&[-1, 1])
            })?;
            weights.take_with(&format!("{module}.embedding_sum"), 2, |sum| sum.div(&usage))
        });
        let codebooks = codebooks.collect::<Result<_>>()?;
        // A convolution of length 1 is a matrix product.
        let projection = weights.take_with(&format!("{module}.output_proj.weight"), 3, |w| {
            w.reshape(&[w.dim(0), w.dim(1)])?.transpose(&[1, 0])
        })?;
        Ok(Self {
            codebooks,
            projection: Linear::dense(projection, None),
        })
    }

    /// `codes` is `[batch, time, codes]`, of which this quantizer uses those from `start`.
    fn decode(&self, codes: &Array, start: usize) -> Result<Array> {
        let mut sum: Option<Array> = None;
        for (codebook, i) in self.codebooks.iter().zip(start as i32..) {
            let ids = codes.slice(2, i, 1)?.reshape(&[codes.dim(0), -1])?;
            let entries = codebook.take(&ids, 0)?;
            sum = Some(match sum {
                Some(sum) => sum.add(&entries)?,
                None => entries,
            });
        }
        match sum {
            Some(sum) => self.projection.forward(&sum),
            None => Err(crate::error::Error::Input("no codebooks".into())),
        }
    }
}

/// The loaded speech decoder.
pub(crate) struct Vocoder {
    semantic: Quantizer,
    acoustic: Quantizer,
    pre_conv: Conv,
    input_proj: Linear,
    transformer: Transformer,
    output_proj: Linear,
    window: i32,
    feature_blocks: Vec<FeatureBlock>,
    first_conv: Conv,
    wave_blocks: Vec<WaveBlock>,
    last_snake: Snake,
    last_conv: Conv,
}

impl Vocoder {
    pub(crate) fn load(weights: &mut Weights, config: &SpeechConfig) -> Result<Self> {
        let config = &config.decoder_config;
        let semantic = config.num_semantic_quantizers;
        let acoustic = config.num_quantizers.saturating_sub(semantic);
        let blocks = config.upsample_rates.len();
        Ok(Self {
            semantic: Quantizer::load(weights, "decoder.quantizer.rvq_first", semantic)?,
            acoustic: Quantizer::load(weights, "decoder.quantizer.rvq_rest", acoustic)?,
            pre_conv: Conv::load(weights, "decoder.pre_conv", 1)?,
            input_proj: weights.linear("decoder.pre_transformer.input_proj", true)?,
            transformer: Transformer::load(
                weights,
                "decoder.pre_transformer",
                &config.transformer,
                Kind::Speech,
            )?,
            output_proj: weights.linear("decoder.pre_transformer.output_proj", true)?,
            window: config.sliding_window,
            feature_blocks: (config.upsampling_ratios.iter().enumerate())
                .map(|(i, &stride)| {
                    FeatureBlock::load(weights, &format!("decoder.upsample.{i}"), stride)
                })
                .collect::<Result<_>>()?,
            first_conv: Conv::load(weights, "decoder.decoder.0", 1)?,
            wave_blocks: (config.upsample_rates.iter().zip(1..))
                .map(|(&stride, i)| {
                    WaveBlock::load(weights, &format!("decoder.decoder.{i}"), stride)
                })
                .collect::<Result<_>>()?,
            last_snake: Snake::load(weights, &format!("decoder.decoder.{}", blocks + 1))?,
            last_conv: Conv::load(weights, &format!("decoder.decoder.{}", blocks + 2), 1)?,
        })
    }

    /// Starts to decode an utterance.
    pub(crate) fn stream(&self) -> VocoderStream<'_> {
        VocoderStream {
            model: self,
            tails: Tails::default(),
            // The current step belongs to the window, too.
            cache: Cache::window(&self.transformer, self.window - 1),
        }
    }
}

/// Decodes the frames of one utterance in order.
pub(crate) struct VocoderStream<'a> {
    model: &'a Vocoder,
    tails: Tails,
    cache: Cache,
}

impl VocoderStream<'_> {
    /// Samples in `[-1, 1]` for the next frames, `[1, time, codes]`.
    pub(crate) fn decode(&mut self, codes: &Array) -> Result<Vec<f32>> {
        let model = self.model;
        let tails = &mut self.tails;
        tails.next = 0;
        let x = model.semantic.decode(codes, 0)?.add(
            &model
                .acoustic
                .decode(codes, model.semantic.codebooks.len())?,
        )?;
        let x = model.pre_conv.forward(&x, tails)?;
        let x = model.input_proj.forward(&x)?;
        let mask = window_mask(x.dim(1), self.cache.position(), model.window)?;
        let x = model
            .transformer
            .forward(&x, &Mask::Allowed(&mask), &mut self.cache)?;
        let mut x = model.output_proj.forward(&x)?;
        for block in &model.feature_blocks {
            x = block.forward(&x, tails)?;
        }
        x = model.first_conv.forward(&x, tails)?;
        for block in &model.wave_blocks {
            x = block.forward(&x, tails)?;
        }
        let x = model
            .last_conv
            .forward(&model.last_snake.forward(&x)?, tails)?
            .clip(-1.0, 1.0)?;
        // Together, so that the tails do not keep their inputs alive.
        eval(&std::iter::once(&x).chain(&tails.tails).collect::<Vec<_>>())?;
        x.to_vec_f32()
    }
}

/// Which keys each of `time` new positions may see: itself and the `window - 1` before it. The
/// keys are those of the window before the new positions, followed by the new ones.
fn window_mask(time: i32, position: i32, window: i32) -> Result<Array> {
    let past = position.min(window - 1);
    let allowed: Vec<bool> = (past..past + time)
        .flat_map(|query| (0..past + time).map(move |key| key <= query && query - key < window))
        .collect();
    Array::from_bool(&allowed, &[time, past + time])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlx::Session;

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-5, "{x} and {y}");
        }
    }

    /// Runs `layer` on nine steps at once and in chunks; both must give the same.
    fn assert_chunks_join(layer: impl Fn(&Array, &mut Tails) -> Array) {
        let input: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let input = Array::from_f32(&input, &[1, 9, 1]).unwrap();
        let whole = layer(&input, &mut Tails::default());
        let mut tails = Tails::default();
        let mut joined = Vec::new();
        for (start, len) in [(0, 1), (1, 3), (4, 2), (6, 3)] {
            tails.next = 0;
            let chunk = layer(&input.slice(1, start, len).unwrap(), &mut tails);
            joined.extend(chunk.to_vec_f32().unwrap());
        }
        close(&joined, &whole.to_vec_f32().unwrap());
    }

    #[test]
    #[ignore = "needs mlx.metallib next to the test program and --test-threads=1"]
    fn chunks_join_without_a_seam() {
        let _session = Session::start().expect("the kernels are missing");
        let array = |data: &[f32], shape: &[i32]| Array::from_f32(data, shape).unwrap();
        let conv = Conv {
            weight: array(&[0.5, 1.0, 0.25], &[1, 3, 1]),
            bias: array(&[0.1], &[1]),
            dilation: 3,
            groups: 1,
        };
        let upsample = Upsample {
            weight: array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[1, 7, 1]),
            bias: array(&[0.5], &[1]),
            stride: 3,
        };
        assert_chunks_join(|x, tails| {
            let x = upsample.forward(x, tails).unwrap();
            conv.forward(&x, tails).unwrap()
        });
    }

    #[test]
    #[ignore = "needs mlx.metallib next to the test program and --test-threads=1"]
    fn window_ends_at_the_query() {
        let _session = Session::start().expect("the kernels are missing");
        let mask = |time, position| {
            let mask = window_mask(time, position, 3).unwrap();
            (mask.shape().to_vec(), mask.to_vec_u32().unwrap())
        };
        assert_eq!(mask(2, 0), (vec![2, 2], vec![1, 0, 1, 1]));
        assert_eq!(mask(2, 100), (vec![2, 4], vec![1, 1, 1, 0, 0, 1, 1, 1]));
    }
}
