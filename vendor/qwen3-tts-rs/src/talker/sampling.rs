// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: rewritten. The repetition penalty counts each code once
// and stays on the GPU, sampling is seeded, control codes are blocked.

//! Selection of the next audio code.

use crate::error::Result;
use crate::mlx::{Array, Dtype};

/// How the codes of one utterance are drawn.
#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    /// 0 always takes the most likely code.
    pub temperature: f32,
    /// The same request with the same seed gives the same audio.
    pub seed: u64,
}

/// Draws codes. Every draw of an utterance has its own random key, derived from the seed.
pub(super) struct Sampler {
    temperature: f32,
    state: u64,
}

impl Sampler {
    pub(super) fn new(sampling: Sampling) -> Self {
        Self {
            temperature: sampling.temperature,
            state: sampling.seed,
        }
    }

    /// SplitMix64: distinct, unrelated keys for consecutive draws and for neighbouring seeds.
    fn next_seed(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// One code `[1, 1]` for logits `[1, vocabulary]`, drawn from the `top_k` most likely ones.
    pub(super) fn draw(&mut self, logits: &Array, top_k: i32) -> Result<Array> {
        if self.temperature <= 0.0 {
            return logits.argmax_last()?.reshape(&[1, 1]);
        }
        let logits = logits.astype(Dtype::FLOAT32)?;
        let mut scaled = logits.div(&Array::scalar(self.temperature)?)?;
        if top_k > 0 && top_k < scaled.dim(1) {
            // MLX returns the top values unsorted.
            let threshold = scaled.top_k(top_k)?.min_last()?;
            let blocked = Array::scalar(f32::NEG_INFINITY)?;
            scaled = scaled.less(&threshold)?.select(&blocked, &scaled)?;
        }
        scaled.categorical(self.next_seed())?.reshape(&[1, 1])
    }
}

/// Adjusts the logits of the first codebook: blocks control codes and makes codes that the
/// utterance already contains less likely.
pub(super) struct FirstCodeFilter {
    /// 0 for allowed codes, minus infinity for blocked ones.
    blocked: Array,
    ids: Array,
    seen: Array,
    penalty: Array,
}

impl FirstCodeFilter {
    /// Allows the `codebook` audio codes and the end marker `eos`.
    pub(super) fn new(vocabulary: u32, codebook: u32, eos: u32, penalty: f32) -> Result<Self> {
        let blocked: Vec<f32> = (0..vocabulary)
            .map(|id| match id < codebook || id == eos {
                true => 0.0,
                false => f32::NEG_INFINITY,
            })
            .collect();
        let ids: Vec<u32> = (0..vocabulary).collect();
        let shape = [1, blocked.len() as i32];
        Ok(Self {
            blocked: Array::from_f32(&blocked, &shape)?,
            ids: Array::from_u32(&ids, &shape)?,
            seen: Array::from_bool(&vec![false; ids.len()], &shape)?,
            penalty: Array::scalar(penalty)?,
        })
    }

    pub(super) fn apply(&self, logits: &Array) -> Result<Array> {
        let logits = logits.astype(Dtype::FLOAT32)?;
        let penalized = logits
            .less(&Array::scalar(0.0)?)?
            .select(&logits.mul(&self.penalty)?, &logits.div(&self.penalty)?)?;
        self.seen.select(&penalized, &logits)?.add(&self.blocked)
    }

    /// Remembers a code `[1, 1]`.
    pub(super) fn record(&mut self, code: &Array) -> Result<()> {
        self.seen = self.seen.logical_or(&self.ids.equal(code)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_give_distinct_reproducible_keys() {
        let keys = |seed| {
            let sampling = Sampling {
                temperature: 1.0,
                seed,
            };
            let mut sampler = Sampler::new(sampling);
            (0..100).map(|_| sampler.next_seed()).collect::<Vec<_>>()
        };
        assert_eq!(keys(7), keys(7));
        let mut all = [keys(0), keys(1), keys(u64::MAX)].concat();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 300);
    }
}
