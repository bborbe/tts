// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: rewritten around one loaded model and one loop.

//! The complete model: from text tokens to samples.

use crate::config::Config;
use crate::error::Result;
use crate::mlx::{async_eval, eval, init, memory, synchronize, Array};
use crate::talker::{Prompt, Sampling, Talker};
use crate::vocoder::Vocoder;
use crate::weights::Weights;
use std::ops::ControlFlow;
use std::path::Path;

/// How an utterance ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The model finished the text.
    Finished,
    /// The callback asked to stop.
    Stopped,
    /// `max_frames` was reached.
    Truncated,
}

/// A model in GPU memory. Dropping it frees the memory.
pub struct Model {
    talker: Talker,
    vocoder: Vocoder,
    end_code: u32,
    // Fields are dropped in order, so this one has to be the last.
    _cache: ClearCacheOnDrop,
}

/// MLX keeps freed memory for reuse until it is told to give it back.
struct ClearCacheOnDrop;

impl Drop for ClearCacheOnDrop {
    fn drop(&mut self) {
        // An error here means that the GPU is not working on anything any more.
        let _ = synchronize();
        memory::clear_cache();
    }
}

impl Model {
    /// Reads the weights of the model that `config` was read from.
    pub fn load(dir: &Path, config: Config) -> Result<Self> {
        init()?;
        // Declared first, so that it also runs after a failed load has dropped its tensors.
        let cache = ClearCacheOnDrop;
        let quantization = config.model.quantization.clone();
        let mut weights = Weights::open(&dir.join("model.safetensors"), quantization)?;
        let end_code = config.model.talker_config.codec_eos_token_id;
        let talker = Talker::load(&mut weights, config.model, config.generation)?;
        weights.finish()?;
        let path = dir.join("speech_tokenizer/model.safetensors");
        let mut weights = Weights::open(&path, None)?;
        let vocoder = Vocoder::load(&mut weights, &config.speech)?;
        weights.finish()?;
        Ok(Self {
            talker,
            vocoder,
            end_code,
            _cache: cache,
        })
    }

    /// Speaks one utterance. `on_audio` receives the samples of `chunk_frames` frames at a time,
    /// in order; the last chunk may be shorter. No frame is computed after it returns `Break`.
    pub fn synthesize(
        &self,
        prompt: &Prompt<'_>,
        sampling: Sampling,
        chunk_frames: usize,
        max_frames: usize,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<End> {
        let result = self.run(prompt, sampling, chunk_frames, max_frames, on_audio);
        memory::clear_cache();
        result
    }

    fn run(
        &self,
        prompt: &Prompt<'_>,
        sampling: Sampling,
        chunk_frames: usize,
        max_frames: usize,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<End> {
        let mut generator = self.talker.start(prompt, sampling)?;
        let mut stream = self.vocoder.stream();
        let mut chunk: Vec<Array> = Vec::new();
        let mut early: Option<Array> = None;
        let mut end = End::Truncated;
        for frame_number in 1..=max_frames {
            let frame = match early.take() {
                Some(frame) => frame,
                None => {
                    let frame = generator.next_frame()?;
                    async_eval(&[&frame, generator.state()])?;
                    frame
                }
            };
            let completes_chunk = chunk.len() + 1 >= chunk_frames;
            // The GPU can work on the next frame while this thread waits for the current one. Not
            // at the end of a chunk, where the samples are more urgent.
            if !completes_chunk && frame_number < max_frames {
                let next = generator.next_frame()?;
                async_eval(&[&next, generator.state()])?;
                early = Some(next);
            }
            eval(&[&frame])?;
            if frame.to_vec_u32()?.first() == Some(&self.end_code) {
                end = End::Finished;
                break;
            }
            chunk.push(frame);
            if completes_chunk {
                let samples = decode(&mut stream, &mut chunk)?;
                if on_audio(&samples).is_break() {
                    return Ok(End::Stopped);
                }
            }
        }
        if !chunk.is_empty() {
            let samples = decode(&mut stream, &mut chunk)?;
            if on_audio(&samples).is_break() {
                return Ok(End::Stopped);
            }
        }
        Ok(end)
    }
}

fn decode(
    stream: &mut crate::vocoder::VocoderStream<'_>,
    chunk: &mut Vec<Array>,
) -> Result<Vec<f32>> {
    let codes = Array::concat(&chunk.iter().collect::<Vec<_>>(), 1)?;
    chunk.clear();
    stream.decode(&codes)
}
