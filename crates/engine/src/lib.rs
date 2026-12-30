//! Speech engine for Qwen3-TTS CustomVoice models on Apple MLX.
//!
//! [`Qwen3Loader`] is the entry point. The model itself is in the vendored crate `qwen3-tts-rs`;
//! this crate adds the text tokenizer, the check of the GPU kernels and the `speech` interface.
//!
//! Only one thread at a time can have engines, because MLX is not safe to use from several. Another
//! thread gets an error from [`EngineLoader::load`] until all engines are dropped.
//! [`EngineLoader::info`] does not use MLX and works everywhere.

use qwen3_tts_rs::config::{Config, Dialect};
use qwen3_tts_rs::{memory, End, Model, Prompt, Sampling};
use speech::{Engine, EngineError, EngineLoader, ModelInfo, Outcome, Request};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

#[cfg(target_os = "macos")]
mod metallib;
mod tokenizer;
use tokenizer::TextTokenizer;

/// Longest utterance: 5 minutes and 27 seconds.
const MAX_FRAMES: usize = 4096;

/// Frames that every utterance may have, 20 seconds, and those that each text token adds, about
/// one second. Sometimes the model misses its end marker and goes on with silence or babble. Normal
/// speech stays far below, see `docs/design.md`.
const BASE_FRAMES: usize = 250;
const FRAMES_PER_TOKEN: usize = 12;

/// The model reads one text token per frame, so it could not even read a longer text.
const MAX_TEXT_TOKENS: usize = MAX_FRAMES;

/// The style is read before the first sound. 1000 tokens are more than 4000 characters.
const MAX_STYLE_TOKENS: usize = 1000;

/// Longest chunk. Longer ones need much more memory, but not less work.
const MAX_CHUNK_SECONDS: f32 = 2.0;

/// Language name that lets the model decide.
const AUTO: &str = "auto";

/// Highest amount of GPU memory, in bytes, that this process has used for models so far.
pub fn peak_memory() -> usize {
    memory::peak()
}

/// GPU memory, in bytes, that this process uses for models now.
pub fn active_memory() -> usize {
    memory::active()
}

/// Loads Qwen3-TTS CustomVoice models, quantized or not.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen3Loader;

impl EngineLoader for Qwen3Loader {
    fn info(&self, model_dir: &Path) -> Result<ModelInfo, EngineError> {
        Ok(model_info(&read_config(model_dir)?))
    }

    fn load(&self, model_dir: &Path) -> Result<Box<dyn Engine>, EngineError> {
        let start = Instant::now();
        let config = read_config(model_dir)?;
        let tokenizer = TextTokenizer::from_model_dir(model_dir)?;
        let markers = Markers::new(&tokenizer, &config)?;
        let info = model_info(&config);
        let frame_rate = info.sample_rate as f32 / config.speech.decode_upsample_rate.max(1) as f32;
        #[cfg(target_os = "macos")]
        metallib::check()?;
        let voice = info.voices.first();
        let voice = voice.ok_or_else(|| EngineError::Load("the model has no voices".into()))?;
        let model = Model::load(model_dir, config).map_err(|e| EngineError::Load(e.to_string()))?;
        warm_up(&model, &tokenizer, &markers, voice)?;
        tracing::debug!(
            seconds = start.elapsed().as_secs_f32(),
            gpu_bytes = memory::active(),
            "model loaded"
        );
        Ok(Box::new(Qwen3Engine {
            model,
            info,
            tokenizer,
            markers,
            frame_rate,
        }))
    }
}

/// Speaks two short chunks that nobody hears. MLX compiles its GPU pipelines at their first use,
/// which would otherwise delay the first message by more than a second.
fn warm_up(
    model: &Model,
    tokenizer: &TextTokenizer,
    markers: &Markers,
    voice: &str,
) -> Result<(), EngineError> {
    const CHUNK_FRAMES: usize = 4;
    let prompt = Prompt {
        text: &tokenizer.encode("Hello there.")?,
        instruction: &[],
        newline: markers.newline,
        voice,
        language: None,
    };
    let sampling = Sampling {
        temperature: 0.9,
        seed: 0,
    };
    model
        .synthesize(
            &prompt,
            sampling,
            CHUNK_FRAMES,
            2 * CHUNK_FRAMES,
            &mut |_| ControlFlow::Continue(()),
        )
        .map_err(|e| EngineError::Load(format!("the model cannot speak: {e}")))?;
    Ok(())
}

fn read_config(model_dir: &Path) -> Result<Config, EngineError> {
    Config::from_model_dir(model_dir).map_err(|e| EngineError::Load(e.to_string()))
}

fn model_info(config: &Config) -> ModelInfo {
    let talker = &config.model.talker_config;
    // A dialect belongs to a voice and is chosen with it.
    let is_dialect = |name: &String| {
        let dialects = talker.spk_is_dialect.values();
        dialects
            .into_iter()
            .any(|d| *d == Dialect::Name(name.clone()))
    };
    let languages = talker.codec_language_id.keys();
    ModelInfo {
        voices: sorted(talker.spk_id.keys()),
        languages: sorted(languages.filter(|name| !is_dialect(name))),
        sample_rate: config.speech.output_sample_rate,
    }
}

fn sorted<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut names: Vec<_> = names.cloned().collect();
    names.sort();
    names
}

/// Tokens around the texts of a request.
struct Markers {
    im_start: u32,
    im_end: u32,
    user: Vec<u32>,
    newline: u32,
}

impl Markers {
    fn new(tokenizer: &TextTokenizer, config: &Config) -> Result<Self, EngineError> {
        let user = tokenizer.encode("user")?;
        let &[newline] = tokenizer.encode("\n")?.as_slice() else {
            return Err(EngineError::Load(
                "the tokenizer has no token for a line break".into(),
            ));
        };
        Ok(Self {
            im_start: config.model.im_start_token_id,
            im_end: config.model.im_end_token_id,
            user,
            newline,
        })
    }

    /// The style as a message of the user: `<|im_start|>user`, line break, text, `<|im_end|>`,
    /// line break.
    fn instruction(&self, text: &[u32]) -> Vec<u32> {
        let mut turn = vec![self.im_start];
        turn.extend(&self.user);
        turn.push(self.newline);
        turn.extend(text);
        turn.extend([self.im_end, self.newline]);
        turn
    }
}

struct Qwen3Engine {
    model: Model,
    info: ModelInfo,
    tokenizer: TextTokenizer,
    markers: Markers,
    /// Frames per second of audio.
    frame_rate: f32,
}

impl Engine for Qwen3Engine {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn synthesize(
        &self,
        request: &Request<'_>,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<Outcome, EngineError> {
        let seed = match request.seed {
            Some(seed) => seed,
            None => getrandom::u64()
                .map_err(|e| EngineError::Synthesis(format!("no random seed: {e}")))?,
        };
        let text = self
            .tokenizer
            .encode_up_to(request.text, MAX_TEXT_TOKENS, "text")?;
        let instruction = match request.instruct {
            Some(style) if !style.trim().is_empty() => {
                let style = self
                    .tokenizer
                    .encode_up_to(style, MAX_STYLE_TOKENS, "style")?;
                self.markers.instruction(&style)
            }
            _ => Vec::new(),
        };
        let prompt = Prompt {
            text: &text,
            instruction: &instruction,
            newline: self.markers.newline,
            voice: request.voice,
            language: Some(request.language).filter(|language| *language != AUTO),
        };
        let sampling = Sampling {
            temperature: request.temperature,
            seed,
        };
        let chunk_frames = chunk_frames(request.chunk_seconds, self.frame_rate);
        let max_frames = max_frames(text.len());
        tracing::debug!(
            tokens = text.len(),
            seed,
            chunk_frames,
            max_frames,
            "synthesis starts"
        );
        let end = self
            .model
            .synthesize(&prompt, sampling, chunk_frames, max_frames, on_audio)
            .map_err(|e| EngineError::Synthesis(e.to_string()))?;
        Ok(match end {
            End::Finished => Outcome::Finished,
            End::Stopped => Outcome::Stopped,
            End::Truncated => Outcome::Truncated,
        })
    }
}

/// Whole frames that fit into a chunk, at least one.
fn chunk_frames(seconds: f32, frame_rate: f32) -> usize {
    ((seconds.min(MAX_CHUNK_SECONDS) * frame_rate) as usize).max(1)
}

/// Where an utterance is cut off.
fn max_frames(text_tokens: usize) -> usize {
    MAX_FRAMES.min(BASE_FRAMES + FRAMES_PER_TOKEN * text_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_have_between_one_frame_and_two_seconds() {
        assert_eq!(chunk_frames(1.0, 12.5), 12);
        assert_eq!(chunk_frames(2.0, 12.5), 25);
        assert_eq!(chunk_frames(0.01, 12.5), 1);
        assert_eq!(chunk_frames(-1.0, 12.5), 1);
        assert_eq!(chunk_frames(f32::INFINITY, 12.5), 25);
        assert_eq!(chunk_frames(f32::NAN, 12.5), 25);
    }

    #[test]
    fn the_length_limit_follows_the_text() {
        assert_eq!(max_frames(1), 262);
        assert_eq!(max_frames(100), 1450);
        assert_eq!(max_frames(320), 4090);
        assert_eq!(max_frames(321), MAX_FRAMES);
        assert_eq!(max_frames(MAX_TEXT_TOKENS), MAX_FRAMES);
    }

    #[test]
    fn instruction_is_a_user_turn() {
        let markers = Markers {
            im_start: 1,
            im_end: 2,
            user: vec![3],
            newline: 4,
        };
        assert_eq!(markers.instruction(&[7, 8]), [1, 3, 4, 7, 8, 2, 4]);
    }
}
