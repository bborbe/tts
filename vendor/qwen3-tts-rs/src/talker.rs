// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: preset voices only, text that is spread over the frames,
// automatic language, dialects, activation from the configuration, one frame per call.

//! The language model that turns text tokens into frames of audio codes.
//!
//! A frame has 16 codes for 80 ms of audio. The talker, a 28-layer transformer, predicts the first
//! code. The predictor, a 5-layer transformer, then predicts the others one after the other.

use crate::config::{GenerationConfig, ModelConfig};
use crate::error::{Error, Result};
use crate::layers::{Cache, Kind, Linear, Transformer};
use crate::mlx::{Array, Dtype};
use crate::weights::Weights;

mod sampling;
pub use sampling::Sampling;
use sampling::{FirstCodeFilter, Sampler};

/// Talker positions that the key-value cache grows by: 20 seconds of audio.
const TALKER_CACHE_STEP: i32 = 256;

/// What to say, as token ids of the text tokenizer.
#[derive(Debug, Clone, Copy)]
pub struct Prompt<'a> {
    /// The text, without markers. Must not be empty.
    pub text: &'a [u32],
    /// A complete chat turn that describes the style. May be empty.
    pub instruction: &'a [u32],
    /// The line break between a role and the text.
    pub newline: u32,
    /// A key of `spk_id`.
    pub voice: &'a str,
    /// A key of `codec_language_id`, or `None` to let the model decide.
    pub language: Option<&'a str>,
}

/// Predicts the codes of a frame after the first one.
struct Predictor {
    /// One table per code, for the codes after the first one.
    embeddings: Vec<Array>,
    projection: Linear,
    transformer: Transformer,
    heads: Vec<Linear>,
}

impl Predictor {
    fn load(weights: &mut Weights, config: &ModelConfig) -> Result<Self> {
        let config = &config.talker_config.code_predictor_config;
        let module = "talker.code_predictor";
        let codes = 0..config.num_code_groups - 1;
        Ok(Self {
            embeddings: codes
                .clone()
                .map(|i| weights.take(&format!("{module}.model.codec_embedding.{i}.weight"), 2))
                .collect::<Result<_>>()?,
            projection: weights.linear(&format!("{module}.small_to_mtp_projection"), true)?,
            transformer: Transformer::load(
                weights,
                &format!("{module}.model"),
                &config.transformer,
                Kind::Language,
            )?,
            heads: codes
                .map(|i| weights.linear(&format!("{module}.lm_head.{i}"), false))
                .collect::<Result<_>>()?,
        })
    }

    /// Adds the other codes to `codes`, which holds the first one. Returns the sum of the
    /// embeddings of all codes.
    fn complete(
        &self,
        hidden: &Array,
        first_embedding: Array,
        codes: &mut Vec<Array>,
        sampler: &mut Sampler,
        top_k: i32,
    ) -> Result<Array> {
        let length = self.heads.len() as i32 + 1;
        let mut cache = Cache::full(&self.transformer, length);
        let mut input = Array::concat(&[hidden, &first_embedding], 1)?;
        let mut sum = first_embedding;
        for (head, table) in self.heads.iter().zip(&self.embeddings) {
            let projected = self.projection.forward(&input)?;
            let hidden = self.transformer.last_hidden(&projected, &mut cache)?;
            let logits = head.forward(&hidden)?.reshape(&[1, -1])?;
            let code = sampler.draw(&logits, top_k)?;
            input = table.take(&code, 0)?;
            sum = sum.add(&input)?;
            codes.push(code);
        }
        Ok(sum)
    }
}

/// The loaded language model.
pub(crate) struct Talker {
    config: ModelConfig,
    generation: GenerationConfig,
    text_embedding: Array,
    text_fc1: Linear,
    text_fc2: Linear,
    code_embedding: Array,
    transformer: Transformer,
    head: Linear,
    predictor: Predictor,
}

impl Talker {
    pub(crate) fn load(
        weights: &mut Weights,
        config: ModelConfig,
        generation: GenerationConfig,
    ) -> Result<Self> {
        let talker = &config.talker_config;
        Ok(Self {
            text_embedding: weights.take("talker.model.text_embedding.weight", 2)?,
            text_fc1: weights.linear("talker.text_projection.linear_fc1", true)?,
            text_fc2: weights.linear("talker.text_projection.linear_fc2", true)?,
            code_embedding: weights.take("talker.model.codec_embedding.weight", 2)?,
            transformer: Transformer::load(
                weights,
                "talker.model",
                &talker.transformer,
                Kind::Language,
            )?,
            head: weights.linear("talker.codec_head", false)?,
            predictor: Predictor::load(weights, &config)?,
            config,
            generation,
        })
    }

    fn embed_text(&self, ids: &[u32]) -> Result<Array> {
        let ids = Array::from_u32(ids, &[1, ids.len() as i32])?;
        let rows = self.text_embedding.take(&ids, 0)?;
        self.text_fc2
            .forward(&self.text_fc1.forward(&rows)?.silu()?)
    }

    fn embed_codes(&self, ids: &[u32]) -> Result<Array> {
        let ids = Array::from_u32(ids, &[1, ids.len() as i32])?;
        self.code_embedding.take(&ids, 0)
    }

    /// Prepares an utterance.
    pub(crate) fn start(&self, prompt: &Prompt<'_>, sampling: Sampling) -> Result<Generator<'_>> {
        let (text, codes) = prompt_streams(&self.config, prompt)?;
        let limit = self.text_embedding.dim(0) as u32;
        if let Some(id) = prompt
            .instruction
            .iter()
            .chain(&text)
            .find(|&&id| id >= limit)
        {
            return Err(Error::Input(format!("token {id} is not in the vocabulary")));
        }
        let role = ROLE_LENGTH as i32;
        let overlap = codes.len() as i32;
        let text = self.embed_text(&text)?;
        let mut parts = Vec::new();
        if !prompt.instruction.is_empty() {
            parts.push(self.embed_text(prompt.instruction)?);
        }
        parts.push(text.slice(1, 0, role)?);
        parts.push(
            text.slice(1, role, overlap)?
                .add(&self.embed_codes(&codes)?)?,
        );
        let start = role + overlap;
        let talker = &self.config.talker_config;
        Ok(Generator {
            model: self,
            input: Array::concat(&parts.iter().collect::<Vec<_>>(), 1)?,
            pending_text: text.slice(1, start, text.dim(1) - start)?,
            frames: 0,
            cache: Cache::full(&self.transformer, TALKER_CACHE_STEP),
            sampler: Sampler::new(sampling),
            filter: FirstCodeFilter::new(
                talker.vocab_size,
                talker.code_predictor_config.vocab_size,
                talker.codec_eos_token_id,
                self.generation.repetition_penalty,
            )?,
        })
    }
}

/// `<|im_start|>`, `assistant` and a line break.
const ROLE_LENGTH: usize = 3;

/// The two streams of the prompt as token ids.
///
/// The text stream starts with the role, which stands alone. From then on, both streams are added
/// position by position. The code stream announces language and voice and ends with the start
/// marker of the audio, which coincides with the first text token. The rest of the text stream is
/// longer than the code stream: one of its tokens is added to each generated frame, and the
/// padding at its end is repeated for all further frames.
fn prompt_streams(config: &ModelConfig, prompt: &Prompt<'_>) -> Result<(Vec<u32>, Vec<u32>)> {
    let talker = &config.talker_config;
    if prompt.text.is_empty() {
        return Err(Error::Input("the text is empty".into()));
    }
    let voice = *talker
        .spk_id
        .get(prompt.voice)
        .ok_or_else(|| Error::Input(format!("unknown voice '{}'", prompt.voice)))?;
    let mut codes = match config.language_id(prompt.voice, prompt.language)? {
        Some(language) => vec![
            talker.codec_think_id,
            talker.codec_think_bos_id,
            language,
            talker.codec_think_eos_id,
        ],
        None => vec![
            talker.codec_nothink_id,
            talker.codec_think_bos_id,
            talker.codec_think_eos_id,
        ],
    };
    codes.extend([voice, talker.codec_pad_id, talker.codec_bos_id]);

    let mut text = vec![
        config.im_start_token_id,
        config.assistant_token_id,
        prompt.newline,
    ];
    text.resize(ROLE_LENGTH + codes.len() - 2, config.tts_pad_token_id);
    text.push(config.tts_bos_token_id);
    text.extend(prompt.text);
    text.extend([config.tts_eos_token_id, config.tts_pad_token_id]);
    Ok((text, codes))
}

impl ModelConfig {
    /// The code of a language, or `None` if the model shall decide. A voice with a dialect uses
    /// the dialect instead of Chinese and of an automatic choice.
    fn language_id(&self, voice: &str, language: Option<&str>) -> Result<Option<u32>> {
        use crate::config::Dialect;
        let talker = &self.talker_config;
        if matches!(language, None | Some("chinese")) {
            if let Some(Dialect::Name(dialect)) = talker.spk_is_dialect.get(voice) {
                if let Some(id) = talker.codec_language_id.get(dialect) {
                    return Ok(Some(*id));
                }
            }
        }
        match language {
            None => Ok(None),
            Some(name) => match talker.codec_language_id.get(name) {
                Some(id) => Ok(Some(*id)),
                None => Err(Error::Input(format!("unknown language '{name}'"))),
            },
        }
    }
}

/// An utterance in progress.
pub(crate) struct Generator<'a> {
    model: &'a Talker,
    /// Input for the next frame, `[1, time, hidden]`.
    input: Array,
    /// Text that is added to the following frames; its last position is the padding.
    pending_text: Array,
    frames: i32,
    cache: Cache,
    sampler: Sampler,
    filter: FirstCodeFilter,
}

impl Generator<'_> {
    /// Records the computation of the next frame, `[1, 1, codes]`, without running it. The first
    /// code is the end marker if the utterance is complete; the other codes then mean nothing.
    pub(crate) fn next_frame(&mut self) -> Result<Array> {
        let model = self.model;
        let hidden = model
            .transformer
            .last_hidden(&self.input, &mut self.cache)?;
        let logits = model.head.forward(&hidden)?.reshape(&[1, -1])?;
        let logits = self.filter.apply(&logits)?;
        let first = self.sampler.draw(&logits, model.generation.top_k)?;
        self.filter.record(&first)?;

        let embedding = model.code_embedding.take(&first, 0)?;
        let mut codes = vec![first];
        let sum = model.predictor.complete(
            &hidden,
            embedding,
            &mut codes,
            &mut self.sampler,
            model.generation.subtalker_top_k,
        )?;
        let position = self.frames.min(self.pending_text.dim(1) - 1);
        self.input = sum.add(&self.pending_text.slice(1, position, 1)?)?;
        self.frames += 1;
        Array::concat(&codes.iter().collect::<Vec<_>>(), 1)?
            .astype(Dtype::UINT32)?
            .reshape(&[1, 1, -1])
    }

    /// What the frame after the last recorded one needs, so that it can be computed early.
    pub(crate) fn state(&self) -> &Array {
        &self.input
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Dialect;

    fn config() -> ModelConfig {
        let transformer = serde_json::json!({
            "hidden_size": 2, "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
            "head_dim": 2, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "hidden_act": "silu",
            "attention_bias": false, "rope_scaling": null,
        });
        let mut predictor = transformer.clone();
        predictor["vocab_size"] = 20.into();
        predictor["num_code_groups"] = 16.into();
        let mut talker = transformer;
        for (key, value) in [
            ("vocab_size", 30),
            ("codec_bos_id", 21),
            ("codec_eos_token_id", 22),
            ("codec_pad_id", 23),
            ("codec_think_id", 24),
            ("codec_nothink_id", 25),
            ("codec_think_bos_id", 26),
            ("codec_think_eos_id", 27),
        ] {
            talker[key] = value.into();
        }
        talker["code_predictor_config"] = predictor;
        talker["spk_id"] = serde_json::json!({"ryan": 50, "eric": 51});
        talker["spk_is_dialect"] = serde_json::json!({"ryan": false, "eric": "sichuan"});
        talker["codec_language_id"] =
            serde_json::json!({"english": 60, "chinese": 61, "sichuan": 62});
        serde_json::from_value(serde_json::json!({
            "tts_model_type": "custom_voice",
            "im_start_token_id": 1, "im_end_token_id": 2, "assistant_token_id": 3,
            "tts_pad_token_id": 4, "tts_bos_token_id": 5, "tts_eos_token_id": 6,
            "talker_config": talker,
        }))
        .unwrap()
    }

    fn prompt<'a>(voice: &'a str, language: Option<&'a str>) -> Prompt<'a> {
        Prompt {
            text: &[100, 101, 102],
            instruction: &[],
            newline: 9,
            voice,
            language,
        }
    }

    #[test]
    fn first_text_token_meets_the_start_marker() {
        let (text, codes) = prompt_streams(&config(), &prompt("ryan", Some("english"))).unwrap();
        assert_eq!(codes, [24, 26, 60, 27, 50, 23, 21]);
        let pads = [4; 5];
        let expected = [&[1, 3, 9][..], &pads, &[5, 100, 101, 102, 6, 4]].concat();
        assert_eq!(text, expected);
        assert_eq!(text[ROLE_LENGTH + codes.len() - 1], 100);
    }

    #[test]
    fn automatic_language_has_a_shorter_prefix() {
        let (text, codes) = prompt_streams(&config(), &prompt("ryan", None)).unwrap();
        assert_eq!(codes, [25, 26, 27, 50, 23, 21]);
        assert_eq!(text[ROLE_LENGTH + codes.len() - 1], 100);
    }

    #[test]
    fn dialect_replaces_chinese_and_automatic_only() {
        let config = config();
        let id = |voice, language| config.language_id(voice, language).unwrap();
        assert_eq!(id("eric", None), Some(62));
        assert_eq!(id("eric", Some("chinese")), Some(62));
        assert_eq!(id("eric", Some("english")), Some(60));
        assert_eq!(id("ryan", Some("chinese")), Some(61));
        assert_eq!(
            config.talker_config.spk_is_dialect["ryan"],
            Dialect::Flag(false)
        );
    }

    #[test]
    fn rejects_unknown_names_and_empty_text() {
        let config = config();
        assert!(prompt_streams(&config, &prompt("nobody", None)).is_err());
        assert!(prompt_streams(&config, &prompt("ryan", Some("klingon"))).is_err());
        let mut empty = prompt("ryan", None);
        empty.text = &[];
        assert!(prompt_streams(&config, &empty).is_err());
    }
}
