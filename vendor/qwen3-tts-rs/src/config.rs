// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: only the keys in use, all of them required, and a check
// for variants of the architecture that this port does not implement.

//! Configuration files of a model directory.

use crate::error::{Error, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// All configuration files of a model.
#[derive(Debug, Clone)]
pub struct Config {
    /// `config.json`
    pub model: ModelConfig,
    /// `generation_config.json`
    pub generation: GenerationConfig,
    /// `speech_tokenizer/config.json`
    pub speech: SpeechConfig,
}

/// The language model that turns text into audio codes.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)] // The names are those of the file.
pub struct ModelConfig {
    pub tts_model_type: String,
    pub im_start_token_id: u32,
    pub im_end_token_id: u32,
    pub assistant_token_id: u32,
    pub tts_pad_token_id: u32,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub talker_config: TalkerConfig,
    /// Present if the weights are quantized.
    pub quantization: Option<Quantization>,
}

/// Storage format of quantized weights.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default = "affine")]
    pub mode: String,
}

fn affine() -> String {
    "affine".into()
}

/// The main transformer, which predicts the first code of each frame.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct TalkerConfig {
    #[serde(flatten)]
    pub transformer: TransformerConfig,
    pub vocab_size: u32,
    pub code_predictor_config: PredictorConfig,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    pub codec_pad_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
    /// Voices of the model.
    pub spk_id: HashMap<String, u32>,
    /// The dialect a voice speaks, or false.
    #[serde(default)]
    pub spk_is_dialect: HashMap<String, Dialect>,
    /// Languages and dialects of the model.
    pub codec_language_id: HashMap<String, u32>,
}

/// The small transformer, which predicts the other codes of a frame.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct PredictorConfig {
    #[serde(flatten)]
    pub transformer: TransformerConfig,
    pub vocab_size: u32,
    pub num_code_groups: usize,
}

/// Shape of a transformer.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct TransformerConfig {
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    hidden_act: String,
    attention_bias: bool,
    rope_scaling: Option<RopeScaling>,
}

#[derive(Debug, Clone, Deserialize)]
struct RopeScaling {
    rope_type: String,
}

/// Value of `spk_is_dialect`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Dialect {
    /// Always false in practice.
    Flag(bool),
    /// A key of `codec_language_id`.
    Name(String),
}

/// Sampling parameters that a request cannot change.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct GenerationConfig {
    pub repetition_penalty: f32,
    pub top_k: i32,
    pub subtalker_top_k: i32,
}

/// The decoder that turns audio codes into samples.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct SpeechConfig {
    pub output_sample_rate: u32,
    /// Samples per frame.
    pub decode_upsample_rate: u32,
    pub decoder_config: DecoderConfig,
}

/// Shape of the speech decoder.
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs)]
pub struct DecoderConfig {
    #[serde(flatten)]
    pub transformer: TransformerConfig,
    pub codebook_size: u32,
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub sliding_window: i32,
    pub upsample_rates: Vec<i32>,
    pub upsampling_ratios: Vec<i32>,
}

impl Config {
    /// Reads and checks the files. Does not touch the weights or the GPU.
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let model_path = dir.join("config.json");
        let speech_path = dir.join("speech_tokenizer/config.json");
        let mut config = Self {
            model: read(&model_path)?,
            generation: read(&dir.join("generation_config.json"))?,
            speech: read(&speech_path)?,
        };
        let talker = &mut config.model.talker_config;
        lower_case_keys(&mut talker.spk_id);
        lower_case_keys(&mut talker.spk_is_dialect);
        lower_case_keys(&mut talker.codec_language_id);
        config
            .model
            .check()
            .map_err(|e| Error::load(&model_path, e))?;
        config
            .speech
            .check(&config.model)
            .map_err(|e| Error::load(&speech_path, e))?;
        Ok(config)
    }
}

/// Requests name voices and languages in lower case.
fn lower_case_keys<T>(map: &mut HashMap<String, T>) {
    *map = map.drain().map(|(k, v)| (k.to_lowercase(), v)).collect();
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::load(path, e))?;
    serde_json::from_str(&text).map_err(|e| Error::load(path, e))
}

impl ModelConfig {
    fn check(&self) -> std::result::Result<(), String> {
        if self.tts_model_type != "custom_voice" {
            return Err(format!(
                "tts_model_type '{}' is not supported, only 'custom_voice'",
                self.tts_model_type
            ));
        }
        let talker = &self.talker_config;
        let predictor = &talker.code_predictor_config;
        talker.transformer.check()?;
        predictor.transformer.check()?;
        // Only models whose transformers differ in width have the projection between them.
        if talker.transformer.hidden_size == predictor.transformer.hidden_size {
            return Err(format!(
                "models with a hidden_size of {} in both transformers, such as those with 0.6B \
                 parameters, are not supported",
                predictor.transformer.hidden_size
            ));
        }
        if talker.codec_eos_token_id >= talker.vocab_size
            || predictor.vocab_size > talker.vocab_size
        {
            return Err("the audio codes do not fit into vocab_size".into());
        }
        match &self.quantization {
            Some(q) if q.mode != "affine" => {
                Err(format!("quantization mode '{}' is not supported", q.mode))
            }
            _ => Ok(()),
        }
    }
}

impl TransformerConfig {
    fn check(&self) -> std::result::Result<(), String> {
        if self.hidden_act != "silu" {
            return Err(format!("hidden_act '{}' is not supported", self.hidden_act));
        }
        if self.attention_bias {
            return Err("attention_bias is not supported".into());
        }
        match &self.rope_scaling {
            // The "mrope" sections only matter if the three positions of a token differ. For
            // speech they are always equal.
            Some(scaling) if scaling.rope_type != "default" => Err(format!(
                "rope_type '{}' is not supported",
                scaling.rope_type
            )),
            _ => Ok(()),
        }
    }
}

impl SpeechConfig {
    fn check(&self, model: &ModelConfig) -> std::result::Result<(), String> {
        let decoder = &self.decoder_config;
        decoder.transformer.check()?;
        let predictor = &model.talker_config.code_predictor_config;
        if decoder.num_quantizers != predictor.num_code_groups
            || decoder.codebook_size != predictor.vocab_size
        {
            return Err("the speech decoder does not fit the model".into());
        }
        let rates = decoder.upsample_rates.iter();
        let factor: i32 = rates.chain(&decoder.upsampling_ratios).product();
        if u32::try_from(factor) != Ok(self.decode_upsample_rate) || self.output_sample_rate == 0 {
            return Err("the sample rates contradict each other".into());
        }
        if decoder.sliding_window < 1 {
            return Err("sliding_window must be positive".into());
        }
        Ok(())
    }
}
