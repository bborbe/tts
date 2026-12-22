//! Interface between the speech engine and the server.
//!
//! An engine is created, used and dropped on one thread. Dropping it frees its GPU memory.

use std::ops::ControlFlow;
use std::path::Path;

/// What a model offers, read from its configuration files without loading it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Voice names in lower case, sorted.
    pub voices: Vec<String>,
    /// Language names in lower case, sorted, without `auto`.
    pub languages: Vec<String>,
    /// Samples per second of the generated mono audio.
    pub sample_rate: u32,
}

/// One text to speak. Voice and language have already been validated.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub text: &'a str,
    pub voice: &'a str,
    /// A language of the model, or `auto`.
    pub language: &'a str,
    /// Free-text style, for example "Very happy and excited."
    pub instruct: Option<&'a str>,
    pub temperature: f32,
    /// The same request with the same seed gives the same audio.
    pub seed: Option<u64>,
    /// Approximate length of each delivered chunk.
    pub chunk_seconds: f32,
}

/// How a synthesis ended without an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The model finished the text.
    Finished,
    /// The callback asked to stop.
    Stopped,
    /// The length limit was reached.
    Truncated,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum EngineError {
    #[error("cannot load the model: {0}")]
    Load(String),
    #[error("cannot synthesize: {0}")]
    Synthesis(String),
}

/// A loaded model.
pub trait Engine {
    fn info(&self) -> &ModelInfo;

    /// Delivers mono samples in `[-1.0, 1.0]` in order. `Break` stops generation before the next frame.
    fn synthesize(
        &self,
        request: &Request<'_>,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<Outcome, EngineError>;
}

/// Creates engines. Shared between threads, unlike the engines themselves.
pub trait EngineLoader: Send + Sync {
    fn info(&self, model_dir: &Path) -> Result<ModelInfo, EngineError>;
    fn load(&self, model_dir: &Path) -> Result<Box<dyn Engine>, EngineError>;
}
