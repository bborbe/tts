//! Text tokenizer of the model.

use serde::Deserialize;
use speech::EngineError;
use std::collections::BTreeMap;
use std::path::Path;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

/// How Qwen2 cuts a text into words before the byte-level merges. Fixed by the tokenizer class; no
/// file of the model contains it unless there is a `tokenizer.json`.
const WORDS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
struct TokenizerConfig {
    tokenizer_class: String,
    added_tokens_decoder: BTreeMap<String, AddedTokenConfig>,
}

#[derive(Deserialize)]
struct AddedTokenConfig {
    content: String,
    lstrip: bool,
    normalized: bool,
    rstrip: bool,
    single_word: bool,
    special: bool,
}

/// Turns text into the token ids of the model.
pub(crate) struct TextTokenizer(Tokenizer);

impl TextTokenizer {
    /// Uses `tokenizer.json` if the model has one, else builds the tokenizer from `vocab.json`,
    /// `merges.txt` and `tokenizer_config.json`.
    pub(crate) fn from_model_dir(dir: &Path) -> Result<Self, EngineError> {
        let complete = dir.join("tokenizer.json");
        let mut tokenizer = if complete.exists() {
            Tokenizer::from_file(&complete).map_err(|e| load_error(&complete, e))?
        } else {
            build(dir)?
        };
        // A marker such as `<|im_end|>` inside a message is text to speak, not a command.
        tokenizer.set_encode_special_tokens(true);
        Ok(Self(tokenizer))
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        let encoding = self
            .0
            .encode_fast(text, false)
            .map_err(|e| EngineError::Synthesis(format!("cannot tokenize the text: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Fails for more than `max_tokens`. `what` names the text in the error.
    pub(crate) fn encode_up_to(
        &self,
        text: &str,
        max_tokens: usize,
        what: &str,
    ) -> Result<Vec<u32>, EngineError> {
        /// Far more than in any language, to refuse a huge text before the work of encoding it.
        const MAX_BYTES_PER_TOKEN: usize = 32;
        let too_long = |length: String| {
            let limit = format!("the {what} is too long: {length}, at most {max_tokens} tokens");
            Err(EngineError::Synthesis(limit))
        };
        if text.len() > max_tokens.saturating_mul(MAX_BYTES_PER_TOKEN) {
            return too_long(format!("{} bytes", text.len()));
        }
        let tokens = self.encode(text)?;
        if tokens.len() > max_tokens {
            return too_long(format!("{} tokens", tokens.len()));
        }
        Ok(tokens)
    }
}

fn load_error(path: &Path, reason: impl std::fmt::Display) -> EngineError {
    EngineError::Load(format!("{}: {reason}", path.display()))
}

fn build(dir: &Path) -> Result<Tokenizer, EngineError> {
    let config_path = dir.join("tokenizer_config.json");
    let config = std::fs::read_to_string(&config_path).map_err(|e| load_error(&config_path, e))?;
    let config: TokenizerConfig =
        serde_json::from_str(&config).map_err(|e| load_error(&config_path, e))?;
    if !config.tokenizer_class.starts_with("Qwen2Tokenizer") {
        return Err(load_error(
            &config_path,
            format!("unknown tokenizer_class '{}'", config.tokenizer_class),
        ));
    }

    let vocab = dir.join("vocab.json");
    let merges = dir.join("merges.txt");
    let (Some(vocab_file), Some(merges_file)) = (vocab.to_str(), merges.to_str()) else {
        return Err(load_error(dir, "the path is not valid UTF-8"));
    };
    let model = BPE::from_file(vocab_file, merges_file)
        .build()
        .map_err(|e| load_error(dir, format!("vocab.json or merges.txt: {e}")))?;

    let mut tokenizer = Tokenizer::new(model);
    let words = Split::new(
        SplitPattern::Regex(WORDS.into()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| load_error(dir, e))?;
    let bytes = ByteLevel::new(false, true, false);
    tokenizer
        .with_normalizer(Some(NFC))
        .map_err(|e| load_error(dir, e))?;
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![words.into(), bytes.into()])));
    add_tokens(&mut tokenizer, config.added_tokens_decoder)
        .map_err(|e| load_error(&config_path, e))?;
    Ok(tokenizer)
}

/// The library numbers added tokens in the order in which they arrive, after the vocabulary. The
/// result is compared with the ids in the file.
fn add_tokens(
    tokenizer: &mut Tokenizer,
    tokens: BTreeMap<String, AddedTokenConfig>,
) -> Result<(), String> {
    let mut numbered = Vec::with_capacity(tokens.len());
    for (id, token) in tokens {
        let id: u32 = id.parse().map_err(|e| format!("token id '{id}': {e}"))?;
        numbered.push((id, token));
    }
    numbered.sort_by_key(|(id, _)| *id);
    for (id, token) in numbered {
        let added = AddedToken::from(token.content.clone(), token.special)
            .lstrip(token.lstrip)
            .rstrip(token.rstrip)
            .normalized(token.normalized)
            .single_word(token.single_word);
        if token.special {
            tokenizer.add_special_tokens([added])
        } else {
            tokenizer.add_tokens([added])
        }
        .map_err(|e| format!("token {}: {e}", token.content))?;
        let actual = tokenizer.token_to_id(&token.content);
        if actual != Some(id) {
            return Err(format!(
                "token {} has the id {actual:?} instead of {id}",
                token.content
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The part of the model's vocabulary that the texts below need, with the original ids.
    const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tokenizer");
    const FILES: [&str; 3] = ["vocab.json", "merges.txt", "tokenizer_config.json"];

    fn copy_of_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for file in FILES {
            std::fs::copy(Path::new(FIXTURE).join(file), dir.path().join(file)).unwrap();
        }
        dir
    }

    #[test]
    fn matches_the_reference_tokenizer() {
        let tokenizer = TextTokenizer::from_model_dir(Path::new(FIXTURE)).unwrap();
        let encode = |text| tokenizer.encode(text).unwrap();
        assert_eq!(encode("Build is green"), [11066, 374, 6176]);
        assert_eq!(
            encode("Don't stop, it's 42.  Größe\n\nok"),
            [8002, 944, 2936, 11, 432, 594, 220, 19, 17, 13, 220, 137208, 271, 562]
        );
        // Composed and decomposed letters are the same.
        assert_eq!(encode("Gro\u{308}ße"), encode("Größe"));
        assert_eq!(encode(""), [0; 0]);
    }

    #[test]
    fn refuses_long_texts() {
        let tokenizer = TextTokenizer::from_model_dir(Path::new(FIXTURE)).unwrap();
        let encode = |text: &str| tokenizer.encode_up_to(text, 3, "text");
        assert_eq!(encode("Build is green").unwrap().len(), 3);
        for (text, length) in [
            ("Build is green green".to_owned(), "4 tokens"),
            (" ".repeat(97), "97 bytes"),
        ] {
            let error = encode(&text).unwrap_err().to_string();
            assert!(error.contains("text is too long"), "{error}");
            assert!(error.contains(length), "{error}");
        }
    }

    #[test]
    fn reads_added_tokens_but_never_special_ones_from_text() {
        let tokenizer = TextTokenizer::from_model_dir(Path::new(FIXTURE)).unwrap();
        let special = tokenizer.0.token_to_id("<|im_start|>").unwrap();
        let normal = tokenizer.0.token_to_id("<think>").unwrap();
        assert_eq!(tokenizer.encode("<think>").unwrap(), [normal]);
        assert!(!tokenizer.encode("<|im_start|>").unwrap().contains(&special));
    }

    #[test]
    fn prefers_tokenizer_json() {
        let dir = copy_of_fixture();
        let built = TextTokenizer::from_model_dir(dir.path()).unwrap();
        built
            .0
            .save(dir.path().join("tokenizer.json"), false)
            .unwrap();
        for file in FILES {
            std::fs::remove_file(dir.path().join(file)).unwrap();
        }
        let read = TextTokenizer::from_model_dir(dir.path()).unwrap();
        assert_eq!(read.encode("Build is green").unwrap(), [11066, 374, 6176]);

        // A damaged file is an error, even if the tokenizer could be built from the others.
        std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
        for file in FILES {
            std::fs::copy(Path::new(FIXTURE).join(file), dir.path().join(file)).unwrap();
        }
        assert!(TextTokenizer::from_model_dir(dir.path()).is_err());
    }

    #[test]
    fn fails_without_one_of_the_files() {
        for file in FILES {
            let dir = copy_of_fixture();
            std::fs::remove_file(dir.path().join(file)).unwrap();
            let result = TextTokenizer::from_model_dir(dir.path());
            assert!(matches!(result, Err(EngineError::Load(_))), "{file}");
        }
    }

    #[test]
    fn fails_if_ids_do_not_match() {
        let dir = copy_of_fixture();
        let path = dir.path().join("tokenizer_config.json");
        let config = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, config.replace("\"80\"", "\"99\"")).unwrap();
        let Err(error) = TextTokenizer::from_model_dir(dir.path()) else {
            panic!("accepted");
        };
        assert!(error.to_string().contains("instead of"), "{error}");
    }
}
