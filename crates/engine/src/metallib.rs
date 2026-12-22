//! The compiled GPU kernels of MLX.
//!
//! MLX looks for `mlx.metallib` next to the program. The file has to come from the official
//! release, because kernels compiled with some versions of the Metal toolchain give wrong results
//! without any error.

use sha2::{Digest, Sha256};
use speech::EngineError;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// SHA-256 of `mlx.metallib` in the wheel `mlx-metal` 0.30.6 for macOS 26 on arm64. The same value
/// is in `scripts/fetch-metallib.sh`.
const SHA256: &str = "098480077b474e8529f9983c7702afcea31fb5f46d36040294951683aaa6158f";

/// Checks the file once per process. A failure is not remembered, so the file can still be added.
pub(crate) fn check() -> Result<(), EngineError> {
    static CHECKED: OnceLock<()> = OnceLock::new();
    if CHECKED.get().is_some() {
        return Ok(());
    }
    let path = expected_path().map_err(EngineError::Load)?;
    check_file(&path, SHA256).map_err(EngineError::Load)?;
    tracing::debug!(path = %path.display(), "GPU kernels are the tested ones");
    CHECKED.get_or_init(|| ());
    Ok(())
}

/// MLX asks the dynamic loader for the directory of its own code. It is linked statically, so that
/// is the directory of the program, without following symbolic links.
fn expected_path() -> Result<PathBuf, String> {
    let program = std::env::current_exe().map_err(|e| format!("cannot find the program: {e}"))?;
    Ok(program.with_file_name("mlx.metallib"))
}

fn check_file(path: &Path, sha256: &str) -> Result<(), String> {
    let hint = "reinstall tts, or run scripts/fetch-metallib.sh with the directory of the program";
    let actual = hash(path).map_err(|e| format!("GPU kernels {}: {e}; {hint}", path.display()))?;
    if actual != sha256 {
        return Err(format!(
            "GPU kernels {} are not the tested ones (SHA-256 {actual}); {hint}",
            path.display()
        ));
    }
    Ok(())
}

fn hash(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        match file.read(&mut buffer)? {
            0 => break,
            n => hasher.update(&buffer[..n]),
        }
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH_OF_ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn accepts_only_the_expected_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mlx.metallib");

        let missing = check_file(&path, HASH_OF_ABC).unwrap_err();
        assert!(missing.contains("mlx.metallib"), "{missing}");
        assert!(missing.contains("fetch-metallib.sh"), "{missing}");

        std::fs::write(&path, "abc").unwrap();
        check_file(&path, HASH_OF_ABC).unwrap();

        std::fs::write(&path, "abd").unwrap();
        let wrong = check_file(&path, HASH_OF_ABC).unwrap_err();
        assert!(wrong.contains("not the tested ones"), "{wrong}");
    }
}
