//! Passes the commit of the source on to `src/identity.rs`.

mod build_git;

use std::path::Path;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = build_git::read(&root);
    println!("cargo:rustc-env=TTS_COMMIT={}", source.commit);
    println!("cargo:rustc-env=TTS_COMMITTED={}", source.committed);
    // Only files that exist: cargo repeats the build every time if one is missing.
    for path in build_git::files_that_change_with_a_commit(&root) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    // An edit of the source can make the commit dirty without touching any file of git.
    for name in ["crates", "vendor", "web", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={}", root.join(name).display());
    }
}
