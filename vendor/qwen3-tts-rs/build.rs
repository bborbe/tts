// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: MLX only, without its GPU kernels.

//! Builds MLX and links it. On Linux, only its C interface is built, and MLX itself comes from the
//! official Python package with CUDA support.

use std::env;
use std::path::{Path, PathBuf};

/// Directory `site-packages/mlx` of the Python package `mlx[cuda13]`. Linux only.
const MLX_DIR: &str = "TTS_MLX_DIR";

fn main() {
    println!("cargo:rerun-if-changed=cmake/CMakeLists.txt");
    println!("cargo:rerun-if-changed=mlx-c");
    println!("cargo:rerun-if-env-changed={MLX_DIR}");

    let target = |name: &str| env::var(name).unwrap_or_default();
    let os = target("CARGO_CFG_TARGET_OS");
    let arch = target("CARGO_CFG_TARGET_ARCH");
    match (os.as_str(), arch.as_str()) {
        ("macos", "aarch64") => link_metal(),
        ("linux", "x86_64") => link_cuda(),
        _ => panic!("MLX needs macOS on Apple silicon or Linux on x86_64"),
    }
}

fn link_metal() {
    let build = build_mlxc(cmake::Config::new("cmake"));
    search(&build.join("_deps/mlx-build"));
    println!("cargo:rustc-link-lib=static=mlx");
    println!("cargo:rustc-link-lib=c++");
    for framework in ["Accelerate", "Foundation", "Metal", "QuartzCore"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

fn link_cuda() {
    let Some(mlx) = env::var_os(MLX_DIR).map(PathBuf::from) else {
        panic!("{MLX_DIR} is not set; it names the directory of the Python package mlx[cuda13]");
    };
    let mut config = cmake::Config::new("cmake");
    config.define("MLX_DIR", mlx.join("share/cmake/MLX"));
    build_mlxc(config);
    search(&mlx.join("lib"));
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=stdc++");
}

/// Returns the build directory of CMake.
fn build_mlxc(mut config: cmake::Config) -> PathBuf {
    let build = config
        .profile("Release")
        .build_target("mlxc")
        .build()
        .join("build");
    search(&build.join("mlx-c"));
    println!("cargo:rustc-link-lib=static=mlxc");
    build
}

fn search(directory: &Path) {
    println!("cargo:rustc-link-search=native={}", directory.display());
}
