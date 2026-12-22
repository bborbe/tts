// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for the `tts` project in 2026: MLX only, without its GPU kernels.

//! Builds MLX and links it.

fn main() {
    let target = |name: &str| std::env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "macos" || target("CARGO_CFG_TARGET_ARCH") != "aarch64" {
        panic!("MLX needs macOS on Apple silicon");
    }
    println!("cargo:rerun-if-changed=cmake/CMakeLists.txt");
    println!("cargo:rerun-if-changed=mlx-c");

    let out = cmake::Config::new("cmake")
        .profile("Release")
        .build_target("mlxc")
        .build();
    let build = out.join("build");
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("mlx-c").display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("_deps/mlx-build").display()
    );
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");
    println!("cargo:rustc-link-lib=c++");
    for framework in ["Accelerate", "Foundation", "Metal", "QuartzCore"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
