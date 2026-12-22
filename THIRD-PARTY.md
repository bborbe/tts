# Third-party components

| Component | Where | License | Changes |
|---|---|---|---|
| [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs) at `f48b145` | `vendor/qwen3-tts-rs` | Apache-2.0 (declared in its `Cargo.toml`), text in `third-party/Apache-2.0.txt` | Modified, see its `README.md` and the file headers. Files not needed here were removed. |
| [mlx-c](https://github.com/ml-explore/mlx-c) at `a1290d2` and [MLX](https://github.com/ml-explore/mlx) 0.30.6 | `vendor/qwen3-tts-rs/mlx-c`, fetched at build time; `mlx.metallib` from the wheel `mlx-metal` 0.30.6, fetched by `scripts/fetch-metallib.sh` | MIT, text in `third-party/MLX-MIT.txt` | None in the sources. MLX is built without its GPU kernels. |

Rust crates from crates.io are listed in `Cargo.lock`.
