# Third-party components

The texts are in `third-party/`. Everything below is in the program `tts` or in `mlx.metallib`, except where it says otherwise.

| Component | Where it comes from | License and text | Changes |
|---|---|---|---|
| [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs) at `f48b145` | `vendor/qwen3-tts-rs` | Apache-2.0 (declared in its `Cargo.toml`), `Apache-2.0.txt` | Modified, see its `README.md` and the file headers. Files not needed here were removed. |
| [mlx-c](https://github.com/ml-explore/mlx-c) at `a1290d2` | `vendor/qwen3-tts-rs/mlx-c` | MIT, `mlx-c-MIT.txt` | None |
| [MLX](https://github.com/ml-explore/mlx) 0.30.6 | fetched at build time; `mlx.metallib` from the wheel `mlx-metal` 0.30.6, fetched by `scripts/fetch-metallib.sh` | MIT, `MLX-MIT.txt` | None in the sources. MLX is built without its GPU kernels. |

MLX brings along or fetches at build time:

| Component | Where it ends up | License and text |
|---|---|---|
| [metal-cpp](https://developer.apple.com/metal/cpp/) 26 | `tts` | Apache-2.0, `metal-cpp-Apache-2.0.txt` |
| [nlohmann/json](https://github.com/nlohmann/json) 3.11.3, with parts by Evan Nemerson, the Abseil Authors, Björn Hoehrmann and Florian Loitsch | `tts` | MIT, `nlohmann-json-MIT.txt` |
| [fmt](https://github.com/fmtlib/fmt) 12.1.0 | `tts` | MIT, `fmt-MIT.txt` |
| [ThreadPool](https://github.com/progschj/ThreadPool), modified by MLX | `tts` | Zlib, `ThreadPool-Zlib.txt` |
| Small vector of [V8](https://github.com/v8/v8), modified by MLX | `tts` | BSD-3-Clause, `V8-BSD-3-Clause.txt` |
| [PocketFFT](https://github.com/mreineck/pocketfft) | `tts`; only its start-up code, because nothing here uses a Fourier transform | BSD-3-Clause, `PocketFFT-BSD-3-Clause.txt` |
| `expm1f` by Norbert Juffa | `mlx.metallib` | BSD-2-Clause, `expm1f-BSD-2-Clause.txt` |
| `cexpf` of [Thrust](https://github.com/NVIDIA/cccl), modified by MLX | `mlx.metallib` | Apache-2.0, `cexpf-Apache-2.0.txt` for the notice and `Apache-2.0.txt` for the text |

MLX also fetches gguflib, but nothing of it is linked.

The Rust standard library is linked, too: MIT or Apache-2.0, `Rust-MIT.txt`. The Rust crates from crates.io are listed in `Cargo.lock`. `scripts/licenses.sh OUTPUT` writes the licenses of those in `tts` into one file, which belongs to every binary release together with this file and `third-party/`.
