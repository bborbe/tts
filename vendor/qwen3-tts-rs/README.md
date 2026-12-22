# qwen3-tts-rs, modified copy

A reduced and modified copy of [second-state/qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs) at `f48b145`, Copyright 2026 Claude Code on behalf of Michael Yuan, Apache-2.0 (text in `../../third-party/Apache-2.0.txt`). It is not the original project; do not report its bugs there.

It runs the Qwen3-TTS CustomVoice models with their preset voices on Apple MLX. `crates/engine` is the only user.

Every changed file says so in its header. In short:

- Removed: libtorch backend, HTTP server, command-line programs, voice cloning and design, audio encoders, profiling.
- Loads checkpoints that are already quantized. Quantized layers are used as they are.
- Text is spread over the audio frames as in the reference implementation, with automatic language and dialects.
- Sampling: correct top-k threshold, repetition penalty once per code, blocked control codes, seeded.
- Activation functions as in the reference: SiLU in the text projection, exact GELU in the speech decoder.
- Errors of MLX calls are returned instead of ending the process. An error while the GPU executes the work (out of memory, timeout) still aborts the process: MLX throws it in Metal's completion handler, where it cannot be caught.
- MLX is built without its GPU kernels, see `cmake/CMakeLists.txt`.

`mlx-c` is an unmodified copy of [ml-explore/mlx-c](https://github.com/ml-explore/mlx-c) at `a1290d2` without its examples.
