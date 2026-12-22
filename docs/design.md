# Design

| Crate | Task |
|---|---|
| `crates/speech` | The interface between engine and server. Types and traits only. |
| `crates/engine` | Implements `EngineLoader` and `Engine` with the vendored Qwen3 port. The only crate that knows MLX. |
| `crates/server` | Binary `tts`: configuration, REST, MCP, queue, playback, loudness, ducking, sessions. Tested with a fake engine. |

Threads of the server: one worker (loads, uses and drops the engine), one player, one for the history file, one for the ducking helper, and the HTTP runtime. MLX must be used by one thread at a time, so nothing but the worker touches the engine; `load` on a second thread is an error. For the same reason the process ends with `_exit`: a normal exit would run the destructors of MLX on the main thread while the worker may still be busy.

## Engine facts (2026-12-22, Apple M5 Max)

- **Tokenizer.** Without `tokenizer.json` the original port fell back to plain BPE and dropped every space. In that case the tokenizer is now built with byte-level splitting from `vocab.json`, `merges.txt` and the added tokens in `tokenizer_config.json`. Check: `Build is green` encodes to `[11066, 374, 6176]`.
- **GPU kernels.** `mlx.metallib` compiled with Xcode 27.3 (Metal toolchain 32023.928) gives babble at bf16. So MLX is built without its kernels, and the program uses the file from the PyPI wheel `mlx-metal` 0.30.6, `macosx_26_0_arm64` (wheel SHA-256 `d761ae26304f2c4b454eeea7f612a56919d9e5e57dbb1dc0788f8e34aa6f41c2`). It has to lie next to the executable and have the SHA-256 `098480077b474e8529f9983c7702afcea31fb5f46d36040294951683aaa6158f`, which is checked at the first load of a process.
- **Metal toolchain.** It is needed although no kernels are compiled: MLX asks it for its version and leaves out the fast code for the M5 GPU if there is no answer. The build stops in that case.
- **Sampling.** MLX `topk` returns unsorted values. The threshold is their minimum.
- **Repetition penalty** 1.05 applies once per distinct token, to the first codebook only.
- **Prompt.** The first text token goes into the prompt; each later one is added to one audio frame, then the end marker, then padding. Control codes from 2048 up, except the end marker 2150, are blocked in the first codebook.
- **8 bit.** Linear layers with 8 bits, groups of 64, affine mode. GPU memory: 2.85 GB loaded, at most 3.8 GB while speaking, 0 after release.
- **Speed** on a machine under heavy load (load average above 35): loading takes 2 to 3 s, the first chunk of 1 s arrives after 0.33 to 0.56 s, and one second of audio takes 0.35 to 0.64 s of work.
- **Warm-up.** MLX compiles GPU pipelines at their first use, which delayed the first message by about 1.4 s. `load` therefore speaks two short chunks that nobody hears. First sound through the server, with chunks of 0.5 s and no loudness warm-up, under the same load: 0.1 to 0.2 s after a load, 0.2 to 0.5 s later on, 1.3 to 2.9 s when the model has to be loaded again.
- One audio frame is 80 ms (12.5 per second), 24 kHz mono.
- **Length limit.** Sometimes the model misses its end marker and goes on, mostly with silence. In 375 utterances (125 combinations of text, voice and style in 10 languages, 3 seeds, temperature 0.6 and 0.9) this happened 3 times, with up to 1500 frames before the test stopped it. The limit of 250 + 12 frames per text token cuts off the two longest. Apart from these 3, the longest speech needed 59 % of the limit without a style (median 14 %) and 80 % with "extremely slowly, with long pauses". The rule max(75, 6 per token), which the batch mode of `mlx_audio` uses, would have cut 93 of the 375, mostly numbers, addresses and slow speech.
- **Long texts.** The model loses long texts. In one run each, prose of 2000 and of 3000 characters was spoken for 75 to 100 s, then came silence up to the limit of 4096 frames. `mlx_audio` did the same with the 2000 characters, so it is not caused by this port. Texts have to be split before they reach the engine to avoid this; that is not done yet.
- **End marker and top-k.** `mlx_audio` always keeps the end marker among the candidates, the original implementation and this one only if it is among the 50 most likely codes. In the 375 utterances it would have added a chance of about 0.02 in total to end anywhere, and practically none in the runaways, so it does not help.
- **Memory of a request.** Peak with chunks of 1, 2, 4 and 8 s: 3.8, 4.5, 5.8 and 7.5 GB, with no less work per second of audio. So chunks are at most 2 s long. A style adds 0.13 GB per 1000 tokens and delays the first sound.
- **GPU errors.** Errors of MLX calls are returned. If the GPU fails while it executes the work (out of memory, timeout), MLX throws in Metal's completion handler, where nobody can catch it, and the process aborts. launchd starts it again.
