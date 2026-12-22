# CLAUDE.md

Instructions for working on `bborbe/tts`.

## What This Is

A local speech server for macOS on Apple Silicon. REST, MCP and a web page in front of one queue, one speech model and one audio output.

| Path | Contents |
|---|---|
| `crates/speech` | the interface between engine and server |
| `crates/engine` | Qwen3-TTS on MLX: tokenizer, loading, warm-up, kernel file check |
| `crates/server` | everything else, binary `tts` |
| `vendor/qwen3-tts-rs` | modified copy of the model code, with `mlx-c` unchanged |
| `helper` | separate Swift app that lowers other applications |
| `web/index.html` | the page, compiled into the binary |

Behaviour is defined in `docs/spec.md`. Change it first, then the code. `docs/design.md` explains the structure, `docs/decisions.md` what the spec leaves open.

## Non-Obvious Invariants

- **This is an independent implementation.** Do not read or copy code from `tts-mcp`, its predecessor. `LICENSE` names one copyright holder; code from others goes to `vendor/` and `THIRD-PARTY.md`.
- **MLX is used from one thread only**, the worker in `crates/server/src/worker.rs`: load, synthesize and drop.
- **`mlx.metallib` comes from the official MLX release, never from a local build.** Kernels compiled with Xcode 27.3 made the model babble. `scripts/fetch-metallib.sh` and `crates/engine/src/metallib.rs` check the same hash; it has to fit the MLX version in `vendor/qwen3-tts-rs/cmake/CMakeLists.txt`.
- **The process ends with `_exit`** (`crates/server/src/main.rs`), because MLX's destructors must not run while the worker is busy.
- **The program runs under its real path.** `Program::resolve` (`crates/server/src/program.rs`) has to stay the first call in `main`: Homebrew starts `tts` through a link, and MLX looks for `mlx.metallib` next to the path of the start.
- **The server ends by itself after an upgrade**, when it is idle and a restart would start another file. Every new kind of pending work has to be known to `Queue::shut_down_if_idle`.
- **`TTS_VERSION` at build time sets the version of a release.** The version in `Cargo.toml` is only the last resort and is not raised.
- **The bundle id and socket path of `helper` still say `tts-mcp`.** macOS ties the audio permission to them.
- **The jump token never appears in a log, an error or a response.**
- **No message text above log level `debug`.**

## Build and Test

```bash
make precommit                    # install format test check — before every commit
make test                         # without sound, model or GPU
make check                        # lint formatcheck audit trivy licenses
make test-model MODEL=DIR         # real model and GPU, no sound; run after changes to engine or vendor
```

CI has no GPU access and no model, so it cannot run `test-model`. Say in the PR whether you did.

## Git Workflow

Feature branch in a worktree → PR to `master` → merge commit.

`.maintainer.yaml` sets `autoRelease: true`: add bullets under `## Unreleased` in `CHANGELOG.md` with a conventional prefix, and the releaser renames the header and tags after the merge. Never tag or rename `## Unreleased` yourself.
