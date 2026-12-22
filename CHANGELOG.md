# Changelog

All notable changes to this project will be documented in this file.

Please choose versions by [Semantic Versioning](http://semver.org/).

- MAJOR version when you make incompatible API changes,
- MINOR version when you add functionality in a backwards-compatible manner, and
- PATCH version when you make backwards-compatible bug fixes.

## Unreleased

- feat: Add the local speech server for macOS — Qwen3-TTS on Apple MLX, REST and MCP, message queue with pause, resume, skip and cancel, loudness normalization, lowering of other applications, web page with version row
- fix: Limit the length of speech by the length of the text, so that a missed end marker no longer causes minutes of silence or babble
- fix: Refuse texts above 4096 tokens and styles above 1000 tokens, and limit chunks to 2 seconds, so that a request cannot take many gigabytes
- fix: Refuse 0.6B models with a clear message instead of a missing tensor
- fix: Make loading a model on a second thread an error
- fix: Add the missing license texts of the components in the program and `scripts/licenses.sh` for those of the Rust crates; correct the claim that MLX errors never end the process
- chore: Add CI on macOS, `make precommit` with dependency audit and secret scan, and the maintainer bot configuration
