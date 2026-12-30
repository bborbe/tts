# Changelog

All notable changes to this project will be documented in this file.

Please choose versions by [Semantic Versioning](http://semver.org/).

- MAJOR version when you make incompatible API changes,
- MINOR version when you add functionality in a backwards-compatible manner, and
- PATCH version when you make backwards-compatible bug fixes.

## Unreleased

- feat: Build the speech engine on Linux with an NVIDIA GPU, linked against the official MLX package with CUDA; only unquantized models work there, and the server is not ported yet

## v0.3.0

- feat: Show on the web page when each message arrived, and add `accepted_at` to the message object of the API
- feat: Show Replay as an icon button like Jump, both with a tooltip that starts with the name of the action
- fix: Rebuild the message list on the web page only when it changed, so that a tooltip no longer disappears every 2 seconds

## v0.2.1

- fix: Wait a few seconds after the last message before the restart after an upgrade, so that its end is not clipped
- fix: Take the example configuration and the launch agent in the README from the installed package instead of `master`
- fix: Limit the length of speech by the length of the text, so that a missed end marker no longer causes minutes of silence or babble
- fix: Refuse texts above 4096 tokens and styles above 1000 tokens, and limit chunks to 2 seconds, so that a request cannot take many gigabytes
- fix: Refuse 0.6B models with a clear message instead of a missing tensor
- fix: Make loading a model on a second thread an error
- fix: Add the missing license texts of the components in the program and `scripts/licenses.sh` for those of the Rust crates; correct the claim that MLX errors never end the process
- chore: Build releases in a job without write access and attach the files in a second one

## v0.2.0

- feat: Start through a symbolic link, as Homebrew installs the program
- feat: Stop when idle after an upgrade, so that launchd starts the new version; a message that arrives while the server stops gets 503
- feat: Take the version from `TTS_VERSION` or the git tag instead of the package
- feat: Launch agent for the Homebrew installation, with a `PATH` that finds WezTerm
- fix: Check the `Host` header on every path, not only `/mcp`, so that a rebound web page cannot read messages
- fix: Treat an audio device that opens but does not play as missing, and open a failing one at most once per second
- fix: Read a long run of dashes in linear time
- fix: Escape and shorten request values in the log
- feat: Release build for Homebrew: archive with program, GPU kernels and licenses, and the cask

## v0.1.0

- feat: Add the local speech server for macOS — Qwen3-TTS on Apple MLX, REST and MCP, message queue with pause, resume, skip and cancel, loudness normalization, lowering of other applications, web page with version row
- chore: Add CI on macOS, `make precommit` with dependency audit and secret scan, and the maintainer bot configuration
