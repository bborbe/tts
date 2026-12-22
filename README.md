# tts

[![CI](https://github.com/bborbe/tts/actions/workflows/ci.yml/badge.svg)](https://github.com/bborbe/tts/actions/workflows/ci.yml)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/bborbe/tts)

A local speech server for macOS on Apple Silicon. Programs send it text over REST or MCP, and it speaks the text through the default output device, one message at a time. A small web page shows the queue and can pause, skip and replay.

[docs/spec.md](docs/spec.md) defines the behaviour, [docs/design.md](docs/design.md) the structure, and [docs/decisions.md](docs/decisions.md) lists what the spec leaves open.

## Build

Needs macOS 26 on Apple Silicon, Rust, CMake, and Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`). The first build downloads and compiles [MLX](https://github.com/ml-explore/mlx), which takes a few minutes.

```sh
make build         # target/release/tts and the GPU kernels next to it
make install-app   # copies both to ~/.local/lib/tts, does not start anything
make precommit     # tests, clippy, formatting, dependency and secret scan
make test-model MODEL=~/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit
```

The GPU kernels, `mlx.metallib`, come from the official MLX release (`scripts/fetch-metallib.sh`). They have to lie in the directory of the program. A symbolic link to the program from another directory does not work; use the full path or a small script.

The model is not included. It has to be a Qwen3-TTS CustomVoice model in MLX format, for example Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit.

For work on the server alone, a fake engine plays tones instead of speech. `TTS_FAKE_AUDIO=1` turns the sound off. A release build does not compile with this feature.

```sh
cargo run -p server --features fake-engine -- serve
```

## Configure

```sh
mkdir -p ~/.config/tts
cp config.example.yaml ~/.config/tts/config.yaml
~/.local/lib/tts/tts check-config
```

`TTS_CONFIG` names another file. Every key is explained in [config.example.yaml](config.example.yaml).

## Run

```sh
~/.local/lib/tts/tts serve
```

`make run` does the same from the source directory. Logs go to stderr. `RUST_LOG=debug` shows more, including the spoken text.

[launchd/com.github.bborbe.tts.plist](launchd/com.github.bborbe.tts.plist) is a template for a launch agent that starts the installed program. Lowering other applications while speech plays needs the separate app in `helper/`.

`scripts/tts-skip`, `scripts/tts-pause` and `scripts/tts-resume` control the server from a hotkey.

## API

| Request | Purpose |
|---|---|
| `GET /` | web page |
| `GET /health` | is the server up |
| `GET /version` | version and commit of the program |
| `GET /voices` | voices and state of the engine |
| `POST /say` | speak `{"text": "…", "voice": "…"}` |
| `POST /cancel` | stop the current message, one by `message_id`, or `all` |
| `POST /pause`, `POST /resume` | hold and continue |
| `GET /state` | current, waiting and recent messages |
| `GET /status/{message_id}` | one message |
| `POST /jump/{message_id}` | show the WezTerm pane of the session that spoke |
| `POST /mcp` | the same as MCP tools |

```sh
curl -X POST http://127.0.0.1:12001/say -d '{"text": "The build is green."}'
claude mcp add --transport http tts http://127.0.0.1:12001/mcp
```

## License

BSD-2-Clause, see [LICENSE](LICENSE). [THIRD-PARTY.md](THIRD-PARTY.md) lists code from others.
