.PHONY: build test test-model check run install

TARGET := $(abspath $(or $(CARGO_TARGET_DIR),target))
RELEASE := $(TARGET)/release
INSTALL_DIR ?= $(HOME)/.local/lib/tts
MEMBERS := -p speech -p engine -p server
# Directory of a Qwen3-TTS CustomVoice model, for test-model.
MODEL ?=

# The program needs the GPU kernels in its own directory; the script downloads them once.
build:
	cargo build --release -p server
	scripts/fetch-metallib.sh "$(RELEASE)"

run: build
	"$(RELEASE)/tts" serve

# Without sound, model or GPU: the server tests bring a fake engine and fake devices.
test:
	cargo test $(MEMBERS) -p qwen3-tts-rs

# With the real model and the GPU, without sound. MLX must not be used by two threads at a time.
test-model: export TTS_TEST_MODEL = $(MODEL)
test-model: export TTS_TEST_METALLIB = $(RELEASE)/mlx.metallib
test-model:
	@test -n "$(MODEL)" || { echo "usage: make test-model MODEL=DIR" >&2; exit 2; }
	scripts/fetch-metallib.sh "$(RELEASE)"
	program=$$(cargo test --release -p qwen3-tts-rs --lib --no-run 2>&1 | sed -n 's/.*Executable.*(\(.*\))$$/\1/p') && \
		test -n "$$program" && \
		ln -sf "$(RELEASE)/mlx.metallib" "$$(dirname "$$program")/mlx.metallib"
	cargo test --release -p qwen3-tts-rs --lib -- --ignored --test-threads=1
	cargo test --release -p engine --test model -- --ignored --test-threads=1
	cargo test -p server --test real_engine -- --ignored --nocapture --test-threads=1

# The second clippy call covers the code that the fake engine of the tests replaces.
check:
	cargo fmt $(MEMBERS) -- --check
	cargo fmt --manifest-path vendor/qwen3-tts-rs/Cargo.toml -- --check
	cargo clippy $(MEMBERS) -p qwen3-tts-rs --all-targets -- -D warnings
	cargo clippy -p server -- -D warnings

# Does not touch launchd. Files are replaced by renaming, so a running server is not disturbed.
install: build
	scripts/fetch-metallib.sh "$(RELEASE)" "$(INSTALL_DIR)"
	cp "$(RELEASE)/tts" "$(INSTALL_DIR)/.tts.new"
	mv -f "$(INSTALL_DIR)/.tts.new" "$(INSTALL_DIR)/tts"
