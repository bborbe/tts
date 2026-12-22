include tools.env

.DEFAULT_GOAL := precommit

.PHONY: precommit install format formatcheck lint audit trivy licenses check test test-model build run install-app

TARGET := $(abspath $(or $(CARGO_TARGET_DIR),target))
RELEASE := $(TARGET)/release
INSTALL_DIR ?= $(HOME)/.local/lib/tts
MEMBERS := -p speech -p engine -p server
# Directory of a Qwen3-TTS CustomVoice model, for test-model.
MODEL ?=

# Run all precommit checks.
precommit: install format test check
	@echo "All precommit checks passed"

# Fetch the locked dependencies and install the audit tool.
install:
	cargo fetch --locked
	@if [ "$$(cargo audit --version 2>/dev/null | awk '{print $$NF}')" != "$(CARGO_AUDIT_VERSION)" ]; then \
		cargo install --locked --version $(CARGO_AUDIT_VERSION) cargo-audit; \
	fi

format:
	cargo fmt $(MEMBERS)
	cargo fmt --manifest-path vendor/qwen3-tts-rs/Cargo.toml

# The program needs the GPU kernels in its own directory; the script downloads them once.
build:
	cargo build --locked --release -p server
	scripts/fetch-metallib.sh "$(RELEASE)"

run: build
	"$(RELEASE)/tts" serve

# Without sound, model or GPU: the server tests bring a fake engine and fake devices.
test:
	cargo test --locked $(MEMBERS) -p qwen3-tts-rs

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

check: lint formatcheck audit trivy licenses

# The second clippy call covers the code that the fake engine of the tests replaces.
lint:
	cargo clippy --locked $(MEMBERS) -p qwen3-tts-rs --all-targets -- -D warnings
	cargo clippy --locked -p server -- -D warnings

formatcheck:
	cargo fmt $(MEMBERS) -- --check
	cargo fmt --manifest-path vendor/qwen3-tts-rs/Cargo.toml -- --check

# Dependency vulnerabilities from the RustSec advisory database. Warnings do not fail the build.
audit:
	cargo audit

# Licenses of all crates in the program, as shipped in the release. Fails on one that is not allowed.
licenses:
	scripts/licenses.sh "$(TARGET)/RUST-LICENSES.txt"

# Dependency vulnerabilities and secrets, with the same call as in the sibling repositories.
trivy:
	trivy fs \
	--db-repository ghcr.io/aquasecurity/trivy-db \
	--ignorefile .trivyignore \
	--scanners vuln,secret \
	--skip-dirs target \
	--quiet \
	--no-progress \
	--disable-telemetry \
	--exit-code 1 .

# Does not touch launchd. Files are replaced by renaming. A server that runs from there finishes what
# it has to say and then ends, so that launchd starts the new version.
install-app: build
	scripts/fetch-metallib.sh "$(RELEASE)" "$(INSTALL_DIR)"
	cp "$(RELEASE)/tts" "$(INSTALL_DIR)/.tts.new"
	mv -f "$(INSTALL_DIR)/.tts.new" "$(INSTALL_DIR)/tts"
