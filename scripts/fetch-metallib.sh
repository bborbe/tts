#!/bin/bash
# Puts the compiled GPU kernels of MLX, mlx.metallib, into the given directories.
#
# usage: scripts/fetch-metallib.sh DIR...
#
# DIR is where the program lies, for example target/release. The file comes from the official
# release, because kernels compiled on this machine can give wrong results. It has to fit the MLX
# version in vendor/qwen3-tts-rs/cmake/CMakeLists.txt. crates/engine/src/metallib.rs checks the
# same hash when a model is loaded.
set -euo pipefail

# mlx-metal 0.30.6 on PyPI
WHEEL_URL=https://files.pythonhosted.org/packages/4c/7d/70cb272f7373c334709f210ed8420511fc9d64d05a7a646c0b3b94c29c04/mlx_metal-0.30.6-py3-none-macosx_26_0_arm64.whl
WHEEL_SHA256=d761ae26304f2c4b454eeea7f612a56919d9e5e57dbb1dc0788f8e34aa6f41c2
FILE_SHA256=098480077b474e8529f9983c7702afcea31fb5f46d36040294951683aaa6158f

if [ $# -eq 0 ]; then
	echo "usage: $0 DIR..." >&2
	exit 2
fi

has_hash() { # FILE SHA256
	[ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d ' ' -f 1)" = "$2" ]
}

# Copies through a temporary name, so that a program never sees half a file.
install_file() { # SOURCE DIR
	mkdir -p "$2"
	cp "$1" "$2/.mlx.metallib.$$"
	mv -f "$2/.mlx.metallib.$$" "$2/mlx.metallib"
	echo "installed $2/mlx.metallib"
}

source=""
missing=()
for dir in "$@"; do
	if has_hash "$dir/mlx.metallib" "$FILE_SHA256"; then
		echo "up to date $dir/mlx.metallib"
		source="$dir/mlx.metallib"
	else
		missing+=("$dir")
	fi
done
if [ ${#missing[@]} -eq 0 ]; then
	exit 0
fi

if [ -z "$source" ]; then
	work=$(mktemp -d)
	trap 'rm -rf "$work"' EXIT
	echo "downloading $WHEEL_URL"
	curl --fail --silent --show-error --location --output "$work/wheel.zip" "$WHEEL_URL"
	if ! has_hash "$work/wheel.zip" "$WHEEL_SHA256"; then
		echo "error: the SHA-256 of the wheel is not $WHEEL_SHA256" >&2
		exit 1
	fi
	/usr/bin/unzip -q -j "$work/wheel.zip" mlx/lib/mlx.metallib -d "$work/content"
	source="$work/content/mlx.metallib"
	if ! has_hash "$source" "$FILE_SHA256"; then
		echo "error: the SHA-256 of mlx.metallib is not $FILE_SHA256" >&2
		exit 1
	fi
fi
for dir in "${missing[@]}"; do
	install_file "$source" "$dir"
done
