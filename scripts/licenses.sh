#!/bin/bash
# Writes the licenses of all Rust crates that are linked into `tts` into one text file.
#
# usage: scripts/licenses.sh OUTPUT
#
# Fails if a crate has no license from the list in scripts/licenses.toml. Code that does not come
# from crates.io is covered by THIRD-PARTY.md and third-party/.
set -euo pipefail

VERSION=0.9.3
NAME="cargo-about-${VERSION}-aarch64-apple-darwin"
URL="https://github.com/EmbarkStudios/cargo-about/releases/download/${VERSION}/${NAME}.tar.gz"
SHA256=45520df8680978a6e7c4023ace0e3f311c73efc208cd68e5a7f4ed4822fa0349

if [ $# -ne 1 ]; then
	echo "usage: $0 OUTPUT" >&2
	exit 2
fi
output=$1
scripts=$(cd "$(dirname "$0")" && pwd)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl --fail --silent --show-error --location --output "$work/about.tar.gz" "$URL"
echo "$SHA256  $work/about.tar.gz" | shasum -a 256 --check --status || {
	echo "error: the SHA-256 of $URL is not $SHA256" >&2
	exit 1
}
tar -xzf "$work/about.tar.gz" -C "$work" "$NAME/cargo-about"

"$work/$NAME/cargo-about" about generate \
	--manifest-path "$scripts/../crates/server/Cargo.toml" \
	--config "$scripts/licenses.toml" \
	--locked --fail \
	--output-file "$work/licenses.txt" \
	"$scripts/licenses.hbs"

mkdir -p "$(dirname "$output")"
mv "$work/licenses.txt" "$output"
echo "wrote $output"
