# Releasing tts

`.maintainer.yaml` sets `autoRelease: true`: after a merge to `master` with bullets under `## Unreleased`, the releaser renames the section to `## vX.Y.Z`, commits and tags.

**A tag alone never reaches Homebrew.** Publishing a GitHub Release starts `.github/workflows/release.yml`, which builds the program on macOS and attaches `tts_darwin_arm64.tar.gz` and the cask `tts.rb`. A pull request brings the cask to [`bborbe/homebrew-tap`](https://github.com/bborbe/homebrew-tap).

## Before publishing

1. `make precommit` is green on the tagged commit.
2. If `crates/engine` or `vendor` changed since the last Release: `make test-model MODEL=DIR`.
3. Listen to it: build the tag, start it on another port, and say a few sentences. CI cannot hear whether the speech is right.

## Publish

```bash
TAG=$(git describe --tags --abbrev=0)
gh release create "$TAG" -R bborbe/tts --verify-tag --title "$TAG" \
  --notes "$(awk -v tag="## $TAG" '$0 == tag {f=1; next} /^## v/ {f=0} f' CHANGELOG.md)"
```

## Bring it to Homebrew

When the workflow is done, the Release has three assets: the archive, `checksums.txt` and `tts.rb`. In a worktree of `bborbe/homebrew-tap`:

```bash
gh release download "$TAG" -R bborbe/tts -p tts.rb -D Casks --clobber
```

Commit `Casks/tts.rb` on a branch and open a pull request.

Repeating the workflow builds the archive again, with another checksum. After that, `tts.rb` has to go to the tap again, or `brew install` fails.

## Check

```bash
brew update && brew upgrade --cask bborbe/tap/tts && tts --version
curl -s http://127.0.0.1:12000/version   # the running server (12000 is the maintainer's port); it restarts by itself when idle
```

`tts` is unsigned in the Release. On the maintainer's Mac a local job signs `/opt/homebrew/bin/tts` after the installation.
