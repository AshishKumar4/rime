#!/bin/bash
set -euo pipefail
out=$PWD/.scratch/out
mkdir -p "$out"
sha=f396c2c0125190464c793e177cef9c54eb94db65
git fetch -q --depth=1 origin "$sha"
git worktree add -q --detach "$RUNNER_TEMP/head" "$sha"
cd "$RUNNER_TEMP/head"
git rev-parse HEAD | tee "$out/revisions.txt"
export CARGO_TARGET_DIR="$RUNNER_TEMP/docs-only"
RIME_AUDIT=1 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --workspace --exclude rime-runtime --exclude rime-pjrt-cuda --release --locked --no-fail-fast --doc > "$out/docs.txt" 2>&1 || { tail -55 "$out/docs.txt"; exit 1; }
grep -E 'Doc-tests|^test result:' "$out/docs.txt"
