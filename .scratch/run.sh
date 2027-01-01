#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
curl -fsSL --retry 3 -o "$RUNNER_TEMP/program.bin" "$PROBE_GET"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
PROBE_AOT="$RUNNER_TEMP/program.bin" sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-pjrt --lib serial::probe -- --nocapture 2>&1 | tee .scratch/out/probe.txt | tail -n 400
