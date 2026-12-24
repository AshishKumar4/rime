#!/usr/bin/env bash
set -uo pipefail
mkdir -p .scratch/out
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-xla --locked --lib -- a_grouped_composite_of_blockwise_fp8_steps 2>&1 | tail -40 | tee .scratch/out/cycles.txt
