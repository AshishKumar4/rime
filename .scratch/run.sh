#!/usr/bin/env bash
set -uo pipefail
mkdir -p .scratch/out
{ sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --locked --lib -- promotes_blockwise_fp8 2>&1 | tail -30
  sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-xla --locked --lib -- blockwise_fp8 grouped_gmm_and_tgmm 2>&1 | tail -20
  sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml -p rime-ptx -p rime-xla --all-targets --locked -- -D warnings 2>&1 | tail -30
} | tee .scratch/out/cycles.txt
