#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
export CARGO_HOME="$HOME/.cache/dew/rust/cargo"
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"
cargo clippy --manifest-path rust/Cargo.toml -p rime-ptx -p rime-xla --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib blackwell_wide_n_2subtile_and_swapped_ab_4x1_exact -- --nocapture
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib legalize_nvidia_request -- --nocapture
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --test ptxas_codegen_cert ptxas_accepts_stage4_gemm -- --nocapture
