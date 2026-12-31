#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
export CARGO_HOME="$HOME/.cache/dew/rust/cargo"
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"
RC=0
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib codegen::cost::tests:: -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-fusion --lib -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib stage4_dense_gemm_blackwell_hopper_ampere_tma_swiglu_mxfp8_nvfp4_and_accumulate -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib grouped_gmm_k_parts_2_roundtrips_and_compiles -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib stage4_attention_sparse_gqa_packing_and_blackwell_pair_fwd_select_and_compile -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib blackwell_bf16_band_bias_query_sinks_decode_routes_to_vector_rxa4 -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --test ptxas_codegen_cert ptxas_accepts_stage4_gemm -- --nocapture || RC=1
cargo test --manifest-path rust/Cargo.toml -p rime-ptx --test ptxas_codegen_cert ptxas_accepts_attention -- --nocapture || RC=1
exit $RC
