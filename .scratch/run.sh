#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
set +e
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-fusion --lib --locked 2>&1 | tee .scratch/out/t_fusion.log
R1=${PIPESTATUS[0]}
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-pjrt --lib --locked -- \
  stage6_recognizes_and_runs_gather_row_with_exact_parity \
  what_rime_recognizes_runs_as_its_kernel \
  stage6_unified_milp_tiled_lowering_and_batch_summed_dot 2>&1 | tee .scratch/out/t_pjrt.log
R2=${PIPESTATUS[0]}
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-xla --lib --locked -- \
  stage5_cross_template_boundary_fusion_complete_e2e 2>&1 | tee .scratch/out/t_xla_lib.log
R3=${PIPESTATUS[0]}
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-xla --test boundary_fusion_e2e --locked -- \
  stage5_column_factorized_residual_norm_existing_product_and_multi_transpose_e2e --nocapture 2>&1 | tee .scratch/out/t_bf.log
R4=${PIPESTATUS[0]}
echo "RESULTS: fusion=$R1 pjrt=$R2 xla_lib=$R3 bf=$R4" | tee .scratch/out/summary.txt
exit 0
