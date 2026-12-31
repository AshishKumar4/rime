#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

echo "=== setup CUDA 13.4 + ptxas + nccl + libclang ==="
uv venv -p 3.12 "$RUNNER_TEMP/cuda" > .scratch/out/cuda_setup.log 2>&1
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1 >> .scratch/out/cuda_setup.log 2>&1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"

echo "=== ptxas half-atomic check ==="
"$DEW_PTXAS" --version > .scratch/out/ptxas_half.log 2>&1
cat << 'PTXEOF' > .scratch/out/half_red.ptx
.version 8.6
.target sm_90a
.address_size 64
.visible .entry half_red_check(
  .param .u64 p_bf16,
  .param .u64 p_f16
) {
  .reg .u64 %rd<4>;
  .reg .b16 %h<2>;
  .reg .b32 %r<8>;
  ld.param.u64 %rd0, [p_bf16];
  ld.param.u64 %rd1, [p_f16];
  mov.b16 %h0, 0x3f80;
  mov.b16 %h1, 0x3c00;
  mov.b32 %r0, 0x3f803f80;
  mov.b32 %r1, 0x3f803f80;
  mov.b32 %r2, 0x3f803f80;
  mov.b32 %r3, 0x3f803f80;
  mov.b32 %r4, 0x3c003c00;
  mov.b32 %r5, 0x3c003c00;
  mov.b32 %r6, 0x3c003c00;
  mov.b32 %r7, 0x3c003c00;
  red.global.add.noftz.bf16 [%rd0], %h0;
  red.global.add.noftz.bf16x2 [%rd0+16], %r0;
  red.global.add.noftz.v2.bf16x2 [%rd0+32], {%r0, %r1};
  red.global.add.noftz.v4.bf16x2 [%rd0+64], {%r0, %r1, %r2, %r3};
  red.global.add.noftz.f16 [%rd1], %h1;
  red.global.add.noftz.f16x2 [%rd1+16], %r4;
  red.global.add.noftz.v2.f16x2 [%rd1+32], {%r4, %r5};
  red.global.add.noftz.v4.f16x2 [%rd1+64], {%r4, %r5, %r6, %r7};
  ret;
}
PTXEOF
for arch in sm_90a sm_100a sm_103a; do
  ver="8.6"
  [ "$arch" = "sm_100a" ] && ver="8.7"
  [ "$arch" = "sm_103a" ] && ver="8.8"
  sed "s/.version 8.6/.version $ver/; s/.target sm_90a/.target $arch/" .scratch/out/half_red.ptx > ".scratch/out/half_red_${arch}.ptx"
  echo "--- $arch ---" >> .scratch/out/ptxas_half.log
  if "$DEW_PTXAS" -arch="$arch" -v ".scratch/out/half_red_${arch}.ptx" -o ".scratch/out/half_red_${arch}.cubin" >> .scratch/out/ptxas_half.log 2>&1; then
    echo "PASS ptxas $arch"
  else
    echo "FAIL ptxas $arch"
    cat .scratch/out/ptxas_half.log
  fi
done

echo "=== duplicates ==="
if python3 tools/duplicates.py --base 2c430a6f8 > .scratch/out/duplicates.log 2>&1; then
  echo "PASS duplicates"
else
  tail -n 30 .scratch/out/duplicates.log
  echo "FAIL duplicates"
fi

run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" > ".scratch/out/${name}.log" 2>&1; then
    echo "PASS $name"
  else
    tail -n 40 ".scratch/out/${name}.log"
    echo "FAIL $name"
  fi
}

run_case rime_ptx cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib -- \
  tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e \
  sm90_plus_half_atomic_add_emits_vectorized_noftz_and_matches_exact_semantics

run_case rime_xla cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib -- \
  stage4_tiled_fused_plans_compiles_prices_and_certifies_cross_template_chains \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  moe_dx_gate_plus_up_uses_inplace_accumulate_and_aliases_dead_buffer

run_case rime_xla_e2e cargo test --manifest-path rust/Cargo.toml -p rime-xla --test boundary_fusion_e2e -- \
  rows_gated_read_gather_row_and_channel_scan_e2e

run_case rime_pjrt cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib -- \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host \
  moe_grouped_gmm_fusion_and_composed_origin_propagation \
  sm90_plus_bf16_scatter_add_stays_native_without_f32_widening_or_workspace \
  overlap_compute_with_exchanges_hides_stall_shadow_pulls_producers_and_honors_cm02_seconds

run_case runtime_sh sh rust/crates/rime-runtime/test.sh

run_case clippy_core cargo clippy --manifest-path rust/Cargo.toml -p rime-ptx -p rime-xla -p rime-pjrt -p rime-runtime --lib -- -D warnings

echo "=== DONE ==="
