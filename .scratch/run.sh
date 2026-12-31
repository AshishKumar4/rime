#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

echo "=== env ===" > .scratch/out/env.txt
which ptxas || true >> .scratch/out/env.txt
find "$HOME" /usr/local /opt /srv -maxdepth 4 \( -name "ptxas" -o -name "nvgpu*" -o -name "cuda.h" \) 2>/dev/null | head -n 40 >> .scratch/out/env.txt || true
ls -la "$HOME/.cache/dew/rust/highs/" >> .scratch/out/env.txt 2>&1 || true

python3 tools/duplicates.py > .scratch/out/duplicates.log 2>&1 && echo "PASS duplicates" || { tail -n 30 .scratch/out/duplicates.log; echo "FAIL duplicates"; }

cd rust
run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" > "../.scratch/out/${name}.log" 2>&1; then
    echo "PASS $name"
  else
    tail -n 35 "../.scratch/out/${name}.log"
    echo "FAIL $name"
  fi
}

run_case xla_tiled cargo test -p rime-xla --lib stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains
run_case xla_moe_inplace cargo test -p rime-xla --lib moe_dx_gate_plus_up_uses_inplace_accumulate_and_aliases_dead_buffer
run_case xla_boundary cargo test -p rime-xla --test boundary_fusion_e2e rows_gated_read_gather_row_and_channel_scan_e2e
run_case pjrt_prenorm cargo test -p rime-pjrt --lib stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host
run_case pjrt_moe_gmm cargo test -p rime-pjrt --lib moe_grouped_gmm_fusion_and_composed_origin_propagation
run_case pjrt_bf16_scatter cargo test -p rime-pjrt --lib sm90_plus_bf16_scatter_add_stays_native_without_f32_widening_or_workspace
run_case half_atomic cargo test -p rime-ptx --lib sm90_plus_half_atomic_add_emits_vectorized_noftz_and_matches_exact_semantics
run_case clippy_core cargo clippy -p rime-ptx -p rime-xla -p rime-pjrt --lib -- -D warnings

echo "=== ptxas half-atomic check ==="
PTXAS_BIN=$(command -v ptxas || find "$HOME/.cache" /usr/local /opt /srv -maxdepth 6 -name ptxas 2>/dev/null | head -n 1 || true)
echo "PTXAS_BIN=$PTXAS_BIN" > ../.scratch/out/ptxas_half.log
if [ -n "$PTXAS_BIN" ]; then
  "$PTXAS_BIN" --version >> ../.scratch/out/ptxas_half.log 2>&1 || true
  cat << 'PTXEOF' > ../.scratch/out/half_red.ptx
.version 8.7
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
    sed "s/.version 8.7/.version $ver/; s/.target sm_90a/.target $arch/" ../.scratch/out/half_red.ptx > "../.scratch/out/half_red_${arch}.ptx"
    echo "--- $arch ---" >> ../.scratch/out/ptxas_half.log
    if "$PTXAS_BIN" -arch="$arch" -v "../.scratch/out/half_red_${arch}.ptx" -o "../.scratch/out/half_red_${arch}.cubin" >> ../.scratch/out/ptxas_half.log 2>&1; then
      echo "PASS ptxas $arch"
    else
      echo "FAIL ptxas $arch"
    fi
  done
fi
echo "=== DONE ==="
