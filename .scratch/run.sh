#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$PWD/.scratch/out"
mkdir -p "$OUT_DIR"
base=4dbdcdf73bec7ea48b596fdbfd31939d16095f0d
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
  git fetch --no-tags --depth=2 origin "$GITHUB_SHA" "$base"
  export NVGPU_LEAN_WORKERS=$(nproc)
  export CARGO_TARGET_DIR=$DEW_RUST_HOME/target
fi
tip=$(git rev-parse HEAD^)
workers=${NVGPU_LEAN_WORKERS:?}
echo "base=$base tip=$tip workers=$workers"
uv venv -p 3.12 "$RUNNER_TEMP/ptx"
uv pip install --python "$RUNNER_TEMP/ptx/bin/python" --no-deps nvidia-cuda-nvcc==13.4.92
site=$("$RUNNER_TEMP/ptx/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export CARGO_BUILD_JOBS=$workers RUST_TEST_THREADS=$workers
(
base=374170a46f32a59f740650eba016cc8e8e105f87
git fetch --no-tags --depth=1 origin "$base"
git worktree add --detach "$RUNNER_TEMP/pre-fix" "$base"
cd "$RUNNER_TEMP/pre-fix"
python3 - <<'PY'
from pathlib import Path
f=Path("rust/crates/rime-ptx/src/codegen/pipeline.rs")
s=f.read_text()
p=s.index("    /// A store's statement, address, bytes and synchronizations before it.")
f.write_text(s[:p]+'''    #[test]
    fn unrelated_panels_can_reuse_the_same_base_before_a_rotating_load() {
        let transient = 49_152;
        let visit = |site, stage, bytes, time| Batch {
            closed_by: site, paired: false, stage, end: stage + bytes, bytes,
            done: (0, time), known: vec![time - 1], needed: vec![time - 1],
            live: Vec::new(), laps: Vec::new(),
        };
        let check = |prologue, loop_body| {
            let mut seen = Pipelines::new(98_304);
            seen.note_batches(None, &[], &Queues::default(), &[prologue, loop_body],
                &OwnWaits::Nothing, |_| unreachable!());
            seen.defects(98_304, 232_448, |pc| pc.to_string())
                .into_iter().any(|d| d.rule == OverlapRule::LoadsInFlight)
        };
        let fill = visit(2, transient, 16_384, 2);
        // A prologue that fills two panels once is a different transfer.
        assert!(!check(visit(1, transient, 32_768, 1), fill.clone()));
        // Separate prologue and steady-state instructions with one physical
        // stage must still expose serialization.
        assert!(check(visit(1, transient, 16_384, 1), fill.clone()));
        // A single copy site rotating between stages remains one stream.
        assert!(check(visit(2, 32_768, 16_384, 1), fill));
    }

'''+s[p:])
PY
if CARGO_TARGET_DIR="$RUNNER_TEMP/parent-target" sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml -p rime-ptx --lib unrelated_panels_can_reuse -- --format terse > "$OUT_DIR/alias-parent.log" 2>&1; then
    echo "parent passed the new overlap witness unexpectedly"
    exit 1
fi
grep -F 'test result: FAILED. 0 passed; 1 failed;' "$OUT_DIR/alias-parent.log"

) &
alias_red=$!
status=0
sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml -p rime-ptx -p rime-cute -p rime-schedule -p rime-xla --lib --test ptxas_codegen_cert --no-fail-fast -- --test-threads=4 \
     stores_that_hold_tensor_memory batched_and_km_syrk spans_bits_tile_skipping short_windows \
     tiled_program_structural_mutations cute_layout_narrow_output gqa_splits_improves_small_batch \
     kda_prescaled_key ptxas_accepts_specialized_gemm ptxas_accepts_decode ptxas_accepts_recurrence_steps ptxas_accepts_rows ptxas_accepts_attention \
     tiled_phase1_foundation lower_tiled_row_reduce_program_runs unrelated_panels_can_reuse stage4_attention_selects_gqa_splits stage4_decode_supports_65536 b300_and_h100_causal \
     fragments_cover_each_k packed_tensor_boxes row_norm_stats_only_fwd stage4_attention_sparse_gqa_packing >"$OUT_DIR/target.log" 2>&1 || status=$?
grep -A3 -E "^error|panicked at|^test result" "$OUT_DIR/target.log" | cut -c1-380 | tail -50
wait "$alias_red" || status=1
exit "$status"
