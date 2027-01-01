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
cd rust/crates/rime-ptx/src/codegen
python3 - <<'PY'
from pathlib import Path
def inject(filename,before,added):
    p=Path(filename)
    s=p.read_text()
    assert before in s, before
    p.write_text(s.replace(before,added+'\n'+before,1))
inject('pipeline.rs','                    self.note_break(OverlapRule::NeededWaits, batch.closed_by, issued_by(completion));','''                    eprintln!("EXTRA {}@{}..{} {}B phase {:?} waits for {} {:?} {:?}",batch.closed_by,batch.stage,batch.end,batch.bytes,batch.done,issued_by(completion),completion,batches.iter().map(|b| (b.closed_by,b.stage,b.bytes,b.done)).collect::<Vec<_>>());''')
inject('pipeline.rs','                found.entry(OverlapRule::LoadsInFlight).or_insert(format!(','''                eprintln!("SERIAL {:?} {:?}", ring.closed_by,ring.stage_starts);''')
inject('gemm/specialized.rs','    let mut lowered = NvidiaPtxLowerer','''    eprintln!("GEOMETRY {} {target_sm:?} {exec_family:?} smem={:?} grid={:?}, tile={:?}, m={} n={} k={} ",prog.schedule.name,prog.schedule.checked_total_smem_bytes(),prog.schedule.grid,(plan.tile_m,plan.tile_n,plan.tile_k),plan.tile_m,plan.tile_n,plan.tile_k);''')
inject('cost.rs','        assert!(t_s4 < t_s1,','''        for gqa_splits in [1,4] {
        eprintln!("COST {plan_s:?} split={gqa_splits} {:?}",attention_launch_geometry_with_grid(&small,&plan_s,(1,1),AttentionCostSurface {gqa_splits,..AttentionCostSurface::default()},&h100));
        }''')
inject('protocol/tests.rs','        let last_load = stmts.iter().rposition','''        eprintln!("STMTS {:?}",stmts.iter().enumerate().filter(|(_,s)| matches!(inst(s),Some(PtxInst::Tcgen05Fence {..}|PtxInst::Tcgen05Wait {..}|PtxInst::Store { space: crate::codegen::inst::Space::Global, .. }|PtxInst::Ret))).map(|(i,s)| (i,s.to_string())).collect::<Vec<_>>());''')
PY
cd - > /dev/null
status=0
sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml -p rime-ptx --lib --test ptxas_codegen_cert --no-fail-fast -- --nocapture --test-threads=6 \
     stores_that_hold_tensor_memory batched_and_km_syrk spans_bits_tile_skipping short_windows \
     tiled_program_structural_mutations cute_layout_narrow_output gqa_splits_improves_small_batch \
     kda_prescaled_key ptxas_accepts_specialized_gemm ptxas_accepts_decode ptxas_accepts_recurrence_steps ptxas_accepts_rows ptxas_accepts_attention tiled_phase1_foundation lower_tiled_row_reduce_program_runs >"$OUT_DIR/target.log" 2>&1 || status=$?
grep -A3 -E "^error|panicked at|^test result" "$OUT_DIR/target.log" | cut -c1-380 | tail -50
exit "$status"
