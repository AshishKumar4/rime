#!/usr/bin/env bash
set -euo pipefail
REPO_PWD="$(pwd)"
OUT_DIR="$REPO_PWD/.scratch/out"
mkdir -p "$OUT_DIR"

PARENT_SHA="2c430a6f8"
HEAD_SHA="00115ccb2bc3264696f618610541322f0d69966d"
CORES="${NVGPU_LEAN_WORKERS:-16}"
WORKERS_PER_JOB=4
MAX_JOBS=$(( CORES / WORKERS_PER_JOB ))
if [ "$MAX_JOBS" -lt 1 ]; then MAX_JOBS=1; fi
echo "=== rime-scratch #8 probe: parent=$PARENT_SHA head=$HEAD_SHA cores=$CORES max_jobs=$MAX_JOBS workers=$WORKERS_PER_JOB ==="

BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d023d0bb7290/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="987555cb3c26e4f740f520c3dd78081b8e5108177f9fa6cbe795e67905a2803c"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
mkdir -p "$RUNNER_TEMP/nvgpu-extract"
tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"

export UV_LINK_MODE=copy
uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"

for f in stage4_ptx_cert.rs tsim_stage4_canon.rs tsim_probe_waterfall.rs tsim_probe_mhc_ext.rs; do
  cp "$REPO_PWD/.scratch/$f" "$RUNNER_TEMP/$f"
done

. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export NVGPU_LEAN_TIMED=rime
export NVGPU_LEAN_VERBOSE=1

# Extract HEAD and PARENT trees cleanly via git archive (no .git/index.lock write needed!)
git rev-parse --verify "${PARENT_SHA}^{commit}"
git rev-parse --verify "${HEAD_SHA}^{commit}"
SRC_HEAD="$RUNNER_TEMP/src_head"
SRC_PARENT="$RUNNER_TEMP/src_parent"
WORK="$RUNNER_TEMP/work"
mkdir -p "$SRC_HEAD" "$SRC_PARENT" "$WORK"
git archive "$HEAD_SHA" | tar -x -C "$SRC_HEAD"
git archive "$PARENT_SHA" | tar -x -C "$SRC_PARENT"

# Byte-exact incremental tree sync preserving mtimes of unchanged files for fast Cargo rebuilds
sync_tree() {
  local src="$1"
  local dst="$2"
  python3 - "$src" "$dst" <<'PY'
import os, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
seen = set()
copied = deleted = 0
for root, dirs, files in os.walk(src):
    rel_root = Path(root).relative_to(src)
    (dst / rel_root).mkdir(parents=True, exist_ok=True)
    for fn in files:
        rel = rel_root / fn
        seen.add(rel)
        sp, dp = src / rel, dst / rel
        if dp.exists() and dp.stat().st_size == sp.stat().st_size and dp.read_bytes() == sp.read_bytes():
            continue
        shutil.copyfile(sp, dp)
        copied += 1
for root, dirs, files in os.walk(dst, topdown=False):
    rel_root = Path(root).relative_to(dst)
    for fn in files:
        rel = rel_root / fn
        if rel not in seen:
            (dst / rel).unlink()
            deleted += 1
    for dn in dirs:
        dp = Path(root) / dn
        try:
            dp.rmdir()
        except OSError:
            pass
print(f"sync_tree {src.name} -> work: updated={copied} deleted={deleted}")
PY
}

build_runtime_test_bin() {
  local test_name="$1"
  (cd "$WORK" && sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml \
    --release --locked --test "$test_name" --no-run --message-format=json) \
    | python3 -c 'import sys,json
for line in sys.stdin:
    if not line.startswith("{"): continue
    m = json.loads(line)
    if m.get("reason")=="compiler-artifact" and m.get("executable") and m.get("target",{}).get("name")==sys.argv[1]:
        print(m["executable"])' "$test_name" | tail -n 1
}

run_s4cert() {
  local label="$1"
  local extra="$2"
  local allow_spill="$3"
  cp "$RUNNER_TEMP/stage4_ptx_cert.rs" "$WORK/rust/crates/rime-xla/tests/stage4_ptx_cert.rs"
  local spill_env=""
  if [ "$allow_spill" = "1" ]; then spill_env="STAGE4_ALLOW_AFF_SPILL=1"; fi
  local rc=0
  (cd "$WORK" && env STAGE4_EXTRA="$extra" $spill_env sh tools/rust_toolchain.sh cargo test \
    --manifest-path rust/crates/rime-xla/Cargo.toml --release --locked \
    --test stage4_ptx_cert -- --nocapture) \
    > "$OUT_DIR/s4cert_${label}.txt" 2>&1 || rc=$?
  rm -f "$WORK/rust/crates/rime-xla/tests/stage4_ptx_cert.rs"
  if [ "$rc" -ne 0 ]; then
    echo "S4CERT $label FAILED ($rc):"
    tail -n 60 "$OUT_DIR/s4cert_${label}.txt"
    return "$rc"
  fi
  grep "^S4CERT canon_" "$OUT_DIR/s4cert_${label}.txt" | sort > "$OUT_DIR/canon_hashes_${label}.txt"
  grep "^S4CERT aff_"   "$OUT_DIR/s4cert_${label}.txt" | sort > "$OUT_DIR/aff_hashes_${label}.txt"
  echo "S4CERT $label OK: $(wc -l < "$OUT_DIR/canon_hashes_${label}.txt") canon, $(wc -l < "$OUT_DIR/aff_hashes_${label}.txt") aff"
}

dump_probe_hashes() {
  local label="$1"
  cp "$RUNNER_TEMP/tsim_probe_waterfall.rs" "$WORK/rust/crates/rime-runtime/tests/tsim_probe_waterfall.rs"
  local bin
  bin=$(build_runtime_test_bin tsim_probe_waterfall)
  for gpu in b300 b200 h100; do
    env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS=1 TSIM_DUMP_HASHES_ONLY=1 \
      "$bin" --nocapture > "$OUT_DIR/hashraw_${label}_${gpu}.txt" 2>&1
    grep "^HASH " "$OUT_DIR/hashraw_${label}_${gpu}.txt" | sort > "$OUT_DIR/hashes_${label}_${gpu}.txt"
  done
  rm -f "$WORK/rust/crates/rime-runtime/tests/tsim_probe_waterfall.rs"
}

run_case_pool() {
  local label="$1"
  local test_name="$2"
  local list_file="$3"
  local src_file="$4"
  if [ ! -s "$list_file" ]; then
    echo "POOL $label ($test_name): 0 cases to simulate"
    return 0
  fi
  cp "$RUNNER_TEMP/${src_file}" "$WORK/rust/crates/rime-runtime/tests/${test_name}.rs"
  local bin
  bin=$(build_runtime_test_bin "$test_name")
  local total
  total=$(wc -l < "$list_file")
  echo "POOL $label ($test_name): launching $total isolated (gpu, case) jobs (max_jobs=$MAX_JOBS, workers=$WORKERS_PER_JOB)"
  local fail=0
  local pids=()
  while read -r gpu case_name; do
    [ -z "$gpu" ] && continue
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
      sleep 0.5
    done
    (
      env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS="$WORKERS_PER_JOB" TSIM_ONLY_CASE="$case_name" \
        "$bin" --nocapture > "$OUT_DIR/case_${label}_${gpu}_${case_name}.txt" 2>&1
    ) &
    pids+=($!)
  done < "$list_file"
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  rm -f "$WORK/rust/crates/rime-runtime/tests/${test_name}.rs"
  return "$fail"
}

# --- Step 1: HEAD (s4cert + ptxas_codegen_cert + hash dump) ---
sync_tree "$SRC_HEAD" "$WORK"
run_s4cert "head" "head" "0"
echo "=== ptxas_accepts_cute + fast schedule/chunk tests on HEAD ==="
(cd "$WORK" && sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-ptx/Cargo.toml \
  --release --locked --test ptxas_codegen_cert ptxas_accepts_cute -- --nocapture) \
  > "$OUT_DIR/ptxas_accepts_cute_head.txt" 2>&1
tail -n 30 "$OUT_DIR/ptxas_accepts_cute_head.txt"
(cd "$WORK" && sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-ptx/Cargo.toml \
  --release --locked --lib tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e -- --nocapture) \
  > "$OUT_DIR/sched_e2e_head.txt" 2>&1
tail -n 15 "$OUT_DIR/sched_e2e_head.txt"
(cd "$WORK" && sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-ptx/Cargo.toml \
  --release --locked --lib the_state_grid_overlaps_heads_or_prefetches_the_next_chunk -- --nocapture) \
  > "$OUT_DIR/chunk_grid_head.txt" 2>&1
tail -n 15 "$OUT_DIR/chunk_grid_head.txt"
dump_probe_hashes "head"

# Also dump mhc_ext case list on HEAD
cp "$RUNNER_TEMP/tsim_probe_mhc_ext.rs" "$WORK/rust/crates/rime-runtime/tests/tsim_probe_mhc_ext.rs"
mhc_ext_bin=$(build_runtime_test_bin tsim_probe_mhc_ext)
: > "$OUT_DIR/mhc_ext_cases.txt"
for gpu in b300 b200 h100; do
  env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS=1 TSIM_DUMP_HASHES_ONLY=1 \
    "$mhc_ext_bin" --nocapture > "$OUT_DIR/hashraw_mhc_ext_${gpu}.txt" 2>&1
  grep "^HASH " "$OUT_DIR/hashraw_mhc_ext_${gpu}.txt" | awk -v g="$gpu" '{print g, $2}' >> "$OUT_DIR/mhc_ext_cases.txt"
done
rm -f "$WORK/rust/crates/rime-runtime/tests/tsim_probe_mhc_ext.rs"

# --- Step 2: PARENT (incremental sync -> s4cert + hash dump) ---
sync_tree "$SRC_PARENT" "$WORK"
run_s4cert "parent" "parent" "1"
dump_probe_hashes "parent"

# --- Step 3: Canonical Stage-4 hash diff ---
if diff -u "$OUT_DIR/canon_hashes_parent.txt" "$OUT_DIR/canon_hashes_head.txt" > "$OUT_DIR/canon_diff.txt"; then
  echo "CANON_PTX_BLAKE3_DIFF: IDENTICAL ($(wc -l < "$OUT_DIR/canon_hashes_head.txt") launches bit-identical PTX + regs)"
else
  echo "CANON_PTX_BLAKE3_DIFF: CHANGED!"
  cat "$OUT_DIR/canon_diff.txt"
  for pair in "parent:$SRC_PARENT" "head:$SRC_HEAD"; do
    lbl="${pair%%:*}"; sdir="${pair##*:}"
    sync_tree "$sdir" "$WORK"
    cp "$RUNNER_TEMP/tsim_stage4_canon.rs" "$WORK/rust/crates/rime-pjrt-cuda/tests/tsim_stage4_canon.rs"
    (cd "$WORK" && sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --test tsim_stage4_canon --no-run)
    for gpu in b300 b200 h100; do
      (cd "$WORK" && env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS="$WORKERS_PER_JOB" \
        sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --test tsim_stage4_canon -- --nocapture \
        > "$OUT_DIR/${lbl}_canon_${gpu}.txt" 2>&1) &
    done
    wait
    rm -f "$WORK/rust/crates/rime-pjrt-cuda/tests/tsim_stage4_canon.rs"
  done
  sync_tree "$SRC_PARENT" "$WORK"
fi
diff -u "$OUT_DIR/aff_hashes_parent.txt" "$OUT_DIR/aff_hashes_head.txt" > "$OUT_DIR/aff_diff.txt" || true

# --- Step 4: Determine changed-PTX cases + mHC unfused comparison anchors ---
python3 - "$OUT_DIR" <<'PY'
import sys
from pathlib import Path
out = Path(sys.argv[1])
mhc_anchors = {
    "sinkhorn_fwd_h4", "sinkhorn_bwd_h4", "sinkhorn_fwd_h8", "sinkhorn_bwd_h8",
    "mhcmix_bwd_unfused_base_s4_d2560", "memblend_bwd_unfused_base_s4_d2560",
    "mhc_unfused_dot_dmix_s4_d2560", "mhc_unfused_dot_drate_s4_d2560",
}
parent_jobs, head_jobs, same_lines = [], [], []
for gpu in ("b300", "b200", "h100"):
    pmap = {}
    for line in (out / f"hashes_parent_{gpu}.txt").read_text().splitlines():
        parts = line.split()
        pmap[parts[1]] = " ".join(parts[2:])
    hmap = {}
    for line in (out / f"hashes_head_{gpu}.txt").read_text().splitlines():
        parts = line.split()
        hmap[parts[1]] = " ".join(parts[2:])
    for case in sorted(hmap):
        if pmap.get(case) == hmap[case]:
            same_lines.append(f"{gpu} {case} SAME_PTX {hmap[case]}")
            if case in mhc_anchors:
                parent_jobs.append(f"{gpu} {case}")
        else:
            parent_jobs.append(f"{gpu} {case}")
            head_jobs.append(f"{gpu} {case}")
(out / "same_ptx.txt").write_text("\n".join(same_lines) + "\n")
(out / "jobs_parent.txt").write_text("\n".join(parent_jobs) + "\n")
(out / "jobs_head.txt").write_text("\n".join(head_jobs) + "\n")
print(f"SAME_PTX={len(same_lines)} PARENT_JOBS={len(parent_jobs)} HEAD_JOBS={len(head_jobs)}")
PY

# --- Step 5: Simulate changed cases (+ mHC anchors) on PARENT ---
run_case_pool "parent" "tsim_probe_waterfall" "$OUT_DIR/jobs_parent.txt" "tsim_probe_waterfall.rs"

# --- Step 6: Simulate changed cases + mhc_ext on HEAD ---
sync_tree "$SRC_HEAD" "$WORK"
run_case_pool "head" "tsim_probe_waterfall" "$OUT_DIR/jobs_head.txt" "tsim_probe_waterfall.rs"
run_case_pool "mhc_ext" "tsim_probe_mhc_ext" "$OUT_DIR/mhc_ext_cases.txt" "tsim_probe_mhc_ext.rs"

# --- Step 7: Build clean comparison summary ---
python3 - "$OUT_DIR" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])

def parse_cycles(path: Path):
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
    hits = re.findall(r"(\d+)\s+device cycles", text)
    if hits:
        return sum(int(x) for x in hits)
    return None

lines = ["=== #8 SUMMARY (parent vs head) ==="]
lines.append(f"CANON_DIFF_BYTES={len((out / 'canon_diff.txt').read_bytes())}")
lines.append("")
lines.append("--- SAME_PTX (skipped tsim) ---")
lines.extend((out / "same_ptx.txt").read_text().splitlines())
lines.append("")
lines.append("--- CHANGED_PTX PARENT vs HEAD ---")
for row in (out / "jobs_head.txt").read_text().splitlines():
    if not row.strip():
        continue
    gpu, case = row.split()
    pc = parse_cycles(out / f"case_parent_{gpu}_{case}.txt")
    hc = parse_cycles(out / f"case_head_{gpu}_{case}.txt")
    if pc and hc:
        pct = (hc - pc) / pc * 100.0
        flag = "  <-- >2% REGRESSION!" if pct > 2.0 else ""
        lines.append(f"{gpu:4s} {case:34s} parent={pc:8d} head={hc:8d} delta={pct:+6.2f}%{flag}")
    else:
        lines.append(f"{gpu:4s} {case:34s} parent={pc} head={hc}")
lines.append("")
lines.append("--- MHC EXT (HEAD vs UNFUSED/BASE ANCHORS) ---")
for row in (out / "mhc_ext_cases.txt").read_text().splitlines():
    if not row.strip():
        continue
    gpu, case = row.split()
    hc = parse_cycles(out / f"case_mhc_ext_{gpu}_{case}.txt")
    lines.append(f"{gpu:4s} {case:34s} head={hc}")
for gpu in ("b300", "b200", "h100"):
    dm = parse_cycles(out / f"case_parent_{gpu}_mhc_unfused_dot_dmix_s4_d2560.txt")
    dr = parse_cycles(out / f"case_parent_{gpu}_mhc_unfused_dot_drate_s4_d2560.txt")
    for ktag in ("mhcmix", "memblend"):
        ub = parse_cycles(out / f"case_parent_{gpu}_{ktag}_bwd_unfused_base_s4_d2560.txt")
        fu = parse_cycles(out / f"case_mhc_ext_{gpu}_{ktag}_bwd_pg_tm_s4_d2560_t256.txt")
        if ub and dm and dr and fu:
            tot = ub + dm + dr
            pct = (fu - tot) / tot * 100.0
            lines.append(f"{gpu:4s} {ktag}_s4_d2560_FUSED_VS_UNFUSED  unfused={tot:8d} (base={ub}+dmix={dm}+drate={dr}) fused={fu:8d} delta={pct:+6.2f}%")
    for dim in (4, 8):
        for lbl in ("fwd", "bwd"):
            bc = parse_cycles(out / f"case_parent_{gpu}_sinkhorn_{lbl}_h{dim}.txt")
            tc = parse_cycles(out / f"case_mhc_ext_{gpu}_sinkhorn_{lbl}_h{dim}_tr.txt")
            if bc and tc:
                pct = (tc - bc) / bc * 100.0
                lines.append(f"{gpu:4s} sinkhorn_{lbl}_h{dim}_tr_VS_base  base={bc:8d} tr={tc:8d} delta={pct:+6.2f}%")

summary = "\n".join(lines) + "\n"
(out / "summary.txt").write_text(summary)
print(summary)
PY
