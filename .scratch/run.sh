#!/usr/bin/env bash
set -euo pipefail
REPO_PWD="$(pwd)"
OUT_DIR="$REPO_PWD/.scratch/out"
mkdir -p "$OUT_DIR"

PARENT_SHA="2c430a6f8"
HEAD_SHA="68c6f130e7ae795507dabc40a2358926ba410ec1"
BOOKED="${NVGPU_LEAN_WORKERS:-16}"
if [ "$BOOKED" -ge 28 ]; then
  # --size=node owns the c3d-standard-180 machine (~172 cores): run up to 32 parallel tsim jobs x 4 workers.
  WORKERS_PER_JOB=4
  MAX_JOBS=32
else
  WORKERS_PER_JOB=2
  MAX_JOBS=$(( BOOKED / WORKERS_PER_JOB ))
  if [ "$MAX_JOBS" -lt 1 ]; then MAX_JOBS=1; fi
fi
HEAD_TARGET_DIR="${CARGO_TARGET_DIR:?CARGO_TARGET_DIR must be set}"
PARENT_TARGET_DIR="$RUNNER_TEMP/parent_target"
mkdir -p "$PARENT_TARGET_DIR"
echo "=== rime-scratch #8 probe: parent=$PARENT_SHA head=$HEAD_SHA booked=$BOOKED max_jobs=$MAX_JOBS workers=$WORKERS_PER_JOB ==="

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
clang_inc=""
for d in "$site/clang/native/include" /usr/lib/clang/*/include /usr/lib/llvm-*/lib/clang/*/include "$(gcc -print-file-name=include 2>/dev/null || true)"; do
  if [ -n "$d" ] && [ -f "$d/stddef.h" ]; then clang_inc="$d"; break; fi
done
if [ -n "$clang_inc" ]; then
  export BINDGEN_EXTRA_CLANG_ARGS="-isystem $clang_inc"
fi
echo "BINDGEN_EXTRA_CLANG_ARGS=${BINDGEN_EXTRA_CLANG_ARGS:-<none>}"

for f in stage4_ptx_cert.rs tsim_stage4_canon.rs tsim_probe_waterfall.rs tsim_probe_mhc_ext.rs; do
  cp "$REPO_PWD/.scratch/$f" "$RUNNER_TEMP/$f"
done

. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export NVGPU_LEAN_TIMED=rime
export NVGPU_LEAN_VERBOSE=1

git rev-parse --verify "${PARENT_SHA}^{commit}"
git rev-parse --verify "${HEAD_SHA}^{commit}"

# Run HEAD in place in the owned incremental checkout (`trees/rustcore-4`, dew-ops 1e7b870ad)
# using HEAD_TARGET_DIR, and isolate PARENT in its own worktree + PARENT_TARGET_DIR so Cargo
# fingerprints can NEVER cross-contaminate between parent and head.
PARENT_WT="$RUNNER_TEMP/parent_wt"
cleanup() {
  git worktree remove --force "$PARENT_WT" 2>/dev/null || true
}
trap cleanup EXIT

# Force-refresh rime-ptx mtime once in case an earlier run polluted the lane target dir.
touch "$REPO_PWD/rust/crates/rime-ptx/src/lib.rs"

build_runtime_test_bin() {
  local workdir="$1"
  local test_name="$2"
  local tdir="$3"
  (cd "$workdir" && CARGO_TARGET_DIR="$tdir" sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml \
    --release --locked --test "$test_name" --no-run --message-format=json) \
    | python3 -c 'import sys,json
for line in sys.stdin:
    if not line.startswith("{"): continue
    m = json.loads(line)
    if m.get("reason")=="compiler-artifact" and m.get("executable") and m.get("target",{}).get("name")==sys.argv[1]:
        print(m["executable"])' "$test_name" | tail -n 1
}

run_s4cert() {
  local workdir="$1"
  local label="$2"
  local extra="$3"
  local allow_spill="$4"
  local tdir="$5"
  cp "$RUNNER_TEMP/stage4_ptx_cert.rs" "$workdir/rust/crates/rime-xla/tests/stage4_ptx_cert.rs"
  local spill_env=""
  if [ "$allow_spill" = "1" ]; then spill_env="STAGE4_ALLOW_AFF_SPILL=1"; fi
  local rc=0
  (cd "$workdir" && env CARGO_TARGET_DIR="$tdir" STAGE4_EXTRA="$extra" $spill_env sh tools/rust_toolchain.sh cargo test \
    --manifest-path rust/crates/rime-xla/Cargo.toml --release --locked \
    --test stage4_ptx_cert -- --nocapture) \
    > "$OUT_DIR/s4cert_${label}.txt" 2>&1 || rc=$?
  rm -f "$workdir/rust/crates/rime-xla/tests/stage4_ptx_cert.rs"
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
  local workdir="$1"
  local label="$2"
  local tdir="$3"
  local out_bin_var="$4"
  cp "$RUNNER_TEMP/tsim_probe_waterfall.rs" "$workdir/rust/crates/rime-runtime/tests/tsim_probe_waterfall.rs"
  local bin
  bin=$(build_runtime_test_bin "$workdir" tsim_probe_waterfall "$tdir")
  for gpu in b300 b200 h100; do
    env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS=1 TSIM_DUMP_HASHES_ONLY=1 \
      "$bin" --nocapture > "$OUT_DIR/hashraw_${label}_${gpu}.txt" 2>&1
    grep "^HASH " "$OUT_DIR/hashraw_${label}_${gpu}.txt" | sort > "$OUT_DIR/hashes_${label}_${gpu}.txt"
  done
  rm -f "$workdir/rust/crates/rime-runtime/tests/tsim_probe_waterfall.rs"
  printf -v "$out_bin_var" '%s' "$bin"
}

# --- Step 1: HEAD in place (fast incremental build!) ---
echo "=== Fast schedule + chunk tests + ptxas_accepts_cute on HEAD ==="
CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-ptx/Cargo.toml \
  --release --locked --lib tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e -- --nocapture \
  > "$OUT_DIR/sched_e2e_head.txt" 2>&1
tail -n 15 "$OUT_DIR/sched_e2e_head.txt"
CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-ptx/Cargo.toml \
  --release --locked --lib the_state_grid_overlaps_heads_or_prefetches_the_next_chunk -- --nocapture \
  > "$OUT_DIR/chunk_grid_head.txt" 2>&1
tail -n 15 "$OUT_DIR/chunk_grid_head.txt"
CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-ptx/Cargo.toml \
  --release --locked --test ptxas_codegen_cert ptxas_accepts_cute -- --nocapture \
  > "$OUT_DIR/ptxas_accepts_cute_head.txt" 2>&1
tail -n 25 "$OUT_DIR/ptxas_accepts_cute_head.txt"

run_s4cert "$REPO_PWD" "head" "head" "0" "$HEAD_TARGET_DIR"
HEAD_WATERFALL_BIN=""
dump_probe_hashes "$REPO_PWD" "head" "$HEAD_TARGET_DIR" HEAD_WATERFALL_BIN

cp "$RUNNER_TEMP/tsim_probe_mhc_ext.rs" "$REPO_PWD/rust/crates/rime-runtime/tests/tsim_probe_mhc_ext.rs"
HEAD_MHC_EXT_BIN=$(build_runtime_test_bin "$REPO_PWD" tsim_probe_mhc_ext "$HEAD_TARGET_DIR")
: > "$OUT_DIR/mhc_ext_cases.txt"
for gpu in b300 b200 h100; do
  env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS=1 TSIM_DUMP_HASHES_ONLY=1 \
    "$HEAD_MHC_EXT_BIN" --nocapture > "$OUT_DIR/hashraw_mhc_ext_${gpu}.txt" 2>&1
  grep "^HASH " "$OUT_DIR/hashraw_mhc_ext_${gpu}.txt" | sort > "$OUT_DIR/hashes_mhc_ext_${gpu}.txt"
  awk -v g="$gpu" '{print g, $2}' "$OUT_DIR/hashes_mhc_ext_${gpu}.txt" >> "$OUT_DIR/mhc_ext_cases.txt"
done
rm -f "$REPO_PWD/rust/crates/rime-runtime/tests/tsim_probe_mhc_ext.rs"

# --- Step 2: PARENT in linked worktree with its own isolated PARENT_TARGET_DIR ---
git worktree add --detach "$PARENT_WT" "$PARENT_SHA"
run_s4cert "$PARENT_WT" "parent" "parent" "1" "$PARENT_TARGET_DIR"
PARENT_WATERFALL_BIN=""
dump_probe_hashes "$PARENT_WT" "parent" "$PARENT_TARGET_DIR" PARENT_WATERFALL_BIN

# --- Step 3: Canonical Stage-4 hash diff ---
if diff -u "$OUT_DIR/canon_hashes_parent.txt" "$OUT_DIR/canon_hashes_head.txt" > "$OUT_DIR/canon_diff.txt"; then
  echo "CANON_PTX_BLAKE3_DIFF: IDENTICAL ($(wc -l < "$OUT_DIR/canon_hashes_head.txt") launches bit-identical PTX + regs)"
else
  echo "CANON_PTX_BLAKE3_DIFF: CHANGED!"
  cat "$OUT_DIR/canon_diff.txt"
  for pair in "parent:$PARENT_WT:$PARENT_TARGET_DIR" "head:$REPO_PWD:$HEAD_TARGET_DIR"; do
    IFS=: read -r lbl wdir tdir <<< "$pair"
    cp "$RUNNER_TEMP/tsim_stage4_canon.rs" "$wdir/rust/crates/rime-pjrt-cuda/tests/tsim_stage4_canon.rs"
    (cd "$wdir" && CARGO_TARGET_DIR="$tdir" sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --test tsim_stage4_canon --no-run)
    for gpu in b300 b200 h100; do
      (cd "$wdir" && env CARGO_TARGET_DIR="$tdir" NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS="$WORKERS_PER_JOB" \
        sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --test tsim_stage4_canon -- --nocapture \
        > "$OUT_DIR/${lbl}_canon_${gpu}.txt" 2>&1) &
    done
    wait
    rm -f "$wdir/rust/crates/rime-pjrt-cuda/tests/tsim_stage4_canon.rs"
  done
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

# --- Step 5: Simulate ALL parent + head + mhc_ext jobs in ONE parallel pool (longest-first!) ---
{
  awk -v b="$HEAD_WATERFALL_BIN"   '{print "head",    $1, $2, b}' "$OUT_DIR/jobs_head.txt"
  awk -v b="$PARENT_WATERFALL_BIN" '{print "parent",  $1, $2, b}' "$OUT_DIR/jobs_parent.txt"
  awk -v b="$HEAD_MHC_EXT_BIN"     '{print "mhc_ext", $1, $2, b}' "$OUT_DIR/mhc_ext_cases.txt"
} > "$OUT_DIR/all_jobs.txt"

TOTAL_JOBS=$(wc -l < "$OUT_DIR/all_jobs.txt")
echo "POOL ALL: launching $TOTAL_JOBS isolated (label, gpu, case) jobs (max_jobs=$MAX_JOBS, workers=$WORKERS_PER_JOB)"
pool_fail=0
pids=()
while read -r lbl gpu case_name bin; do
  [ -z "$lbl" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
    sleep 0.5
  done
  (
    env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS="$WORKERS_PER_JOB" TSIM_ONLY_CASE="$case_name" \
      "$bin" --nocapture > "$OUT_DIR/case_${lbl}_${gpu}_${case_name}.txt" 2>&1
  ) &
  pids+=($!)
done < "$OUT_DIR/all_jobs.txt"
for pid in "${pids[@]}"; do
  wait "$pid" || pool_fail=1
done
if [ "$pool_fail" -ne 0 ]; then
  echo "POOL ALL FAILED!"
  exit 1
fi

# --- Step 6: Build hash-verified comparison summary ---
python3 - "$OUT_DIR" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])

def load_hashes(prefix: str):
    res = {}
    for gpu in ("b300", "b200", "h100"):
        p = out / f"hashes_{prefix}_{gpu}.txt"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            m = re.match(r"HASH (\S+) blake3=(\S+)", line)
            if m:
                res[(gpu, m.group(1))] = m.group(2)
    return res

def parse_case(path: Path):
    if not path.exists():
        return None, None
    text = path.read_text(errors="replace")
    hm = re.search(r"=== CASE \S+ blake3=(\S+)", text)
    hits = re.findall(r"(\d+)\s+device cycles", text)
    cycles = sum(int(x) for x in hits) if hits else None
    return (hm.group(1) if hm else None), cycles

exp_parent = load_hashes("parent")
exp_head = load_hashes("head")
exp_mhc = load_hashes("mhc_ext")
hash_errors = []

def check_hash(lbl, gpu, case, got, expected):
    if got != expected:
        hash_errors.append(f"HASH MISMATCH {lbl} {gpu} {case}: got={got} expected={expected}")

lines = ["=== #8 SUMMARY (parent 2c430a6f8 vs head 68c6f130e) ==="]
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
    ph, pc = parse_case(out / f"case_parent_{gpu}_{case}.txt")
    hh, hc = parse_case(out / f"case_head_{gpu}_{case}.txt")
    check_hash("parent", gpu, case, ph, exp_parent.get((gpu, case)))
    check_hash("head", gpu, case, hh, exp_head.get((gpu, case)))
    if pc and hc:
        pct = (hc - pc) / pc * 100.0
        flag = "  <-- >2% REGRESSION!" if pct > 2.0 else ""
        lines.append(f"{gpu:4s} {case:34s} parent={pc:8d} ({ph}) head={hc:8d} ({hh}) delta={pct:+6.2f}%{flag}")
    else:
        lines.append(f"{gpu:4s} {case:34s} parent={pc} ({ph}) head={hc} ({hh})")
lines.append("")
lines.append("--- MHC EXT (HEAD vs UNFUSED/BASE ANCHORS) ---")
for row in (out / "mhc_ext_cases.txt").read_text().splitlines():
    if not row.strip():
        continue
    gpu, case = row.split()
    hh, hc = parse_case(out / f"case_mhc_ext_{gpu}_{case}.txt")
    check_hash("mhc_ext", gpu, case, hh, exp_mhc.get((gpu, case)))
    lines.append(f"{gpu:4s} {case:34s} head={hc} ({hh})")
for gpu in ("b300", "b200", "h100"):
    dmh, dm = parse_case(out / f"case_parent_{gpu}_mhc_unfused_dot_dmix_s4_d2560.txt")
    drh, dr = parse_case(out / f"case_parent_{gpu}_mhc_unfused_dot_drate_s4_d2560.txt")
    check_hash("parent", gpu, "mhc_unfused_dot_dmix_s4_d2560", dmh, exp_parent.get((gpu, "mhc_unfused_dot_dmix_s4_d2560")))
    check_hash("parent", gpu, "mhc_unfused_dot_drate_s4_d2560", drh, exp_parent.get((gpu, "mhc_unfused_dot_drate_s4_d2560")))
    for ktag in ("mhcmix", "memblend"):
        ubh, ub = parse_case(out / f"case_parent_{gpu}_{ktag}_bwd_unfused_base_s4_d2560.txt")
        fuh, fu = parse_case(out / f"case_mhc_ext_{gpu}_{ktag}_bwd_pg_tm_s4_d2560_t256.txt")
        check_hash("parent", gpu, f"{ktag}_bwd_unfused_base_s4_d2560", ubh, exp_parent.get((gpu, f"{ktag}_bwd_unfused_base_s4_d2560")))
        if ub and dm and dr and fu:
            tot = ub + dm + dr
            pct = (fu - tot) / tot * 100.0
            lines.append(f"{gpu:4s} {ktag}_s4_d2560_FUSED_VS_UNFUSED  unfused={tot:8d} (base={ub}+dmix={dm}+drate={dr}) fused={fu:8d} delta={pct:+6.2f}%")
    for dim in (4, 8):
        for lbl in ("fwd", "bwd"):
            bch, bc = parse_case(out / f"case_parent_{gpu}_sinkhorn_{lbl}_h{dim}.txt")
            tch, tc = parse_case(out / f"case_mhc_ext_{gpu}_sinkhorn_{lbl}_h{dim}_tr.txt")
            check_hash("parent", gpu, f"sinkhorn_{lbl}_h{dim}", bch, exp_parent.get((gpu, f"sinkhorn_{lbl}_h{dim}")))
            if bc and tc:
                pct = (tc - bc) / bc * 100.0
                lines.append(f"{gpu:4s} sinkhorn_{lbl}_h{dim}_tr_VS_base  base={bc:8d} tr={tc:8d} delta={pct:+6.2f}%")

if hash_errors:
    lines.append("")
    lines.append("HASH ERRORS:")
    lines.extend(hash_errors)

summary = "\n".join(lines) + "\n"
(out / "summary.txt").write_text(summary)
print(summary)
if hash_errors:
    sys.exit(1)
PY
