#!/usr/bin/env bash
set -euo pipefail
REPO_PWD="$(pwd)"
OUT_DIR="$REPO_PWD/.scratch/out"
mkdir -p "$OUT_DIR"

PARENT_SHA="a30d57c0d"
HEAD_SHA="9941a3e0a"
BOOKED="${NVGPU_LEAN_WORKERS:-16}"
if [ "$BOOKED" -ge 28 ]; then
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
echo "=== B300 waterfall verify + #8 cycle matrix: parent=$PARENT_SHA head=$HEAD_SHA booked=$BOOKED max_jobs=$MAX_JOBS workers=$WORKERS_PER_JOB ==="

# 1. Install CUDA 13.4 ptxas + nvgpu-lean bundle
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
export PATH="$site/nvidia/cu13/bin:$PATH"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
clang_inc=""
for d in "$site/clang/native/include" /usr/lib/clang/*/include /usr/lib/llvm-*/lib/clang/*/include "$(gcc -print-file-name=include 2>/dev/null || true)"; do
  if [ -n "$d" ] && [ -f "$d/stddef.h" ]; then clang_inc="$d"; break; fi
done
if [ -n "$clang_inc" ]; then
  export BINDGEN_EXTRA_CLANG_ARGS="-isystem $clang_inc"
fi

cp "$REPO_PWD/.scratch/dump_fused_ptx.rs" "$RUNNER_TEMP/dump_fused_ptx.rs"
cp "$REPO_PWD/.scratch/tsim_probe_b300.rs" "$RUNNER_TEMP/tsim_probe_b300.rs"

. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export NVGPU_LEAN_TIMED=rime
export NVGPU_LEAN_VERBOSE=1

git rev-parse --verify "${PARENT_SHA}^{commit}"
git rev-parse --verify "${HEAD_SHA}^{commit}"

PARENT_WT="$RUNNER_TEMP/parent_wt"
cleanup() {
  rm -f "$REPO_PWD/rust/crates/rime-ptx/tests/dump_fused_ptx.rs" \
        "$REPO_PWD/rust/crates/rime-runtime/tests/tsim_probe_b300.rs"
  git worktree remove --force "$PARENT_WT" 2>/dev/null || true
}
trap cleanup EXIT

# --- Step 1: Fast Rust unit tests + clippy on HEAD ---
echo "=== [1/2] Rust unit tests + clippy on HEAD ($HEAD_SHA) ==="
(cd "$REPO_PWD" && CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/Cargo.toml -p rime-schedule -p rime-ptx -p rime-xla -p rime-mosaic-tpu \
  --all-targets -- -D warnings) > "$OUT_DIR/clippy_head.txt" 2>&1
(cd "$REPO_PWD" && CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test \
  --manifest-path rust/Cargo.toml -p rime-schedule --locked) > "$OUT_DIR/test_schedule.txt" 2>&1
(cd "$REPO_PWD" && CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test \
  --manifest-path rust/Cargo.toml -p rime-ptx --lib --locked -- \
  codegen::cute::schedule:: codegen::rows:: codegen::recurrence::) > "$OUT_DIR/test_ptx.txt" 2>&1
(cd "$REPO_PWD" && CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test \
  --manifest-path rust/Cargo.toml -p rime-xla --lib --locked -- \
  fusion_wire:: stage4_rows:: stage4_recurrence:: schema::) > "$OUT_DIR/test_xla.txt" 2>&1
(cd "$REPO_PWD" && CARGO_TARGET_DIR="$HEAD_TARGET_DIR" sh tools/rust_toolchain.sh cargo test \
  --manifest-path rust/Cargo.toml -p rime-mosaic-tpu --locked) > "$OUT_DIR/test_tpu.txt" 2>&1
echo "=== [1/2] ALL RUST TESTS + CLIPPY GREEN ==="

# --- Step 2: Isolated PARENT vs HEAD #8 nvgpu-lean B300/B200/H100 cycle + ptxas receipt ---
echo "=== [2/2] #8 nvgpu-lean B300/B200/H100 parent-vs-head cycle & ptxas matrix ==="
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

prepare_side() {
  local workdir="$1"
  local label="$2"
  local tdir="$3"
  local out_bin_var="$4"
  local fdir="$RUNNER_TEMP/fused_${label}"
  mkdir -p "$fdir"
  cp "$RUNNER_TEMP/dump_fused_ptx.rs" "$workdir/rust/crates/rime-ptx/tests/dump_fused_ptx.rs"
  (cd "$workdir" && env CARGO_TARGET_DIR="$tdir" FUSED_DUMP_DIR="$fdir" sh tools/rust_toolchain.sh cargo test \
    --manifest-path rust/crates/rime-ptx/Cargo.toml --release --locked --test dump_fused_ptx -- --nocapture) \
    > "$OUT_DIR/fused_dump_${label}.txt" 2>&1
  rm -f "$workdir/rust/crates/rime-ptx/tests/dump_fused_ptx.rs"

  cp "$RUNNER_TEMP/tsim_probe_b300.rs" "$workdir/rust/crates/rime-runtime/tests/tsim_probe_b300.rs"
  local bin
  bin=$(build_runtime_test_bin "$workdir" tsim_probe_b300 "$tdir")
  for gpu in b300 b200 h100; do
    local pdir="$RUNNER_TEMP/ptx_${label}_${gpu}"
    mkdir -p "$pdir"
    env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS=1 TSIM_DUMP_HASHES_ONLY=1 \
      FUSED_DUMP_DIR="$fdir" PTX_SAVE_DIR="$pdir" \
      "$bin" --nocapture > "$OUT_DIR/hashraw_${label}_${gpu}.txt" 2>&1
    grep "^HASH " "$OUT_DIR/hashraw_${label}_${gpu}.txt" | sort > "$OUT_DIR/hashes_${label}_${gpu}.txt"
  done
  rm -f "$workdir/rust/crates/rime-runtime/tests/tsim_probe_b300.rs"
  printf -v "$out_bin_var" '%s' "$bin"
}

HEAD_BIN=""
prepare_side "$REPO_PWD" "head" "$HEAD_TARGET_DIR" HEAD_BIN

git worktree add --detach "$PARENT_WT" "$PARENT_SHA"
PARENT_BIN=""
prepare_side "$PARENT_WT" "parent" "$PARENT_TARGET_DIR" PARENT_BIN

# Diff hashes -> fast-skip bit-identical unchanged PTX, build parallel tsim pool + ptxas check
python3 - "$OUT_DIR" "$RUNNER_TEMP" "$DEW_PTXAS" <<'PY'
import re, subprocess, sys
from pathlib import Path

out = Path(sys.argv[1])
rtmp = Path(sys.argv[2])
ptxas = sys.argv[3]
gpu_sm = {"b300": "sm_103a", "b200": "sm_100a", "h100": "sm_90a"}

parent_jobs, head_jobs, same_lines, ptxas_lines = [], [], [], []
ptxas_errors = []

def run_ptxas(sm, ptx_path):
    r = subprocess.run([ptxas, "-v", f"--gpu-name={sm}", "-o", "/dev/null", str(ptx_path)],
                       capture_output=True, text=True)
    txt = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        return None, None, f"FAIL({r.returncode}): {txt.strip()[:200]}"
    rm = re.search(r"Used\s+(\d+)\s+registers", txt)
    sm_l = re.search(r"(\d+)\s+bytes\s+spill\s+loads", txt)
    sm_s = re.search(r"(\d+)\s+bytes\s+spill\s+stores", txt)
    regs = int(rm.group(1)) if rm else -1
    spills = (int(sm_l.group(1)) if sm_l else 0) + (int(sm_s.group(1)) if sm_s else 0)
    return regs, spills, None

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
        else:
            parent_jobs.append(f"{gpu} {case}")
            head_jobs.append(f"{gpu} {case}")
            pr, ps, pe = run_ptxas(gpu_sm[gpu], rtmp / f"ptx_parent_{gpu}" / f"{case}.ptx")
            hr, hs, he = run_ptxas(gpu_sm[gpu], rtmp / f"ptx_head_{gpu}" / f"{case}.ptx")
            ptxas_lines.append(f"{gpu:4s} {case:36s} parent_regs={pr} spill={ps} | head_regs={hr} spill={hs}")
            if he or (hs and hs > 0):
                ptxas_errors.append(f"PTXAS HEAD ERROR {gpu} {case}: regs={hr} spill={hs} err={he}")

(out / "same_ptx.txt").write_text("\n".join(same_lines) + "\n")
(out / "jobs_parent.txt").write_text("\n".join(parent_jobs) + "\n")
(out / "jobs_head.txt").write_text("\n".join(head_jobs) + "\n")
(out / "ptxas_diff.txt").write_text("\n".join(ptxas_lines) + "\n")
print(f"SAME_PTX={len(same_lines)} CHANGED_CASES={len(head_jobs)}")
print("\n".join(ptxas_lines))
if ptxas_errors:
    print("PTXAS ERRORS:\n" + "\n".join(ptxas_errors))
    sys.exit(1)
PY

{
  awk -v b="$HEAD_BIN"   -v f="$RUNNER_TEMP/fused_head"   '{print "head",   $1, $2, b, f}' "$OUT_DIR/jobs_head.txt"
  awk -v b="$PARENT_BIN" -v f="$RUNNER_TEMP/fused_parent" '{print "parent", $1, $2, b, f}' "$OUT_DIR/jobs_parent.txt"
} > "$OUT_DIR/all_jobs.txt"

TOTAL_JOBS=$(wc -l < "$OUT_DIR/all_jobs.txt")
echo "POOL ALL: launching $TOTAL_JOBS isolated (label, gpu, case) tsim jobs (max_jobs=$MAX_JOBS, workers=$WORKERS_PER_JOB)"
pool_fail=0
pids=()
while read -r lbl gpu case_name bin fdir; do
  [ -z "$lbl" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
    sleep 0.5
  done
  (
    env NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_WORKERS="$WORKERS_PER_JOB" \
      TSIM_ONLY_CASE="$case_name" FUSED_DUMP_DIR="$fdir" \
      "$bin" --nocapture > "$OUT_DIR/case_${lbl}_${gpu}_${case_name}.txt" 2>&1
  ) &
  pids+=($!)
done < "$OUT_DIR/all_jobs.txt"
for pid in "${pids[@]}"; do
  wait "$pid" || pool_fail=1
done
if [ "$pool_fail" -ne 0 ]; then
  echo "POOL ALL FAILED!"
  for f in "$OUT_DIR"/case_*.txt; do
    if grep -q "FAILED\|panicked" "$f"; then
      echo "--- FAILED: $f ---"
      tail -n 25 "$f"
    fi
  done
  exit 1
fi

python3 - "$OUT_DIR" "$PARENT_SHA" "$HEAD_SHA" <<'PY'
import re, sys
from pathlib import Path

out = Path(sys.argv[1])
parent_sha = sys.argv[2]
head_sha = sys.argv[3]

def parse_case(path: Path):
    if not path.exists():
        return None, None
    text = path.read_text(errors="replace")
    hm = re.search(r"=== CASE \S+ blake3=(\S+)", text)
    hits = re.findall(r"(\d+)\s+device cycles", text)
    cycles = sum(int(x) for x in hits) if hits else None
    return (hm.group(1) if hm else None), cycles

lines = [f"=== #8 SUMMARY (parent {parent_sha} vs head {head_sha}) ==="]
lines.append("")
lines.append("--- SAME_PTX (skipped tsim) ---")
lines.extend((out / "same_ptx.txt").read_text().splitlines())
lines.append("")
lines.append("--- PTXAS REGS / SPILLS (CHANGED CASES) ---")
lines.extend((out / "ptxas_diff.txt").read_text().splitlines())
lines.append("")
lines.append("--- CHANGED_PTX PARENT vs HEAD CYCLES ---")
regressions = []
missing = []
for row in (out / "jobs_head.txt").read_text().splitlines():
    if not row.strip():
        continue
    gpu, case = row.split()
    ph, pc = parse_case(out / f"case_parent_{gpu}_{case}.txt")
    hh, hc = parse_case(out / f"case_head_{gpu}_{case}.txt")
    if pc is not None and hc is not None and pc > 0 and hc > 0:
        pct = (hc - pc) / pc * 100.0
        flag = "  <-- >2% REGRESSION!" if pct > 2.0 else ""
        if pct > 2.0:
            regressions.append(f"{gpu} {case}: {pct:+.2f}% ({pc} -> {hc})")
        lines.append(f"{gpu:4s} {case:36s} parent={pc:8d} ({ph}) head={hc:8d} ({hh}) delta={pct:+6.2f}%{flag}")
    else:
        missing.append(f"{gpu} {case}: parent={pc} head={hc}")
        lines.append(f"{gpu:4s} {case:36s} parent={pc} ({ph}) head={hc} ({hh})  <-- MISSING CYCLES!")

summary = "\n".join(lines) + "\n"
(out / "summary.txt").write_text(summary)
print(summary)
if missing:
    print("MISSING CYCLES DETECTED:", missing)
    sys.exit(1)
if regressions:
    print("REGRESSIONS >2% DETECTED:", regressions)
    sys.exit(1)
PY
