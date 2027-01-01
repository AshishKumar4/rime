#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out/ptx .scratch/out/sim

echo "=== 0. Stage CUDA 13.4, ptxas 13.4, NCCL, libclang, nvgpu-lean ==="
uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
"$DEW_PTXAS" --version

BUNDLE="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-5ef18eff0357/nvgpu-lean-bundle.tar.gz"
SHA256="b17db43c369e298ac64f2682d127c9680baa6d10acea245ff14531e4893364a5"
mkdir -p "$RUNNER_TEMP/nvgpu"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu/bundle.tar.gz" "$BUNDLE"
echo "$SHA256  $RUNNER_TEMP/nvgpu/bundle.tar.gz" | sha256sum -c -
tar xzf "$RUNNER_TEMP/nvgpu/bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu"

PARENT_SHA="d5ca11ede5e3e2a584538cc429c32b6c54dbab13"
echo "PARENT_SHA=$PARENT_SHA SCRATCH_TIP=$(git rev-parse HEAD)"

echo "=== 1. duplicates.py + clippy + all R2 targeted tests ==="
python3 tools/duplicates.py --base "$PARENT_SHA" 2>&1 | tee .scratch/out/duplicates.log
CARGO_BUILD_WARNINGS=deny timeout -k 10 420 sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/Cargo.toml --all-targets --locked 2>&1 | tee .scratch/out/clippy.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-fusion --lib --locked 2>&1 | tee .scratch/out/rime_fusion.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-xla --lib --locked -- \
  stage4_tiled_fused \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  stage5_plan_seconds_milp_drives_admission_without_mixed_clock_bias \
  stage5_cross_template_boundary_fusion_complete_e2e \
  rewrite_graph_admitted_skips_declined_composites_without_refusal 2>&1 | tee .scratch/out/rime_xla.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-xla --test boundary_fusion_e2e --locked 2>&1 | tee .scratch/out/boundary_fusion_e2e.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-pjrt --lib --locked -- \
  stage6_recognizes_and_runs_gather_row_with_exact_parity \
  what_rime_recognizes_runs_as_its_kernel \
  stage6_unified_milp_tiled_lowering_and_batch_summed_dot \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage6_plan_seconds_milp \
  moe_grouped_gmm_fusion_and_composed_origin_propagation \
  replay_can_wait_for_a_partially_assembled_stack 2>&1 | tee .scratch/out/rime_pjrt.log

inject_probe() {
  python3 - <<'PY'
from pathlib import Path
p = Path("rust/crates/rime-pjrt-cuda/src/device.rs")
src = p.read_text()
snippet = Path(".scratch/ab_probe.rs").read_text()
idx = src.rfind("}")
assert idx != -1
p.write_text(src[:idx] + "\n" + snippet + "\n")
PY
}

dump_and_ptxas() {
  local tag="$1"
  echo "=== Building & dumping offline PTX for $tag ==="
  inject_probe
  AB_TAG="$tag" AB_OUT_DIR="$PWD/.scratch/out/ptx" AB_DUMP_PTX=1 AB_RUN_GPU=0 \
    timeout -k 10 600 sh tools/rust_toolchain.sh cargo test \
      --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --lib \
      -- --ignored --nocapture ab_half_scatter_probe 2>&1 | tee ".scratch/out/offline_${tag}.log"

  python3 - "$tag" "$DEW_PTXAS" <<'PY' | tee ".scratch/out/ptxas_${tag}.log"
import hashlib, re, subprocess, sys
from pathlib import Path
tag, ptxas = sys.argv[1], sys.argv[2]
out = Path(".scratch/out/ptx")
for p in sorted(out.glob(f"{tag}_*.ptx")):
    m = re.match(rf"^{re.escape(tag)}_(.+)_(sm_(?:90|100|103)a)_(\d+)_(.+)\.ptx$", p.name)
    if not m:
        continue
    case, arch, idx, sym = m.groups()
    h = hashlib.blake2b(p.read_bytes(), digest_size=8).hexdigest()
    res = subprocess.run([ptxas, f"-arch={arch}", "--verbose", "-o", "/dev/null", str(p)],
                         capture_output=True, text=True)
    txt = res.stdout + "\n" + res.stderr
    regs = re.search(r"Used (\d+) registers", txt)
    spill_st = re.search(r"(\d+) bytes spill stores", txt)
    spill_ld = re.search(r"(\d+) bytes spill loads", txt)
    smem = re.search(r"(\d+) bytes smem", txt)
    if res.returncode != 0:
        print(f"PTXAS_FAIL {tag} {case} {arch} {idx} {sym}: {txt.strip()[:300]}")
        sys.exit(1)
    r = int(regs.group(1)) if regs else -1
    ss = int(spill_st.group(1)) if spill_st else 0
    sl = int(spill_ld.group(1)) if spill_ld else 0
    sm = int(smem.group(1)) if smem else 0
    print(f"PTXAS {tag} {case} {arch} #{idx} {sym} hash={h} regs={r} spill_st={ss} spill_ld={sl} smem={sm}")
    assert ss == 0 and sl == 0, f"SPILL DETECTED: {p.name} st={ss} ld={sl}"
PY
}

run_sim() {
  local tag="$1"
  shift
  local cases=("$@")
  for gpu in b300 b200 h100; do
    echo "=== Emulating $tag on nvgpu-lean $gpu (${cases[*]}) ==="
    (
      set -euo pipefail
      export NVGPU_LEAN_GPU="$gpu"
      export NVGPU_LEAN_TIMED=1
      export NVGPU_LEAN_REPORT=1
      export NVGPU_LEAN_WORKERS=4
      . "$RUNNER_TEMP/nvgpu/nvgpu-lean/env.sh"
      pids=()
      for case in "${cases[@]}"; do
        AB_TAG="$tag" AB_OUT_DIR="$PWD/.scratch/out/ptx" AB_DUMP_PTX=0 AB_RUN_GPU=1 AB_CASE="$case" \
          timeout -k 10 360 sh tools/rust_toolchain.sh cargo test \
            --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --lib \
            -- --ignored --nocapture ab_half_scatter_probe \
            > ".scratch/out/sim/${tag}_${gpu}_${case}.log" 2>&1 &
        pids+=($!)
      done
      for pid in "${pids[@]}"; do
        wait "$pid"
      done
    )
  done
}

# 1. Head offline PTX + ptxas + timed emulation
dump_and_ptxas head
run_sim head bf16_scatter f16_scatter gemm_chain gemm_silu_gemm attn_gemm bhsd_attn_gemm chunk_o_gemm
git checkout -- rust/crates/rime-pjrt-cuda/src/device.rs

# 2. Real parent offline PTX + ptxas + timed emulation
cp .scratch/ab_probe.rs "$RUNNER_TEMP/ab_probe.rs"
git checkout --detach "$PARENT_SHA"
mkdir -p .scratch
cp "$RUNNER_TEMP/ab_probe.rs" .scratch/ab_probe.rs
dump_and_ptxas parent
run_sim parent bf16_scatter f16_scatter gemm_chain gemm_silu_gemm attn_gemm bhsd_attn_gemm chunk_o_gemm
git checkout -- rust/crates/rime-pjrt-cuda/src/device.rs

echo "=== PARENT vs HEAD A/B SUMMARY ==="
python3 - <<'PY' | tee .scratch/out/ab_summary.txt
import re
from pathlib import Path

out = Path(".scratch/out")
for tag in ("parent", "head"):
    print(f"--- OFFLINE {tag} ---")
    for line in (out / f"offline_{tag}.log").read_text().splitlines():
        if line.startswith("OFFLINE "):
            print(" ", line)

print("--- PTXAS HASH & REGS DIFF (parent vs head) ---")
def parse_ptxas(tag):
    m = {}
    for l in (out / f"ptxas_{tag}.log").read_text().splitlines():
        if not l.startswith("PTXAS "):
            continue
        parts = l.split()
        case, arch = parts[2], parts[3]
        m.setdefault((case, arch), []).append(" ".join(parts[4:]))
    return m
pp_map, hp_map = parse_ptxas("parent"), parse_ptxas("head")
for key in sorted(set(pp_map) | set(hp_map)):
    p_rows, h_rows = pp_map.get(key, []), hp_map.get(key, [])
    status = "IDENTICAL" if p_rows == h_rows else "CHANGED"
    print(f"  {key[0]:15s} {key[1]:7s} [{status}]")
    if status == "CHANGED":
        print(f"    parent: {p_rows}")
        print(f"    head:   {h_rows}")

def parse_cycles(path: Path):
    txt = path.read_text()
    parity = [l for l in txt.splitlines() if l.startswith("PARITY ")]
    cyc = []
    for line in txt.splitlines():
        m = re.search(r"^\s*cycles\s+\d+\s+start\s+\+\s+\d+\s+active\s+\+\s+\d+\s+end\s+=\s+(\d+)", line)
        if m:
            cyc.append(int(m.group(1)))
    return sum(cyc), cyc, parity

print("--- EMULATED CYCLES (B300, B200, H100) ---")
max_delta = -1e9
for gpu in ("b300", "b200", "h100"):
    for case in ("bf16_scatter", "f16_scatter", "gemm_chain", "gemm_silu_gemm", "attn_gemm", "bhsd_attn_gemm", "chunk_o_gemm"):
        pt, pc, pp = parse_cycles(out / "sim" / f"parent_{gpu}_{case}.log")
        ht, hc, hp = parse_cycles(out / "sim" / f"head_{gpu}_{case}.log")
        delta = ((ht - pt) / pt * 100.0) if pt > 0 else 0.0
        max_delta = max(max_delta, delta)
        print(f"  {gpu:4s} {case:15s}: parent={pt:7d} ({pc})  head={ht:7d} ({hc})  delta={delta:+6.2f}%  parity={hp}")
assert max_delta <= 2.0, f"P0 CYCLE REGRESSION > +2%: max_delta={max_delta:+.2f}%"
PY
echo "=== EXACT_HEAD_AB_OK ==="
