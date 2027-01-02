#!/usr/bin/env bash
set -euo pipefail
ulimit -n "$(ulimit -Hn)"
harness=$PWD/.scratch
export REPORT=$harness/out
mkdir -p "$REPORT"
base=4dbdcdf73bec7ea48b596fdbfd31939d16095f0d
head=$(git rev-list --max-count=1 HEAD -- rust/crates/rime-ptx/src/codegen/opt rust/lean/Rime/Ptx/Opt.lean)
echo "base=$base head=$head" | tee "$REPORT/revisions.txt"
export UV_LINK_MODE=copy
work=$RUNNER_TEMP
for side in base head; do
    git worktree add -q --detach "$work/$side" "${!side}"
done
trap 'cd "$harness"; git worktree remove -f "$work/base"; git worktree remove -f "$work/head"' EXIT
cd "$work/head"
export DEW_VERIFY_HOME=$RIME_SCRATCH_CACHE/lean-rime-ptx-opt/verify
export LAKE_CACHE_DIR=$RIME_SCRATCH_CACHE/lean-rime-ptx-opt/lake
mkdir -p "$DEW_VERIFY_HOME" "$LAKE_CACHE_DIR"
sh tools/aeneas_lean.sh --proofs > "$REPORT/lean.txt" 2>&1 & lean=$!
python3 tools/duplicates.py --base "$base" > "$REPORT/duplicates.txt" 2>&1 & dup=$!
uv venv -p 3.12 "$work/cuda"
uv pip install --python "$work/cuda/bin/python" --no-deps \
    nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
    nvidia-cuda-nvcc==13.4.92 nvidia-cuda-nvdisasm==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$work/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13" DEW_PTXAS="$site/nvidia/cu13/bin/ptxas" DEW_REQUIRE_PTXAS=1
export LIBCLANG_PATH="$site/clang/native" NCCL_PATH="$site/nvidia/nccl" PATH="$site/nvidia/cu13/bin:$PATH"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
export CARGO_BUILD_JOBS=$(((NVGPU_LEAN_WORKERS+1)/2))
export RUST_TEST_THREADS=$(((NVGPU_LEAN_WORKERS+3)/4))
sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml --workspace --release --locked --all-targets -- -D warnings > "$REPORT/clippy.txt" 2>&1 & lint=$!
sh tools/rust_toolchain.sh cargo rustc --manifest-path rust/Cargo.toml -p rime-ptx --lib --profile check --locked -- --cfg rime_auditor -A warnings > "$REPORT/auditor.txt" 2>&1 & audit=$!
RIME_AUDIT=1 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --workspace --exclude rime-runtime --exclude rime-pjrt-cuda --release --locked --no-fail-fast > "$REPORT/workspace.txt" 2>&1 & workspace=$!
sh tools/rust_toolchain.sh sh rust/crates/rime-runtime/test.sh > "$REPORT/runtime.txt" 2>&1 & runtime=$!
fetch_simulator() {
    curl -fsSL -o "$work/bundle.tar.gz" https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d023d0bb7290/nvgpu-lean-bundle.tar.gz
    echo "987555cb3c26e4f740f520c3dd78081b8e5108177f9fa6cbe795e67905a2803c  $work/bundle.tar.gz" | sha256sum -c -
    tar xzf "$work/bundle.tar.gz" -C "$work"
}
fetch_simulator > "$REPORT/bundle.txt" 2>&1 & simulator=$!
# Build standalone integration programs against both unmodified checkouts.
measure() (
    set -euo pipefail
    side=$1
    cd "$work/$side"
    export CARGO_TARGET_DIR="$RIME_SCRATCH_CACHE/rust/target-rime-ptx-opt-$side"
    dir=$work/tests-$side
    mkdir -p "$dir/tests"
    cp -r rust/crates/rime-runtime/tests/common "$dir/tests/"
    cp "$harness/bench.rs" "$dir/tests/bench.rs"
    cat > "$dir/Cargo.toml" <<TOML
[workspace]
[package]
name = "opt-matrix"
version = "0.0.0"
edition = "2024"
[dependencies]
rime-ptx = { path = "$PWD/rust/crates/rime-ptx" }
rime-ffi = { path = "$PWD/rust/crates/rime-ffi" }
rime-facts = { path = "$PWD/rust/crates/rime-facts" }
rime-runtime = { path = "$PWD/rust/crates/rime-runtime" }
rime-schedule = { path = "$PWD/rust/crates/rime-schedule" }
TOML
    cp rust/Cargo.lock "$dir/Cargo.lock"
    python3 - "$dir/tests/offline.rs" <<'PY'
from pathlib import Path
import sys
source=Path('rust/crates/rime-ptx/tests/ptxas_codegen_cert.rs').read_text()
source=source.replace('const TARGETS: [TargetSm; 6] =\n    [TargetSm::Sm80,', 'const TARGETS: [TargetSm; 7] =\n    [TargetSm::Sm80, TargetSm::Sm86,')
assert 'const TARGETS: [TargetSm; 7]' in source
source=source.replace("let want_long_bq = if matches!(sm,", "let want_long_bq = if sm == TargetSm::Sm86 { 16 } else if matches!(sm,")
source=source.replace("if !matches!(sm, TargetSm::Sm80) {", "if !matches!(sm, TargetSm::Sm80 | TargetSm::Sm86) {")
source=source.replace('        TargetSm::Sm80,\n        TargetSm::Sm89,', '        TargetSm::Sm80,\n        TargetSm::Sm86,\n        TargetSm::Sm89,')
start='    check_clean_cubin_ptx(label, &kernel.ptx_text, sm, expected_symbol, ptxas, scratch, report)'
assert source.count(start)==1
source=source.replace(start,'''    use rime_ptx::codegen::{ir::PtxRegDecl, inst::PtxStmt};
    let mut count = 0;
    let mut virtual_regs = 0usize;
    let mut referenced = std::collections::HashSet::new();
    for k in &kernel.module.kernels {
        for d in &k.reg_decls {
            virtual_regs += match d {
                PtxRegDecl::Named { names, .. } => names.len(),
                PtxRegDecl::Bank { count, .. } => *count as usize,
            };
        }
        for s in k.body.stmts().unwrap() {
            if let PtxStmt::Op { inst, guard } = s {
                count += 1;
                if let Some(g) = guard { referenced.insert(g.pred.clone()); }
                inst.map_regs(&mut |_, reg| { referenced.insert(reg.clone()); });
            }
        }
    }
    eprintln!("VIRTUAL\\t{sm:?}\\t{label}\\t{expected_symbol}\\t{virtual_regs}\\t{}\\t{count}",referenced.len());
'''+start)
source=source.replace('let assembled = match assemble_ptx(ptx_text,', 'let start = std::time::Instant::now();\n    let assembled = match assemble_ptx(ptx_text,')
source=source.replace('    if !entry.is_kernel_entry || !entry.has_text {', '''    eprintln!("MATRIX\\t{sm:?}\\t{label}\\t{}\\t{}\\t{}\\t{}",entry.name,entry.registers,entry.frame_bytes,start.elapsed().as_nanos());
    if !entry.is_kernel_entry || !entry.has_text {''')
Path(sys.argv[1]).write_text(source)
PY
    sh tools/rust_toolchain.sh cargo test --manifest-path "$dir/Cargo.toml" --release --tests --no-run --message-format=json-render-diagnostics > "$work/build-$side.json"
    for target in bench offline; do
        bin=$(python3 -c 'import json,sys; print(next(m["executable"] for m in map(json.loads,sys.stdin) if m.get("executable") and m["target"]["name"] == sys.argv[1]))' "$target" < "$work/build-$side.json")
        test -x "$bin"
        ln -s "$bin" "$work/$target-$side"
    done
)
measure base > "$REPORT/build-base.txt" 2>&1 & parent=$!
measure head > "$REPORT/build-head.txt" 2>&1 & optimized=$!
status=0
for name in parent optimized simulator; do
    result=0; wait "${!name}" || result=$?
    echo "$name $result" | tee -a "$REPORT/status.txt"
    if (( result )); then status=1; fi
done
if (( status )); then
    tail -n 35 "$REPORT"/build-*.txt "$REPORT/bundle.txt"
    exit "$status"
fi
"$work/offline-base" --nocapture --test-threads=1 > "$REPORT/assembly-base.txt" 2>&1 & asm_base=$!
"$work/offline-head" --nocapture --test-threads=1 > "$REPORT/assembly-head.txt" 2>&1 & asm_head=$!
bash "$harness/mixed.sh" "$head" > "$REPORT/mixed.txt" 2>&1 & mixed=$!
if [[ -x $work/bench-base && -x $work/bench-head && -f $work/nvgpu-lean/env.sh ]]; then
    ( . "$work/nvgpu-lean/env.sh"; python3 "$harness/matrix.py" "$work/bench-base" "$work/bench-head" ) > "$REPORT/matrix.txt" 2>&1 & cycles=$!
else
    false & cycles=$!
fi
for name in asm_base asm_head; do
    result=0; wait "${!name}" || result=$?
    echo "$name $result" | tee -a "$REPORT/status.txt"
    if (( result )); then status=1; fi
done
python3 "$harness/assembly.py" > "$REPORT/assembly.txt" 2>&1 & assembly=$!
for name in dup lint audit workspace runtime lean assembly cycles mixed; do
    result=0; wait "${!name}" || result=$?
    echo "$name $result" | tee -a "$REPORT/status.txt"
    if (( result )); then status=1; fi
done
for file in assembly matrix; do tail -n 12 "$REPORT/$file.txt"; done
exit "$status"
