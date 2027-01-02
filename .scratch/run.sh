#!/bin/bash
set -euo pipefail
out=$PWD/.scratch/out
mkdir -p "$out"
uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps nvidia-cuda-nvcc==13.4.92 nvidia-cuda-runtime==13.4.92
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export DEW_REQUIRE_PTXAS=1
base=7c041ef780129f1afe67306d4983a876bba4e27e
head=1ab146c615321c9f8a06e705d7605d85b316d549
git fetch -q --depth=1 origin "$base" "$head"
for sha in "$base" "$head"; do
    git worktree add -q --detach "$RUNNER_TEMP/$sha" "$sha"
    cd "$RUNNER_TEMP/$sha"
    export EVIDENCE="$out/$sha"
    mkdir -p "$EVIDENCE"
    cat >> rust/crates/rime-ptx/src/codegen/opt/tests.rs <<'RS'

#[test]
fn mixed_emission() {
    use crate::codegen::ir::MmaDType;
    use crate::codegen::legalize::{IsaRequest, legalize_nvidia_request};
    for (case, lines) in [
        ("wide", "cvt.u16.u32 %r2, 65537; st.global.u32 [%d1], %r2;"),
        ("class", "or.b32 %f0, %r0, 0; st.global.f32 [%d1], %f0;"),
        ("select", "setp.lt.u32 %p0, %r1, %r0; selp.u32 %r2, 65538, 131075, %p0; cvt.u16.u32 %r3, %r2; st.global.u32 [%d1], %r3;")
    ] {
        for sm in TARGETS {
            let raw = kernel(lines);
            let optimized = optimize_kernel(raw.clone(), NvidiaTargetFacts::for_sm(sm).unwrap(), &[]).unwrap();
            for (step, k) in [("raw", raw), ("optimized", optimized)] {
                let plan = legalize_nvidia_request(IsaRequest {
                    target_sm: sm, mma_dtype: MmaDType::Bf16, tile_m: 1, tile_n: 1, tile_k: 1,
                    stages: 1, smem_bytes: 0, tmem_columns: 0, threads_per_block: 64,
                    cluster_ctas: 1, allow_nonportable_cluster: false, uses_tma: false, uses_mma: false,
                    uses_cta_group_2: false, uses_clc: false, uses_pdl: false,
                }).unwrap();
                let module = crate::codegen::ir::PtxModule { ptx_version: plan.ptx_version, target_sm: sm, kernels: vec![k], mma_throughput: false };
                let root = std::path::PathBuf::from(std::env::var_os("EVIDENCE").unwrap());
                let filename = format!("{}_{}_{}.ptx",sm.ptx_arch_name().unwrap(),case,step);
                std::fs::write(root.join(filename),module.emit_text().unwrap()).unwrap();
            }
        }
    }
}
RS
    sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked -p rime-ptx --lib -- codegen::opt::tests::mixed_emission --exact > "$out/build-$sha.txt" 2>&1 || { tail -45 "$out/build-$sha.txt"; exit 1; }
    cd "$EVIDENCE"
    for ptx in *.ptx; do
        arch=${ptx%_*_*}; status=0
        "$DEW_PTXAS" -arch="$arch" "$ptx" -o "$RUNNER_TEMP/out.cubin" > "$ptx.log" 2>&1 || status=$?
        printf '%s %s %s\n' "$sha" "$ptx" "$status" >> "$out/status.txt"
    done
done
cd "$out"
cat status.txt
awk -v base="$base" '$1==base && /_optimized.ptx/{red+=($3!=0);next}{green+=($3==0)}END{print red,green;exit !(red==21&&green==63)}' status.txt
