#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
export CARGO_HOME="$HOME/.cache/dew/rust/cargo"
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"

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

BUNDLE="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-5ef18eff0357/nvgpu-lean-bundle.tar.gz"
SHA256="b17db43c369e298ac64f2682d127c9680baa6d10acea245ff14531e4893364a5"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/bundle.tar.gz" "$BUNDLE"
echo "$SHA256  $RUNNER_TEMP/bundle.tar.gz" | sha256sum -c -
tar xzf "$RUNNER_TEMP/bundle.tar.gz" -C "$RUNNER_TEMP"

python3 - << 'PY_EOF'
from pathlib import Path
stream_rs = Path("rust/crates/rime-runtime/src/stream.rs")
stxt = stream_rs.read_text()
timed = """
    pub fn timed_run(&mut self, launch: Launch) -> Result<f32, RuntimeError> {
        self.raw.context().bind_to_thread()?;
        let (mut start, mut stop) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: context is current and events are locally owned.
        unsafe {
            sys::cuEventCreate(&mut start, 0).result()?;
            sys::cuEventCreate(&mut stop, 0).result()?;
            sys::cuEventRecord(start, self.raw.cu_stream()).result()?;
        }
        let res = self.run(launch);
        let mut ms = 0.0f32;
        // SAFETY: events are valid on this context and stream.
        let timing = unsafe {
            sys::cuEventRecord(stop, self.raw.cu_stream())
                .result()
                .and_then(|()| sys::cuEventSynchronize(stop).result())
                .and_then(|()| sys::cuEventElapsedTime_v2(&mut ms, start, stop).result())
        };
        // SAFETY: destroy locally owned events.
        unsafe {
            let _ = sys::cuEventDestroy_v2(start);
            let _ = sys::cuEventDestroy_v2(stop);
        }
        res?;
        timing?;
        Ok(ms)
    }
"""
assert "pub fn mark(&mut self)" in stxt
stream_rs.write_text(stxt.replace("    pub fn mark(&mut self)", timed + "\n    pub fn mark(&mut self)", 1))

prod_rs = Path("rust/crates/rime-runtime/tests/numerics/products.rs")
ptxt = prod_rs.read_text()
test_code = r'''
#[test]
#[ignore]
fn wave3_wide_n_and_swab_cycles() {
    use rime_ptx::codegen::gemm::{
        GemmEpilogueScales, GemmOutputDType, GemmPlanRequest, Stage4GemmSpec,
        emit_stage4_gemm_ptx_with_facts, plan_stage4_gemm_with_facts,
    };
    use rime_ptx::codegen::legalize::NvidiaTargetFacts;
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let ptx_dir = std::env::var("W3_PTX_DIR").unwrap();

    for (tag, m, n, k, b_kn) in [
        ("canon_8256x12288x4096_nk", 8256u32, 12288u32, 4096u32, false),
        ("canon_8192x8192x8192_kn", 8192, 8192, 8192, true),
        ("canon_4096x4096x4096_kn", 4096, 4096, 4096, true),
        ("canon_64x12288x4096_kn", 64, 12288, 4096, true),
        ("canon_32x12288x4096_kn", 32, 12288, 4096, true),
        ("canon_64x4096x4096_kn", 64, 4096, 4096, true),
    ] {
        let spec = Stage4GemmSpec {
            target_sm,
            req: GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                persistent: true,
                ..dense(MmaDType::Bf16, [m as u64, n as u64, k as u64])
            },
            b_kn,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let lp = plan_stage4_gemm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
        eprintln!(
            "PLAN {tag:<26} tile={}x{}x{} st={} cl={} cg2={} smem={} swab={} wide_n={}",
            lp.tile_m, lp.tile_n, lp.tile_k, lp.stages, lp.cluster_ctas, lp.uses_cta_group_2,
            lp.smem_bytes,
            rime_ptx::codegen::gemm::plan::is_blackwell_dense_swapped_ab(spec.req, lp),
            rime_ptx::codegen::gemm::plan::is_blackwell_wide_n_2subtile(spec.req, lp),
        );
    }

    let cases: &[(&str, u32, u32, u32, bool, u32, u32, u32)] = &[
        ("w384_nk_base256", 512, 1536, 512, false, 256, 256, 64),
        ("w384_nk_wide384", 512, 1536, 512, false, 256, 384, 64),
        ("w384_kn_base256", 512, 1536, 512, true, 256, 256, 64),
        ("w384_kn_wide384", 512, 1536, 512, true, 256, 384, 64),
        ("w512_nk_base256", 512, 1024, 512, false, 256, 256, 64),
        ("w512_nk_wide512", 512, 1024, 512, false, 256, 512, 64),
        ("w512_kn_base256", 512, 1024, 512, true, 256, 256, 64),
        ("w512_kn_wide512", 512, 1024, 512, true, 256, 512, 64),
        ("swab64_kn_ord",   64, 2048, 512, true, 64, 256, 64),
        ("swab64_kn_cl4",   64, 2048, 512, true, 64, 256, 0),
        ("swab32_kn_auto",  32, 2048, 512, true, 0, 0, 0),
        ("sib_512x512_kn",  512, 512, 512, true, 0, 0, 0),
    ];
    for &(tag, m, n, k, b_kn, tm, tn, tk) in cases {
        let req = GemmPlanRequest {
            output_dtype: GemmOutputDType::Bf16,
            persistent: true,
            requested_tile_m: tm,
            requested_tile_n: tn,
            requested_tile_k: tk,
            ..dense(MmaDType::Bf16, [m as u64, n as u64, k as u64])
        };
        let spec = Stage4GemmSpec {
            target_sm,
            req,
            b_kn,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let lp = plan_stage4_gemm_with_facts(spec, facts).unwrap().launch_plan.unwrap();
        let emitted = emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();
        std::fs::write(format!("{ptx_dir}/{tag}.ptx"), &emitted.ptx_text).unwrap();
        let kernel = load(&gpu, &emitted);
        let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[m as u64, k as u64]).unwrap();
        let b_dims = if b_kn { [k as u64, n as u64] } else { [n as u64, k as u64] };
        let b = gpu.zeros(&mut stream, BufferDType::Bf16, &b_dims).unwrap();
        let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[m as u64, n as u64]).unwrap();
        let ms = stream.timed_run(kernel.launch(&[&a, &b], &[&out], &[]).unwrap()).unwrap();
        let tflops = (2.0 * (m as f64) * (n as f64) * (k as f64)) / ((ms as f64) * 1e9);
        eprintln!(
            "TIMED {tag:<18} tile={}x{}x{} st={} cl={} cg2={} smem={:<6} us={:>8.2} tflops={:>6.2}",
            lp.tile_m, lp.tile_n, lp.tile_k, lp.stages, lp.cluster_ctas, lp.uses_cta_group_2,
            lp.smem_bytes, ms * 1000.0, tflops
        );
    }
}
'''
prod_rs.write_text(ptxt + test_code)
PY_EOF

cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test numerics --no-run 2> "$RUNNER_TEMP/build.err" || { cat "$RUNNER_TEMP/build.err"; exit 1; }
BIN=$(grep -oE 'Executable .*\(([^)]+)\)' "$RUNNER_TEMP/build.err" | sed -E 's/.*\(([^)]+)\)/\1/' | tail -n1)
. "$RUNNER_TEMP/nvgpu-lean/env.sh"

for gpu in b300 b200; do
  arch="sm_103a"
  [ "$gpu" = "b200" ] && arch="sm_100a"
  echo "================ GPU=$gpu ($arch) ================"
  mkdir -p "$RUNNER_TEMP/ptx_$gpu"
  NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_TIMED=1 NVGPU_LEAN_UNCHECKED=1 NVGPU_LEAN_VERBOSE=1 \
    W3_PTX_DIR="$RUNNER_TEMP/ptx_$gpu" \
    "$BIN" --ignored --nocapture --exact products::wave3_wide_n_and_swab_cycles
  for f in "$RUNNER_TEMP/ptx_$gpu"/*.ptx; do
    base=$(basename "$f" .ptx)
    info=$("$DEW_PTXAS" -v -arch="$arch" "$f" -o "$RUNNER_TEMP/$base.cubin" 2>&1 | grep -E 'Used |spill|stack frame' | tr '\n' ' ')
    echo "PTXAS $gpu $base: $info"
  done
done
