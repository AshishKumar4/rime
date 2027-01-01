#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
export CARGO_HOME="$HOME/.cache/dew/rust/cargo"
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"
mkdir -p .scratch/out

uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-cuda-nvdisasm==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export NVDISASM="$site/nvidia/cu13/bin/nvdisasm"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

SHA=$(git rev-parse --short=9 HEAD~1)
FULL_SHA=$(git rev-parse HEAD~1)
IS_PARENT=0
case "$FULL_SHA" in d8b25bc18*) IS_PARENT=1 ;; esac
echo "=== SCOREBOARD MATRIX ($SHA, is_parent=$IS_PARENT) ===" | tee .scratch/out/summary.txt

if [ "$IS_PARENT" = "0" ]; then
  cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib codegen::protocol::tests::restricted_async_generic_proxy_fence_enforces_direction_warp_sync_and_tmem_epochs -- --exact
  cargo test --manifest-path rust/Cargo.toml -p rime-ptx --lib codegen::attention::tests::
  cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib schema::tests::
  cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib stage4_attention::tests::
  cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib stage4_families::tests::
  if cargo clippy --version >/dev/null 2>&1; then
    cargo clippy --manifest-path rust/Cargo.toml -p rime-ptx -p rime-xla --tests -- -D warnings
  fi
fi

BUNDLE="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-a3c3bfd40c50/nvgpu-lean-bundle.tar.gz"
SHA256="1b99e65a4a54070438772c6418600dba3643ccc4b4fe01fefce4dcd12515303b"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/bundle.tar.gz" "$BUNDLE"
echo "$SHA256  $RUNNER_TEMP/bundle.tar.gz" | sha256sum -c -
tar xzf "$RUNNER_TEMP/bundle.tar.gz" -C "$RUNNER_TEMP"
. "$RUNNER_TEMP/nvgpu-lean/env.sh"

cat > "$RUNNER_TEMP/patch_bench.py" << 'PY_EOF'
from pathlib import Path

rt_toml = Path("rust/crates/rime-runtime/Cargo.toml")
rt_txt = rt_toml.read_text()
if "rime-xla" not in rt_txt:
    rt_toml.write_text(rt_txt + '\n[dev-dependencies]\nrime-xla = { path = "../rime-xla", default-features = false }\n')

stream_rs = Path("rust/crates/rime-runtime/src/stream.rs")
stxt = stream_rs.read_text()
if "pub fn timed_run" not in stxt:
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
    stream_rs.write_text(stxt.replace("    pub fn mark(&mut self)", timed + "\n    pub fn mark(&mut self)", 1))

prod_rs = Path("rust/crates/rime-runtime/tests/numerics/products.rs")
ptxt = prod_rs.read_text()
if "fn w2_attn_scoreboard_probe" not in ptxt:
    bench_code = r'''
#[test]
#[ignore]
fn w2_attn_scoreboard_probe() {
    use rime_ptx::codegen::tma::KernelParamBinding;
    use rime_runtime::Scalar;
    use rime_xla::compile::compile_kernel_with_abi;
    use rime_xla::plan::{PlanOutcome, plan_region};
    use rime_xla::schema::COMPOSITE_ATTENTION;
    use rime_xla::wire::{ArchSuffix, AttrValue, CompileKernelRequest, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc};

    let (gpu, mut stream, target_sm) = device();
    let label = std::env::var("QSA_LABEL").unwrap_or_else(|_| "HEAD".into());
    let case = std::env::var("QSA_CASE").expect("QSA_CASE required");
    let out_dir = std::env::var("QSA_PTX_DIR").unwrap_or_else(|_| ".".into());
    let (gpu_tag, dev) = match target_sm {
        TargetSm::Sm103a => ("b300", DeviceTarget { sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated, sm_count: 148, clock_mhz: 2032, smem_per_block_optin: 232_448, l2_bytes: 132_644_864, driver_ptx_major: 8, driver_ptx_minor: 8 }),
        TargetSm::Sm100a => ("b200", DeviceTarget { sm_major: 10, sm_minor: 0, arch_suffix: ArchSuffix::Accelerated, sm_count: 148, clock_mhz: 1965, smem_per_block_optin: 232_448, l2_bytes: 132_644_864, driver_ptx_major: 8, driver_ptx_minor: 8 }),
        TargetSm::Sm90a => ("h100", DeviceTarget { sm_major: 9, sm_minor: 0, arch_suffix: ArchSuffix::Accelerated, sm_count: 132, clock_mhz: 1980, smem_per_block_optin: 232_448, l2_bytes: 52_428_800, driver_ptx_major: 8, driver_ptx_minor: 8 }),
        other => panic!("unexpected target {other:?}"),
    };
    let mk_tensor = |dtype: Dtype, dims: &[u64], laid: bool| TensorDesc {
        dtype, dims: dims.to_vec(),
        minor_to_major: if laid { (0..dims.len() as u32).rev().collect() } else { Vec::new() },
    };
    let laid = |t: &TensorDesc| mk_tensor(t.dtype, &t.dims, true);
    let to_scalar = |b: &KernelParamBinding| -> Scalar {
        match *b {
            KernelParamBinding::ScalarU32(v) => Scalar::U32(v),
            KernelParamBinding::ScalarU64(v) => Scalar::U64(v),
            KernelParamBinding::ScalarF32Bits(v) => Scalar::F32(f32::from_bits(v)),
            other => panic!("unexpected scalar binding {other:?}"),
        }
    };
    let to_bd = |dt: Dtype| match dt {
        Dtype::Bf16 => BufferDType::Bf16,
        Dtype::F32 => BufferDType::F32,
        Dtype::S32 => BufferDType::S32,
        other => panic!("unexpected dtype {other:?}"),
    };

    let mut run_case = |tag: &str, attrs: Vec<(String, AttrValue)>, ops_p: Vec<TensorDesc>, res_p: Vec<TensorDesc>, ops_r: Vec<TensorDesc>, res_r: Vec<TensorDesc>, span_end_idx: Option<usize>, bits_idx: Option<(usize, u64, u64)>| {
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(), composite_version: 1, target: dev,
            operands: ops_p, results: res_p, attrs, has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(acc) = plan_region(&req).unwrap() else { panic!("{gpu_tag}/{tag} declined"); };
        let compiled = compile_kernel_with_abi(&CompileKernelRequest {
            backend_config: acc.backend_config.clone(), target: dev,
            operands: ops_r.iter().map(laid).collect(), results: res_r.iter().map(laid).collect(),
            output_aliases: acc.output_aliases.clone(), ptxas_path: None, scratch_dir: None,
        }).unwrap();
        let mut op_t: Vec<Tensor> = Vec::new();
        for (i, t) in ops_r.iter().enumerate() {
            if span_end_idx == Some(i) {
                let sr = t.dims[1];
                let br = t.dims[0];
                let vals = vec![sr as i32; (br * sr) as usize];
                op_t.push(gpu.from_host(&mut stream, BufferDType::S32, &t.dims, &vals).unwrap());
            } else if bits_idx.is_some_and(|(bi, _, _)| bi == i) {
                let (_, active_words, sr) = bits_idx.unwrap();
                let br = t.dims[0];
                let wr = t.dims[1];
                let mut vals = vec![0i32; (br * wr * sr) as usize];
                for w in 0..(active_words.min(wr) as usize) {
                    for q in 0..(sr as usize) { vals[w * (sr as usize) + q] = -1i32; }
                }
                op_t.push(gpu.from_host(&mut stream, BufferDType::S32, &t.dims, &vals).unwrap());
            } else {
                op_t.push(gpu.zeros(&mut stream, to_bd(t.dtype), &t.dims).unwrap());
            }
        }
        let res_t: Vec<Option<Tensor>> = res_r.iter().enumerate().map(|(ri, t)| {
            if acc.output_aliases.iter().any(|a| a.result_index as usize == ri) { None }
            else { Some(gpu.zeros(&mut stream, to_bd(t.dtype), &t.dims).unwrap()) }
        }).collect();
        for (li, (l, ek)) in compiled.response.launches.iter().zip(&compiled.emitted).enumerate() {
            std::fs::write(format!("{out_dir}/{label}_{gpu_tag}_{tag}_L{li}.ptx"), &ek.kernel.ptx_text).unwrap();
            let kernel = load(&gpu, &ek.kernel);
            let arg_refs: Vec<&Tensor> = ek.operands.iter().map(|&oi| &op_t[oi as usize]).collect();
            let ret_refs: Vec<&Tensor> = ek.results.iter().map(|&ri| {
                if let Some(a) = acc.output_aliases.iter().find(|a| a.result_index == ri) { &op_t[a.operand_index as usize] }
                else { res_t[ri as usize].as_ref().unwrap() }
            }).collect();
            let scalars: Vec<Scalar> = ek.scalars.iter().map(to_scalar).collect();
            let ms = stream.timed_run(kernel.launch(&arg_refs, &ret_refs, &scalars).unwrap()).unwrap();
            eprintln!("SCOREBOARD[{label}][{gpu_tag}][{tag}] L{li} sym={} grid={:?} blk={:?} cl={:?} smem={} us={:>8.2}",
                ek.kernel.symbol, l.grid_dims, l.block_dims, l.cluster_dims, l.shared_memory_bytes, ms * 1000.0);
        }
    };

    if case.starts_with("qsa_") {
        let (bp, sp, hq, hkv, d) = (2u64, 32_768u64, 16u64, 2u64, 256u64);
        let wp = sp.div_ceil(32);
        let (br, sr) = (1u64, 512u64);
        let wr = sr.div_ceil(32);
        let scale = 1.0f64 / (d as f64).sqrt();
        let is_fwd = case.ends_with("_fwd");
        let active_words = if case.contains("_sp25_") { 4u64 } else { wr };
        let mut attrs = vec![
            ("direction".into(), AttrValue::Str(if is_fwd { "forward" } else { "backward" }.into())),
            ("layout".into(), AttrValue::Str("bshd".into())),
            ("mask".into(), AttrValue::Str("causal".into())),
            ("scale".into(), AttrValue::F64(scale)),
            ("spans".into(), AttrValue::Bool(true)),
            ("runs".into(), AttrValue::I64(1)),
            ("ids".into(), AttrValue::Bool(false)),
            ("bits".into(), AttrValue::Bool(true)),
            ("rope".into(), AttrValue::Str("half".into())),
            ("rotary_dim".into(), AttrValue::I64(64)),
        ];
        if is_fwd {
            attrs.extend([
                ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ("gate".into(), AttrValue::Str("sigmoid".into())),
                ("query_norm".into(), AttrValue::Bool(true)),
                ("query_norm_eps".into(), AttrValue::F64(1e-6)),
            ]);
            let mk_ops = |b: u64, s: u64, w: u64| vec![
                mk_tensor(Dtype::Bf16, &[b, s, hq, d], false),
                mk_tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                mk_tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                mk_tensor(Dtype::Bf16, &[b, s, hq, d], false),
                mk_tensor(Dtype::S32, &[b, s], false),
                mk_tensor(Dtype::S32, &[b, s], false),
                mk_tensor(Dtype::S32, &[b, w, s], false),
                mk_tensor(Dtype::F32, &[d], false),
                mk_tensor(Dtype::F32, &[b, s, 32], false),
                mk_tensor(Dtype::F32, &[b, s, 32], false),
            ];
            let mk_res = |b: u64, s: u64| vec![
                mk_tensor(Dtype::Bf16, &[b, s, hq, d], false),
                mk_tensor(Dtype::F32, &[b, hq, s], false),
                mk_tensor(Dtype::F32, &[b, hq, s], false),
            ];
            run_case(&case, attrs, mk_ops(bp, sp, wp), mk_res(bp, sp), mk_ops(br, sr, wr), mk_res(br, sr), Some(5), Some((6, active_words, sr)));
        } else {
            attrs.extend([
                ("query_rope".into(), AttrValue::Bool(true)),
                ("key_rope".into(), AttrValue::Bool(true)),
            ]);
            let mk_ops = |b: u64, s: u64, w: u64| vec![
                mk_tensor(Dtype::Bf16, &[b, s, hq, d], false),
                mk_tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                mk_tensor(Dtype::Bf16, &[b, s, hkv, d], false),
                mk_tensor(Dtype::Bf16, &[b, s, hq, d], false),
                mk_tensor(Dtype::F32, &[b, hq, s], false),
                mk_tensor(Dtype::F32, &[b, hq, s], false),
                mk_tensor(Dtype::F32, &[b, hq, s], false),
                mk_tensor(Dtype::S32, &[b, s], false),
                mk_tensor(Dtype::S32, &[b, s], false),
                mk_tensor(Dtype::S32, &[b, w, s], false),
                mk_tensor(Dtype::F32, &[b, s, 32], false),
                mk_tensor(Dtype::F32, &[b, s, 32], false),
                mk_tensor(Dtype::F32, &[b, s, 32], false),
                mk_tensor(Dtype::F32, &[b, s, 32], false),
            ];
            let mk_res = |b: u64, s: u64| vec![
                mk_tensor(Dtype::F32, &[b, s, hq, d], false),
                mk_tensor(Dtype::F32, &[b, s, hkv, d], false),
                mk_tensor(Dtype::F32, &[b, s, hkv, d], false),
            ];
            run_case(&case, attrs, mk_ops(bp, sp, wp), mk_res(bp, sp), mk_ops(br, sr, wr), mk_res(br, sr), Some(8), Some((9, active_words, sr)));
        }
    } else if case == "rope_d128_backward" {
        let (b_plan, s_plan, b_run, s_run, heads, hd) = (2u64, 8192u64, 2u64, 384u64, 16u64, 128u64);
        let sc = 1.0f64 / (hd as f64).sqrt();
        let attrs = vec![
            ("direction".into(), AttrValue::Str("backward".into())),
            ("layout".into(), AttrValue::Str("bshd".into())),
            ("mask".into(), AttrValue::Str("causal".into())),
            ("scale".into(), AttrValue::F64(sc)),
            ("rope".into(), AttrValue::Str("half".into())),
            ("rotary_dim".into(), AttrValue::I64(64)),
            ("query_rope".into(), AttrValue::Bool(true)),
            ("key_rope".into(), AttrValue::Bool(true)),
        ];
        let mk_ops = |b: u64, s: u64| vec![
            mk_tensor(Dtype::Bf16, &[b, s, heads, hd], false),
            mk_tensor(Dtype::Bf16, &[b, s, heads, hd], false),
            mk_tensor(Dtype::Bf16, &[b, s, heads, hd], false),
            mk_tensor(Dtype::Bf16, &[b, s, heads, hd], false),
            mk_tensor(Dtype::F32, &[b, heads, s], false),
            mk_tensor(Dtype::F32, &[b, heads, s], false),
            mk_tensor(Dtype::F32, &[b, heads, s], false),
            mk_tensor(Dtype::F32, &[b, s, 32], false),
            mk_tensor(Dtype::F32, &[b, s, 32], false),
            mk_tensor(Dtype::F32, &[b, s, 32], false),
            mk_tensor(Dtype::F32, &[b, s, 32], false),
        ];
        let mk_res = |b: u64, s: u64| vec![
            mk_tensor(Dtype::F32, &[b, s, heads, hd], false),
            mk_tensor(Dtype::F32, &[b, s, heads, hd], false),
            mk_tensor(Dtype::F32, &[b, s, heads, hd], false),
        ];
        run_case(&case, attrs, mk_ops(b_plan, s_plan), mk_res(b_plan, s_plan), mk_ops(b_run, s_run), mk_res(b_run, s_run), None, None);
    } else {
        // dense_d{64,128,256}_{forward,backward}
        let parts: Vec<&str> = case.split('_').collect();
        let hd: u64 = parts[1].strip_prefix('d').unwrap().parse().unwrap();
        let dir = parts[2];
        let (s_plan, s_run, b_run, heads) = (8192u64, 384u64, 2u64, 16u64);
        let sc = 1.0f64 / (hd as f64).sqrt();
        let attrs = vec![
            ("direction".into(), AttrValue::Str(dir.into())),
            ("mask".into(), AttrValue::Str("causal".into())),
            ("scale".into(), AttrValue::F64(sc)),
        ];
        if dir == "forward" {
            let mk_o = |bh: u64, s: u64| vec![
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
            ];
            let mk_r = |bh: u64, s: u64| vec![
                mk_tensor(Dtype::F32, &[bh, s, hd], false),
                mk_tensor(Dtype::F32, &[bh, s], false),
                mk_tensor(Dtype::F32, &[bh, s], false),
            ];
            run_case(&case, attrs, mk_o(2 * heads, s_plan), mk_r(2 * heads, s_plan), mk_o(b_run * heads, s_run), mk_r(b_run * heads, s_run), None, None);
        } else {
            let mk_o = |bh: u64, s: u64| vec![
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
                mk_tensor(Dtype::Bf16, &[bh, s, hd], false),
                mk_tensor(Dtype::F32, &[bh, s], false),
                mk_tensor(Dtype::F32, &[bh, s], false),
                mk_tensor(Dtype::F32, &[bh, s], false),
                mk_tensor(Dtype::F32, &[bh, s, hd], false),
            ];
            let mk_r = |bh: u64, s: u64| vec![
                mk_tensor(Dtype::F32, &[bh, s, hd], false),
                mk_tensor(Dtype::F32, &[bh, s, hd], false),
                mk_tensor(Dtype::F32, &[bh, s, hd], false),
            ];
            run_case(&case, attrs, mk_o(2 * heads, s_plan), mk_r(2 * heads, s_plan), mk_o(b_run * heads, s_run), mk_r(b_run * heads, s_run), None, None);
        }
    }
}
'''
    prod_rs.write_text(ptxt + "\n" + bench_code)
PY_EOF

python3 "$RUNNER_TEMP/patch_bench.py"
BIN=$(cargo test --manifest-path rust/Cargo.toml --release --no-run --message-format=json -p rime-runtime --test numerics \
  | python3 -c "import sys,json; [print(d['executable']) for l in sys.stdin if l.startswith('{') for d in [json.loads(l)] if d.get('executable')]" \
  | tail -n 1)

PIDS=()
run_bg() {
  local gpu="$1" case="$2"
  NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_TIMED=1 NVGPU_LEAN_UNCHECKED=1 NVGPU_LEAN_REPORT=1 NVGPU_LEAN_WORKERS=4 \
    QSA_LABEL="$SHA" QSA_CASE="$case" QSA_PTX_DIR="$RUNNER_TEMP" \
    "$BIN" products::w2_attn_scoreboard_probe --exact --ignored --nocapture \
    > ".scratch/out/${gpu}_${case}.log" 2>&1 &
  PIDS+=("$!")
}

for c in qsa_sp25_fwd qsa_full_fwd qsa_sp25_bwd qsa_full_bwd \
         dense_d64_forward dense_d64_backward dense_d128_forward dense_d128_backward dense_d256_forward dense_d256_backward; do
  run_bg b300 "$c"
done
for c in dense_d64_forward dense_d64_backward dense_d128_forward dense_d128_backward dense_d256_forward dense_d256_backward; do
  run_bg b200 "$c"
done
for c in dense_d64_forward dense_d64_backward dense_d128_forward dense_d128_backward dense_d256_forward dense_d256_backward rope_d128_backward; do
  run_bg h100 "$c"
done

if [ "$IS_PARENT" = "0" ]; then
  (
    NVGPU_LEAN_GPU=b300 NVGPU_LEAN_WORKERS=4 "$BIN" attention::blackwell_packed_sparse_gqa_and_pair_d256_3k2v_match_fp64 --exact --nocapture
    NVGPU_LEAN_GPU=b300 NVGPU_LEAN_WORKERS=4 "$BIN" attention::blackwell_split_kv_d256_and_fwd_sparse_meta_match_fp64 --exact --nocapture
  ) > .scratch/out/num_b300.log 2>&1 &
  PIDS+=("$!")
  NVGPU_LEAN_GPU=b300 NVGPU_LEAN_WORKERS=4 "$BIN" attention::attention_takes_its_edges --exact --nocapture > .scratch/out/num_b300_edges.log 2>&1 &
  PIDS+=("$!")
  NVGPU_LEAN_GPU=h100 NVGPU_LEAN_WORKERS=4 "$BIN" attention::attention_takes_its_edges --exact --nocapture > .scratch/out/num_h100_edges.log 2>&1 &
  PIDS+=("$!")
fi

FAIL=0
for p in "${PIDS[@]}"; do
  if ! wait "$p"; then FAIL=1; fi
done

for ptx in "$RUNNER_TEMP/${SHA}"_*.ptx; do
  base=$(basename "$ptx" .ptx)
  arch="sm_103a"
  case "$base" in
    *_b200_*) arch="sm_100a" ;;
    *_h100_*) arch="sm_90a" ;;
  esac
  "$DEW_PTXAS" -v -arch="$arch" "$ptx" -o "$RUNNER_TEMP/${base}.cubin" 2>&1 | tee -a .scratch/out/ptxas.log >/dev/null
  sha256sum "$ptx" >> .scratch/out/ptx_sha256.txt
done

{
  echo "=== SCOREBOARD CYCLES ($SHA) ==="
  for f in .scratch/out/{b300,b200,h100}_*.log; do
    echo "--- $(basename "$f" .log) ---"
    grep -E 'SCOREBOARD\[|cycles|binding|stalls|shared|FAILED|panicked' "$f" || true
  done
  echo "=== PTXAS SPILLS ($SHA) ==="
  grep -E 'Compiling|stack frame|Used ' .scratch/out/ptxas.log || true
  echo "=== PTX SHA256 ($SHA) ==="
  sort .scratch/out/ptx_sha256.txt || true
  if [ "$IS_PARENT" = "0" ]; then
    echo "=== FP64 NUMERICS ($SHA) ==="
    for nf in .scratch/out/num_*.log; do
      echo "--- $(basename "$nf") ---"
      tail -n 6 "$nf" || true
    done
  fi
} | tee -a .scratch/out/summary.txt

exit "$FAIL"
