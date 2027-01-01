#!/usr/bin/env bash
set -euo pipefail

mkdir -p .scratch/out

CUDA_ENV="$RUNNER_TEMP/cuda"
if [ ! -x "$CUDA_ENV/bin/python" ]; then
  uv venv -p 3.12 "$CUDA_ENV"
  uv pip install --python "$CUDA_ENV/bin/python" --no-deps \
    nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
    nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
fi
site=$("$CUDA_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

BUNDLE="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-5ef18eff0357/nvgpu-lean-bundle.tar.gz"
SHA256="b17db43c369e298ac64f2682d127c9680baa6d10acea245ff14531e4893364a5"
if [ ! -f "$RUNNER_TEMP/nvgpu-lean/env.sh" ]; then
  curl -fsSL --retry 3 -o "$RUNNER_TEMP/bundle.tar.gz" "$BUNDLE"
  echo "$SHA256  $RUNNER_TEMP/bundle.tar.gz" | sha256sum -c -
  tar xzf "$RUNNER_TEMP/bundle.tar.gz" -C "$RUNNER_TEMP"
fi

# NOTE: ZERO edits to any product crate (rime-ptx, rime-xla, rime-fusion, rime-facts, rime-schedule)!
python3 - << 'PY_EOF'
from pathlib import Path

rt_toml = Path("rust/crates/rime-runtime/Cargo.toml")
rt_txt = rt_toml.read_text()
if "rime-xla" not in rt_txt:
    rt_toml.write_text(rt_txt + '\n[dev-dependencies]\nrime-xla = { path = "../rime-xla", default-features = false }\n')

stream_rs = Path("rust/crates/rime-runtime/src/stream.rs")
stxt = stream_rs.read_text()
if "pub fn timed_run(" not in stxt:
    timed = """
    pub fn timed_run(&mut self, launch: Launch) -> Result<f32, RuntimeError> {
        self.raw.context().bind_to_thread()?;
        let (mut start, mut stop) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            sys::cuEventCreate(&mut start, 0).result()?;
            sys::cuEventCreate(&mut stop, 0).result()?;
            sys::cuEventRecord(start, self.raw.cu_stream()).result()?;
        }
        let res = self.run(launch);
        let mut ms = 0.0f32;
        let timing = unsafe {
            sys::cuEventRecord(stop, self.raw.cu_stream())
                .result()
                .and_then(|()| sys::cuEventSynchronize(stop).result())
                .and_then(|()| sys::cuEventElapsedTime_v2(&mut ms, start, stop).result())
        };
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

kern_rs = Path("rust/crates/rime-runtime/src/kernel.rs")
ktxt = kern_rs.read_text()
if "pub fn launch_with_scratch(" not in ktxt:
    lws = """
    pub fn launch_with_scratch(
        &self,
        args: &[&Tensor],
        rets: &[&Tensor],
        scratch: &[(&Tensor, u64)],
        scalars: &[Scalar],
    ) -> Result<Launch, RuntimeError> {
        let context = self.context();
        if args.iter().chain(rets).chain(scratch.iter().map(|(t, _)| t)).any(|t| t.storage().context() != context) {
            return Err(INVALID_CONTEXT.into());
        }
        let buffers = |tensors: &[&Tensor]| -> Vec<Buffer> {
            tensors.iter().map(|t| Buffer { contract: t.contract(), address: t.storage().cu_deviceptr() }).collect()
        };
        let contracts = |tensors: &[&Tensor]| -> Vec<BufferContract> {
            tensors.iter().map(|t| t.contract()).collect()
        };
        let s_ptrs: Vec<u64> = scratch.iter().map(|(t, off)| t.storage().cu_deviceptr() + *off).collect();
        let certified = self.certify(&contracts(args), &contracts(rets), scalars)?;
        let work = self.bind(&certified, &buffers(args), &buffers(rets), &s_ptrs)?;
        let held = |tensors: &[&Tensor], written: bool| -> Vec<(RawDeviceBuffer, bool)> {
            tensors.iter().map(|t| (t.storage().clone(), written)).collect()
        };
        let mut all_bufs = [held(args, false), held(rets, true)].concat();
        for (t, _) in scratch {
            all_bufs.push((t.storage().clone(), true));
        }
        let zeroed = self.zeroed().map(|index| rets[index].storage().clone());
        Ok(Launch { context: context.clone(), buffers: all_bufs, zeroed: zeroed.collect(), work })
    }
"""
    assert "pub fn launch(" in ktxt
    kern_rs.write_text(ktxt.replace("    pub fn launch(", lws + "\n    pub fn launch(", 1))

prod_rs = Path("rust/crates/rime-runtime/tests/numerics/products.rs")
ptxt = prod_rs.read_text()
has_launch_slot = "enum LaunchSlot" in Path("rust/crates/rime-xla/src/compile.rs").read_text()
slot_binding_code = r'''
            use rime_xla::compile::LaunchSlot;
            let resolve_slot = |slot: LaunchSlot| -> &Tensor {
                match slot {
                    LaunchSlot::Operand(i) => &op_t[i as usize],
                    LaunchSlot::Result(i) => {
                        if let Some(a) = acc.output_aliases.iter().find(|a| a.result_index == i) {
                            &op_t[a.operand_index as usize]
                        } else {
                            res_t[i as usize].as_ref().unwrap()
                        }
                    }
                    LaunchSlot::Scratch(i) => &scratch_t[i as usize],
                }
            };
            let arg_refs: Vec<&Tensor> = ek.operands.iter().map(|&s| resolve_slot(s)).collect();
            let ret_refs: Vec<&Tensor> = ek.results.iter().map(|&s| resolve_slot(s)).collect();
''' if has_launch_slot else r'''
            let arg_refs: Vec<&Tensor> = ek.operands.iter().map(|&oi| &op_t[oi as usize]).collect();
            let ret_refs: Vec<&Tensor> = ek
                .results
                .iter()
                .map(|&ri| {
                    if let Some(a) = acc.output_aliases.iter().find(|a| a.result_index == ri) {
                        &op_t[a.operand_index as usize]
                    } else {
                        res_t[ri as usize].as_ref().unwrap()
                    }
                })
                .collect();
'''
bench_code = r'''
#[test]
#[ignore]
fn w2_ab_matrix_case() {
    use rime_ptx::codegen::tma::KernelParamBinding;
    use rime_runtime::Scalar;
    use rime_xla::compile::compile_kernel_with_abi;
    use rime_xla::plan::{PlanOutcome, plan_region};
    use rime_xla::schema::{
        COMPOSITE_BATCHED_GEMM, COMPOSITE_CHAINED_GEMM, COMPOSITE_GROUPED_GMM,
        COMPOSITE_GROUPED_TGMM, COMPOSITE_STAGE4_GEMM, COMPOSITE_SYRK,
    };
    use rime_xla::wire::{
        ArchSuffix, AttrValue, CompileKernelRequest, DeviceTarget, Dtype,
        RegionPlanRequest, TensorDesc,
    };

    let (gpu, mut stream, target_sm) = device();
    let ptx_dir = std::env::var("W2_PTX_DIR").unwrap();
    let case_name = std::env::var("W2_CASE").unwrap();
    let rev_tag = std::env::var("W2_REV_TAG").unwrap();
    let do_time = std::env::var("W2_TIME").unwrap_or_else(|_| "1".into()) == "1";

    let dev = match target_sm {
        TargetSm::Sm103a => DeviceTarget {
            sm_major: 10, sm_minor: 3, arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148, clock_mhz: 2062, smem_per_block_optin: 232_448,
            l2_bytes: 128 * 1024 * 1024, driver_ptx_major: 8, driver_ptx_minor: 8,
        },
        TargetSm::Sm100a => DeviceTarget {
            sm_major: 10, sm_minor: 0, arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148, clock_mhz: 1965, smem_per_block_optin: 232_448,
            l2_bytes: 128 * 1024 * 1024, driver_ptx_major: 8, driver_ptx_minor: 8,
        },
        TargetSm::Sm90a => DeviceTarget {
            sm_major: 9, sm_minor: 0, arch_suffix: ArchSuffix::Accelerated,
            sm_count: 132, clock_mhz: 1980, smem_per_block_optin: 232_448,
            l2_bytes: 50 * 1024 * 1024, driver_ptx_major: 8, driver_ptx_minor: 8,
        },
        other => panic!("unexpected target {other:?}"),
    };

    let mk_t = |dtype: Dtype, dims: &[u64], laid: bool| TensorDesc {
        dtype,
        dims: dims.to_vec(),
        minor_to_major: if laid { (0..dims.len() as u32).rev().collect() } else { Vec::new() },
    };
    let to_scalar = |b: &KernelParamBinding| -> Scalar {
        match *b {
            KernelParamBinding::ScalarU32(v) => Scalar::U32(v),
            KernelParamBinding::ScalarU64(v) => Scalar::U64(v),
            KernelParamBinding::ScalarF32Bits(v) => Scalar::F32(f32::from_bits(v)),
            KernelParamBinding::ScalarF64Bits(v) => Scalar::F64(f64::from_bits(v)),
            other => panic!("unexpected scalar binding {other:?}"),
        }
    };
    let to_bd = |dt: Dtype| -> BufferDType {
        match dt {
            Dtype::Bf16 => BufferDType::Bf16,
            Dtype::F32 => BufferDType::F32,
            Dtype::S32 => BufferDType::S32,
            Dtype::F8E4M3Fn => BufferDType::F8E4M3Fn,
            Dtype::U8 => BufferDType::U8,
            other => panic!("unexpected dtype {other:?}"),
        }
    };

    let mut run_stage4 = |tag: &str,
                          composite: &str,
                          ops: Vec<TensorDesc>,
                          res: Vec<TensorDesc>,
                          attrs: Vec<(String, AttrValue)>,
                          host_s32: &[(usize, Vec<i32>)],
                          time_this: bool| {
        let req = RegionPlanRequest {
            composite_name: composite.into(),
            composite_version: 1,
            target: dev,
            operands: ops.clone(),
            results: res.clone(),
            attrs,
            has_inplace_accumulator: false,
        };
        let acc = match plan_region(&req).unwrap() {
            PlanOutcome::Accepted(a) => a,
            PlanOutcome::Declined(why) => {
                eprintln!("S4_PLAN {rev_tag} {target_sm:?} {tag:<38} DECLINED: {why}");
                return;
            }
            PlanOutcome::Reference(why) => {
                eprintln!("S4_PLAN {rev_tag} {target_sm:?} {tag:<38} REFERENCE: {why:?}");
                return;
            }
        };
        let laid = |t: &TensorDesc| mk_t(t.dtype, &t.dims, true);
        let compiled = compile_kernel_with_abi(&CompileKernelRequest {
            backend_config: acc.backend_config.clone(),
            target: dev,
            operands: ops.iter().map(laid).collect(),
            results: res.iter().map(laid).collect(),
            output_aliases: acc.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap_or_else(|e| panic!("{tag}: compile_kernel_with_abi failed: {e:?}"));

        let total_scratch: u64 = compiled.response.scratch_buffers.iter().map(|s| s.size_bytes).sum();
        for (li, (l, ek)) in compiled.response.launches.iter().zip(&compiled.emitted).enumerate() {
            let ptx_file = format!("{ptx_dir}/{tag}_L{li}.ptx");
            std::fs::write(&ptx_file, &ek.kernel.ptx_text).unwrap();
            let sha_out = std::process::Command::new("sha256sum").arg(&ptx_file).output().unwrap();
            let sha = String::from_utf8_lossy(&sha_out.stdout)
                .split_whitespace()
                .next()
                .unwrap_or("")
                .chars()
                .take(16)
                .collect::<String>();
            eprintln!(
                "S4_PLAN {rev_tag} {target_sm:?} {tag:<38} L{li}/{} sym={} sha256={sha} grid={:?} blk={:?} cl={:?} smem={} tma={} scratch={total_scratch}",
                compiled.emitted.len(),
                ek.kernel.symbol,
                l.grid_dims,
                l.block_dims,
                l.cluster_dims,
                l.shared_memory_bytes,
                l.tma_descriptors.len(),
            );
        }
        if !(do_time && time_this) {
            return;
        }

        let mut op_t: Vec<Tensor> = Vec::with_capacity(ops.len());
        for (oi, t) in ops.iter().enumerate() {
            if let Some((_, data)) = host_s32.iter().find(|&&(idx, _)| idx == oi) {
                op_t.push(gpu.from_host(&mut stream, BufferDType::S32, &t.dims, data).unwrap());
            } else {
                op_t.push(gpu.zeros(&mut stream, to_bd(t.dtype), &t.dims).unwrap());
            }
        }
        let mut res_t: Vec<Option<Tensor>> = Vec::with_capacity(res.len());
        for (ri, t) in res.iter().enumerate() {
            if acc.output_aliases.iter().any(|a| a.result_index as usize == ri) {
                res_t.push(None);
            } else {
                res_t.push(Some(gpu.zeros(&mut stream, to_bd(t.dtype), &t.dims).unwrap()));
            }
        }
        let scratch_t: Vec<Tensor> = compiled
            .response
            .scratch_buffers
            .iter()
            .map(|sb| gpu.zeros(&mut stream, BufferDType::U8, &[sb.size_bytes]).unwrap())
            .collect();

        let mut total_ms = 0.0f32;
        for (li, ek) in compiled.emitted.iter().enumerate() {
            let kernel = load(&gpu, &ek.kernel);
__SLOT_BINDINGS__
            let scratch_refs: Vec<(&Tensor, u64)> = ek
                .scratch
                .iter()
                .map(|&(si, off)| (&scratch_t[si as usize], off))
                .collect();
            let scalars: Vec<Scalar> = ek.scalars.iter().map(to_scalar).collect();
            let launch = kernel.launch_with_scratch(&arg_refs, &ret_refs, &scratch_refs, &scalars).unwrap();
            let ms = stream.timed_run(launch).unwrap();
            total_ms += ms;
            eprintln!(
                "S4_TIMED {rev_tag} {target_sm:?} {tag:<38} L{li} sym={} us={:>9.2}",
                ek.kernel.symbol,
                ms * 1000.0
            );
        }
        eprintln!("S4_TOTAL {rev_tag} {target_sm:?} {tag:<38} us={:>9.2}", total_ms * 1000.0);
    };

    let run_one = |c: &str, run_stage4: &mut dyn FnMut(&str, &str, Vec<TensorDesc>, Vec<TensorDesc>, Vec<(String, AttrValue)>, &[(usize, Vec<i32>)], bool)| {
        match c {
            "dense_bf16_4096_kn_plan" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[4096, 4096], false), mk_t(Dtype::Bf16, &[4096, 4096], false)],
                vec![mk_t(Dtype::Bf16, &[4096, 4096], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], false,
            ),
            "dense_bf16_8192_kn_plan" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[8192, 8192], false), mk_t(Dtype::Bf16, &[8192, 8192], false)],
                vec![mk_t(Dtype::Bf16, &[8192, 8192], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], false,
            ),
            "dense_bf16_4096x4096x512_kn" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[4096, 512], false), mk_t(Dtype::Bf16, &[512, 4096], false)],
                vec![mk_t(Dtype::Bf16, &[4096, 4096], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            "dense_bf16_1024x1024x512_kn" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[1024, 512], false), mk_t(Dtype::Bf16, &[512, 1024], false)],
                vec![mk_t(Dtype::Bf16, &[1024, 1024], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            "dense_bf16_1024x1024x512_nk" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[1024, 512], false), mk_t(Dtype::Bf16, &[1024, 512], false)],
                vec![mk_t(Dtype::Bf16, &[1024, 1024], false)],
                vec![("b_layout".into(), AttrValue::Str("nk".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            "dense_bf16_128x6144x1024_kn" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[128, 1024], false), mk_t(Dtype::Bf16, &[1024, 6144], false)],
                vec![mk_t(Dtype::Bf16, &[128, 6144], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            "h100_dense_4096x4096x512_kn" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[4096, 512], false), mk_t(Dtype::Bf16, &[512, 4096], false)],
                vec![mk_t(Dtype::Bf16, &[4096, 4096], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into()))],
                &[], true,
            ),
            "h100_dense_8192x4096x256_kn" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[8192, 256], false), mk_t(Dtype::Bf16, &[256, 4096], false)],
                vec![mk_t(Dtype::Bf16, &[8192, 4096], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into()))],
                &[], true,
            ),
            "h100_dense_1024x2048x512_nk" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[1024, 512], false), mk_t(Dtype::Bf16, &[2048, 512], false)],
                vec![mk_t(Dtype::Bf16, &[1024, 2048], false)],
                vec![("b_layout".into(), AttrValue::Str("nk".into())), ("output_dtype".into(), AttrValue::Str("bf16".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            "h100_dense_1024x2048x512_kn_f32" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![mk_t(Dtype::Bf16, &[1024, 512], false), mk_t(Dtype::Bf16, &[512, 2048], false)],
                vec![mk_t(Dtype::F32, &[1024, 2048], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("f32".into())), ("explicit".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            "gmm_bf16_128x2048x768_kn" => {
                let off_128: Vec<i32> = (0..=128).map(|i| i * 4).collect();
                let gath_512: Vec<i32> = (0..512).map(|i| i % 64).collect();
                run_stage4(
                    c, COMPOSITE_GROUPED_GMM,
                    vec![
                        mk_t(Dtype::Bf16, &[64, 2048], false),
                        mk_t(Dtype::Bf16, &[128, 2048, 768], false),
                        mk_t(Dtype::S32, &[129], false),
                        mk_t(Dtype::S32, &[512], false),
                    ],
                    vec![mk_t(Dtype::Bf16, &[512, 768], false)],
                    vec![
                        ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                        ("b_layout".into(), AttrValue::Str("kn".into())),
                        ("output_dtype".into(), AttrValue::Str("bf16".into())),
                    ],
                    &[(2, off_128), (3, gath_512)], true,
                );
            }
            "gmm_bf16_32x768x2048_kn_plan" => run_stage4(
                c, COMPOSITE_GROUPED_GMM,
                vec![
                    mk_t(Dtype::Bf16, &[2048, 768], false),
                    mk_t(Dtype::Bf16, &[32, 768, 2048], false),
                    mk_t(Dtype::S32, &[33], false),
                    mk_t(Dtype::S32, &[16384], false),
                ],
                vec![mk_t(Dtype::Bf16, &[16384, 2048], false)],
                vec![
                    ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                    ("b_layout".into(), AttrValue::Str("kn".into())),
                    ("output_dtype".into(), AttrValue::Str("bf16".into())),
                ],
                &[], false,
            ),
            "gmm_bf16_32x768x2048_kn_2wave" => {
                let off_32: Vec<i32> = (0..=32).map(|i| i * 64).collect();
                let gath_2k: Vec<i32> = (0..2048).map(|i| i % 512).collect();
                run_stage4(
                    c, COMPOSITE_GROUPED_GMM,
                    vec![
                        mk_t(Dtype::Bf16, &[512, 768], false),
                        mk_t(Dtype::Bf16, &[32, 768, 2048], false),
                        mk_t(Dtype::S32, &[33], false),
                        mk_t(Dtype::S32, &[2048], false),
                    ],
                    vec![mk_t(Dtype::Bf16, &[2048, 2048], false)],
                    vec![
                        ("gather_mode".into(), AttrValue::Str("gathered_rows".into())),
                        ("b_layout".into(), AttrValue::Str("kn".into())),
                        ("output_dtype".into(), AttrValue::Str("bf16".into())),
                    ],
                    &[(2, off_32), (3, gath_2k)], true,
                );
            }
            "tgmm_bf16_k260" => {
                let off: Vec<i32> = (0..=16).map(|i| i * 64).collect();
                run_stage4(
                    c, COMPOSITE_GROUPED_TGMM,
                    vec![
                        mk_t(Dtype::Bf16, &[1024, 512], false),
                        mk_t(Dtype::Bf16, &[1024, 260], false),
                        mk_t(Dtype::S32, &[17], false),
                    ],
                    vec![mk_t(Dtype::Bf16, &[16, 512, 260], false)],
                    vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
                    &[(2, off)], true,
                );
            }
            "tgmm_tf32_512" => {
                let off: Vec<i32> = (0..=8).map(|i| i * 128).collect();
                run_stage4(
                    c, COMPOSITE_GROUPED_TGMM,
                    vec![
                        mk_t(Dtype::F32, &[1024, 512], false),
                        mk_t(Dtype::F32, &[1024, 512], false),
                        mk_t(Dtype::S32, &[9], false),
                    ],
                    vec![mk_t(Dtype::F32, &[8, 512, 512], false)],
                    vec![("output_dtype".into(), AttrValue::Str("f32".into()))],
                    &[(2, off)], true,
                );
            }
            "tgmm_mxfp8_1g_4096m_512x512" => run_stage4(
                c, COMPOSITE_GROUPED_TGMM,
                vec![
                    mk_t(Dtype::F8E4M3Fn, &[512, 4096], false),
                    mk_t(Dtype::F8E4M3Fn, &[512, 4096], false),
                    mk_t(Dtype::S32, &[2], false),
                    mk_t(Dtype::U8, &[4, 32, 32, 16], false),
                    mk_t(Dtype::U8, &[4, 32, 32, 16], false),
                ],
                vec![mk_t(Dtype::F32, &[1, 512, 512], false)],
                vec![("scale_mode".into(), AttrValue::Str("block_scaled_mxfp8".into())), ("output_dtype".into(), AttrValue::Str("f32".into()))],
                &[(2, vec![0, 4096])], true,
            ),
            "dense_mxfp8_2048x2048x512_tiled" => run_stage4(
                c, COMPOSITE_STAGE4_GEMM,
                vec![
                    mk_t(Dtype::F8E4M3Fn, &[2048, 512], false),
                    mk_t(Dtype::F8E4M3Fn, &[2048, 512], false),
                    mk_t(Dtype::U8, &[16, 4, 32, 16], false),
                    mk_t(Dtype::U8, &[16, 4, 32, 16], false),
                ],
                vec![mk_t(Dtype::Bf16, &[2048, 2048], false)],
                vec![("scale_mode".into(), AttrValue::Str("block_scaled_mxfp8".into())), ("output_dtype".into(), AttrValue::Str("bf16".into()))],
                &[], true,
            ),
            "syrk_bf16_512x512" => run_stage4(
                c, COMPOSITE_SYRK,
                vec![mk_t(Dtype::Bf16, &[512, 512], false)],
                vec![mk_t(Dtype::F32, &[512, 512], false)],
                vec![("output_dtype".into(), AttrValue::Str("f32".into()))],
                &[], true,
            ),
            "batched_bf16_8x2_256x256x256" => run_stage4(
                c, COMPOSITE_BATCHED_GEMM,
                vec![mk_t(Dtype::Bf16, &[8, 256, 256], false), mk_t(Dtype::Bf16, &[2, 256, 256], false)],
                vec![mk_t(Dtype::Bf16, &[8, 256, 256], false)],
                vec![("b_layout".into(), AttrValue::Str("kn".into())), ("output_dtype".into(), AttrValue::Str("bf16".into()))],
                &[], true,
            ),
            "chained_bf16_256x512_qkv" => run_stage4(
                c, COMPOSITE_CHAINED_GEMM,
                vec![
                    mk_t(Dtype::Bf16, &[256, 512], false),
                    mk_t(Dtype::Bf16, &[256, 512], false),
                    mk_t(Dtype::Bf16, &[128, 512], false),
                    mk_t(Dtype::Bf16, &[128, 512], false),
                    mk_t(Dtype::F32, &[256], false),
                    mk_t(Dtype::F32, &[128], false),
                    mk_t(Dtype::F32, &[128], false),
                ],
                vec![
                    mk_t(Dtype::Bf16, &[256, 256], false),
                    mk_t(Dtype::Bf16, &[256, 128], false),
                    mk_t(Dtype::Bf16, &[256, 128], false),
                ],
                vec![("output_dtype".into(), AttrValue::Str("bf16".into())), ("has_bias".into(), AttrValue::Bool(true))],
                &[], true,
            ),
            other => panic!("unknown W2_CASE {other}"),
        }
    };

    if case_name == "ALL" {
        let all: &[&str] = match target_sm {
            TargetSm::Sm103a => &[
                "dense_bf16_4096_kn_plan", "dense_bf16_8192_kn_plan",
                "dense_bf16_1024x1024x512_kn", "dense_bf16_1024x1024x512_nk",
                "dense_bf16_128x6144x1024_kn",
                "gmm_bf16_128x2048x768_kn", "gmm_bf16_32x768x2048_kn_plan", "gmm_bf16_32x768x2048_kn_2wave",
                "tgmm_bf16_k260", "tgmm_tf32_512", "tgmm_mxfp8_1g_4096m_512x512",
                "dense_mxfp8_2048x2048x512_tiled",
                "syrk_bf16_512x512", "batched_bf16_8x2_256x256x256", "chained_bf16_256x512_qkv",
            ],
            TargetSm::Sm100a => &[
                "dense_bf16_1024x1024x512_kn",
                "gmm_bf16_128x2048x768_kn", "gmm_bf16_32x768x2048_kn_2wave",
                "tgmm_bf16_k260", "tgmm_mxfp8_1g_4096m_512x512",
                "dense_mxfp8_2048x2048x512_tiled",
                "syrk_bf16_512x512", "batched_bf16_8x2_256x256x256",
            ],
            TargetSm::Sm90a => &[
                "dense_bf16_4096_kn_plan", "dense_bf16_8192_kn_plan",
                "h100_dense_4096x4096x512_kn", "h100_dense_8192x4096x256_kn",
                "h100_dense_1024x2048x512_nk", "h100_dense_1024x2048x512_kn_f32",
                "syrk_bf16_512x512", "batched_bf16_8x2_256x256x256",
            ],
            _ => &[],
        };
        for &c in all {
            run_one(c, &mut run_stage4);
        }
    } else {
        run_one(&case_name, &mut run_stage4);
    }
}
'''
if "fn w2_ab_matrix_case" not in ptxt:
    prod_rs.write_text(ptxt + bench_code.replace("__SLOT_BINDINGS__", slot_binding_code))
PY_EOF

cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --test numerics --no-run 2> "$RUNNER_TEMP/build.err" || { cat "$RUNNER_TEMP/build.err"; exit 1; }
BIN=$(grep -oE 'Executable .*\(([^)]+)\)' "$RUNNER_TEMP/build.err" | sed -E 's/.*\(([^)]+)\)/\1/' | tail -n1)
. "$RUNNER_TEMP/nvgpu-lean/env.sh"

REV_TAG=$(cat .scratch/rev_tag)
MODE=$(cat .scratch/mode) # "plan" or "time"

run_case() {
  local gpu="$1"
  local arch="$2"
  local cname="$3"
  local time_flag="$4"
  local tag="${gpu}__${cname}"
  local log="$RUNNER_TEMP/out_${tag}.log"
  mkdir -p "$RUNNER_TEMP/ptx_${tag}"
  {
    NVGPU_LEAN_WORKERS="${W2_WORKERS:-4}" NVGPU_LEAN_GPU="$gpu" NVGPU_LEAN_TIMED=1 NVGPU_LEAN_UNCHECKED=1 NVGPU_LEAN_VERBOSE=1 \
      W2_PTX_DIR="$RUNNER_TEMP/ptx_${tag}" W2_CASE="$cname" W2_REV_TAG="$REV_TAG" W2_TIME="$time_flag" \
      "$BIN" --ignored --nocapture --exact products::w2_ab_matrix_case
    for f in "$RUNNER_TEMP/ptx_${tag}"/*.ptx; do
      [ -e "$f" ] || continue
      base=$(basename "$f" .ptx)
      h=$(sha256sum "$f" | awk '{print substr($1,1,16)}')
      info=$("$DEW_PTXAS" -v -arch="$arch" "$f" -o "$RUNNER_TEMP/${tag}_${base}.cubin" 2>&1 | grep -E 'Used |spill|stack frame|error|fatal' | tr '\n' ' ')
      echo "PTXAS ${REV_TAG} ${gpu} ${base} sha256=${h}: ${info}"
    done
  } > "$log" 2>&1
}

if [ "$MODE" = "plan" ]; then
  run_case b300 sm_103a ALL 0 &
  p1=$!
  run_case b200 sm_100a ALL 0 &
  p2=$!
  run_case h100 sm_90a ALL 0 &
  p3=$!
  rc=0
  wait "$p1" || rc=1
  wait "$p2" || rc=1
  wait "$p3" || rc=1
  cat "$RUNNER_TEMP/out_b300__ALL.log" "$RUNNER_TEMP/out_b200__ALL.log" "$RUNNER_TEMP/out_h100__ALL.log" | tee .scratch/out/plan.log
  exit "$rc"
fi

# MODE=time: run 1 fresh OS process per (gpu, case) from .scratch/cases.list (ZERO L2 cache aliasing!),
# bounded to `max(1, nproc / W2_WORKERS)` concurrent processes so we never oversubscribe CPU cores.
workers="${W2_WORKERS:-4}"
ncpu="$(nproc 2>/dev/null || echo 16)"
max_jobs=$(( ncpu / workers ))
[ "$max_jobs" -lt 1 ] && max_jobs=1
echo "MODE=time ncpu=${ncpu} workers=${workers} max_jobs=${max_jobs}"

pids=()
tags=()
while IFS=' ' read -r gpu arch cname; do
  [ -z "${gpu:-}" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    wait -n || true
  done
  tags+=("${gpu}__${cname}")
  run_case "$gpu" "$arch" "$cname" 1 &
  pids+=($!)
done < .scratch/cases.list

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done

{
  for tag in "${tags[@]}"; do
    echo "================ ${REV_TAG} ${tag} ================"
    cat "$RUNNER_TEMP/out_${tag}.log"
  done
} | tee .scratch/out/time.log
exit "$rc"
