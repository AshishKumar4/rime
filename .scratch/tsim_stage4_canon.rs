#![cfg(not(miri))]

use rime_pjrt::kernel::KernelParamBinding;
use rime_runtime::{BufferDType, Gpu, Kernel, Scalar, Stream, Tensor};
use rime_xla::compile::compile_kernel_with_abi;
use rime_xla::plan::{PlanOutcome, plan_region_standalone};
use rime_xla::wire::{
    ArchSuffix, AttrValue, CompileKernelRequest, DeviceTarget, Dtype, RegionPlanRequest, TensorDesc,
};

fn device() -> (Gpu, Stream, DeviceTarget) {
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let cc = gpu.context().compute_capability().unwrap();
    let (sm_major, sm_minor, accelerated, smem, sms) = match cc {
        (9, 0) => (9, 0, true, 232_448, 132),
        (10, 0) => (10, 0, true, 232_448, 148),
        (10, 3) => (10, 3, true, 232_448, 148),
        (8, 0) => (8, 0, false, 166_912, 108),
        other => panic!("unsupported CC {other:?}"),
    };
    let tgt = DeviceTarget {
        sm_major,
        sm_minor,
        arch_suffix: if accelerated { ArchSuffix::Accelerated } else { ArchSuffix::Base },
        sm_count: sms,
        clock_mhz: 2032,
        smem_per_block_optin: smem,
        l2_bytes: 132_120_576,
        driver_ptx_major: 0,
        driver_ptx_minor: 0,
    };
    (gpu, stream, tgt)
}

fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
    TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
}

fn map_dt(d: Dtype) -> BufferDType {
    match d {
        Dtype::Bf16 => BufferDType::Bf16,
        Dtype::F16 => BufferDType::F16,
        Dtype::F32 => BufferDType::F32,
        Dtype::F64 => BufferDType::F64,
        Dtype::S32 => BufferDType::S32,
        Dtype::U32 => BufferDType::U32,
        Dtype::S64 => BufferDType::S64,
        Dtype::U64 => BufferDType::U64,
        Dtype::U8 => BufferDType::U8,
        Dtype::F8E4M3Fn => BufferDType::F8E4M3Fn,
        Dtype::F8E5M2 => BufferDType::F8E5M2,
        other => panic!("unmapped dtype {other:?}"),
    }
}

fn hex16(bytes: &[u8; 32]) -> String {
    bytes[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn run_stage4_case(
    gpu: &Gpu,
    stream: &mut Stream,
    tgt: DeviceTarget,
    label: &str,
    composite: &str,
    operands: Vec<TensorDesc>,
    results: Vec<TensorDesc>,
    attrs: Vec<(String, AttrValue)>,
    host_s32_op: Option<(usize, Vec<i32>)>,
) {
    let req = RegionPlanRequest {
        composite_name: composite.to_owned(),
        composite_version: 1,
        target: tgt,
        operands: operands.clone(),
        results: results.clone(),
        attrs,
        has_inplace_accumulator: false,
    };
    let PlanOutcome::Accepted(plan) = plan_region_standalone(&req)
        .unwrap_or_else(|e| panic!("{label}: plan error: {e}"))
    else {
        panic!("{label}: plan was not Accepted");
    };
    let fin_ops: Vec<TensorDesc> = operands
        .iter()
        .zip(plan.operand_layouts.iter())
        .map(|(t, l)| TensorDesc { dtype: t.dtype, dims: t.dims.clone(), minor_to_major: l.clone() })
        .collect();
    let fin_rets: Vec<TensorDesc> = results
        .iter()
        .zip(plan.result_layouts.iter())
        .map(|(t, l)| TensorDesc { dtype: t.dtype, dims: t.dims.clone(), minor_to_major: l.clone() })
        .collect();
    let compiled = compile_kernel_with_abi(&CompileKernelRequest {
        target: tgt,
        backend_config: plan.backend_config,
        operands: fin_ops,
        results: fin_rets,
        output_aliases: plan.output_aliases.clone(),
        ptxas_path: None,
        scratch_dir: None,
    })
    .unwrap_or_else(|e| panic!("{label}: compile error: {e}"));

    let mut op_bufs: Vec<Tensor> = Vec::with_capacity(operands.len());
    for (i, desc) in operands.iter().enumerate() {
        if let Some((hi, ref data)) = host_s32_op
            && hi == i
        {
            op_bufs.push(gpu.from_host(stream, BufferDType::S32, &desc.dims, data).unwrap());
        } else {
            op_bufs.push(gpu.zeros(stream, map_dt(desc.dtype), &desc.dims).unwrap());
        }
    }
    let mut ret_bufs: Vec<Option<Tensor>> = Vec::with_capacity(results.len());
    for (i, desc) in results.iter().enumerate() {
        if plan.output_aliases.iter().any(|a| a.result_index as usize == i) {
            ret_bufs.push(None);
        } else {
            ret_bufs.push(Some(gpu.zeros(stream, map_dt(desc.dtype), &desc.dims).unwrap()));
        }
    }
    let ret_ref = |ri: usize| -> &Tensor {
        if let Some(a) = plan.output_aliases.iter().find(|a| a.result_index as usize == ri) {
            &op_bufs[a.operand_index as usize]
        } else {
            ret_bufs[ri].as_ref().unwrap()
        }
    };

    for (li, em) in compiled.emitted.iter().enumerate() {
        let mut scratch_arg_bufs: Vec<Tensor> = Vec::new();
        let mut scratch_ret_bufs: Vec<Tensor> = Vec::new();
        for c in em.args.iter().skip(em.operands.len()) {
            scratch_arg_bufs.push(gpu.zeros(stream, c.dtype, &c.dims[..usize::from(c.rank)]).unwrap());
        }
        for c in em.rets.iter().skip(em.results.len()) {
            scratch_ret_bufs.push(gpu.zeros(stream, c.dtype, &c.dims[..usize::from(c.rank)]).unwrap());
        }
        let mut args: Vec<&Tensor> = em.operands.iter().map(|&idx| &op_bufs[idx as usize]).collect();
        args.extend(scratch_arg_bufs.iter());
        let mut rets: Vec<&Tensor> = em.results.iter().map(|&idx| ret_ref(idx as usize)).collect();
        rets.extend(scratch_ret_bufs.iter());
        let scalars: Vec<Scalar> = em
            .scalars
            .iter()
            .map(|b| match *b {
                KernelParamBinding::ScalarU32(v) => Scalar::U32(v),
                KernelParamBinding::ScalarU64(v) => Scalar::U64(v),
                KernelParamBinding::ScalarF32Bits(bits) => Scalar::F32(f32::from_bits(bits)),
                KernelParamBinding::ScalarF64Bits(bits) => Scalar::F64(f64::from_bits(bits)),
                other => panic!("{label}: unexpected scalar binding {other:?}"),
            })
            .collect();
        let k = &em.kernel;
        eprintln!(
            "=== CASE {label}_L{li} blake3={} sym={} smem={} tpb={} ===",
            hex16(&k.formal_abi.ptx_blake3),
            k.symbol,
            k.smem_bytes,
            k.threads_per_block
        );
        let loaded = unsafe {
            Kernel::load_ptx(gpu, &k.ptx_text, &k.symbol, &k.formal_abi, k.module.target_sm)
        }
        .unwrap();
        stream.run(loaded.launch(&args, &rets, &scalars).unwrap()).unwrap();
    }
}

#[test]
fn stage4_canonical_tsim_probe() {
    let (gpu, mut stream, tgt) = device();

    // 1. Canonical Stage-4 Dense BF16 GEMM (1024x1024x1024 TN)
    run_stage4_case(
        &gpu,
        &mut stream,
        tgt,
        "s4_gemm_dense_1024_tn",
        "rime.gemm",
        vec![tensor(Dtype::Bf16, &[1024, 1024]), tensor(Dtype::Bf16, &[1024, 1024])],
        vec![tensor(Dtype::Bf16, &[1024, 1024])],
        vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
        None,
    );

    // 2. Canonical Stage-4 Grouped BF16 GEMM (exact 8 x 128 x 2048 x 768 scoreboard shape!)
    let offs: Vec<i32> = (0..=8).map(|i| i * 128).collect();
    run_stage4_case(
        &gpu,
        &mut stream,
        tgt,
        "s4_gemm_grouped_8x128x2048x768",
        "rime.grouped_gmm",
        vec![
            tensor(Dtype::Bf16, &[1024, 768]),
            tensor(Dtype::Bf16, &[8, 2048, 768]),
            tensor(Dtype::S32, &[9]),
        ],
        vec![tensor(Dtype::Bf16, &[1024, 2048])],
        vec![("output_dtype".into(), AttrValue::Str("bf16".into()))],
        Some((2, offs)),
    );

    // 3. Canonical Stage-4 Attention Causal BSHD D=64/128/256 fwd + bwd (Stage-4 planned, no hand-set splits/tiles!)
    const B: u64 = 1;
    const S: u64 = 512;
    const H: u64 = 2;
    for d in [64u64, 128, 256] {
        let scale = 1.0 / (d as f64).sqrt();
        run_stage4_case(
            &gpu,
            &mut stream,
            tgt,
            &format!("s4_attn_fwd_d{d}"),
            "rime.attention",
            vec![
                tensor(Dtype::Bf16, &[B, S, H, d]),
                tensor(Dtype::Bf16, &[B, S, H, d]),
                tensor(Dtype::Bf16, &[B, S, H, d]),
            ],
            vec![
                tensor(Dtype::F32, &[B, S, H, d]),
                tensor(Dtype::F32, &[B, H, S]),
                tensor(Dtype::F32, &[B, H, S]),
            ],
            vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(scale)),
            ],
            None,
        );
        run_stage4_case(
            &gpu,
            &mut stream,
            tgt,
            &format!("s4_attn_bwd_d{d}"),
            "rime.attention",
            vec![
                tensor(Dtype::Bf16, &[B, S, H, d]),
                tensor(Dtype::Bf16, &[B, S, H, d]),
                tensor(Dtype::Bf16, &[B, S, H, d]),
                tensor(Dtype::Bf16, &[B, S, H, d]),
                tensor(Dtype::F32, &[B, H, S]),
                tensor(Dtype::F32, &[B, H, S]),
                tensor(Dtype::F32, &[B, H, S]),
                tensor(Dtype::F32, &[B, S, H, d]),
            ],
            vec![
                tensor(Dtype::F32, &[B, S, H, d]),
                tensor(Dtype::F32, &[B, S, H, d]),
                tensor(Dtype::F32, &[B, S, H, d]),
            ],
            vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("layout".into(), AttrValue::Str("bshd".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(scale)),
            ],
            None,
        );
    }
}
