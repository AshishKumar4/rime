use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{ScratchFactor, compute_ptx_blake3};
use rime_ptx::codegen::gemm::{
    BatchedGemmSpec, GemmEpilogue, GemmOutputDType, emit_batched_gemm_ptx_with_facts,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::chunk_fwd::{
    emit_recurrence_chunk_fwd_h_ptx, emit_recurrence_chunk_fwd_o_ptx,
    emit_recurrence_chunk_fwd_wu_ptx, emit_recurrence_chunk_wu_bwd_ptx,
};
use rime_ptx::codegen::recurrence::conv1d::{
    DepthwiseConv1dSpec, emit_depthwise_conv1d_bwd_ptx, emit_depthwise_conv1d_fwd_ptx,
};
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, RecurrenceKernelKind, RecurrencePlanRequest,
    emit_recurrence_chunk_bwd_dq_dh_ptx,
};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    MhcStreamMixSpec, SinkhornSpec, StreamMixKind, emit_mhc_stream_mix_ptx, emit_sinkhorn_ptx,
};
use rime_runtime::{BufferDType, Gpu, Kernel, Scalar, Step, Stream};

fn device() -> (Gpu, Stream, TargetSm) {
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let target = match gpu.context().compute_capability().unwrap() {
        (8, _) => TargetSm::Sm80,
        (9, 0) => TargetSm::Sm90a,
        (10, 0) => TargetSm::Sm100a,
        (10, 3) => TargetSm::Sm103a,
        (12, 0) => TargetSm::Sm120a,
        other => panic!("unsupported CC {other:?}"),
    };
    (gpu, stream, target)
}

fn load(gpu: &Gpu, k: &GeneratedKernel) -> Kernel {
    unsafe { Kernel::load_ptx(gpu, &k.ptx_text, &k.symbol, &k.formal_abi, k.module.target_sm) }
        .unwrap()
}

fn ptx_hex16(k: &GeneratedKernel) -> String {
    let h = compute_ptx_blake3(&k.ptx_text);
    assert_eq!(h, k.formal_abi.ptx_blake3);
    h[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn want_case(name: &str) -> bool {
    match std::env::var("TSIM_ONLY_CASE") {
        Ok(s) if !s.is_empty() => s.split(',').any(|p| p.trim() == name),
        _ => true,
    }
}

fn dump_only() -> bool {
    std::env::var("TSIM_DUMP_HASHES_ONLY").is_ok()
}

fn fixed_scratch_bytes(spec: &rime_ptx::codegen::abi::FormalScratchSpec) -> u64 {
    let mut prod = 1u64;
    for f in spec.size_factors {
        match f {
            ScratchFactor::One => {}
            ScratchFactor::Fixed(v) => prod = prod.checked_mul(v).unwrap(),
            other => panic!("unexpected non-fixed scratch factor: {other:?}"),
        }
    }
    prod
}

#[test]
fn affected_waterfall_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();

    // 1. Sinkhorn + MhcStreamMix baselines & S=4 D=2560 unfused anchors
    let eps = Scalar::F32(1e-5);
    for dim in [4u32, 8] {
        let hh = u64::from(dim * dim);
        for backward in [false, true] {
            let lbl = if backward { "bwd" } else { "fwd" };
            let name = format!("sinkhorn_{lbl}_h{dim}");
            if !want_case(&name) {
                continue;
            }
            let sk = emit_sinkhorn_ptx(SinkhornSpec {
                target_sm,
                io_dtype: ReductionIoDType::F32,
                dim,
                iters: 10,
                backward,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 64,
            })
            .unwrap();
            let h = ptx_hex16(&sk);
            if dump_only() {
                eprintln!("HASH {name} blake3={h} smem={} tpb={}", sk.smem_bytes, sk.threads_per_block);
                continue;
            }
            eprintln!("=== CASE {name} blake3={h} smem={} tpb={} ===", sk.smem_bytes, sk.threads_per_block);
            let logits = gpu.zeros(&mut stream, BufferDType::F32, &[32, hh]).unwrap();
            let cot = gpu.zeros(&mut stream, BufferDType::F32, &[32, hh]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::F32, &[32, hh]).unwrap();
            if backward {
                stream.run(load(&gpu, &sk).launch(&[&logits, &cot], &[&out], &[eps]).unwrap()).unwrap();
            } else {
                stream.run(load(&gpu, &sk).launch(&[&logits], &[&out], &[eps]).unwrap()).unwrap();
            }
        }
    }
    for (kind, ktag) in [(StreamMixKind::MhcResidualMix, "mhcmix"), (StreamMixKind::MemoryBlend, "memblend")] {
        for s in [4u32, 6] {
            let (r, d) = (8u64, 256u64);
            let sd = u64::from(s) * d;
            let ss = u64::from(s * s);
            for backward in [false, true] {
                let lbl = if backward { "bwd" } else { "fwd" };
                let name = format!("{ktag}_{lbl}_s{s}_d{d}");
                if !want_case(&name) {
                    continue;
                }
                let mk = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
                    target_sm,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype: ReductionIoDType::Bf16,
                    kind,
                    streams: s,
                    backward,
                    uses_pdl: false,
                    threads_per_block: 128,
                    row_width_hint: d as u32,
                })
                .unwrap();
                let h = ptx_hex16(&mk);
                if dump_only() {
                    eprintln!("HASH {name} blake3={h} smem={} tpb={}", mk.smem_bytes, mk.threads_per_block);
                    continue;
                }
                eprintln!("=== CASE {name} blake3={h} smem={} tpb={} ===", mk.smem_bytes, mk.threads_per_block);
                let lanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
                let mix = gpu.zeros(&mut stream, BufferDType::F32, &[r, ss]).unwrap();
                let rate = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(s)]).unwrap();
                let br = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
                let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
                let dbr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
                if backward {
                    stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate], &[&out, &dbr], &[]).unwrap()).unwrap();
                } else {
                    stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate, &br], &[&out], &[]).unwrap()).unwrap();
                }
            }
        }
        let name = format!("{ktag}_bwd_unfused_base_s4_d2560");
        if want_case(&name) {
            let (r, d, s) = (16u64, 2560u64, 4u32);
            let sd = u64::from(s) * d;
            let ss = u64::from(s * s);
            let mk = emit_mhc_stream_mix_ptx(MhcStreamMixSpec {
                target_sm,
                io_dtype: ReductionIoDType::Bf16,
                branch_dtype: ReductionIoDType::Bf16,
                kind,
                streams: s,
                backward: true,
                uses_pdl: false,
                threads_per_block: 256,
                row_width_hint: d as u32,
            })
            .unwrap();
            let h = ptx_hex16(&mk);
            if dump_only() {
                eprintln!("HASH {name} blake3={h} smem={} tpb={}", mk.smem_bytes, mk.threads_per_block);
            } else {
                eprintln!("=== CASE {name} blake3={h} smem={} tpb={} ===", mk.smem_bytes, mk.threads_per_block);
                let dout = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
                let mix = gpu.zeros(&mut stream, BufferDType::F32, &[r, ss]).unwrap();
                let rate = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(s)]).unwrap();
                let dlanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
                let dbr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
                stream.run(load(&gpu, &mk).launch(&[&dout, &mix, &rate], &[&dlanes, &dbr], &[]).unwrap()).unwrap();
            }
        }
    }
    for (lbl, n) in [("mhc_unfused_dot_dmix_s4_d2560", 4u32), ("mhc_unfused_dot_drate_s4_d2560", 1u32)] {
        if !want_case(lbl) {
            continue;
        }
        let bg = emit_batched_gemm_ptx_with_facts(
            BatchedGemmSpec {
                target_sm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                batch: 16,
                b_batch: 0,
                m: 4,
                n,
                k: 2560,
                a_km: false,
                b_kn: false,
                accumulate: false,
                uses_pdl: false,
                accurate: false,
                deterministic: true,
            },
            facts,
        )
        .unwrap();
        let h = ptx_hex16(&bg);
        if dump_only() {
            eprintln!("HASH {lbl} blake3={h} smem={} tpb={}", bg.smem_bytes, bg.threads_per_block);
            continue;
        }
        eprintln!("=== CASE {lbl} blake3={h} smem={} tpb={} ===", bg.smem_bytes, bg.threads_per_block);
        let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[16, 4, 2560]).unwrap();
        let b_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &[16, u64::from(n), 2560]).unwrap();
        let y_buf = gpu.zeros(&mut stream, BufferDType::F32, &[16, 4, u64::from(n)]).unwrap();
        stream.run(load(&gpu, &bg).launch(&[&a, &b_buf], &[&y_buf], &[]).unwrap()).unwrap();
    }

    // 2. Recurrence: dense chunk state (8 shapes), packed-doc d128 (5 kernels), conv1d fwd + bwd
    const T: u64 = 256;
    const NC: u64 = 4;
    for (batch, hv, hk, d) in [(2u64, 32u64, 16u64, 64u64), (2, 32, 16, 128), (1, 32, 16, 128), (1, 16, 8, 256)] {
        let mk = |kind| ChunkRecurrenceBwdSpec {
            requested_key_heads: hk as u32,
            ..ChunkRecurrenceBwdSpec::plain(
                target_sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
                    kind,
                    dtype: MmaDType::Bf16,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    batch: batch as u32,
                    seq_len: T as u32,
                    num_heads: hv as u32,
                    key_dim: d as u32,
                    value_dim: d as u32,
                    conv_width: 0,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: false,
                    has_silu: false,
                    has_bias: false,
                    accurate: false,
                    uses_pdl: false,
                    requested_chunk_size: 64,
                    requested_value_block: 0,
                },
            )
        };
        let n_fh = format!("rec_cfwd_h_b{batch}_d{d}");
        if want_case(&n_fh) {
            let fh = emit_recurrence_chunk_fwd_h_ptx(mk(RecurrenceKernelKind::ChunkState)).unwrap();
            let h = ptx_hex16(&fh);
            if dump_only() {
                eprintln!("HASH {n_fh} blake3={h} smem={} tpb={}", fh.smem_bytes, fh.threads_per_block);
            } else {
                eprintln!("=== CASE {n_fh} blake3={h} smem={} tpb={} ===", fh.smem_bytes, fh.threads_per_block);
                let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
                let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
                let u = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
                let g = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
                let h_c = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, NC, d, d]).unwrap();
                let vn = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
                stream.run(load(&gpu, &fh).launch(&[&k, &w, &u, &g], &[&h_c, &vn], &[]).unwrap()).unwrap();
            }
        }
        let n_bd = format!("rec_cbwd_dqdh_b{batch}_d{d}");
        if want_case(&n_bd) {
            let bd = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
            let h = ptx_hex16(&bd);
            if dump_only() {
                eprintln!("HASH {n_bd} blake3={h} smem={} tpb={}", bd.smem_bytes, bd.threads_per_block);
            } else {
                eprintln!("=== CASE {n_bd} blake3={h} smem={} tpb={} ===", bd.smem_bytes, bd.threads_per_block);
                let q = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
                let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
                let do_b = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
                let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
                let g = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
                let h_c = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, NC, d, d]).unwrap();
                let dh0 = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, d, d]).unwrap();
                let vn = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
                stream.run(load(&gpu, &bd).launch(&[&q, &k, &do_b, &w, &g], &[&h_c, &dh0, &vn], &[]).unwrap()).unwrap();
            }
        }
    }
    {
        let (batch, hv, hk, d) = (1u64, 16u64, 8u64, 128u64);
        let mkp = |kind| ChunkRecurrenceBwdSpec {
            requested_key_heads: hk as u32,
            requested_chunks: NC as u32,
            ..ChunkRecurrenceBwdSpec::plain(
                target_sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
                    kind,
                    dtype: MmaDType::Bf16,
                    decay: DecayKind::PerHead,
                    delta_rule: true,
                    batch: batch as u32,
                    seq_len: T as u32,
                    num_heads: hv as u32,
                    key_dim: d as u32,
                    value_dim: d as u32,
                    conv_width: 0,
                    has_skip: false,
                    has_state_in: false,
                    has_state_out: false,
                    has_silu: false,
                    has_bias: false,
                    accurate: false,
                    uses_pdl: false,
                    requested_chunk_size: 64,
                    requested_value_block: 0,
                },
            )
        };
        let table_data: Vec<i32> = (0..NC as i32).flat_map(|c| [c * 64, 64, 0, 0]).collect();
        for &(name, kind_tag) in &[
            ("rec_packed_cfwd_wu_d128", 0u8),
            ("rec_packed_cfwd_h_d128", 1),
            ("rec_packed_cfwd_o_d128", 2),
            ("rec_packed_cbwd_dqdh_d128", 3),
            ("rec_packed_cwu_bwd_d128", 4),
        ] {
            if !want_case(name) {
                continue;
            }
            let kern = match kind_tag {
                0 => emit_recurrence_chunk_fwd_wu_ptx(mkp(RecurrenceKernelKind::ChunkIntra)).unwrap(),
                1 => emit_recurrence_chunk_fwd_h_ptx(mkp(RecurrenceKernelKind::ChunkState)).unwrap(),
                2 => emit_recurrence_chunk_fwd_o_ptx(mkp(RecurrenceKernelKind::ChunkOutput)).unwrap(),
                3 => emit_recurrence_chunk_bwd_dq_dh_ptx(mkp(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap(),
                _ => emit_recurrence_chunk_wu_bwd_ptx(mkp(RecurrenceKernelKind::ChunkIntra)).unwrap(),
            };
            let h = ptx_hex16(&kern);
            if dump_only() {
                eprintln!("HASH {name} blake3={h} smem={} tpb={}", kern.smem_bytes, kern.threads_per_block);
                continue;
            }
            eprintln!("=== CASE {name} blake3={h} smem={} tpb={} ===", kern.smem_bytes, kern.threads_per_block);
            let q = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
            let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
            let v = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let u = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let beta = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
            let g = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
            let h_c = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, NC, d, d]).unwrap();
            let dh0 = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, d, d]).unwrap();
            let vn = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let tmat = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, 64]).unwrap();
            let dk_o = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let dv_o = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let db_o = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
            let dg_o = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
            let ctable = gpu.from_host(&mut stream, BufferDType::S32, &[batch, NC, 4], &table_data).unwrap();
            match kind_tag {
                0 => stream.run(load(&gpu, &kern).launch(&[&k, &v, &beta, &g, &ctable], &[&w, &u, &tmat], &[]).unwrap()).unwrap(),
                1 => stream.run(load(&gpu, &kern).launch(&[&k, &w, &u, &g, &ctable], &[&h_c, &vn], &[]).unwrap()).unwrap(),
                2 => stream.run(load(&gpu, &kern).launch(&[&q, &k, &vn, &h_c, &g, &ctable], &[&out], &[]).unwrap()).unwrap(),
                3 => stream.run(load(&gpu, &kern).launch(&[&q, &k, &out, &w, &g, &ctable], &[&h_c, &dh0, &vn], &[]).unwrap()).unwrap(),
                _ => stream.run(load(&gpu, &kern).launch(&[&k, &v, &beta, &g, &tmat, &w, &u, &ctable], &[&dk_o, &dv_o, &db_o, &dg_o], &[]).unwrap()).unwrap(),
            }
        }
    }
    {
        let (b, t, c, k) = (2u64, 256u64, 2560u64, 4u64);
        let mk_req = |kind| RecurrencePlanRequest {
            kind,
            dtype: MmaDType::Bf16,
            decay: DecayKind::None,
            delta_rule: false,
            batch: b as u32,
            seq_len: t as u32,
            num_heads: 1,
            key_dim: 1,
            value_dim: c as u32,
            conv_width: k as u32,
            has_skip: false,
            has_state_in: false,
            has_state_out: false,
            has_silu: true,
            has_bias: false,
            accurate: false,
            uses_pdl: false,
            requested_chunk_size: 0,
            requested_value_block: 0,
        };
        if want_case("rec_conv1d_fwd_c2560") {
            let cf = emit_depthwise_conv1d_fwd_ptx(DepthwiseConv1dSpec::whole(
                target_sm, ReductionIoDType::Bf16, mk_req(RecurrenceKernelKind::DepthwiseConv1dFwd),
            ))
            .unwrap();
            let h = ptx_hex16(&cf);
            if dump_only() {
                eprintln!("HASH rec_conv1d_fwd_c2560 blake3={h} smem={} tpb={}", cf.smem_bytes, cf.threads_per_block);
            } else {
                eprintln!("=== CASE rec_conv1d_fwd_c2560 blake3={h} smem={} tpb={} ===", cf.smem_bytes, cf.threads_per_block);
                let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
                let w = gpu.zeros(&mut stream, BufferDType::F32, &[c, k]).unwrap();
                let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
                stream.run(load(&gpu, &cf).launch(&[&x, &w], &[&y], &[]).unwrap()).unwrap();
            }
        }
        if want_case("rec_conv1d_bwd_c2560") {
            let cb = emit_depthwise_conv1d_bwd_ptx(DepthwiseConv1dSpec::whole(
                target_sm, ReductionIoDType::Bf16, mk_req(RecurrenceKernelKind::DepthwiseConv1dBwd),
            ))
            .unwrap();
            let h = ptx_hex16(&cb);
            if dump_only() {
                eprintln!("HASH rec_conv1d_bwd_c2560 blake3={h} smem={} tpb={}", cb.smem_bytes, cb.threads_per_block);
            } else {
                eprintln!("=== CASE rec_conv1d_bwd_c2560 blake3={h} smem={} tpb={} ===", cb.smem_bytes, cb.threads_per_block);
                let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
                let w = gpu.zeros(&mut stream, BufferDType::F32, &[c, k]).unwrap();
                let dy = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
                let dx = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
                let kern = load(&gpu, &cb);
                let mut step = Step::new();
                let args = [step.tensor(&x), step.tensor(&w), step.tensor(&dy)];
                let rets = [step.tensor(&dx)];
                let scratch: Vec<_> = cb
                    .formal_abi
                    .scratch_specs
                    .iter()
                    .map(|s| (step.workspace(BufferDType::U8, &[fixed_scratch_bytes(s)]).unwrap(), 0u64))
                    .collect();
                step.launch_with_scratch(
                    &kern,
                    &args,
                    &rets,
                    &scratch,
                    &[Scalar::U32(b as u32), Scalar::U32(t as u32), Scalar::U32(c as u32)],
                )
                .unwrap();
                let mut graph = gpu.compile(&mut stream, step).unwrap();
                stream.replay(&mut graph).unwrap();
                stream.synchronize().unwrap();
            }
        }
    }
}
