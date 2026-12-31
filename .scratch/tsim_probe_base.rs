use rime_facts::TargetSm;
use rime_ptx::codegen::abi::compute_ptx_blake3;
use rime_ptx::codegen::gemm::{
    BatchedGemmSpec, GemmEpilogue, GemmOutputDType, emit_batched_gemm_ptx_with_facts,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::chunk_fwd::{
    emit_recurrence_chunk_fwd_h_ptx, emit_recurrence_chunk_fwd_o_ptx,
    emit_recurrence_chunk_fwd_wu_ptx, emit_recurrence_chunk_wu_bwd_ptx,
};
use rime_ptx::codegen::recurrence::conv1d::{DepthwiseConv1dSpec, emit_depthwise_conv1d_fwd_ptx};
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, RecurrenceKernelKind, RecurrencePlanRequest,
    emit_recurrence_chunk_bwd_dq_dh_ptx,
};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeSpec, MhcStreamMixSpec, RowChainReduce, RowChainSpec,
    SinkhornSpec, StreamMixKind, TopKMaskSpec, emit_block_quantize_ptx_with_facts,
    emit_mhc_stream_mix_ptx, emit_row_chain_ptx_with_facts, emit_sinkhorn_ptx,
    emit_top_k_mask_ptx,
};
use rime_runtime::{BufferDType, Gpu, Kernel, Scalar, Stream};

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

fn has_suite(name: &str) -> bool {
    match std::env::var("TSIM_SUITES") {
        Ok(s) => s.split(',').any(|p| p.trim() == name || p.trim() == "all"),
        Err(_) => true,
    }
}

#[test]
fn affected_and_sibling_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();

    // 1. TopKMask radix (4x4096 f32/bf16 keep=0/1 t=128/256/512[/1024] + 4x8192 f32 keep=0)
    if has_suite("topk") {
        for (rows, cols, tag) in [(4usize, 4096usize, "4x4096"), (4usize, 8192usize, "4x8192")] {
            let logits_f32: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 2654435761usize) >> 16) % 1009) as f32 * 0.01 - 5.0)
                .collect();
            let logits_bf16: Vec<u16> =
                logits_f32.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            let x_f32 = gpu
                .from_host(&mut stream, BufferDType::F32, &[rows as u64, cols as u64], &logits_f32)
                .unwrap();
            let x_bf16 = gpu
                .from_host(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64], &logits_bf16)
                .unwrap();
            let keep = gpu
                .from_host(
                    &mut stream,
                    BufferDType::U8,
                    &[rows as u64, cols as u64],
                    &vec![1u8; rows * cols],
                )
                .unwrap();
            let out_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
            let out_bf16 =
                gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
            let mut tlist = if cols == 4096 { vec![128u32, 256, 512] } else { vec![256u32, 512] };
            if std::env::var("TSIM_TOPK_1024").is_ok() {
                tlist.push(1024);
            }
            for &tpb in &tlist {
                for (dt, x_buf, o_buf, dtag) in [
                    (ReductionIoDType::F32, &x_f32, &out_f32, "f32"),
                    (ReductionIoDType::Bf16, &x_bf16, &out_bf16, "bf16"),
                ] {
                    if cols == 8192 && dt == ReductionIoDType::Bf16 {
                        continue;
                    }
                    for has_keep in [false, true] {
                        if (cols == 8192 && has_keep)
                            || (tpb == 1024 && (dt == ReductionIoDType::Bf16 || has_keep))
                        {
                            continue;
                        }
                        let tk = emit_top_k_mask_ptx(TopKMaskSpec {
                            target_sm,
                            io_dtype: dt,
                            top_k: 64,
                            emit_indices: false,
                            emit_values: false,
                            has_keep,
                            mask_output: false,
                            uses_pdl: false,
                            threads_per_block: tpb,
                        })
                        .unwrap();
                        eprintln!(
                            "=== CASE topk_{tag}_{dtag}_k64_keep{}_t{tpb} blake3={} smem={} tpb={} ===",
                            u8::from(has_keep),
                            ptx_hex16(&tk),
                            tk.smem_bytes,
                            tk.threads_per_block
                        );
                        if has_keep {
                            stream.run(load(&gpu, &tk).launch(&[x_buf, &keep], &[o_buf], &[]).unwrap()).unwrap();
                        } else {
                            stream.run(load(&gpu, &tk).launch(&[x_buf], &[o_buf], &[]).unwrap()).unwrap();
                        }
                    }
                }
            }
        }
    }

    // 2. Sinkhorn + MhcStreamMix baseline + S=4 D=2560 UNFUSED TOTAL (bwd + standalone dmix/drate dots)
    if has_suite("mhc") {
        let eps = Scalar::F32(1e-5);
        for dim in [4u32, 8] {
            let hh = u64::from(dim * dim);
            let logits = gpu.zeros(&mut stream, BufferDType::F32, &[32, hh]).unwrap();
            let cot = gpu.zeros(&mut stream, BufferDType::F32, &[32, hh]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::F32, &[32, hh]).unwrap();
            for backward in [false, true] {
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
                let lbl = if backward { "bwd" } else { "fwd" };
                eprintln!(
                    "=== CASE sinkhorn_{lbl}_h{dim} blake3={} smem={} tpb={} ===",
                    ptx_hex16(&sk),
                    sk.smem_bytes,
                    sk.threads_per_block
                );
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
                let lanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
                let mix = gpu.zeros(&mut stream, BufferDType::F32, &[r, ss]).unwrap();
                let rate = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(s)]).unwrap();
                let br = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
                let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
                let dbr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
                for backward in [false, true] {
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
                    let lbl = if backward { "bwd" } else { "fwd" };
                    eprintln!(
                        "=== CASE {ktag}_{lbl}_s{s}_d{d} blake3={} smem={} tpb={} ===",
                        ptx_hex16(&mk),
                        mk.smem_bytes,
                        mk.threads_per_block
                    );
                    if backward {
                        stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate], &[&out, &dbr], &[]).unwrap()).unwrap();
                    } else {
                        stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate, &br], &[&out], &[]).unwrap()).unwrap();
                    }
                }
            }
            // S=4 R=16 D=2560 unfused backward anchor (`dx` + `dbranch` only)
            let (r, d, s) = (16u64, 2560u64, 4u32);
            let sd = u64::from(s) * d;
            let ss = u64::from(s * s);
            let dout = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
            let mix = gpu.zeros(&mut stream, BufferDType::F32, &[r, ss]).unwrap();
            let rate = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(s)]).unwrap();
            let dlanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
            let dbr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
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
            eprintln!(
                "=== CASE {ktag}_bwd_unfused_base_s4_d2560 blake3={} smem={} tpb={} ===",
                ptx_hex16(&mk),
                mk.smem_bytes,
                mk.threads_per_block
            );
            stream.run(load(&gpu, &mk).launch(&[&dout, &mix, &rate], &[&dlanes, &dbr], &[]).unwrap()).unwrap();
        }
        // Standalone unfused dmix ([16,4,2560]@[16,4,2560]^T -> [16,4,4]) & drate ([16,4,2560]@[16,1,2560]^T -> [16,4,1])
        {
            let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[16, 4, 2560]).unwrap();
            let b_dmix = gpu.zeros(&mut stream, BufferDType::Bf16, &[16, 4, 2560]).unwrap();
            let b_drate = gpu.zeros(&mut stream, BufferDType::Bf16, &[16, 1, 2560]).unwrap();
            let y_dmix = gpu.zeros(&mut stream, BufferDType::F32, &[16, 4, 4]).unwrap();
            let y_drate = gpu.zeros(&mut stream, BufferDType::F32, &[16, 4, 1]).unwrap();
            for (lbl, n, b_buf, y_buf) in [
                ("mhc_unfused_dot_dmix_s4_d2560", 4u32, &b_dmix, &y_dmix),
                ("mhc_unfused_dot_drate_s4_d2560", 1u32, &b_drate, &y_drate),
            ] {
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
                eprintln!(
                    "=== CASE {lbl} blake3={} smem={} tpb={} ===",
                    ptx_hex16(&bg),
                    bg.smem_bytes,
                    bg.threads_per_block
                );
                stream.run(load(&gpu, &bg).launch(&[&a, b_buf], &[y_buf], &[]).unwrap()).unwrap();
            }
        }
    }

    // 3. Recurrence (dense b2_d64/b2_d128/b1_d128/b1_d256 + packed-doc d128 + conv1d_fwd)
    if has_suite("rec") {
        const T: u64 = 256;
        const NC: u64 = 4;
        for (batch, hv, hk, d) in [(2u64, 32u64, 16u64, 64u64), (2, 32, 16, 128), (1, 32, 16, 128), (1, 16, 8, 256)] {
            let q = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
            let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hk, d]).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let u = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let do_b = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
            let g = gpu.zeros(&mut stream, BufferDType::F32, &[batch, T, hv]).unwrap();
            let h_c = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, NC, d, d]).unwrap();
            let dh0 = gpu.zeros(&mut stream, BufferDType::F32, &[batch, hv, d, d]).unwrap();
            let vn = gpu.zeros(&mut stream, BufferDType::Bf16, &[batch, T, hv, d]).unwrap();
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
            let fh = emit_recurrence_chunk_fwd_h_ptx(mk(RecurrenceKernelKind::ChunkState)).unwrap();
            eprintln!("=== CASE rec_cfwd_h_b{batch}_d{d} blake3={} smem={} tpb={} ===", ptx_hex16(&fh), fh.smem_bytes, fh.threads_per_block);
            stream.run(load(&gpu, &fh).launch(&[&k, &w, &u, &g], &[&h_c, &vn], &[]).unwrap()).unwrap();

            let bd = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
            eprintln!("=== CASE rec_cbwd_dqdh_b{batch}_d{d} blake3={} smem={} tpb={} ===", ptx_hex16(&bd), bd.smem_bytes, bd.threads_per_block);
            stream.run(load(&gpu, &bd).launch(&[&q, &k, &do_b, &w, &g], &[&h_c, &dh0, &vn], &[]).unwrap()).unwrap();
        }
        {
            let (batch, hv, hk, d) = (1u64, 16u64, 8u64, 128u64);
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
            let table_data: Vec<i32> = (0..NC as i32).flat_map(|c| [c * 64, 64, 0, 0]).collect();
            let ctable = gpu.from_host(&mut stream, BufferDType::S32, &[batch, NC, 4], &table_data).unwrap();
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
            let pwu = emit_recurrence_chunk_fwd_wu_ptx(mkp(RecurrenceKernelKind::ChunkIntra)).unwrap();
            eprintln!("=== CASE rec_packed_cfwd_wu_d128 blake3={} smem={} tpb={} ===", ptx_hex16(&pwu), pwu.smem_bytes, pwu.threads_per_block);
            stream.run(load(&gpu, &pwu).launch(&[&k, &v, &beta, &g, &ctable], &[&w, &u, &tmat], &[]).unwrap()).unwrap();

            let ph = emit_recurrence_chunk_fwd_h_ptx(mkp(RecurrenceKernelKind::ChunkState)).unwrap();
            eprintln!("=== CASE rec_packed_cfwd_h_d128 blake3={} smem={} tpb={} ===", ptx_hex16(&ph), ph.smem_bytes, ph.threads_per_block);
            stream.run(load(&gpu, &ph).launch(&[&k, &w, &u, &g, &ctable], &[&h_c, &vn], &[]).unwrap()).unwrap();

            let po = emit_recurrence_chunk_fwd_o_ptx(mkp(RecurrenceKernelKind::ChunkOutput)).unwrap();
            eprintln!("=== CASE rec_packed_cfwd_o_d128 blake3={} smem={} tpb={} ===", ptx_hex16(&po), po.smem_bytes, po.threads_per_block);
            stream.run(load(&gpu, &po).launch(&[&q, &k, &vn, &h_c, &g, &ctable], &[&out], &[]).unwrap()).unwrap();

            let pdq = emit_recurrence_chunk_bwd_dq_dh_ptx(mkp(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
            eprintln!("=== CASE rec_packed_cbwd_dqdh_d128 blake3={} smem={} tpb={} ===", ptx_hex16(&pdq), pdq.smem_bytes, pdq.threads_per_block);
            stream.run(load(&gpu, &pdq).launch(&[&q, &k, &out, &w, &g, &ctable], &[&h_c, &dh0, &vn], &[]).unwrap()).unwrap();

            let pwub = emit_recurrence_chunk_wu_bwd_ptx(mkp(RecurrenceKernelKind::ChunkIntra)).unwrap();
            eprintln!("=== CASE rec_packed_cwu_bwd_d128 blake3={} smem={} tpb={} ===", ptx_hex16(&pwub), pwub.smem_bytes, pwub.threads_per_block);
            stream.run(load(&gpu, &pwub).launch(&[&k, &v, &beta, &g, &tmat, &w, &u, &ctable], &[&dk_o, &dv_o, &db_o, &dg_o], &[]).unwrap()).unwrap();
        }
        {
            let (b, t, c, k) = (2u64, 256u64, 2560u64, 4u64);
            let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::F32, &[c, k]).unwrap();
            let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, c]).unwrap();
            let req = RecurrencePlanRequest {
                kind: RecurrenceKernelKind::DepthwiseConv1dFwd,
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
            let cf = emit_depthwise_conv1d_fwd_ptx(DepthwiseConv1dSpec::whole(target_sm, ReductionIoDType::Bf16, req)).unwrap();
            eprintln!("=== CASE rec_conv1d_fwd_c2560 blake3={} smem={} tpb={} ===", ptx_hex16(&cf), cf.smem_bytes, cf.threads_per_block);
            stream.run(load(&gpu, &cf).launch(&[&x, &w], &[&y], &[]).unwrap()).unwrap();
        }
    }

    // 4. RowChain baseline (rmsnorm/layernorm/softmax/sum)
    if has_suite("rows_base") {
        let x_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 512]).unwrap();
        let y_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 512]).unwrap();
        for (reduce, tag) in [
            (RowChainReduce::RmsNorm { has_weight: false, weight_offset: false }, "rmsnorm"),
            (RowChainReduce::LayerNorm { has_weight: false, has_bias: false }, "layernorm"),
            (RowChainReduce::Softmax, "softmax"),
            (RowChainReduce::Sum, "sum"),
        ] {
            let ck = emit_row_chain_ptx_with_facts(
                RowChainSpec {
                    target_sm, io_dtype: ReductionIoDType::Bf16, out_dtype: ReductionIoDType::Bf16,
                    reduce, num_sides: 0, num_aux_outs: 0, eps_bits: 1e-5f32.to_bits(),
                    accurate: false, uses_pdl: false, threads_per_block: 128, row_width_hint: 512,
                },
                &[], &[], facts,
            ).unwrap();
            eprintln!("=== CASE row_chain_{tag}_64x512 blake3={} smem={} tpb={} ===", ptx_hex16(&ck), ck.smem_bytes, ck.threads_per_block);
            stream.run(load(&gpu, &ck).launch(&[&x_buf], &[&y_buf], &[]).unwrap()).unwrap();
        }
    }

    // 5. BlockQuantize MXFP8 + NVFP4 siblings
    if has_suite("bquant") {
        let x_bf16 = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
        let x_swiglu = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 1024]).unwrap();
        let x_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[512, 512]).unwrap();
        let codes = gpu.zeros(&mut stream, BufferDType::F8E4M3Fn, &[512, 512]).unwrap();
        let codes2 = gpu.zeros(&mut stream, BufferDType::F8E4M3Fn, &[512, 512]).unwrap();
        let scales = gpu.zeros(&mut stream, BufferDType::U8, &[4, 4, 32, 16]).unwrap();
        let scales2 = gpu.zeros(&mut stream, BufferDType::U8, &[4, 4, 32, 16]).unwrap();
        let fp4_codes = gpu.zeros(&mut stream, BufferDType::U8, &[512, 256]).unwrap();
        let fp4_scales = gpu.zeros(&mut stream, BufferDType::U8, &[4, 8, 32, 16]).unwrap();
        let fp4_ts = Scalar::F32(1.0);

        let base = BlockQuantizeSpec {
            target_sm, io_dtype: ReductionIoDType::Bf16, format: BlockQuantFormat::MxFp8,
            transpose: false, tiled_scales: true, dual_orientation: false, tiled_scales_col: false,
            batched: false, has_live: false, rounded_to: None, dynamic_tensor_scale: false,
            fused_gated_swiglu: false, keep_activation: false, accurate: false, uses_pdl: false,
            threads_per_block: 128,
        };
        for (lbl, spec, is_swiglu) in [
            ("mxfp8_bf16_row_128", base, false),
            ("mxfp8_bf16_row_256", BlockQuantizeSpec { threads_per_block: 256, ..base }, false),
            ("mxfp8_bf16_tr_128", BlockQuantizeSpec { transpose: true, ..base }, false),
            ("mxfp8_bf16_tr_256", BlockQuantizeSpec { transpose: true, threads_per_block: 256, ..base }, false),
            ("mxfp8_bf16_swiglu_row", BlockQuantizeSpec { fused_gated_swiglu: true, ..base }, true),
            ("mxfp8_f32_row_sibling", BlockQuantizeSpec { io_dtype: ReductionIoDType::F32, ..base }, false),
        ] {
            let k = emit_block_quantize_ptx_with_facts(spec, facts).unwrap();
            eprintln!("=== CASE bquant_{lbl} blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
            let inp = if is_swiglu { &x_swiglu } else if spec.io_dtype == ReductionIoDType::F32 { &x_f32 } else { &x_bf16 };
            stream.run(load(&gpu, &k).launch(&[inp], &[&codes, &scales], &[]).unwrap()).unwrap();
        }
        let dual_k = emit_block_quantize_ptx_with_facts(
            BlockQuantizeSpec { dual_orientation: true, tiled_scales_col: true, ..base },
            facts,
        ).unwrap();
        eprintln!("=== CASE bquant_mxfp8_bf16_dual_128 blake3={} smem={} tpb={} ===", ptx_hex16(&dual_k), dual_k.smem_bytes, dual_k.threads_per_block);
        stream.run(load(&gpu, &dual_k).launch(&[&x_bf16], &[&codes, &scales, &codes2, &scales2], &[]).unwrap()).unwrap();

        if !matches!(target_sm, TargetSm::Sm90a | TargetSm::Sm80 | TargetSm::Sm86 | TargetSm::Sm89) {
            for (lbl, tr) in [("nvfp4_bf16_row_sibling", false), ("nvfp4_bf16_tr_sibling", true)] {
                let k = emit_block_quantize_ptx_with_facts(
                    BlockQuantizeSpec { format: BlockQuantFormat::NvFp4, transpose: tr, ..base },
                    facts,
                ).unwrap();
                eprintln!("=== CASE bquant_{lbl} blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
                stream.run(load(&gpu, &k).launch(&[&x_bf16], &[&fp4_codes, &fp4_scales], &[fp4_ts]).unwrap()).unwrap();
            }
        }
    }
}
