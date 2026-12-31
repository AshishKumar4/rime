use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest,
    AttentionScheduleKind, AttentionSurface, GRADIENTS_MADE, derive_attention_plan,
    emit_attention_ptx,
};
use rime_ptx::codegen::gemm::{
    GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType,
    GemmPlanRequest, GemmScaleMode, GroupedGemmSpec, Stage4GemmSpec, emit_grouped_gmm_ptx,
    emit_stage4_gemm_ptx,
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
    MhcStreamMixSpec, SinkhornSpec, StreamMixKind, TopKMaskSpec, emit_mhc_stream_mix_ptx,
    emit_sinkhorn_ptx, emit_top_k_mask_ptx,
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

fn has_suite(name: &str) -> bool {
    match std::env::var("TSIM_SUITES") {
        Ok(s) => s.split(',').any(|p| p.trim() == name || p.trim() == "all"),
        Err(_) => true,
    }
}

#[test]
fn canonical_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();

    // 1. Canonical Dense + Grouped BF16 GEMM + Attention D=64/128/256 fwd+bwd
    if has_suite("gemm_attn") {
        let dense_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 512,
            n: 512,
            k: 512,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };
        let dg = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm,
            req: dense_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
        let b = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::F32, &[512, 512]).unwrap();
        eprintln!("=== CASE gemm_dense_512 sym={} smem={} tpb={} ===", dg.symbol, dg.smem_bytes, dg.threads_per_block);
        stream.run(load(&gpu, &dg).launch(&[&a, &b], &[&y], &[]).unwrap()).unwrap();

        let grp_req = GemmPlanRequest {
            kind: GemmKernelKind::GroupedGmm,
            m: 512,
            n: 256,
            k: 256,
            groups: 4,
            ..dense_req
        };
        let gg = emit_grouped_gmm_ptx(GroupedGemmSpec {
            target_sm,
            req: grp_req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        })
        .unwrap();
        let ga = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 256]).unwrap();
        let gw = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 256, 256]).unwrap();
        let offs = gpu.from_host(&mut stream, BufferDType::S32, &[5], &[0i32, 128, 256, 384, 512]).unwrap();
        let gy = gpu.zeros(&mut stream, BufferDType::F32, &[512, 256]).unwrap();
        eprintln!("=== CASE gemm_grouped_4x128x256x256 sym={} smem={} tpb={} ===", gg.symbol, gg.smem_bytes, gg.threads_per_block);
        stream.run(load(&gpu, &gg).launch(&[&ga, &gw, &offs], &[&gy], &[]).unwrap()).unwrap();

        // Canonical Attention D=64/128/256 fwd + bwd
        const H: u64 = 2;
        const Q: u64 = 256;
        for d in [64u32, 128, 256] {
            let d64 = u64::from(d);
            let scale = Scalar::F32(((1.0 / (d as f64).sqrt()) * std::f64::consts::LOG2_E) as f32);
            let q = gpu.zeros(&mut stream, BufferDType::Bf16, &[H, Q, d64]).unwrap();
            let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[H, Q, d64]).unwrap();
            let v = gpu.zeros(&mut stream, BufferDType::Bf16, &[H, Q, d64]).unwrap();
            let dout = gpu.zeros(&mut stream, BufferDType::Bf16, &[H, Q, d64]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q, d64]).unwrap();
            let lse = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q]).unwrap();
            let tail = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q]).unwrap();
            let along = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q]).unwrap();
            let dq = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q, d64]).unwrap();
            let dk = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q, d64]).unwrap();
            let dv = gpu.zeros(&mut stream, BufferDType::F32, &[H, Q, d64]).unwrap();

            for (is_bwd, kind, dir, lbl) in [
                (false, AttentionScheduleKind::PrefillForward, AttentionDirection::Forward, "fwd"),
                (true, AttentionScheduleKind::PrefillBackward, AttentionDirection::BackwardDkvDq, "bwd"),
            ] {
                let req = AttentionPlanRequest {
                    kind,
                    dtype: MmaDType::Bf16,
                    batch: 1,
                    seq_q: Q as u32,
                    seq_kv: Q as u32,
                    num_q_heads: H as u32,
                    num_kv_heads: H as u32,
                    head_dim: d,
                    value_dim: d,
                    page_size: 0,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    has_sinks: false,
                    has_doc_ids: false,
                    accurate: false,
                    uses_pdl: false,
                    requested_block_q: 0,
                    requested_block_kv: 0,
                    requested_stages: 0,
                    requested_splits: 0,
                    keeps_probabilities: false,
                    staged_key_bytes: 0,
                    values_in_key: false,
                    makes: GRADIENTS_MADE,
                    split_grads: false,
                };
                let plan = derive_attention_plan(req, facts).unwrap();
                let ak = emit_attention_ptx(&AttentionCodegenSpec {
                    symbol: format!("rime_probe_attn_{lbl}_d{d}"),
                    target_sm,
                    direction: dir,
                    dtype: MmaDType::Bf16,
                    block_q: plan.block_q,
                    block_kv: plan.block_kv,
                    head_dim: d,
                    value_dim: d,
                    stages: plan.stages,
                    cluster_ctas: plan.cluster_ctas,
                    allow_nonportable_cluster: false,
                    uses_cta_group_2: plan.uses_cta_group_2,
                    uses_pdl: false,
                    mask: AttentionMask::Causal,
                    softcap: false,
                    gqa_ratio: 1,
                    swizzle: plan.swizzle,
                    surface: AttentionSurface::default(),
                    kv_splits: 1,
                    packed_heads: 1,
                })
                .unwrap();
                eprintln!("=== CASE attn_{lbl}_d{d} sym={} smem={} tpb={} ===", ak.symbol, ak.smem_bytes, ak.threads_per_block);
                if !is_bwd {
                    stream.run(load(&gpu, &ak).launch(&[&q, &k, &v], &[&out, &lse, &tail], &[scale]).unwrap()).unwrap();
                } else {
                    stream.run(load(&gpu, &ak).launch(&[&q, &k, &v, &dout, &lse, &tail, &along, &dq], &[&dq, &dk, &dv], &[scale]).unwrap()).unwrap();
                }
            }
        }
    }

    // 2. Canonical Recurrence D=64/128/256 fwd+bwd + packed-doc + conv1d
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
            eprintln!("=== CASE rec_cfwd_h_b{batch}_d{d} sym={} smem={} tpb={} ===", fh.symbol, fh.smem_bytes, fh.threads_per_block);
            stream.run(load(&gpu, &fh).launch(&[&k, &w, &u, &g], &[&h_c, &vn], &[]).unwrap()).unwrap();

            let bd = emit_recurrence_chunk_bwd_dq_dh_ptx(mk(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
            eprintln!("=== CASE rec_cbwd_dqdh_b{batch}_d{d} sym={} smem={} tpb={} ===", bd.symbol, bd.smem_bytes, bd.threads_per_block);
            stream.run(load(&gpu, &bd).launch(&[&q, &k, &do_b, &w, &g], &[&h_c, &dh0, &vn], &[]).unwrap()).unwrap();
        }
        // Packed-doc D=128 (exercises 4D TMA on requested_chunks > 0) + ChunkFwdWu/O/WuBwd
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
            eprintln!("=== CASE rec_packed_cfwd_wu_d128 sym={} smem={} tpb={} ===", pwu.symbol, pwu.smem_bytes, pwu.threads_per_block);
            stream.run(load(&gpu, &pwu).launch(&[&k, &v, &beta, &g, &ctable], &[&w, &u, &tmat], &[]).unwrap()).unwrap();

            let ph = emit_recurrence_chunk_fwd_h_ptx(mkp(RecurrenceKernelKind::ChunkState)).unwrap();
            eprintln!("=== CASE rec_packed_cfwd_h_d128 sym={} smem={} tpb={} ===", ph.symbol, ph.smem_bytes, ph.threads_per_block);
            stream.run(load(&gpu, &ph).launch(&[&k, &w, &u, &g, &ctable], &[&h_c, &vn], &[]).unwrap()).unwrap();

            let po = emit_recurrence_chunk_fwd_o_ptx(mkp(RecurrenceKernelKind::ChunkOutput)).unwrap();
            eprintln!("=== CASE rec_packed_cfwd_o_d128 sym={} smem={} tpb={} ===", po.symbol, po.smem_bytes, po.threads_per_block);
            stream.run(load(&gpu, &po).launch(&[&q, &k, &vn, &h_c, &g, &ctable], &[&out], &[]).unwrap()).unwrap();

            let pdq = emit_recurrence_chunk_bwd_dq_dh_ptx(mkp(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
            eprintln!("=== CASE rec_packed_cbwd_dqdh_d128 sym={} smem={} tpb={} ===", pdq.symbol, pdq.smem_bytes, pdq.threads_per_block);
            stream.run(load(&gpu, &pdq).launch(&[&q, &k, &out, &w, &g, &ctable], &[&h_c, &dh0, &vn], &[]).unwrap()).unwrap();

            let pwub = emit_recurrence_chunk_wu_bwd_ptx(mkp(RecurrenceKernelKind::ChunkIntra)).unwrap();
            eprintln!("=== CASE rec_packed_cwu_bwd_d128 sym={} smem={} tpb={} ===", pwub.symbol, pwub.smem_bytes, pwub.threads_per_block);
            stream.run(load(&gpu, &pwub).launch(&[&k, &v, &beta, &g, &tmat, &w, &u, &ctable], &[&dk_o, &dv_o, &db_o, &dg_o], &[]).unwrap()).unwrap();
        }
        // Conv1d fwd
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
            eprintln!("=== CASE rec_conv1d_fwd_c2560 sym={} smem={} tpb={} ===", cf.symbol, cf.smem_bytes, cf.threads_per_block);
            stream.run(load(&gpu, &cf).launch(&[&x, &w], &[&y], &[]).unwrap()).unwrap();
            let _ = emit_depthwise_conv1d_bwd_ptx(DepthwiseConv1dSpec::whole(
                target_sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest { kind: RecurrenceKernelKind::DepthwiseConv1dBwd, ..req },
            ));
        }
    }

    // 3. TopKMask radix
    if has_suite("topk") {
        let (rows, cols) = (4usize, 4096usize);
        let logits_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 2654435761usize) >> 16) % 1009) as f32 * 0.01 - 5.0)
            .collect();
        let logits_bf16: Vec<u16> = logits_f32.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        let x_f32 = gpu.from_host(&mut stream, BufferDType::F32, &[rows as u64, cols as u64], &logits_f32).unwrap();
        let x_bf16 = gpu.from_host(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64], &logits_bf16).unwrap();
        let keep = gpu.from_host(&mut stream, BufferDType::U8, &[rows as u64, cols as u64], &vec![1u8; rows * cols]).unwrap();
        let out_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[rows as u64, cols as u64]).unwrap();
        let out_bf16 = gpu.zeros(&mut stream, BufferDType::Bf16, &[rows as u64, cols as u64]).unwrap();
        let mut tlist = vec![128u32, 256, 512];
        if std::env::var("TSIM_TOPK_1024").is_ok() {
            tlist.push(1024);
        }
        for &tpb in &tlist {
            for (dt, x_buf, o_buf, dtag) in [
                (ReductionIoDType::F32, &x_f32, &out_f32, "f32"),
                (ReductionIoDType::Bf16, &x_bf16, &out_bf16, "bf16"),
            ] {
                for has_keep in [false, true] {
                    if tpb == 1024 && (dt == ReductionIoDType::Bf16 || has_keep) {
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
                    eprintln!("=== CASE topk_radix_{dtag}_k64_keep{}_t{tpb} sym={} smem={} tpb={} ===", u8::from(has_keep), tk.symbol, tk.smem_bytes, tk.threads_per_block);
                    if has_keep {
                        stream.run(load(&gpu, &tk).launch(&[x_buf, &keep], &[o_buf], &[]).unwrap()).unwrap();
                    } else {
                        stream.run(load(&gpu, &tk).launch(&[x_buf], &[o_buf], &[]).unwrap()).unwrap();
                    }
                }
            }
        }
    }

    // 4. Sinkhorn + MhcStreamMix baseline (shared across parent & head)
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
                eprintln!("=== CASE sinkhorn_{lbl}_h{dim} sym={} smem={} tpb={} ===", sk.symbol, sk.smem_bytes, sk.threads_per_block);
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
                    eprintln!("=== CASE {ktag}_{lbl}_s{s} sym={} smem={} tpb={} ===", mk.symbol, mk.smem_bytes, mk.threads_per_block);
                    if backward {
                        stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate], &[&out, &dbr], &[]).unwrap()).unwrap();
                    } else {
                        stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate, &br], &[&out], &[]).unwrap()).unwrap();
                    }
                }
            }
        }
    }
}
