use std::path::PathBuf;

use rime_facts::TargetSm;
use rime_ptx::codegen::abi::{ScratchFactor, compute_ptx_blake3, decode_formal_abi};
use rime_ptx::codegen::hooks::{Binary, Builder, Dtype, Index, Unary};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::chunk_bwd::emit_recurrence_chunk_bwd_wy_key_ptx;
use rime_ptx::codegen::recurrence::chunk_fwd::{
    emit_recurrence_chunk_fwd_h_ptx, emit_recurrence_chunk_fwd_o_ptx,
    emit_recurrence_chunk_fwd_wu_ptx, emit_recurrence_chunk_wu_bwd_ptx,
};
use rime_ptx::codegen::recurrence::conv1d::{DepthwiseConv1dSpec, emit_depthwise_conv1d_bwd_ptx};
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, RecurrenceKernelKind, RecurrencePlanRequest,
    emit_recurrence_chunk_bwd_dq_dh_ptx,
};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::gated_read::{
    GatedReadHooks, GatedReadSpec, emit_gated_read_ptx_with_facts,
};
use rime_ptx::codegen::rows::norm::{emit_row_norm_bwd_ptx, emit_row_norm_fwd_ptx};
use rime_ptx::codegen::rows::plan::{
    GateActivation, GateForm, GatherRowKind, GatherRowSpec, MhcCollapsedNormSpec, MhcStreamMixSpec,
    ResidualMode, RowNormEpilogue, RowNormKind, RowNormSpec, StreamMixKind,
};
use rime_ptx::codegen::rows::pointwise::{
    MhcStreamMixOptions, emit_mhc_collapsed_norm_ptx_with_facts,
    emit_mhc_stream_mix_ptx_with_options,
};
use rime_ptx::codegen::rows::quantize::emit_gather_row_ptx;
use rime_ptx::codegen::rows::row_map::{RowMapOut, RowMapSpec, emit_row_map_ptx_with_facts};
use rime_runtime::{BufferDType, Gpu, Kernel, Scalar, Step, Stream};

fn device() -> (Gpu, Stream, TargetSm, &'static str) {
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let (target, tag) = match gpu.context().compute_capability().unwrap() {
        (8, _) => (TargetSm::Sm80, "a100"),
        (9, 0) => (TargetSm::Sm90a, "h100"),
        (10, 0) => (TargetSm::Sm100a, "b200"),
        (10, 3) => (TargetSm::Sm103a, "b300"),
        (12, 0) => (TargetSm::Sm120a, "rtx50"),
        other => panic!("unsupported CC {other:?}"),
    };
    (gpu, stream, target, tag)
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

fn maybe_dump_ptx(name: &str, ptx_text: &str) {
    if let Ok(dir) = std::env::var("PTX_SAVE_DIR")
        && !dir.is_empty()
    {
        let p = PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&p);
        std::fs::write(p.join(format!("{name}.ptx")), ptx_text).unwrap();
    }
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
fn b300_waterfall_tsim_probe() {
    let (gpu, mut stream, target_sm, gpu_tag) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();

    // --- 1. Chunked GDN (PerHead) + KDA (PerKeyDim) recurrence (all 6 stages) ---
    let rec_configs: &[(&str, u64, u64, u64, u64, u64, DecayKind, bool, bool)] = &[
        ("gdn_b1_t512_d128_tape", 1, 512, 16, 32, 128, DecayKind::PerHead, false, true),
        ("gdn_b1_t512_d128_se", 1, 512, 16, 32, 128, DecayKind::PerHead, true, true),
        ("gdn_b1_t256_d256", 1, 256, 8, 16, 256, DecayKind::PerHead, false, false),
        ("kda_b1_t256_d128", 1, 256, 16, 16, 128, DecayKind::PerKeyDim, false, true),
    ];
    for &(cfg_tag, b, t, hk, hv, d, decay, step_exp, token_tape) in rec_configs {
        let nc = t / 64;
        let mk_spec = |kind| ChunkRecurrenceBwdSpec {
            requested_key_heads: hk as u32,
            step_exponents: step_exp,
            token_tape,
            ..ChunkRecurrenceBwdSpec::plain(
                target_sm,
                ReductionIoDType::Bf16,
                RecurrencePlanRequest {
                    kind,
                    dtype: MmaDType::Bf16,
                    decay,
                    delta_rule: true,
                    batch: b as u32,
                    seq_len: t as u32,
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
        let stages: &[(&str, u8)] = if step_exp {
            &[("cfwd_h", 1)]
        } else if cfg_tag.contains("d256") {
            &[("cfwd_h", 1), ("cfwd_o", 2), ("cbwd_dqdh", 3), ("cbwd_wykey", 4)]
        } else {
            &[
                ("cfwd_wu", 0), ("cfwd_h", 1), ("cfwd_o", 2),
                ("cbwd_dqdh", 3), ("cbwd_wykey", 4), ("cwu_bwd", 5),
            ]
        };
        for &(stag, code) in stages {
            let name = format!("rec_{cfg_tag}_{stag}");
            if !want_case(&name) {
                continue;
            }
            let kern = match code {
                0 => emit_recurrence_chunk_fwd_wu_ptx(mk_spec(RecurrenceKernelKind::ChunkIntra)).unwrap(),
                1 => emit_recurrence_chunk_fwd_h_ptx(mk_spec(RecurrenceKernelKind::ChunkState)).unwrap(),
                2 => emit_recurrence_chunk_fwd_o_ptx(mk_spec(RecurrenceKernelKind::ChunkOutput)).unwrap(),
                3 => emit_recurrence_chunk_bwd_dq_dh_ptx(mk_spec(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap(),
                4 => emit_recurrence_chunk_bwd_wy_key_ptx(mk_spec(RecurrenceKernelKind::ChunkBwdWyKey)).unwrap(),
                _ => emit_recurrence_chunk_wu_bwd_ptx(mk_spec(RecurrenceKernelKind::ChunkIntra)).unwrap(),
            };
            let h = ptx_hex16(&kern);
            maybe_dump_ptx(&name, &kern.ptx_text);
            if dump_only() {
                eprintln!("HASH {name} blake3={h} smem={} tpb={}", kern.smem_bytes, kern.threads_per_block);
                continue;
            }
            eprintln!("=== CASE {name} blake3={h} smem={} tpb={} ===", kern.smem_bytes, kern.threads_per_block);
            let q = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hk, d]).unwrap();
            let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hk, d]).unwrap();
            let v = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let beta = gpu.zeros(&mut stream, BufferDType::F32, &[b, t, hv]).unwrap();
            let g_shape: Vec<u64> = if decay == DecayKind::PerKeyDim {
                vec![b, t, hv, d]
            } else {
                vec![b, t, hv]
            };
            let g = gpu.zeros(&mut stream, BufferDType::F32, &g_shape).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let u = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let tape_dt = if token_tape { BufferDType::Bf16 } else { BufferDType::F32 };
            let h_c = gpu.zeros(&mut stream, tape_dt, &[b, hv, nc, d, d]).unwrap();
            let dh_c = gpu.zeros(&mut stream, tape_dt, &[b, hv, nc, d, d]).unwrap();
            let dh0 = gpu.zeros(&mut stream, BufferDType::F32, &[b, hv, d, d]).unwrap();
            let vn = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let tmat = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, 64]).unwrap();
            let dk_o = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let dv_o = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let dq_o = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let dw_o = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, t, hv, d]).unwrap();
            let db_o = gpu.zeros(&mut stream, BufferDType::F32, &[b, t, hv]).unwrap();
            let dg_o = gpu.zeros(&mut stream, BufferDType::F32, &g_shape).unwrap();
            match code {
                0 => stream.run(load(&gpu, &kern).launch(&[&k, &v, &beta, &g], &[&w, &u, &tmat], &[]).unwrap()).unwrap(),
                1 => stream.run(load(&gpu, &kern).launch(&[&k, &w, &u, &g], &[&h_c, &vn], &[]).unwrap()).unwrap(),
                2 => stream.run(load(&gpu, &kern).launch(&[&q, &k, &vn, &h_c, &g], &[&out], &[]).unwrap()).unwrap(),
                3 => stream.run(load(&gpu, &kern).launch(&[&q, &k, &out, &w, &g], &[&dh_c, &dh0, &dv_o], &[]).unwrap()).unwrap(),
                4 => stream.run(load(&gpu, &kern).launch(&[&q, &k, &vn, &out, &h_c, &dh_c, &dv_o, &g], &[&dq_o, &dk_o, &dw_o, &dg_o], &[]).unwrap()).unwrap(),
                _ => stream.run(load(&gpu, &kern).launch(&[&k, &v, &beta, &g, &tmat, &dw_o, &u], &[&dk_o, &dv_o, &db_o, &dg_o], &[]).unwrap()).unwrap(),
            }
        }
    }

    // --- 2. Conv1d backward ---
    if want_case("rec_conv1d_bwd_c2560") {
        let (b, t, c, k) = (2u64, 256u64, 2560u64, 4u64);
        let req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::DepthwiseConv1dBwd,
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
        let cb = emit_depthwise_conv1d_bwd_ptx(DepthwiseConv1dSpec::whole(target_sm, ReductionIoDType::Bf16, req)).unwrap();
        let h = ptx_hex16(&cb);
        maybe_dump_ptx("rec_conv1d_bwd_c2560", &cb.ptx_text);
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
            step.launch_with_scratch(&kern, &args, &rets, &scratch, &[]).unwrap();
            let mut graph = gpu.compile(&mut stream, step).unwrap();
            stream.replay(&mut graph).unwrap();
            stream.synchronize().unwrap();
        }
    }

    // --- 3. Rows: row_map (Row+RowSums), RMSNorm fwd/bwd, GatherSum/GatherDot ---
    let (r, c) = (128u64, 2560u64);
    if want_case("rows_rowmap_mixed_rowsums_d2560") {
        let prog = {
            let mut b = Builder::new(0);
            let x = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let dy = b.side(Dtype::Bf16, Index::ELEMENT).unwrap();
            let sx = b.unary(Unary::Silu, x).unwrap();
            let dx = b.binary(Binary::Mul, dy, sx).unwrap();
            let prod = b.binary(Binary::Mul, dy, x).unwrap();
            b.output(dx, Dtype::Bf16).unwrap();
            b.output(prod, Dtype::F32).unwrap();
            b.finish().unwrap()
        };
        let rk = emit_row_map_ptx_with_facts(
            RowMapSpec { target_sm, accurate: false, uses_pdl: false, threads_per_block: 0, row_width_hint: c as u32 },
            &prog,
            &[RowMapOut::Row(Dtype::Bf16), RowMapOut::RowSums { count: 1, dtype: Dtype::F32 }],
            facts,
        ).unwrap();
        let h = ptx_hex16(&rk);
        maybe_dump_ptx("rows_rowmap_mixed_rowsums_d2560", &rk.ptx_text);
        if dump_only() {
            eprintln!("HASH rows_rowmap_mixed_rowsums_d2560 blake3={h} smem={} tpb={}", rk.smem_bytes, rk.threads_per_block);
        } else {
            eprintln!("=== CASE rows_rowmap_mixed_rowsums_d2560 blake3={h} smem={} tpb={} ===", rk.smem_bytes, rk.threads_per_block);
            let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dy = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dx = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let rs = gpu.zeros(&mut stream, BufferDType::F32, &[r, 1]).unwrap();
            stream.run(load(&gpu, &rk).launch(&[&x, &dy], &[&dx, &rs], &[]).unwrap()).unwrap();
        }
    }

    let base_norm = RowNormSpec {
        target_sm,
        kind: RowNormKind::RmsNorm,
        io_dtype: ReductionIoDType::Bf16,
        residual: ResidualMode::None,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: true,
        has_bias: false,
        weight_offset: false,
        after_cast: false,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        inject_group_size: 1,
        has_stream_cotangent: false,
        accurate: false,
        uses_pdl: false,
        threads_per_block: 0,
        row_width_hint: c as u32,
    };
    if want_case("rows_rmsnorm_fwd_plain_d2560") {
        let nk = emit_row_norm_fwd_ptx(base_norm).unwrap();
        let h = ptx_hex16(&nk);
        maybe_dump_ptx("rows_rmsnorm_fwd_plain_d2560", &nk.ptx_text);
        if dump_only() {
            eprintln!("HASH rows_rmsnorm_fwd_plain_d2560 blake3={h} smem={} tpb={}", nk.smem_bytes, nk.threads_per_block);
        } else {
            eprintln!("=== CASE rows_rmsnorm_fwd_plain_d2560 blake3={h} smem={} tpb={} ===", nk.smem_bytes, nk.threads_per_block);
            let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[c]).unwrap();
            let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let inv = gpu.zeros(&mut stream, BufferDType::F32, &[r]).unwrap();
            stream.run(load(&gpu, &nk).launch(&[&x, &w], &[&y, &inv], &[Scalar::F32(1e-5)]).unwrap()).unwrap();
        }
    }
    for (tag, spec) in [
        ("rows_rmsnorm_bwd_plain_d2560", base_norm),
        ("rows_rmsnorm_bwd_stream_cot_d2560", RowNormSpec { has_stream_cotangent: true, ..base_norm }),
    ] {
        if !want_case(tag) {
            continue;
        }
        let nk = emit_row_norm_bwd_ptx(spec).unwrap();
        let h = ptx_hex16(&nk);
        maybe_dump_ptx(tag, &nk.ptx_text);
        if dump_only() {
            eprintln!("HASH {tag} blake3={h} smem={} tpb={}", nk.smem_bytes, nk.threads_per_block);
        } else {
            eprintln!("=== CASE {tag} blake3={h} smem={} tpb={} ===", nk.smem_bytes, nk.threads_per_block);
            let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dy = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let inv = gpu.zeros(&mut stream, BufferDType::F32, &[r]).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[c]).unwrap();
            let ds = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dx = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dw = gpu.zeros(&mut stream, BufferDType::F32, &[r, c]).unwrap();
            if spec.has_stream_cotangent {
                stream.run(load(&gpu, &nk).launch(&[&x, &dy, &inv, &w, &ds], &[&dx, &dw], &[]).unwrap()).unwrap();
            } else {
                stream.run(load(&gpu, &nk).launch(&[&x, &dy, &inv, &w], &[&dx, &dw], &[]).unwrap()).unwrap();
            }
        }
    }
    for (tag, kind, routes, out_dt) in [
        ("rows_gather_sum_k4_d2560", GatherRowKind::GatherSum, 4u32, ReductionIoDType::Bf16),
        ("rows_gather_sum_k8_d2560", GatherRowKind::GatherSum, 8u32, ReductionIoDType::Bf16),
        ("rows_gather_dot_k8_d2560", GatherRowKind::GatherDot, 8u32, ReductionIoDType::F32),
    ] {
        if !want_case(tag) {
            continue;
        }
        let gk = emit_gather_row_ptx(GatherRowSpec {
            target_sm,
            io_dtype: ReductionIoDType::Bf16,
            out_dtype: out_dt,
            kind,
            routes,
            has_weights: matches!(kind, GatherRowKind::GatherSum),
            has_initial: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: c as u32,
        }).unwrap();
        let h = ptx_hex16(&gk);
        maybe_dump_ptx(tag, &gk.ptx_text);
        if dump_only() {
            eprintln!("HASH {tag} blake3={h} smem={} tpb={}", gk.smem_bytes, gk.threads_per_block);
            continue;
        }
        eprintln!("=== CASE {tag} blake3={h} smem={} tpb={} ===", gk.smem_bytes, gk.threads_per_block);
        let rows_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
        let tbl = gpu.zeros(&mut stream, BufferDType::S32, &[r, u64::from(routes)]).unwrap();
        if matches!(kind, GatherRowKind::GatherDot) {
            let against = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(routes)]).unwrap();
            stream.run(load(&gpu, &gk).launch(&[&rows_buf, &tbl, &against], &[&out], &[]).unwrap()).unwrap();
        } else {
            let wgt = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(routes)]).unwrap();
            let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            stream.run(load(&gpu, &gk).launch(&[&rows_buf, &tbl, &wgt], &[&out], &[]).unwrap()).unwrap();
        }
    }

    // --- 3b. Collapsed TiledProgram Row families: MhcStreamMix, GatedRead, MhcCollapsedNorm ---
    for &(tag, bwd, pg) in &[
        ("rows_mhcmix_s4_fwd_d2560", false, false),
        ("rows_mhcmix_s4_bwd_pg_d2560", true, true),
    ] {
        if !want_case(tag) {
            continue;
        }
        let mk = emit_mhc_stream_mix_ptx_with_options(
            MhcStreamMixSpec {
                target_sm,
                io_dtype: ReductionIoDType::Bf16,
                branch_dtype: ReductionIoDType::Bf16,
                kind: StreamMixKind::MhcResidualMix,
                streams: 4,
                backward: bwd,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: c as u32,
            },
            MhcStreamMixOptions { emit_param_grads: pg, ..Default::default() },
            facts,
        )
        .unwrap();
        let h = ptx_hex16(&mk);
        maybe_dump_ptx(tag, &mk.ptx_text);
        if dump_only() {
            eprintln!("HASH {tag} blake3={h} smem={} tpb={}", mk.smem_bytes, mk.threads_per_block);
            continue;
        }
        eprintln!("=== CASE {tag} blake3={h} smem={} tpb={} ===", mk.smem_bytes, mk.threads_per_block);
        let lanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
        let mix = gpu.zeros(&mut stream, BufferDType::F32, &[r, 16]).unwrap();
        let rate = gpu.zeros(&mut stream, BufferDType::F32, &[r, 4]).unwrap();
        let br = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
        if !bwd {
            let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
            stream.run(load(&gpu, &mk).launch(&[&lanes, &mix, &rate, &br], &[&out], &[]).unwrap()).unwrap();
        } else {
            let dout = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
            let dl = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
            let dbr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dm = gpu.zeros(&mut stream, BufferDType::F32, &[r, 16]).unwrap();
            let dr = gpu.zeros(&mut stream, BufferDType::F32, &[r, 4]).unwrap();
            stream
                .run(load(&gpu, &mk).launch(&[&dout, &mix, &rate, &lanes, &br], &[&dl, &dbr, &dm, &dr], &[]).unwrap())
                .unwrap();
        }
    }
    for &(tag, bwd) in &[("rows_gated_read_w4_fwd_d2560", false), ("rows_gated_read_w4_bwd_d2560", true)] {
        if !want_case(tag) {
            continue;
        }
        let gk = emit_gated_read_ptx_with_facts(
            GatedReadSpec {
                target_sm,
                io_dtype: ReductionIoDType::Bf16,
                up_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                ways: 4,
                run_cols: 0,
                backward: bwd,
                has_other: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: c as u32,
            },
            GatedReadHooks::default(),
            facts,
        )
        .unwrap();
        let h = ptx_hex16(&gk);
        maybe_dump_ptx(tag, &gk.ptx_text);
        if dump_only() {
            eprintln!("HASH {tag} blake3={h} smem={} tpb={}", gk.smem_bytes, gk.threads_per_block);
            continue;
        }
        eprintln!("=== CASE {tag} blake3={h} smem={} tpb={} ===", gk.smem_bytes, gk.threads_per_block);
        let up = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
        let st = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
        if !bwd {
            let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            stream.run(load(&gpu, &gk).launch(&[&up, &st], &[&out], &[]).unwrap()).unwrap();
        } else {
            let dr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let dup = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
            let dst = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
            stream.run(load(&gpu, &gk).launch(&[&up, &st, &dr], &[&dup, &dst], &[]).unwrap()).unwrap();
        }
    }
    if want_case("rows_mhc_collapsed_s4_fwd_d2560") {
        let mk = emit_mhc_collapsed_norm_ptx_with_facts(
            MhcCollapsedNormSpec {
                target_sm,
                io_dtype: ReductionIoDType::Bf16,
                streams: 4,
                has_weight: true,
                weight_offset: false,
                after_cast: false,
                backward: false,
                has_read_cotangent: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: c as u32,
            },
            facts,
        )
        .unwrap();
        let h = ptx_hex16(&mk);
        maybe_dump_ptx("rows_mhc_collapsed_s4_fwd_d2560", &mk.ptx_text);
        if dump_only() {
            eprintln!("HASH rows_mhc_collapsed_s4_fwd_d2560 blake3={h} smem={} tpb={}", mk.smem_bytes, mk.threads_per_block);
        } else {
            eprintln!("=== CASE rows_mhc_collapsed_s4_fwd_d2560 blake3={h} smem={} tpb={} ===", mk.smem_bytes, mk.threads_per_block);
            let st = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, 4 * c]).unwrap();
            let pre = gpu.zeros(&mut stream, BufferDType::F32, &[r, 4]).unwrap();
            let w = gpu.zeros(&mut stream, BufferDType::Bf16, &[c]).unwrap();
            let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let rd = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, c]).unwrap();
            let msq = gpu.zeros(&mut stream, BufferDType::F32, &[r]).unwrap();
            stream
                .run(load(&gpu, &mk).launch(&[&st, &pre, &w], &[&y, &rd, &msq], &[Scalar::F32(1e-6)]).unwrap())
                .unwrap();
        }
    }

    // --- 4. Cross-template fused_dag cases dumped by dump_fused_ptx.rs ---
    if let Ok(fused_root) = std::env::var("FUSED_DUMP_DIR")
        && !fused_root.is_empty()
    {
        let dir = PathBuf::from(fused_root).join(gpu_tag);
        let cases: Vec<(&str, Vec<(BufferDType, Vec<u64>)>, Vec<(BufferDType, Vec<u64>)>)> = vec![
            ("fused_gemm_chain",
                vec![(BufferDType::Bf16, vec![128, 64]), (BufferDType::Bf16, vec![64, 64]), (BufferDType::Bf16, vec![64, 64])],
                vec![(BufferDType::F32, vec![128, 64])]),
            ("fused_gemm_silu_gemm",
                vec![(BufferDType::Bf16, vec![128, 64]), (BufferDType::Bf16, vec![64, 64]), (BufferDType::Bf16, vec![64, 64])],
                vec![(BufferDType::Bf16, vec![128, 64])]),
            ("fused_rms_gemm",
                vec![(BufferDType::Bf16, vec![128, 64]), (BufferDType::Bf16, vec![64]), (BufferDType::Bf16, vec![64, 64])],
                vec![(BufferDType::Bf16, vec![128, 64])]),
            ("fused_attn_gemm_64",
                vec![(BufferDType::Bf16, vec![1, 64, 2, 64]), (BufferDType::Bf16, vec![1, 64, 2, 64]), (BufferDType::Bf16, vec![1, 64, 2, 64]), (BufferDType::Bf16, vec![128, 64])],
                vec![(BufferDType::F32, vec![64, 64])]),
            ("fused_attn_gemm_128",
                vec![(BufferDType::Bf16, vec![1, 128, 2, 64]), (BufferDType::Bf16, vec![1, 128, 2, 64]), (BufferDType::Bf16, vec![1, 128, 2, 64]), (BufferDType::Bf16, vec![128, 64])],
                vec![(BufferDType::F32, vec![128, 64])]),
            ("fused_chunk_o_gemm",
                vec![(BufferDType::Bf16, vec![1, 128, 1, 64]), (BufferDType::Bf16, vec![1, 128, 1, 64]), (BufferDType::Bf16, vec![1, 128, 1, 64]), (BufferDType::F32, vec![1, 1, 2, 64, 64]), (BufferDType::F32, vec![1, 128, 1]), (BufferDType::Bf16, vec![64, 64])],
                vec![(BufferDType::F32, vec![128, 64])]),
        ];
        for (name, in_specs, out_specs) in &cases {
            if !want_case(name) {
                continue;
            }
            let ptx_text = std::fs::read_to_string(dir.join(format!("{name}.ptx"))).unwrap();
            let abi_bytes = std::fs::read(dir.join(format!("{name}.abi"))).unwrap();
            let sym = std::fs::read_to_string(dir.join(format!("{name}.sym"))).unwrap();
            let abi = decode_formal_abi(&abi_bytes).unwrap();
            let h = compute_ptx_blake3(&ptx_text);
            let hex: String = h[..8].iter().map(|b| format!("{b:02x}")).collect();
            maybe_dump_ptx(name, &ptx_text);
            if dump_only() {
                eprintln!("HASH {name} blake3={hex} smem={} tpb={}", abi.smem_bytes, abi.required_block[0]);
                continue;
            }
            eprintln!("=== CASE {name} blake3={hex} smem={} tpb={} ===", abi.smem_bytes, abi.required_block[0]);
            let kern = unsafe { Kernel::load_ptx(&gpu, &ptx_text, sym.trim(), &abi, target_sm) }.unwrap();
            let ins: Vec<_> = in_specs.iter().map(|(dt, sh)| gpu.zeros(&mut stream, *dt, sh).unwrap()).collect();
            let outs: Vec<_> = out_specs.iter().map(|(dt, sh)| gpu.zeros(&mut stream, *dt, sh).unwrap()).collect();
            let in_refs: Vec<_> = ins.iter().collect();
            let out_refs: Vec<_> = outs.iter().collect();
            stream.run(kern.launch(&in_refs, &out_refs, &[]).unwrap()).unwrap();
        }
    }
}
