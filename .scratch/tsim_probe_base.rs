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
use rime_ptx::codegen::hooks::{Builder, Dtype as HookDtype};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::chain::{RowChainReduce, RowChainSpec, emit_row_chain_ptx_with_facts};
use rime_ptx::codegen::rows::plan::{BlockQuantFormat, BlockQuantizeSpec};
use rime_ptx::codegen::rows::quantize::emit_block_quantize_ptx_with_facts;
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
fn rows_and_tile128_base_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();

    if has_suite("gemm_attn") {
        let dense_req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: 512, n: 512, k: 512, groups: 1,
            accumulate: false, tiled_scales: false, persistent: true,
            uses_pdl: false, uses_clc: false, accurate: false,
            requested_tile_m: 0, requested_tile_n: 0, requested_tile_k: 0,
            requested_stages: 0, requested_splits: 0,
        };
        let dg = emit_stage4_gemm_ptx(Stage4GemmSpec {
            target_sm, req: dense_req, b_kn: false, b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false, round_pre_act: false,
        }).unwrap();
        let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
        let b = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::F32, &[512, 512]).unwrap();
        eprintln!("=== CASE gemm_dense_512 sym={} smem={} tpb={} ===", dg.symbol, dg.smem_bytes, dg.threads_per_block);
        stream.run(load(&gpu, &dg).launch(&[&a, &b], &[&y], &[]).unwrap()).unwrap();

        let gg = emit_grouped_gmm_ptx(GroupedGemmSpec {
            target_sm,
            req: GemmPlanRequest { kind: GemmKernelKind::GroupedGmm, m: 512, n: 256, k: 256, groups: 4, ..dense_req },
            b_kn: false, b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false, round_pre_act: false,
        }).unwrap();
        let ga = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 256]).unwrap();
        let gw = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 256, 256]).unwrap();
        let offs = gpu.from_host(&mut stream, BufferDType::S32, &[5], &[0i32, 128, 256, 384, 512]).unwrap();
        let gy = gpu.zeros(&mut stream, BufferDType::F32, &[512, 256]).unwrap();
        eprintln!("=== CASE gemm_grouped_4x128x256x256 sym={} smem={} tpb={} ===", gg.symbol, gg.smem_bytes, gg.threads_per_block);
        stream.run(load(&gpu, &gg).launch(&[&ga, &gw, &offs], &[&gy], &[]).unwrap()).unwrap();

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
                    kind, dtype: MmaDType::Bf16, batch: 1, seq_q: Q as u32, seq_kv: Q as u32,
                    num_q_heads: H as u32, num_kv_heads: H as u32, head_dim: d, value_dim: d,
                    page_size: 0, mask: AttentionMask::Causal, softcap: false, has_sinks: false,
                    has_doc_ids: false, accurate: false, uses_pdl: false,
                    requested_block_q: 0, requested_block_kv: 0, requested_stages: 0,
                    requested_splits: 0, keeps_probabilities: false, staged_key_bytes: 0,
                    values_in_key: false, makes: GRADIENTS_MADE, split_grads: false,
                };
                let plan = derive_attention_plan(req, facts).unwrap();
                let ak = emit_attention_ptx(&AttentionCodegenSpec {
                    symbol: format!("rime_probe_attn_{lbl}_d{d}"),
                    target_sm, direction: dir, dtype: MmaDType::Bf16,
                    block_q: plan.block_q, block_kv: plan.block_kv, head_dim: d, value_dim: d,
                    stages: plan.stages, cluster_ctas: plan.cluster_ctas,
                    allow_nonportable_cluster: false, uses_cta_group_2: plan.uses_cta_group_2,
                    uses_pdl: false, mask: AttentionMask::Causal, softcap: false, gqa_ratio: 1,
                    swizzle: plan.swizzle, surface: AttentionSurface::default(),
                    kv_splits: 1, packed_heads: 1,
                }).unwrap();
                eprintln!("=== CASE attn_{lbl}_d{d} sym={} smem={} tpb={} ===", ak.symbol, ak.smem_bytes, ak.threads_per_block);
                if !is_bwd {
                    stream.run(load(&gpu, &ak).launch(&[&q, &k, &v], &[&out, &lse, &tail], &[scale]).unwrap()).unwrap();
                } else {
                    stream.run(load(&gpu, &ak).launch(&[&q, &k, &v, &dout, &lse, &tail, &along, &dq], &[&dq, &dk, &dv], &[scale]).unwrap()).unwrap();
                }
            }
        }
    }

    if has_suite("rows_base") {
        let mut pre_b = Builder::new(1);
        let x = pre_b.lane(0).unwrap();
        pre_b.output(x, HookDtype::F32).unwrap();
        let pre = pre_b.finish().unwrap();

        let mut post_b = Builder::new(3);
        let nrm = post_b.lane(0).unwrap();
        post_b.output(nrm, HookDtype::Bf16).unwrap();
        let post = post_b.finish().unwrap();

        let x_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 512]).unwrap();
        let y_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 512]).unwrap();
        for (reduce, tag) in [
            (RowChainReduce::RmsNorm, "rmsnorm"),
            (RowChainReduce::LayerNorm, "layernorm"),
            (RowChainReduce::Softmax, "softmax"),
            (RowChainReduce::Sum, "sum"),
        ] {
            let ck = emit_row_chain_ptx_with_facts(
                RowChainSpec {
                    target_sm, io_dtype: ReductionIoDType::Bf16, out_dtype: ReductionIoDType::Bf16,
                    reduce, num_sides: 0, num_aux_outs: 0, eps_bits: 1e-5f32.to_bits(),
                    accurate: false, uses_pdl: false, threads_per_block: 128, row_width_hint: 512,
                },
                &pre, &post, facts,
            ).unwrap();
            eprintln!("=== CASE row_chain_{tag}_64x512 sym={} smem={} tpb={} ===", ck.symbol, ck.smem_bytes, ck.threads_per_block);
            stream.run(load(&gpu, &ck).launch(&[&x_buf], &[&y_buf], &[]).unwrap()).unwrap();
        }
    }

    if has_suite("bquant") {
        let x_bf16 = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
        let x_swiglu = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 1024]).unwrap();
        let x_f32 = gpu.zeros(&mut stream, BufferDType::F32, &[512, 512]).unwrap();
        let codes = gpu.zeros(&mut stream, BufferDType::U8, &[512, 512]).unwrap();
        let codes2 = gpu.zeros(&mut stream, BufferDType::U8, &[512, 512]).unwrap();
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
            ("mxfp8_bf16_swiglu_tr", BlockQuantizeSpec { transpose: true, fused_gated_swiglu: true, ..base }, true),
            ("mxfp8_f32_row_sibling", BlockQuantizeSpec { io_dtype: ReductionIoDType::F32, ..base }, false),
        ] {
            let k = emit_block_quantize_ptx_with_facts(spec, facts).unwrap();
            eprintln!("=== CASE bquant_{lbl} sym={} smem={} tpb={} ===", k.symbol, k.smem_bytes, k.threads_per_block);
            let inp = if is_swiglu { &x_swiglu } else if spec.io_dtype == ReductionIoDType::F32 { &x_f32 } else { &x_bf16 };
            stream.run(load(&gpu, &k).launch(&[inp], &[&codes, &scales], &[]).unwrap()).unwrap();
        }
        let dual_k = emit_block_quantize_ptx_with_facts(
            BlockQuantizeSpec { dual_orientation: true, tiled_scales_col: true, ..base },
            facts,
        ).unwrap();
        eprintln!("=== CASE bquant_mxfp8_bf16_dual_128 sym={} smem={} tpb={} ===", dual_k.symbol, dual_k.smem_bytes, dual_k.threads_per_block);
        stream.run(load(&gpu, &dual_k).launch(&[&x_bf16], &[&codes, &scales, &codes2, &scales2], &[]).unwrap()).unwrap();

        for (lbl, tr) in [("nvfp4_bf16_row_sibling", false), ("nvfp4_bf16_tr_sibling", true)] {
            let k = emit_block_quantize_ptx_with_facts(
                BlockQuantizeSpec { format: BlockQuantFormat::NvFp4, transpose: tr, ..base },
                facts,
            ).unwrap();
            eprintln!("=== CASE bquant_{lbl} sym={} smem={} tpb={} ===", k.symbol, k.smem_bytes, k.threads_per_block);
            stream.run(load(&gpu, &k).launch(&[&x_bf16], &[&fp4_codes, &fp4_scales], &[fp4_ts]).unwrap()).unwrap();
        }
    }
}
