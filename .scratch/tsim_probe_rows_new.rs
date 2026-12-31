use rime_facts::TargetSm;
use rime_ptx::codegen::abi::compute_ptx_blake3;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    CrossPassBlendSpec, DepthReadSpec, ExpertOrderSpec, L2ClipSpec, MixedSourcesKind,
    MixedSourcesSpec, PagedKvWriteSpec, PairRmsNormSpec, RowChainReduce, RowChainSpec,
    emit_cross_pass_blend_ptx_with_facts, emit_depth_read_ptx_with_facts,
    emit_expert_order_ptx_with_facts, emit_l2_clip_ptx_with_facts,
    emit_mixed_sources_ptx_with_facts, emit_paged_kv_write_ptx_with_facts,
    emit_pair_rms_norm_ptx_with_facts, emit_row_chain_ptx_with_facts,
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

#[test]
fn harvested_new_rows_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();

    // 1. rime.l2_clip (fast subwarp D=128 + streaming D=2048)
    for (cols, lbl) in [(128u64, "fast128"), (2048u64, "stream2048")] {
        let k = emit_l2_clip_ptx_with_facts(
            L2ClipSpec {
                target_sm, io_dtype: ReductionIoDType::Bf16, has_scale: true,
                scale_dtype: ReductionIoDType::F32, scale_period: 4,
                row_width_hint: cols as u32, uses_pdl: false, threads_per_block: 128,
            },
            facts,
        ).unwrap();
        let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, cols]).unwrap();
        let sc = gpu.zeros(&mut stream, BufferDType::F32, &[4, cols]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, cols]).unwrap();
        eprintln!("=== CASE new_l2_clip_{lbl} blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
        stream.run(load(&gpu, &k).launch(&[&x, &sc], &[&y], &[Scalar::F32(1.0), Scalar::F32(1e-6)]).unwrap()).unwrap();
        let rn = emit_row_chain_ptx_with_facts(
            RowChainSpec {
                target_sm, io_dtype: ReductionIoDType::Bf16, out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::RmsNorm { has_weight: false, weight_offset: false },
                num_sides: 0, num_aux_outs: 0, eps_bits: 1e-6f32.to_bits(),
                accurate: false, uses_pdl: false, threads_per_block: 128, row_width_hint: cols as u32,
            },
            &[], &[], facts,
        ).unwrap();
        eprintln!("=== CASE ref_rmsnorm_{lbl} blake3={} smem={} tpb={} ===", ptx_hex16(&rn), rn.smem_bytes, rn.threads_per_block);
        stream.run(load(&gpu, &rn).launch(&[&x], &[&y], &[]).unwrap()).unwrap();
    }

    // 2. rime.pair_rms_norm (sites=4, rows=32, cols=1024, emit_sigma=true)
    {
        let k = emit_pair_rms_norm_ptx_with_facts(
            PairRmsNormSpec {
                target_sm, u_dtype: ReductionIoDType::Bf16, raw_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16, sites: 4, raw_total_sites: 4, raw_site_offset: 0,
                shared_u: false, raw_site_inner: false, emit_sigma: true,
                row_width_hint: 1024, uses_pdl: false, threads_per_block: 0,
            },
            facts,
        ).unwrap();
        let u = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 1024]).unwrap();
        let r = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 1024]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 2048]).unwrap();
        let sig = gpu.zeros(&mut stream, BufferDType::F32, &[4, 32]).unwrap();
        eprintln!("=== CASE new_pair_rms_norm_4x32x1024 blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
        stream.run(load(&gpu, &k).launch(&[&u, &r], &[&y, &sig], &[Scalar::F32(1e-5)]).unwrap()).unwrap();
    }

    // 3. rime.cross_pass_blend (plain + fused norm)
    for (has_norm, lbl) in [(false, "plain"), (true, "norm")] {
        let k = emit_cross_pass_blend_ptx_with_facts(
            CrossPassBlendSpec {
                target_sm, u_dtype: ReductionIoDType::Bf16, raw_dtype: ReductionIoDType::Bf16,
                gates_dtype: ReductionIoDType::Bf16, norm_weight_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16, sites: 4, raw_total_sites: 4, raw_site_offset: 0,
                shared_u: false, raw_site_inner: false, additive: true, has_sigma: true,
                has_norm, shared_norm_weight: false, scale_offset: true, scale_after_cast: true,
                round_before_norm: true, row_width_hint: 1024, uses_pdl: false, threads_per_block: 0,
            },
            facts,
        ).unwrap();
        let u = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 1024]).unwrap();
        let r = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 1024]).unwrap();
        let g = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 3072]).unwrap();
        let sig = gpu.zeros(&mut stream, BufferDType::F32, &[4, 32]).unwrap();
        let nw = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 1024]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 32, 1024]).unwrap();
        eprintln!("=== CASE new_cross_pass_blend_{lbl}_4x32x1024 blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
        if has_norm {
            stream.run(load(&gpu, &k).launch(&[&u, &r, &g, &sig, &nw], &[&y], &[Scalar::F32(1e-5)]).unwrap()).unwrap();
        } else {
            stream.run(load(&gpu, &k).launch(&[&u, &r, &g, &sig], &[&y], &[Scalar::F32(1e-5)]).unwrap()).unwrap();
        }
    }

    // 4. rime.depth_read (multi-warp 2-barrier N=4, Q=1 & Q=2, D=1024) vs mixed_sources Mixture baseline
    for num_queries in [1u32, 2] {
        let k = emit_depth_read_ptx_with_facts(
            DepthReadSpec {
                target_sm, io_dtype: ReductionIoDType::Bf16, query_dtype: ReductionIoDType::F32,
                sources: 4, num_queries, has_extra: false, normalize_values: true,
                scaled: true, row_width_hint: 1024, uses_pdl: false, threads_per_block: 0,
            },
            facts,
        ).unwrap();
        let vals = gpu.zeros(&mut stream, BufferDType::Bf16, &[32, 4, 1024]).unwrap();
        let q = gpu.zeros(&mut stream, BufferDType::F32, &[u64::from(num_queries), 1024]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::Bf16, &[32, u64::from(num_queries), 1024]).unwrap();
        eprintln!("=== CASE new_depth_read_32x4_q{num_queries}_d1024 blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
        stream.run(load(&gpu, &k).launch(&[&vals, &q], &[&y], &[Scalar::F32(1e-5)]).unwrap()).unwrap();
    }
    {
        let ms = emit_mixed_sources_ptx_with_facts(
            MixedSourcesSpec {
                target_sm, io_dtype: ReductionIoDType::Bf16, kind: MixedSourcesKind::Mixture,
                sources: 4, scaled: true, has_known: false, has_valid: false, shifted: false,
                accurate: false, uses_pdl: false, threads_per_block: 0, row_width_hint: 1024,
            },
            facts,
        ).unwrap();
        let srcs = gpu.zeros(&mut stream, BufferDType::Bf16, &[32, 4096]).unwrap();
        let q = gpu.zeros(&mut stream, BufferDType::F32, &[32, 1024]).unwrap();
        let starts = gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap();
        let out = gpu.zeros(&mut stream, BufferDType::F32, &[32, 1024]).unwrap();
        eprintln!("=== CASE ref_mixed_sources_32x4_q1_d1024 blake3={} smem={} tpb={} ===", ptx_hex16(&ms), ms.smem_bytes, ms.threads_per_block);
        stream.run(load(&gpu, &ms).launch(&[&srcs, &q, &starts], &[&out], &[Scalar::F32(1e-5)]).unwrap()).unwrap();
    }

    // 5. rime.expert_order (T=512, E=64; 4 returns: slots, sorted_ids, bounds, inverse)
    {
        let k = emit_expert_order_ptx_with_facts(
            ExpertOrderSpec { target_sm, experts: 64, slots: 512, uses_pdl: false, threads_per_block: 0 },
            facts,
        ).unwrap();
        let ids_host: Vec<i32> = (0..512).map(|i| (i * 13) % 64).collect();
        let ids = gpu.from_host(&mut stream, BufferDType::S32, &[512], &ids_host).unwrap();
        let slots = gpu.zeros(&mut stream, BufferDType::S32, &[512]).unwrap();
        let sorted_ids = gpu.zeros(&mut stream, BufferDType::S32, &[512]).unwrap();
        let bounds = gpu.zeros(&mut stream, BufferDType::S32, &[65]).unwrap();
        let inverse = gpu.zeros(&mut stream, BufferDType::S32, &[512]).unwrap();
        eprintln!("=== CASE new_expert_order_512_e64 blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
        stream.run(load(&gpu, &k).launch(&[&ids], &[&slots, &sorted_ids, &bounds, &inverse], &[]).unwrap()).unwrap();
    }

    // 6. rime.paged_kv_write (T=64, H=4, D=128)
    {
        let k = emit_paged_kv_write_ptx_with_facts(
            PagedKvWriteSpec {
                target_sm, io_dtype: ReductionIoDType::Bf16, layers: 2, num_kv_heads: 4,
                num_pages: 16, page_size: 16, head_dim: 128, value_dim: 128,
                table_rows: 4, max_pages: 4, uses_pdl: false, threads_per_block: 0,
            },
            facts,
        ).unwrap();
        let kp = gpu.zeros(&mut stream, BufferDType::Bf16, &[2, 4, 16, 16, 128]).unwrap();
        let vp = gpu.zeros(&mut stream, BufferDType::Bf16, &[2, 4, 16, 16, 128]).unwrap();
        let kv_k = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 4, 128]).unwrap();
        let kv_v = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 4, 128]).unwrap();
        let tbl_h: Vec<i32> = (0..16).collect();
        let tbl = gpu.from_host(&mut stream, BufferDType::S32, &[4, 4], &tbl_h).unwrap();
        let rows_h: Vec<i32> = (0..64).map(|i| i / 16).collect();
        let rows = gpu.from_host(&mut stream, BufferDType::S32, &[64], &rows_h).unwrap();
        let pos_h: Vec<i32> = (0..64).map(|i| i % 16).collect();
        let pos = gpu.from_host(&mut stream, BufferDType::S32, &[64], &pos_h).unwrap();
        let layer = gpu.from_host(&mut stream, BufferDType::S32, &[1], &[0i32]).unwrap();
        eprintln!("=== CASE new_paged_kv_write_64x4x128 blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
        stream.run(load(&gpu, &k).launch(&[&kp, &vp, &kv_k, &kv_v, &tbl, &rows, &pos, &layer], &[&kp, &vp], &[]).unwrap()).unwrap();
    }
}
