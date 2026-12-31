use rime_facts::TargetSm;
use rime_ptx::codegen::abi::compute_ptx_blake3;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    MhcStreamMixOptions, MhcStreamMixSpec, SinkhornOptions, SinkhornSpec, StreamMixKind,
    emit_mhc_stream_mix_ptx_with_options, emit_sinkhorn_ptx_with_options,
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

fn want_case(name: &str) -> bool {
    match std::env::var("TSIM_ONLY_CASE") {
        Ok(s) if !s.is_empty() => s.split(',').any(|p| p.trim() == name),
        _ => true,
    }
}

fn dump_only() -> bool {
    std::env::var("TSIM_DUMP_HASHES_ONLY").is_ok()
}

#[test]
fn mhc_ext_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let eps = Scalar::F32(1e-5);
    for dim in [4u32, 8] {
        let hh = u64::from(dim * dim);
        for backward in [false, true] {
            let lbl = if backward { "bwd" } else { "fwd" };
            let name = format!("sinkhorn_{lbl}_h{dim}_tr");
            if !want_case(&name) {
                continue;
            }
            let sk = emit_sinkhorn_ptx_with_options(
                SinkhornSpec {
                    target_sm,
                    io_dtype: ReductionIoDType::F32,
                    dim,
                    iters: 10,
                    backward,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 64,
                },
                SinkhornOptions { transpose_output: true },
                facts,
            )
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
        for (s, r, d, tpb) in [
            (4u32, 16u64, 2560u64, 256u32),
            (6u32, 8u64, 256u64, 256u32),
            (32u32, 4u64, 256u64, 256u32),
        ] {
            let name = format!("{ktag}_bwd_pg_tm_s{s}_d{d}_t{tpb}");
            if !want_case(&name) {
                continue;
            }
            let mk = emit_mhc_stream_mix_ptx_with_options(
                MhcStreamMixSpec {
                    target_sm,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype: ReductionIoDType::Bf16,
                    kind,
                    streams: s,
                    backward: true,
                    uses_pdl: false,
                    threads_per_block: tpb,
                    row_width_hint: d as u32,
                },
                MhcStreamMixOptions { emit_squares: false, transpose_mix: true, emit_param_grads: true },
                facts,
            )
            .unwrap();
            let h = ptx_hex16(&mk);
            if dump_only() {
                eprintln!("HASH {name} blake3={h} smem={} tpb={}", mk.smem_bytes, mk.threads_per_block);
                continue;
            }
            eprintln!("=== CASE {name} blake3={h} smem={} tpb={} ===", mk.smem_bytes, mk.threads_per_block);
            let sd = u64::from(s) * d;
            let ss = u64::from(s * s);
            let dout = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
            let lanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
            let mix = gpu.zeros(&mut stream, BufferDType::F32, &[r, ss]).unwrap();
            let rate = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(s)]).unwrap();
            let br = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
            let dlanes = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, sd]).unwrap();
            let dbr = gpu.zeros(&mut stream, BufferDType::Bf16, &[r, d]).unwrap();
            let dmix = gpu.zeros(&mut stream, BufferDType::F32, &[r, ss]).unwrap();
            let drate = gpu.zeros(&mut stream, BufferDType::F32, &[r, u64::from(s)]).unwrap();
            stream
                .run(
                    load(&gpu, &mk)
                        .launch(&[&dout, &mix, &rate, &lanes, &br], &[&dlanes, &dbr, &dmix, &drate], &[])
                        .unwrap(),
                )
                .unwrap();
        }
    }
}
