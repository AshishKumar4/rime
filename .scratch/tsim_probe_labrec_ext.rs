use rime_facts::TargetSm;
use rime_ptx::codegen::abi::compute_ptx_blake3;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::conv1d::{
    ShortConvRingStepSpec, emit_short_conv_ring_step_ptx_with_facts,
};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Kernel, Stream};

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
fn labrec_short_conv_ring_step_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let (b, s, layers, slots, d, k_sz) = (4u64, 1u64, 2u64, 8u64, 2048u64, 4u64);
    let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, s, d]).unwrap();
    let ring = gpu.zeros(&mut stream, BufferDType::Bf16, &[layers, b, slots, d]).unwrap();
    let taps = gpu.zeros(&mut stream, BufferDType::F32, &[d, k_sz]).unwrap();
    let before = gpu.from_host(&mut stream, BufferDType::S32, &[b], &[3i32, 3, 3, 3]).unwrap();
    let layer = gpu.from_host(&mut stream, BufferDType::S32, &[1], &[0i32]).unwrap();
    let places = gpu.from_host(&mut stream, BufferDType::S32, &[b, s], &[4i32, 4, 4, 4]).unwrap();
    let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[b, s, d]).unwrap();

    let spec = ShortConvRingStepSpec {
        target_sm,
        io_dtype: ReductionIoDType::Bf16,
        taps_dtype: ReductionIoDType::F32,
        own_dtype: ReductionIoDType::F32,
        kernel_size: k_sz as u32,
        slots: slots as u32,
        channels: d as u32,
        dynamic_heads: 0,
        has_places: true,
        has_valid: false,
        scale_bits: 1.0f32.to_bits(),
        uses_pdl: false,
    };
    let k = emit_short_conv_ring_step_ptx_with_facts(spec, facts).unwrap();
    eprintln!(
        "=== CASE new_short_conv_ring_step_b4_d2048 blake3={} smem={} tpb={} ===",
        ptx_hex16(&k),
        k.smem_bytes,
        k.threads_per_block
    );
    stream
        .run(load(&gpu, &k).launch(&[&x, &ring, &taps, &before, &layer, &places], &[&out, &ring], &[]).unwrap())
        .unwrap();
}
