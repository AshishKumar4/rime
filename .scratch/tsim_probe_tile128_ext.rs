use rime_facts::TargetSm;
use rime_ptx::codegen::abi::compute_ptx_blake3;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeOptions, BlockQuantizeSpec,
    emit_block_quantize_ptx_with_options,
};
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
fn tile128_gather_tsim_probe() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let x = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
    let g_h: Vec<i32> = (0..512).map(|i| (511 - i) as i32).collect();
    let g = gpu.from_host(&mut stream, BufferDType::S32, &[512], &g_h).unwrap();
    let codes = gpu.zeros(&mut stream, BufferDType::F8E4M3Fn, &[512, 512]).unwrap();
    let scales = gpu.zeros(&mut stream, BufferDType::U8, &[4, 4, 32, 16]).unwrap();
    let spec = BlockQuantizeSpec {
        target_sm, io_dtype: ReductionIoDType::Bf16, format: BlockQuantFormat::MxFp8,
        transpose: true, tiled_scales: true, dual_orientation: false, tiled_scales_col: false,
        batched: false, has_live: false, rounded_to: None, dynamic_tensor_scale: false,
        fused_gated_swiglu: false, keep_activation: false, accurate: false, uses_pdl: false,
        threads_per_block: 128,
    };
    let k = emit_block_quantize_ptx_with_options(
        spec,
        BlockQuantizeOptions { has_gather: true, ..BlockQuantizeOptions::default() },
        facts,
    ).unwrap();
    eprintln!("=== CASE bquant_mxfp8_bf16_gather_tr_128 blake3={} smem={} tpb={} ===", ptx_hex16(&k), k.smem_bytes, k.threads_per_block);
    stream.run(load(&gpu, &k).launch(&[&x, &g], &[&codes, &scales], &[]).unwrap()).unwrap();
}
