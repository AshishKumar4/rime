//! One attention backward on the device the process sees, of the case the environment names, to the end of its launch:
//! which ends and which never does on silicon (`cargo test --release --test numerics -- --ignored --nocapture
//! hang::one_backward`). `DTYPE` is `bf16` or `tf32`, `MASK` `full` or `causal`, `TILE` `block_q,block_kv,ctas,stages`,
//! `SHAPE` `heads,queries,keys,head_dim`, the layout `[BH, S, D]`; `TARGET` `sm80` takes Ampere's PTX on a later GPU.

use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionSurface, emit_attention_ptx, products_family,
};
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::MmaDType;
use rime_facts::TargetSm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_runtime::{BufferDType, Scalar};

use crate::common::load;
use crate::device;

fn numbers(name: &str) -> Vec<u32> {
    std::env::var(name).unwrap().split(',').map(|n| n.trim().parse().unwrap()).collect()
}

#[test]
#[ignore = "one case of a backward on silicon"]
fn one_backward() {
    let (gpu, mut stream, target) = device();
    let target = if std::env::var("TARGET").is_ok_and(|target| target == "sm80") { TargetSm::Sm80 } else { target };
    let dtype = if std::env::var("DTYPE").unwrap() == "tf32" { MmaDType::Tf32 } else { MmaDType::Bf16 };
    let mask = if std::env::var("MASK").unwrap() == "causal" { AttentionMask::Causal } else { AttentionMask::Full };
    let [block_q, block_kv, cluster_ctas, stages] = numbers("TILE")[..] else { panic!("TILE") };
    let [heads, queries, keys, head_dim] = numbers("SHAPE")[..] else { panic!("SHAPE") };
    let family = products_family(NvidiaTargetFacts::for_sm(target).unwrap().family, dtype);
    let kernel = emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "hang".into(),
        target_sm: target,
        direction: AttentionDirection::BackwardDkvDq,
        dtype,
        block_q,
        block_kv,
        head_dim,
        value_dim: head_dim,
        stages,
        cluster_ctas,
        allow_nonportable_cluster: false,
        uses_cta_group_2: cluster_ctas == 2,
        uses_pdl: false,
        mask,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, dtype, head_dim),
        surface: AttentionSurface::default(),
        kv_splits: 1,
        packed_heads: 1,
    })
    .unwrap();
    eprintln!("case {dtype:?} {mask:?} tile {block_q}x{block_kv} x{stages} shape {heads},{queries},{keys},{head_dim}: {} threads, {} bytes",
        kernel.threads_per_block, kernel.smem_bytes);
    let kernel = load(&gpu, &kernel);
    eprintln!("loaded");
    let dims = |count: u32| [u64::from(heads), u64::from(count), u64::from(head_dim)];
    let values = |count: u32, seed: usize| -> Vec<f32> {
        (0..(heads * count * head_dim) as usize).map(|i| ((i * 37 + i / 64 * 11 + seed) % 23) as f32 / 8.0 - 1.375).collect()
    };
    let mut upload = |count: u32, seed: usize| {
        let values = values(count, seed);
        if dtype == MmaDType::Tf32 {
            gpu.from_host(&mut stream, BufferDType::F32, &dims(count), &values).unwrap()
        } else {
            let bf16: Vec<u16> = values.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            gpu.from_host(&mut stream, BufferDType::Bf16, &dims(count), &bf16).unwrap()
        }
    };
    let [q, k, v, d_out] = [(queries, 1), (keys, 2), (keys, 5), (queries, 7)].map(|(count, seed)| upload(count, seed));
    let stats = [u64::from(heads), u64::from(queries)];
    // Each row's LSE (base 2) above its every score, so that no probability passes 1.
    let lse = gpu.from_host(&mut stream, BufferDType::F32, &stats, &vec![30.0f32; (heads * queries) as usize]).unwrap();
    let [tail, d_row] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &stats).unwrap());
    let dq = gpu.zeros(&mut stream, BufferDType::F32, &dims(queries)).unwrap();
    let [dk, dv] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &dims(keys)).unwrap());
    let scale = Scalar::F32(std::f32::consts::LOG2_E / (head_dim as f32).sqrt());
    let launch = kernel.launch(&[&q, &k, &v, &d_out, &lse, &tail, &d_row, &dq], &[&dq, &dk, &dv], &[scale]).unwrap();
    eprintln!("launching");
    stream.run(launch).unwrap();
    stream.synchronize().unwrap();
    eprintln!("ended");
}
