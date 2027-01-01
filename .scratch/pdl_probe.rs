//! What PDL costs a kernel that launches alone: each as the work head emits it (its `griddepcontrol` wait and launch of
//! dependents) and as main did (without), on the device nvgpu-lean's `NVGPU_LEAN_GPU` names. Each pair's PTX goes to
//! `$PDL_PROBE_PTX/<case>.<variant>.<sm>.ptx` for ptxas's registers.

mod common;

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    AttentionSurface, GRADIENTS_MADE, derive_attention_plan, emit_attention_ptx,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::loops::{Binary, Buffer, Index, Loops, Node, Part, Store, Ty};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Kernel, Scalar, Stream, Tensor};

fn device() -> (Gpu, Stream, TargetSm) {
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let target = match gpu.context().compute_capability().unwrap() {
        (9, 0) => TargetSm::Sm90a,
        (10, 0) => TargetSm::Sm100a,
        (10, 3) => TargetSm::Sm103a,
        other => panic!("unsupported CC {other:?}"),
    };
    (gpu, stream, target)
}

fn without_pdl(ptx: &str) -> String {
    ptx.lines().filter(|line| !line.contains("griddepcontrol.")).map(|line| format!("{line}\n")).collect()
}

fn run(
    gpu: &Gpu,
    stream: &mut Stream,
    case: &str,
    [head, parent]: [(&GeneratedKernel, String); 2],
    args: &[&Tensor],
    rets: &[&Tensor],
    scalars: &[Scalar],
) {
    assert!(head.1.contains("griddepcontrol."), "{case}: the head's kernel has no PDL");
    assert!(!parent.1.contains("griddepcontrol."), "{case}: main's kernel has PDL");
    let sm = format!("{:?}", head.0.module.target_sm).to_lowercase();
    for (variant, (kernel, ptx)) in [("head", head), ("parent", parent)] {
        if let Ok(dir) = std::env::var("PDL_PROBE_PTX") {
            std::fs::write(format!("{dir}/{case}.{variant}.{sm}.ptx"), &ptx).unwrap();
        }
        // The ABI names its PTX by digest: the parent's `loops` PTX is the head's without its `griddepcontrol` lines.
        let mut abi = kernel.formal_abi.clone();
        abi.ptx_blake3 = rime_ptx::codegen::abi::compute_ptx_blake3(&ptx);
        // SAFETY: rime-ptx emitted the PTX and its ABI together; the parent's only lacks `griddepcontrol` lines.
        let loaded = unsafe { Kernel::load_ptx(gpu, &ptx, &kernel.symbol, &abi, kernel.module.target_sm) }.unwrap();
        for launch in 0..2 {
            eprintln!("=== CASE {case} {variant} launch {launch} ===");
            stream.run(loaded.launch(args, rets, scalars).unwrap()).unwrap();
            stream.synchronize().unwrap();
        }
    }
}

#[test]
fn pdl_cost_alone() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    assert!(facts.supports_pdl);

    // `loops`: 65536 F32 elements plus one.
    let count = 1 << 16;
    let loops = Loops {
        inputs: vec![Buffer { ty: Ty::F32, count }],
        outputs: vec![Buffer { ty: Ty::F32, count }],
        parts: vec![Part {
            dims: vec![count],
            nodes: vec![
                Node::Load { input: 0, at: Index::dim(0) },
                Node::Const(Ty::F32, u64::from(1f32.to_bits())),
                Node::Binary(Binary::Add, 0, 1),
            ],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 2)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let added = rime_ptx::codegen::loops::emit(&loops, target).unwrap();
    let x = gpu.zeros(&mut stream, BufferDType::F32, &[count]).unwrap();
    let y = gpu.zeros(&mut stream, BufferDType::F32, &[count]).unwrap();
    let pair = [(&added, added.ptx_text.clone()), (&added, without_pdl(&added.ptx_text))];
    run(&gpu, &mut stream, "loops_add_65536", pair, &[&x], &[&y], &[]);

    // A dense BF16 GEMM, 512 cubed.
    let shape = [512, 512, 512];
    let [with, without] = [true, false].map(|uses_pdl| {
        common::gemm_of(target, rime_ptx::codegen::gemm::GemmPlanRequest {
            uses_pdl,
            ..common::dense(MmaDType::Bf16, shape)
        })
    });
    let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
    let b = gpu.zeros(&mut stream, BufferDType::Bf16, &[512, 512]).unwrap();
    let c = gpu.zeros(&mut stream, BufferDType::F32, &[512, 512]).unwrap();
    let pair = [(&with, with.ptx_text.clone()), (&without, without.ptx_text.clone())];
    run(&gpu, &mut stream, "gemm_bf16_512", pair, &[&a, &b], &[&c], &[]);

    // RMSNorm over 256 rows of 4096 F32.
    let [with, without] =
        [true, false].map(|uses_pdl| common::rmsnorm_with_pdl(target, ReductionIoDType::F32, 4096, uses_pdl));
    let rows = gpu.zeros(&mut stream, BufferDType::F32, &[256, 4096]).unwrap();
    let normed = gpu.zeros(&mut stream, BufferDType::F32, &[256, 4096]).unwrap();
    let stats = gpu.zeros(&mut stream, BufferDType::F32, &[256]).unwrap();
    let pair = [(&with, with.ptx_text.clone()), (&without, without.ptx_text.clone())];
    run(&gpu, &mut stream, "rmsnorm_256x4096", pair, &[&rows], &[&normed, &stats], &[Scalar::F32(1e-6)]);

    // Causal attention forward, 2 heads of 256 queries at D = 128.
    let (heads, queries, d) = (2u64, 256u64, 128u32);
    let [with, without] = [true, false].map(|uses_pdl| {
        let req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillForward,
            dtype: MmaDType::Bf16,
            batch: 1,
            seq_q: queries as u32,
            seq_kv: queries as u32,
            num_q_heads: heads as u32,
            num_kv_heads: heads as u32,
            head_dim: d,
            value_dim: d,
            page_size: 0,
            mask: AttentionMask::Causal,
            softcap: false,
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl,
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
        emit_attention_ptx(&AttentionCodegenSpec {
            symbol: format!("rime_probe_attn_fwd_pdl{}", u8::from(uses_pdl)),
            target_sm: target,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: plan.block_q,
            block_kv: plan.block_kv,
            head_dim: d,
            value_dim: d,
            stages: plan.stages,
            cluster_ctas: plan.cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: plan.uses_cta_group_2,
            uses_pdl,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: plan.swizzle,
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        })
        .unwrap()
    });
    let d64 = u64::from(d);
    let q = gpu.zeros(&mut stream, BufferDType::Bf16, &[heads, queries, d64]).unwrap();
    let k = gpu.zeros(&mut stream, BufferDType::Bf16, &[heads, queries, d64]).unwrap();
    let v = gpu.zeros(&mut stream, BufferDType::Bf16, &[heads, queries, d64]).unwrap();
    let out = gpu.zeros(&mut stream, BufferDType::F32, &[heads, queries, d64]).unwrap();
    let lse = gpu.zeros(&mut stream, BufferDType::F32, &[heads, queries]).unwrap();
    let tail = gpu.zeros(&mut stream, BufferDType::F32, &[heads, queries]).unwrap();
    let scale = Scalar::F32(((1.0 / f64::from(d).sqrt()) * std::f64::consts::LOG2_E) as f32);
    let pair = [(&with, with.ptx_text.clone()), (&without, without.ptx_text.clone())];
    run(&gpu, &mut stream, "attention_fwd_d128", pair, &[&q, &k, &v], &[&out, &lse, &tail], &[scale]);
}

/// What patching the dynamic-work header costs a replay on the host: the same one-graph step (a dynamic loop of no
/// turns) replayed as is and with its header patched each time (a new `step_seq`, so every replay writes it), the stream
/// synchronized between replays so that no replay still reads the header and the patch is the direct write.
#[test]
fn dynamic_work_patch_cost() {
    use rime_runtime::Step;
    use rime_runtime::dynamic_work::OFF_DECODE_STEPS;
    use std::time::{Duration, Instant};

    let (gpu, mut stream, _) = device();
    let flag = gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap();
    let mut step = Step::new();
    let header = step.dynamic_work_header().unwrap();
    let limit = step.dynamic_work_field(header, u64::from(OFF_DECODE_STEPS)).unwrap();
    let zeroed = step.tensor(&flag);
    step.repeat_dynamic_count(limit, None, |body| body.zero(zeroed)).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    assert!(!graph.waits_for_host());
    let rounds = 500u64;
    let mut timed = |patch: bool, stream: &mut Stream| {
        let mut calls = Vec::with_capacity(rounds as usize);
        for round in 0..rounds {
            let began = Instant::now();
            if patch {
                stream.replay_with_dynamic_work(&mut graph, &[], None, |h| h.step_seq = round + 1).unwrap();
            } else {
                stream.replay(&mut graph).unwrap();
            }
            calls.push(began.elapsed());
            stream.synchronize().unwrap();
        }
        calls.sort();
        calls
    };
    // Warm both paths, then time them.
    timed(false, &mut stream);
    timed(true, &mut stream);
    let plain = timed(false, &mut stream);
    let patched = timed(true, &mut stream);
    let at = |calls: &[Duration], q: usize| calls[calls.len() * q / 100];
    for q in [10, 50, 90] {
        eprintln!(
            "=== PATCH p{q}: replay {:?}, replay_with_dynamic_work {:?}, patch {:?} ===",
            at(&plain, q),
            at(&patched, q),
            at(&patched, q).saturating_sub(at(&plain, q))
        );
    }
}
