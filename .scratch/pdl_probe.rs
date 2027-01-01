//! What an explicit `uses_pdl` costs and saves a `rime.tiled_fused` kernel (a BF16 `Gemm -> Gemm` chain) on the
//! device nvgpu-lean's `NVGPU_LEAN_GPU` names: each variant launched alone, and two of it replayed in one graph, the
//! second waiting for the first (a programmatic edge where both launch dependents). Each variant's PTX goes to
//! `$PDL_PROBE_PTX/<case>.<variant>.<sm>.ptx` for ptxas. Then what patching the dynamic-work header costs a replay.

mod common;

use rime_facts::TargetSm;
use rime_ptx::codegen::cute::{TiledLaunch, lower_tiled_schedule_with};
use rime_runtime::{BufferDType, Gpu, Kernel, Step, Stream};
use rime_schedule::fused_dag::{
    BridgePlacement, BridgeSpace, FusedBridge, FusedOutputSlot, FusedStage, FusedStageKind, FusedTensorSlot,
    FusedValueRef, TILED_FUSED_DAG_VERSION, TiledFusedDag, build_tiled_fused_program,
};
use rime_schedule::ir::{ScalarDType, TargetCapabilities};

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

fn gemm(m: u64, n: u64, lhs: FusedValueRef, rhs: FusedValueRef, dtype: ScalarDType) -> FusedStage {
    FusedStage {
        kind: FusedStageKind::Gemm {
            m,
            n,
            k: 64,
            batch: 1,
            transpose_a: false,
            transpose_b: false,
            accum_dtype: ScalarDType::F32,
            cta_group: 1,
        },
        operands: vec![lhs, rhs],
        result_dtypes: vec![dtype],
        result_shapes: vec![vec![m, n]],
    }
}

#[test]
fn tiled_fused_pdl_ab() {
    let (gpu, mut stream, target) = device();
    let m = 1024u64;
    let slot = |shape: &[u64]| FusedTensorSlot { dtype: ScalarDType::Bf16, shape: shape.to_vec() };
    let dag = TiledFusedDag {
        accurate: false,
        bridges: vec![FusedBridge {
            producer_stage: 0,
            producer_output: 0,
            consumer_stage: 1,
            consumer_operand: 0,
            handoff_dtype: ScalarDType::Bf16,
            placement: BridgePlacement::OnChipOnly,
            space: BridgeSpace::Auto,
        }],
        stages: vec![
            gemm(m, 64, FusedValueRef::ExternalInput(0), FusedValueRef::ExternalInput(1), ScalarDType::Bf16),
            gemm(m, 64, FusedValueRef::StageOutput { stage: 0, output: 0 }, FusedValueRef::ExternalInput(2), ScalarDType::F32),
        ],
        outputs: vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: ScalarDType::F32,
            shape: vec![m, 64],
            escapes: true,
        }],
        inputs: vec![slot(&[m, 64]), slot(&[64, 64]), slot(&[64, 64])],
        version: TILED_FUSED_DAG_VERSION,
    };
    let caps = TargetCapabilities::from_target_spec(&rime_facts::catalog::target_for_sm(target).unwrap());
    let sm = format!("{target:?}").to_lowercase();
    let a = gpu.zeros(&mut stream, BufferDType::Bf16, &[m, 64]).unwrap();
    let w1 = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 64]).unwrap();
    let w2 = gpu.zeros(&mut stream, BufferDType::Bf16, &[64, 64]).unwrap();
    let y = gpu.zeros(&mut stream, BufferDType::F32, &[m, 64]).unwrap();
    for (variant, uses_pdl) in [("parent", false), ("head", true)] {
        let symbol = format!("rime_probe_gemm_chain_{variant}");
        let program = build_tiled_fused_program(&symbol, &dag, &caps).unwrap();
        let lowered = lower_tiled_schedule_with(&program, target, TiledLaunch { dynamic_work: None, uses_pdl }).unwrap();
        assert_eq!(lowered.ptx_text.contains("griddepcontrol."), uses_pdl);
        if let Ok(dir) = std::env::var("PDL_PROBE_PTX") {
            std::fs::write(format!("{dir}/gemm_chain_{m}.{variant}.{sm}.ptx"), &lowered.ptx_text).unwrap();
        }
        // SAFETY: rime-ptx lowered the PTX and its ABI together.
        let kernel =
            unsafe { Kernel::load_ptx(&gpu, &lowered.ptx_text, &lowered.kernel.name, &lowered.abi, target) }.unwrap();
        for launch in 0..2 {
            eprintln!("=== CASE gemm_chain_{m} {variant} alone {launch} ===");
            stream.run(kernel.launch(&[&a, &w1, &w2], &[&y], &[]).unwrap()).unwrap();
            stream.synchronize().unwrap();
        }
        let mut step = Step::new();
        let [va, vw1, vw2, vy] = [&a, &w1, &w2, &y].map(|t| step.tensor(t));
        step.launch(&kernel, &[va, vw1, vw2], &[vy], &[]).unwrap();
        step.launch(&kernel, &[va, vw1, vw2], &[vy], &[]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        for replay in 0..2 {
            eprintln!("=== CASE gemm_chain_{m} {variant} graph of two {replay} ===");
            let began = std::time::Instant::now();
            stream.replay(&mut graph).unwrap();
            stream.synchronize().unwrap();
            eprintln!("=== GRAPH gemm_chain_{m} {variant}: {:?} host wall ===", began.elapsed());
        }
    }
}

/// What patching the dynamic-work header costs a replay on the host: the same one-graph step (a dynamic loop of no
/// turns) replayed as is and with its header patched each time (a new `step_seq`, so every replay writes it), the stream
/// synchronized between replays so that no replay still reads the header and the patch is the direct write.
#[test]
fn dynamic_work_patch_cost() {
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
