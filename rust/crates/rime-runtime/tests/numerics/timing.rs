//! Times the attention backward of every gradient in BF16 on the device the process sees, as the planner tiles it: not a
//! test of numbers but of time, for silicon (`cargo test --release --test numerics -- --ignored --nocapture
//! times_the_attention_backward`). `SHAPES` takes the shapes as `HEADS,SEQ,HEAD_DIM;...`. Each kernel runs many times
//! within one CUDA graph, so launching it from the host is not in its time. Before it is timed, each kernel's gradients
//! are those of the tile of 64 queries and 64 keys at 2 stages, which the numerics check against 64-bit arithmetic: its
//! column `off` is how far they are, at most, as a share of the largest of each.

use std::time::Instant;

use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest, AttentionScheduleKind, AttentionSurface,
    GRADIENTS_MADE, checked_tile_cols, derive_attention_plan, emit_attention_ptx,
};
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_runtime::{BufferDType, Scalar, Step};

use crate::common::load;
use crate::{device, values};

/// Seconds a turn takes at least.
const TURN: f64 = 0.02;
/// How far a kernel's gradients may be from the checked tile's, as a share of the largest of each: they round the same
/// products to BF16 and add them in another order.
const AGREES: f64 = 1e-2;

#[test]
#[ignore = "times kernels on silicon"]
fn times_the_attention_backward() {
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let shapes: Vec<[u32; 3]> = match std::env::var("SHAPES") {
        Ok(text) => text
            .split(';')
            .map(|shape| {
                let sides: Vec<u32> = shape.split(',').map(|side| side.trim().parse().unwrap()).collect();
                [sides[0], sides[1], sides[2]]
            })
            .collect(),
        Err(_) => vec![[16, 4096, 64], [16, 4096, 128], [8, 8192, 128], [32, 2048, 128], [16, 4096, 256]],
    };
    let (runs, turns) = (8usize, 9usize);
    println!("heads,seq,head_dim,mask,microseconds,low,high,teraflops,block_q,block_kv,stages,off");
    let mut disagree = Vec::new();
    for [heads, seq, head_dim] in shapes {
        for mask in [AttentionMask::Full, AttentionMask::Causal] {
            let request = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillBackward,
                dtype: MmaDType::Bf16,
                batch: 1,
                seq_q: seq,
                seq_kv: seq,
                num_q_heads: heads,
                num_kv_heads: heads,
                head_dim,
                value_dim: head_dim,
                page_size: 0,
                mask,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let plan = derive_attention_plan(request, facts).unwrap();
            let spec = AttentionCodegenSpec {
                symbol: "backward".into(),
                target_sm: target,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q: plan.block_q,
                block_kv: plan.block_kv,
                head_dim,
                value_dim: head_dim,
                stages: plan.stages,
                cluster_ctas: plan.cluster_ctas,
                allow_nonportable_cluster: false,
                uses_cta_group_2: plan.uses_cta_group_2,
                uses_pdl: false,
                mask,
                softcap: false,
                gqa_ratio: 1,
                swizzle: plan.swizzle,
                surface: AttentionSurface::default(),
                kv_splits: 1,
                packed_heads: 1,
            };
            let checked = AttentionCodegenSpec {
                symbol: "checked".into(),
                block_q: 64,
                block_kv: 64,
                stages: 2,
                cluster_ctas: 1,
                uses_cta_group_2: false,
                swizzle: derive_gemm_swizzle(facts.family, MmaDType::Bf16, checked_tile_cols(MmaDType::Bf16, head_dim).unwrap()),
                ..spec.clone()
            };
            let [loaded, checked] = [&spec, &checked].map(|spec| load(&gpu, &emit_attention_ptx(spec).unwrap()));
            let rows = [heads, seq, head_dim].map(u64::from);
            let stats = [heads, seq].map(u64::from);
            let elements = (heads * seq * head_dim) as usize;
            let bf16 = |seed: usize| -> Vec<u16> {
                let element = |i: usize| ((i * 37 + i / head_dim as usize * 11 + seed) % 23) as f32 / 8.0 - 1.375;
                (0..elements).map(|i| (element(i).to_bits() >> 16) as u16).collect()
            };
            let [q, k, v, d_out] =
                [1, 2, 5, 7].map(|seed| gpu.from_host(&mut stream, BufferDType::Bf16, &rows, &bf16(seed)).unwrap());
            // Each row's LSE (base 2) above its every score, so that no probability passes 1.
            let lse = gpu.from_host(&mut stream, BufferDType::F32, &stats, &vec![30.0f32; (heads * seq) as usize]).unwrap();
            let [tail, d_row] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &stats).unwrap());
            let scale = Scalar::F32(std::f32::consts::LOG2_E / (head_dim as f32).sqrt());
            let [made, want] = [&loaded, &checked].map(|kernel| {
                let grads = [(); 3].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &rows).unwrap());
                let args = [&q, &k, &v, &d_out, &lse, &tail, &d_row, &grads[0]];
                stream.run(kernel.launch(&args, &grads.each_ref(), &[scale]).unwrap()).unwrap();
                grads.map(|grad| values(&mut stream, &grad))
            });
            let off = made.iter().zip(&want).fold(0.0f64, |most, (made, want)| {
                let largest = want.iter().fold(0.0f32, |most, x| most.max(x.abs()));
                let worst = made.iter().zip(want).fold(0.0f32, |most, (made, want)| most.max((made - want).abs()));
                most.max(f64::from(worst) / f64::from(largest))
            });
            let [dq, dk, dv] = [(); 3].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &rows).unwrap());
            let mut step = Step::new();
            let [q, k, v, d_out, lse, tail, d_row, dq, dk, dv] =
                [&q, &k, &v, &d_out, &lse, &tail, &d_row, &dq, &dk, &dv].map(|tensor| step.tensor(tensor));
            for _ in 0..runs {
                step.launch(&loaded, &[q, k, v, d_out, lse, tail, d_row, dq], &[dq, dk, dv], &[scale]).unwrap();
            }
            let mut graph = gpu.compile(&mut stream, step).unwrap();
            stream.replay(&mut graph).unwrap();
            stream.synchronize().unwrap();
            let start = Instant::now();
            stream.replay(&mut graph).unwrap();
            stream.synchronize().unwrap();
            let replays = (TURN / start.elapsed().as_secs_f64()).ceil().max(1.0) as usize;
            let mut times = Vec::with_capacity(turns);
            for _ in 0..turns {
                let start = Instant::now();
                for _ in 0..replays {
                    stream.replay(&mut graph).unwrap();
                }
                stream.synchronize().unwrap();
                times.push(start.elapsed().as_secs_f64() / (replays * runs) as f64);
            }
            times.sort_by(f64::total_cmp);
            let [low, middle, high] = [turns / 10, turns / 2, turns - 1 - turns / 10].map(|i| 1e6 * times[i]);
            let (name, share) = if mask == AttentionMask::Causal { ("causal", 0.5) } else { ("full", 1.0) };
            // Five products of a tile pair: two over the queries' keys and values' widths each, and dQ's.
            let work = 10.0 * share * [heads, seq, seq, head_dim].map(f64::from).iter().product::<f64>();
            println!(
                "{heads},{seq},{head_dim},{name},{middle:.3},{low:.3},{high:.3},{:.1},{},{},{},{off:.2e}",
                work / middle / 1e6,
                plan.block_q,
                plan.block_kv,
                plan.stages
            );
            if off.is_nan() || off > AGREES {
                disagree.push(format!("{heads},{seq},{head_dim},{name}: off {off:.2e}"));
            }
        }
    }
    assert!(disagree.is_empty(), "gradients off the checked tile's: {disagree:?}");
}
