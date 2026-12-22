//! Times prefill attention of BF16 on the CUDA device the process sees, over the larger tiles its kernels have:
//! `time_attention [HEADS,QUERIES,KEYS,HEAD_DIM[,BLOCK_Q,BLOCK_KV,CTAS,STAGES] ...]`. The planner's own tile comes first.
//!
//! Every kernel runs many times within one CUDA graph, so launching it from the host is not in its time. Tiles take
//! turns, so what drifts, drifts for all. The output of each is also compared with the first's on some elements.

use std::time::Instant;

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    derive_attention_plan, emit_attention_ptx,
};
use rime_ptx::codegen::ir::{MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_runtime::{BufferDType, Gpu, Graph, Kernel, Scalar, Step};

/// How many, from the environment or this many.
fn count(name: &str, usual: usize) -> usize {
    std::env::var(name).map_or(usual, |count| count.parse().unwrap())
}

/// Seconds a turn takes at least.
const TURN: f64 = 0.02;

/// Heads, queries, keys and elements of a head.
const SHAPES: [[u32; 4]; 5] =
    [[64, 1024, 1024, 64], [32, 4096, 4096, 64], [32, 4096, 4096, 128], [16, 16384, 16384, 128], [32, 512, 8192, 128]];

/// Rows of queries and of keys a tile has, CTAs that share it, and stages.
type Tile = [u32; 4];

fn main() {
    let (runs, turns) = (count("RUNS", 8), count("TURNS", 9));
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let capability = gpu.context().compute_capability().unwrap();
    let target = match capability {
        (8, _) => TargetSm::Sm80,
        (9, 0) => TargetSm::Sm90a,
        (10, 0) => TargetSm::Sm100a,
        (10, 3) => TargetSm::Sm103a,
        (12, 0) => TargetSm::Sm120a,
        other => panic!("no Rime target for compute capability {other:?}"),
    };
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let mut asked: Vec<([u32; 4], Option<Tile>)> = Vec::new();
    for arg in std::env::args().skip(1) {
        let sides: Vec<u32> = arg.split(',').map(|side| side.parse().unwrap()).collect();
        match sides[..] {
            [h, q, k, d] => asked.push(([h, q, k, d], None)),
            [h, q, k, d, block_q, block_kv, ctas, stages] => {
                asked.push(([h, q, k, d], Some([block_q, block_kv, ctas, stages])));
            }
            _ => panic!("HEADS,QUERIES,KEYS,HEAD_DIM[,BLOCK_Q,BLOCK_KV,CTAS,STAGES], not {arg}"),
        }
    }
    if asked.is_empty() {
        asked.extend(SHAPES.map(|shape| (shape, None)));
    }

    println!("compute capability {}.{}", capability.0, capability.1);
    println!("heads,queries,keys,head_dim,mask,microseconds,low,high,teraflops,block_q,block_kv,ctas,stages");
    for (shape @ [heads, queries, keys, head_dim], tile) in asked {
        for mask in [AttentionMask::Full, AttentionMask::Causal] {
            let plan = derive_attention_plan(
                AttentionPlanRequest {
                    kind: AttentionScheduleKind::PrefillForward,
                    dtype: MmaDType::Bf16,
                    batch: 1,
                    seq_q: queries,
                    seq_kv: keys,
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
                    requested_block_q: 0,
                    requested_block_kv: 0,
                    requested_stages: 0,
                    requested_splits: 0,
                },
                facts,
            )
            .unwrap();
            let own = [plan.block_q, plan.block_kv, plan.cluster_ctas, plan.stages];
            let every = [[64, 1], [128, 1], [256, 1], [256, 2]].into_iter().flat_map(|[block_q, ctas]| {
                [64, 128, 256]
                    .into_iter()
                    .flat_map(move |block_kv| [2, 3].map(|stages| [block_q, block_kv, ctas, stages]))
            });
            let tiles: Vec<Tile> = match tile {
                Some(tile) => vec![tile],
                None => std::iter::once(own).chain(every.filter(|tile| *tile != own)).collect(),
            };
            time(&gpu, &mut stream, target, (shape, mask, plan.swizzle), &tiles, (runs, turns, tile.is_some()));
        }
    }
}

fn time(
    gpu: &Gpu,
    stream: &mut rime_runtime::Stream,
    target: TargetSm,
    ([heads, queries, keys, head_dim], mask, swizzle): ([u32; 4], AttentionMask, SwizzleMode),
    tiles: &[Tile],
    (runs, turns, must): (usize, usize, bool),
) {
    let values = |rows: u32, seed: usize| -> Vec<u16> {
        let element = |i: usize| ((i * 37 + i / head_dim as usize * 11 + seed) % 23) as f32 / 8.0 - 1.375;
        (0..(heads * rows * head_dim) as usize).map(|i| (element(i).to_bits() >> 16) as u16).collect()
    };
    let mut upload = |rows: u32, seed| {
        let dims = [heads, rows, head_dim].map(u64::from);
        gpu.from_host(stream, BufferDType::Bf16, &dims, &values(rows, seed)).unwrap()
    };
    let [q, k, v] = [upload(queries, 1), upload(keys, 2), upload(keys, 5)];
    let dims = [heads, queries, head_dim].map(u64::from);
    let output = gpu.zeros(stream, BufferDType::F32, &dims).unwrap();
    let sums = gpu.zeros(stream, BufferDType::F32, &dims[..2]).unwrap();
    let scale = Scalar::F32(std::f32::consts::LOG2_E / (head_dim as f32).sqrt());
    let mut first: Option<Vec<f32>> = None;
    let mut made: Vec<(Tile, Graph, usize, Vec<f64>)> = Vec::new();
    for tile @ [block_q, block_kv, ctas, stages] in tiles {
        let kernel = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: format!("attention_{block_q}_{block_kv}_{ctas}_{stages}"),
            target_sm: target,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: *block_q,
            block_kv: *block_kv,
            head_dim,
            stages: *stages,
            cluster_ctas: *ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: *ctas == 2,
            uses_pdl: false,
            mask,
            softcap: false,
            gqa_ratio: 1,
            swizzle,
        });
        let kernel = match kernel {
            Ok(kernel) => kernel,
            Err(why) if must => panic!("{tile:?}: {why:?}"),
            Err(_) => continue,
        };
        // SAFETY: rime-ptx emitted the PTX and its ABI together.
        let loaded = unsafe { Kernel::load_ptx(gpu, &kernel) }.unwrap();
        let mut step = Step::new();
        let [q, k, v, o, l] = [&q, &k, &v, &output, &sums].map(|tensor| step.tensor(tensor));
        for _ in 0..runs {
            step.launch(&loaded, &[q, k, v], &[o, l], &[scale]).unwrap();
        }
        let mut graph = gpu.compile(stream, step).unwrap();
        stream.replay(&mut graph).unwrap();
        let got: Vec<f32> = output.to_host(stream).unwrap();
        let known = first.get_or_insert_with(|| got.clone());
        for i in 0..512 {
            let at = i * 104_729 % got.len();
            assert!((got[at] - known[at]).abs() < 0.02, "{tile:?} at {at}: {} and {}", got[at], known[at]);
        }
        let start = Instant::now();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        let replays = (TURN / start.elapsed().as_secs_f64()).ceil().max(1.0) as usize;
        made.push((*tile, graph, replays, Vec::new()));
    }
    for _ in 0..turns {
        for (_, graph, replays, times) in &mut made {
            let start = Instant::now();
            for _ in 0..*replays {
                stream.replay(graph).unwrap();
            }
            stream.synchronize().unwrap();
            times.push(start.elapsed().as_secs_f64() / (*replays * runs) as f64);
        }
    }
    let (mask, share) = match mask {
        AttentionMask::Causal => ("causal", 0.5),
        _ => ("full", 1.0),
    };
    let work = 4.0 * share * [heads, queries, keys, head_dim].map(f64::from).iter().product::<f64>();
    for ([block_q, block_kv, ctas, stages], _, _, mut times) in made {
        times.sort_by(f64::total_cmp);
        let [low, middle, high] = [turns / 10, turns / 2, turns - 1 - turns / 10].map(|i| 1e6 * times[i]);
        println!(
            "{heads},{queries},{keys},{head_dim},{mask},{middle:.3},{low:.3},{high:.3},{:.1},{block_q},{block_kv},{ctas},{stages}",
            work / middle / 1e6
        );
    }
}
