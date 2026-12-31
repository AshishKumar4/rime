//! Attention, against 64-bit arithmetic.

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionMask, AttentionPlanRequest, GRADIENTS_MADE, AttentionScheduleKind,
    AttentionSurface, Bias, Carried, DecodeMergeSpec, checked_tile_cols, Dropout, FlashDecodeSpec, CodeKind, CodeScales, Codes, Gate, GateAct, KeyCache, KeySpans, Pages,
    QueryPrologue, Rope, RopePullback, Rounds, Sinks, derive_attention_plan, emit_attention_ptx, emit_decode_merge_ptx,
    products_family, two_passes, emit_gathered_bias_sum, emit_attention_row_support_ptx,
    emit_flash_decode_direct_ptx,
    emit_flash_decode_split_kv_ptx,
};
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType, SwizzleMode};
use rime_ptx::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Scalar, Step, Stream, Tensor, Value};

use crate::common::load;
use crate::{assert_near, device, sizes, upload, values};

/// Heads, queries, keys and elements of a head: no tile divides the queries or keys.
const HEADS: usize = 2;
const QUERIES: usize = 300;
const KEYS: usize = 400;
const HEAD_DIM: usize = 64;

/// `count` rows for every head, in multiples of 1/8, which BF16 holds.
fn rows(count: usize, seed: usize) -> Vec<f32> {
    (0..HEADS * count * HEAD_DIM)
        .map(|i| ((i * 37 + i / HEAD_DIM * 11 + seed) % 23) as f32 / 8.0 - 1.375)
        .collect()
}

fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().map(|x| f64::from(*x)).collect()
}

/// `a @ b` of each head, for `a[HEADS, rows, inner]` and `b[HEADS, inner, cols]`.
fn product(a: &[f64], b: &[f64], inner: usize, cols: usize) -> Vec<f64> {
    let rows = a.len() / HEADS / inner;
    let mut out = vec![0.0; HEADS * rows * cols];
    for (at, out) in out.chunks_mut(cols).enumerate() {
        let (head, row) = (at / rows, at % rows);
        for i in 0..inner {
            let a = a[(head * rows + row) * inner + i];
            let b = &b[(head * inner + i) * cols..][..cols];
            out.iter_mut().zip(b).for_each(|(out, b)| *out += a * b);
        }
    }
    out
}

/// `a[outer, rows, cols, ...]` with its rows and columns exchanged, each element of which is `block` numbers.
fn exchanged<T: Copy>(a: &[T], rows: usize, cols: usize, block: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len());
    for outer in a.chunks(rows * cols * block) {
        for at in 0..rows * cols {
            let (col, row) = (at / rows, at % rows);
            out.extend_from_slice(&outer[(row * cols + col) * block..][..block]);
        }
    }
    out
}

/// The factor of a query's product with a key.
fn scale() -> f64 {
    1.0 / (HEAD_DIM as f64).sqrt()
}

/// That factor as the kernels take it, which weigh by powers of 2.
fn scale_log2e() -> Scalar {
    Scalar::F32((scale() * std::f64::consts::LOG2_E) as f32)
}

/// The weight of every key for every query that sees it, and the base-2 logarithm of what each query's were divided by.
fn weights(q: &[f64], k: &[f64], sees: impl Fn(usize, usize) -> bool) -> (Vec<f64>, Vec<f64>) {
    let queries = q.len() / HEADS / HEAD_DIM;
    let mut weights = product(q, &exchanged(k, KEYS, HEAD_DIM, 1), HEAD_DIM, KEYS);
    let mut sums = Vec::new();
    for (at, weights) in weights.chunks_mut(KEYS).enumerate() {
        for (key, weight) in weights.iter_mut().enumerate() {
            *weight = if sees(at % queries, key) { (*weight * scale()).exp() } else { 0.0 };
        }
        let sum: f64 = weights.iter().sum();
        weights.iter_mut().for_each(|weight| *weight /= sum);
        sums.push(sum.log2());
    }
    (weights, sums)
}

/// What each query's output adds to `sum(cotangent * output)`, and the gradients of that by the queries, keys and values.
fn gradients(weights: &[f64], [q, k, v, cotangent]: [&[f64]; 4]) -> (Vec<f64>, [Vec<f64>; 3]) {
    let output = product(weights, v, KEYS, HEAD_DIM);
    let along: Vec<f64> = (output.chunks(HEAD_DIM).zip(cotangent.chunks(HEAD_DIM)))
        .map(|(output, cotangent)| output.iter().zip(cotangent).map(|(o, c)| o * c).sum())
        .collect();
    // What the sum gains with each product of a query and a key.
    let mut gains = product(cotangent, &exchanged(v, KEYS, HEAD_DIM, 1), HEAD_DIM, KEYS);
    for (at, gain) in gains.iter_mut().enumerate() {
        *gain = (*gain - along[at / KEYS]) * weights[at] * scale();
    }
    let by_key = |of: &[f64], rows: &[f64]| product(&exchanged(of, QUERIES, KEYS, 1), rows, QUERIES, HEAD_DIM);
    let gradients = [product(&gains, k, KEYS, HEAD_DIM), by_key(&gains, q), by_key(weights, cotangent)];
    (along, gradients)
}

/// The operand types attention takes: BF16, and fp32 as TF32, which every target multiplies with `mma.sync`
/// (`products_family`).
const DTYPES: [MmaDType; 2] = [MmaDType::Bf16, MmaDType::Tf32];

/// The family whose products attention in `dtype` issues on `target_sm`.
fn family(target_sm: TargetSm, dtype: MmaDType) -> NvidiaIsaFamily {
    products_family(NvidiaTargetFacts::for_sm(target_sm).unwrap().family, dtype)
}

/// `values` as operands of `dtype`: BF16 (`upload`), or the fp32 a `tf32` call reads, the same values, which TF32 holds
/// exactly.
fn upload_as(gpu: &Gpu, stream: &mut Stream, dims: &[u64], values: &[f32], dtype: MmaDType) -> Tensor {
    match dtype {
        MmaDType::Tf32 => gpu.from_host(stream, BufferDType::F32, dims, values).unwrap(),
        MmaDType::F16 => {
            let f16: Vec<u16> = values
                .iter()
                .map(|&x| {
                    let bits = x.to_bits();
                    let sign = ((bits >> 16) & 0x8000) as u16;
                    if bits & 0x7fff_ffff == 0 {
                        return sign;
                    }
                    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                    let mant = ((bits >> 13) & 0x03ff) as u16;
                    sign | ((exp as u16) << 10) | mant
                })
                .collect();
            gpu.from_host(stream, BufferDType::F16, dims, &f16).unwrap()
        }
        _ => upload(gpu, stream, dims, values),
    }
}

fn attention(
    target_sm: TargetSm,
    (direction, dtype, highest): (AttentionDirection, MmaDType, bool),
    mask: AttentionMask,
    [block_q, block_kv, cluster_ctas, stages]: [u32; 4],
) -> GeneratedKernel {
    emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "attention".into(),
        target_sm,
        direction,
        dtype,
        block_q,
        block_kv,
        head_dim: HEAD_DIM as u32,
        value_dim: HEAD_DIM as u32,
        stages,
        cluster_ctas,
        allow_nonportable_cluster: false,
        uses_cta_group_2: cluster_ctas == 2,
        uses_pdl: false,
        mask,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family(target_sm, dtype), dtype, HEAD_DIM as u32),
        surface: AttentionSurface { highest, ..AttentionSurface::default() },
        kv_splits: 1,
        packed_heads: 1,
    })
    .unwrap()
}

/// Every size of tile the target has, as `[block_q, block_kv, ctas, stages]`: on Blackwell one or two softmax warpgroups,
/// with the scores of one or two tiles of keys in flight (two from three stages on, and with four two warpgroups take
/// turns), rows of 64 and a pair of CTAs that share theirs among them; on Hopper two warpgroups, and with three stages
/// a tile's scores beside the values of the one before. Short windows leave each CTA a few tiles of keys, or one.
#[test]
fn attention_does_not_depend_on_its_tiles() {
    let (gpu, mut stream, target) = device();
    let (q, k, v) = (rows(QUERIES, 1), rows(KEYS, 2), rows(KEYS, 5));
    for dtype in DTYPES {
        let operands = [(QUERIES, &q), (KEYS, &k), (KEYS, &v)]
            .map(|(rows, values)| upload_as(&gpu, &mut stream, &sizes(&[HEADS, rows, HEAD_DIM]), values, dtype));
        let tiles: &[[u32; 4]] = match family(target, dtype) {
            NvidiaIsaFamily::BlackwellTcgen05Tmem => &[
                [128, 128, 1, 2],
                [256, 128, 2, 2],
                [128, 256, 1, 2],
                [256, 256, 2, 2],
                [256, 64, 1, 2],
                [256, 128, 1, 2],
                [64, 128, 1, 2],
                [128, 64, 1, 3],
                [256, 64, 1, 3],
                [256, 64, 1, 4],
            ],
            NvidiaIsaFamily::HopperWgmmaTma => &[[64, 128, 1, 2], [128, 128, 1, 2], [128, 64, 1, 2], [128, 64, 1, 3]],
            NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => &[[64, 128, 1, 2]],
        };
        let dims = sizes(&[HEADS, QUERIES, HEAD_DIM]);
        let windows = [40, 1].map(|window_size| AttentionMask::SlidingWindow { window_size });
        for mask in [AttentionMask::Full, AttentionMask::Causal].into_iter().chain(windows) {
            let sees = |query: usize, key: usize| match mask {
                AttentionMask::Full => true,
                AttentionMask::Causal => key <= query,
                AttentionMask::SlidingWindow { window_size } => key <= query && query - key < window_size as usize,
            };
            let (weights, expected_sums) = weights(&wide(&q), &wide(&k), sees);
            let expected = product(&weights, &wide(&v), KEYS, HEAD_DIM);
            for tile in tiles {
                let kernel = load(&gpu, &attention(target, (AttentionDirection::Forward, dtype, false), mask, *tile));
                let output = gpu.zeros(&mut stream, BufferDType::F32, &dims).unwrap();
                let [sums, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &dims[..2]).unwrap());
                let launch = kernel.launch(&operands.each_ref(), &[&output, &sums, &tail], &[scale_log2e()]);
                stream.run(launch.unwrap()).unwrap();
                let what = format!("{dtype:?} {mask:?}, {tile:?}");
                assert_near(&what, &values(&mut stream, &output), &expected, 0.01);
                assert_near(&what, &values(&mut stream, &sums), &expected_sums, 1e-4);
            }
        }
    }
}

#[test]
fn attention_goes_back_to_the_gradients_of_its_operands() {
    let (gpu, mut stream, target) = device();
    let all = [(QUERIES, 1), (KEYS, 2), (KEYS, 5), (QUERIES, 7)].map(|(count, seed)| (count, rows(count, seed)));
    for dtype in DTYPES {
        let operands = (all.each_ref())
            .map(|(count, values)| upload_as(&gpu, &mut stream, &sizes(&[HEADS, *count, HEAD_DIM]), values, dtype));
        let [q, k, v, cotangent] = all.each_ref().map(|(_, values)| wide(values));
        // With `mma.sync`, a square of 32 rows too, its four warps in two column groups; TF32's heads of 64 columns are
        // wide (`wide_heads`), which only 32 rows take, in four.
        let tiles: &[[u32; 4]] = match (family(target, dtype), dtype) {
            (NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma, _) => &[[64, 64, 1, 2]],
            (_, MmaDType::Tf32) => &[[32, 32, 1, 2]],
            (NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma, _) => &[[64, 64, 1, 2], [32, 32, 1, 2]],
        };
        for (mask, tile) in [AttentionMask::Full, AttentionMask::Causal].into_iter().flat_map(|mask| tiles.iter().map(move |tile| (mask, *tile))) {
            let sees = |query: usize, key: usize| mask == AttentionMask::Full || key <= query;
            let (weights, sums) = weights(&q, &k, sees);
            let (along, expected) = gradients(&weights, [&q, &k, &v, &cotangent]);
            let kernel = load(&gpu, &attention(target, (AttentionDirection::BackwardDkvDq, dtype, false), mask, tile));
            // Each row's LSE and what its rounding to `f32` lost, as a forward keeps them.
            let tail = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), &tail_of(&sums)).unwrap();
            let [sums, along] = [sums, along].map(|values| {
                let values: Vec<f32> = values.iter().map(|x| *x as f32).collect();
                gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), &values).unwrap()
            });
            let [dq, dk, dv] = [QUERIES, KEYS, KEYS]
                .map(|rows| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[HEADS, rows, HEAD_DIM])).unwrap());
            let [q, k, v, cotangent] = &operands;
            let args = [q, k, v, cotangent, &sums, &tail, &along, &dq];
            stream.run(kernel.launch(&args, &[&dq, &dk, &dv], &[scale_log2e()]).unwrap()).unwrap();
            for ((name, got), want) in [("dq", &dq), ("dk", &dk), ("dv", &dv)].into_iter().zip(&expected) {
                assert_near(&format!("{dtype:?} {mask:?} {tile:?} {name}"), &values(&mut stream, got), want, 0.01);
            }
        }
    }
}

/// The backward at the tiles the planner takes at length, 4096 queries and keys, over a call that no tile of them divides:
/// heads of 64, 128 and 256 columns, full and causal, every gradient against 64-bit arithmetic. The other tests' tiles of
/// a backward on Hopper and Blackwell are 64 by 64 at two stages, which no call at length takes there.
#[test]
fn attention_goes_back_at_the_planners_tiles() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    for width in [64, 128, 256] {
        let call = Call { layout: AttentionLayout::Bhsd, batch: 1, heads: 2, kv_heads: 2, queries: 200, keys: 200, width, value_width: width };
        let hosts = [1, 2, 5, 9].map(|seed| filled(call.heads * call.queries * width, seed));
        let [q, k, v, d_out] = hosts.each_ref().map(|values| upload(&gpu, &mut stream, &call.dims(call.heads, call.queries, width), values));
        let [q_wide, k_wide, v_wide, cotangent] = hosts.each_ref().map(|values| wide(values.as_slice()));
        let scale = Scalar::F32((scale_of(width) * std::f64::consts::LOG2_E) as f32);
        for mask in [AttentionMask::Full, AttentionMask::Causal] {
            let sees = move |_: usize, query: usize, key: usize| mask == AttentionMask::Full || key <= query;
            let reference = Reference {
                call,
                sees: &sees,
                initial: &|_, _, _| None,
                values: &v_wide,
                value_heads_width: width,
                bias: &|_, _, _, _| 0.0,
                fill: None,
                cap: None,
                drop: &|_, _, _, _| 1.0,
                scales: &|_, _, _, _| 1.0,
                rounds: None,
            };
            let (weights, out, sums) = reference.forward(&q_wide, &k_wide);
            let (along, expected, _) = reference.backward([&q_wide, &k_wide], (&weights, &out), &cotangent);
            let req = AttentionPlanRequest {
                seq_kv: 4096,
                num_kv_heads: call.kv_heads as u32,
                head_dim: width as u32,
                value_dim: width as u32,
                mask,
                ..request(AttentionScheduleKind::PrefillBackward, 4096, call.heads)
            };
            let plan = derive_attention_plan(req, facts).unwrap();
            let kernel = load(
                &gpu,
                &emit_attention_ptx(&AttentionCodegenSpec {
                    symbol: "planned".into(),
                    target_sm,
                    direction: AttentionDirection::BackwardDkvDq,
                    dtype: MmaDType::Bf16,
                    block_q: plan.block_q,
                    block_kv: plan.block_kv,
                    head_dim: width as u32,
                    value_dim: width as u32,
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
                })
                .unwrap(),
            );
            let [lse, along] = [&sums, &along].map(|values| values.iter().map(|x| *x as f32).collect::<Vec<f32>>());
            let [lse, tail, along] = [lse, tail_of(&sums), along]
                .map(|values| gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &values).unwrap());
            let [dq, dk, dv] = [(); 3].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &call.dims(call.heads, call.queries, width)).unwrap());
            let args = [&q, &k, &v, &d_out, &lse, &tail, &along, &dq];
            stream.run(kernel.launch(&args, &[&dq, &dk, &dv], &[scale]).unwrap()).unwrap();
            let what = format!("{width} wide, {mask:?}, {}x{} at {} stages", plan.block_q, plan.block_kv, plan.stages);
            for ((name, got), want) in [("dq", &dq), ("dk", &dk), ("dv", &dv)].into_iter().zip(&expected) {
                assert_near(&format!("{what}: {name}"), &values(&mut stream, got), want, 0.02);
            }
        }
    }
}

/// fp32 queries, keys and values off TF32's grid at the highest precision (`AttentionSurface::highest`): three TF32
/// products of each operand's parts keep fp32's accuracy, where one TF32 product keeps its operands' 10 bits. Forward and
/// backward, on every target, whose `mma.sync` multiplies TF32.
#[test]
fn attention_multiplies_fp32_at_the_highest_precision() {
    let (gpu, mut stream, target) = device();
    // Each value's low bits past TF32's 10, which a lone TF32 product drops.
    let fine = |count: usize, seed: usize| -> Vec<f32> {
        rows(count, seed).iter().enumerate().map(|(i, x)| x + ((i * 7919 + seed) % 1013) as f32 * 9.765_625e-5).collect()
    };
    let all = [(QUERIES, 1), (KEYS, 2), (KEYS, 5), (QUERIES, 7)].map(|(count, seed)| (count, fine(count, seed)));
    let dtype = MmaDType::Tf32;
    let operands = (all.each_ref())
        .map(|(count, values)| upload_as(&gpu, &mut stream, &sizes(&[HEADS, *count, HEAD_DIM]), values, dtype));
    let [q, k, v, cotangent] = all.each_ref().map(|(_, values)| wide(values));
    let (weights, sums) = weights(&q, &k, |_, _| true);
    let dims = sizes(&[HEADS, QUERIES, HEAD_DIM]);
    let forward = load(&gpu, &attention(target, (AttentionDirection::Forward, dtype, true), AttentionMask::Full, [64, 128, 1, 2]));
    let output = gpu.zeros(&mut stream, BufferDType::F32, &dims).unwrap();
    let [lse, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &dims[..2]).unwrap());
    let launch = forward.launch(&[&operands[0], &operands[1], &operands[2]], &[&output, &lse, &tail], &[scale_log2e()]);
    stream.run(launch.unwrap()).unwrap();
    assert_near("highest output", &values(&mut stream, &output), &product(&weights, &v, KEYS, HEAD_DIM), 2e-6);

    let (along, expected) = gradients(&weights, [&q, &k, &v, &cotangent]);
    let backward = load(&gpu, &attention(target, (AttentionDirection::BackwardDkvDq, dtype, true), AttentionMask::Full, [32, 32, 1, 2]));
    let tail = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), &tail_of(&sums)).unwrap();
    let [sums, along] = [sums, along].map(|values| {
        let values: Vec<f32> = values.iter().map(|x| *x as f32).collect();
        gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), &values).unwrap()
    });
    let [dq, dk, dv] = [QUERIES, KEYS, KEYS]
        .map(|rows| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[HEADS, rows, HEAD_DIM])).unwrap());
    let [q, k, v, cotangent] = &operands;
    let args = [q, k, v, cotangent, &sums, &tail, &along, &dq];
    stream.run(backward.launch(&args, &[&dq, &dk, &dv], &[scale_log2e()]).unwrap()).unwrap();
    for ((name, got), want) in [("dq", &dq), ("dk", &dk), ("dv", &dv)].into_iter().zip(&expected) {
        assert_near(&format!("highest {name}"), &values(&mut stream, got), want, 5e-6);
    }
}

/// An output gradient in fp32 beside BF16 operands (`AttentionSurface::split_grads`, as a gate's pullback leaves it): its
/// products take its two BF16 halves, so `dV`, linear in it, is the sum of its halves' own, which of the gradient rounded
/// to BF16 it is not; and each gradient is as 64-bit arithmetic has it, on every target.
#[test]
fn attention_goes_back_from_an_fp32_output_gradient() {
    let (gpu, mut stream, target) = device();
    let [q, k, v] = [(QUERIES, 1), (KEYS, 2), (KEYS, 5)].map(|(count, seed)| (count, rows(count, seed)));
    let [q_t, k_t, v_t] = [&q, &k, &v].map(|(count, values)| upload(&gpu, &mut stream, &sizes(&[HEADS, *count, HEAD_DIM]), values));
    // A gradient off BF16's grid: each element its nearest BF16 and the rest, a BF16 too.
    let grad: Vec<f32> = rows(QUERIES, 7).iter().enumerate().map(|(i, x)| x + ((i * 13 % 29) as f32 - 14.0) / 4096.0).collect();
    let hi: Vec<f32> = grad.iter().map(|x| bf16(f64::from(*x)) as f32).collect();
    let lo: Vec<f32> = grad.iter().zip(&hi).map(|(x, hi)| x - hi).collect();
    assert!(lo.iter().all(|x| f64::from(*x) == bf16(f64::from(*x))) && lo.iter().any(|x| *x != 0.0), "the rest is a BF16, not all 0");
    let [q, k, v] = [q, k, v].map(|(_, values)| wide(&values));
    let (weights, sums) = weights(&q, &k, |query, key| key <= query);
    let (along, expected) = gradients(&weights, [&q, &k, &v, &wide(&grad)]);
    let stats = |stream: &mut Stream, values: &[f32]| gpu.from_host(stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), values).unwrap();
    let tail = stats(&mut stream, &tail_of(&sums));
    let [sums, along] = [sums, along].map(|values| stats(&mut stream, &values.iter().map(|x| *x as f32).collect::<Vec<_>>()));
    let family = products_family(NvidiaTargetFacts::for_sm(target).unwrap().family, MmaDType::Bf16);
    let backward = |[block_q, block_kv]: [u32; 2]| {
        load(&gpu, &emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "attention".into(),
            target_sm: target,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q,
            block_kv,
            head_dim: HEAD_DIM as u32,
            value_dim: HEAD_DIM as u32,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: derive_gemm_swizzle(family, MmaDType::Bf16, HEAD_DIM as u32),
            surface: AttentionSurface { split_grads: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        }).unwrap())
    };
    // `[dQ, dK, dV]` of a gradient.
    let mut run = |kernel: &rime_runtime::Kernel, gradient: &[f32]| {
        let gradient = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES, HEAD_DIM]), gradient).unwrap();
        let [dq, dk, dv] = [QUERIES, KEYS, KEYS].map(|rows| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[HEADS, rows, HEAD_DIM])).unwrap());
        let args = [&q_t, &k_t, &v_t, &gradient, &sums, &tail, &along, &dq];
        stream.run(kernel.launch(&args, &[&dq, &dk, &dv], &[scale_log2e()]).unwrap()).unwrap();
        [&dq, &dk, &dv].map(|got| values(&mut stream, got))
    };
    // With `mma.sync`, a square of 32 rows too; `wgmma`'s rows come 64 at a time.
    let tiles: &[[u32; 2]] = match family {
        NvidiaIsaFamily::HopperWgmmaTma | NvidiaIsaFamily::BlackwellTcgen05Tmem => &[[64, 64]],
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => &[[64, 64], [32, 32]],
    };
    for &tile in tiles {
        let kernel = backward(tile);
        let got = run(&kernel, &grad);
        for ((name, got), want) in ["dq", "dk", "dv"].into_iter().zip(&got).zip(&expected) {
            assert_near(&format!("fp32 output gradient {tile:?} {name}"), got, want, 0.01);
        }
        if tile == [64, 64] {
            let [_, _, dv_hi] = run(&kernel, &hi);
            let [_, _, dv_lo] = run(&kernel, &lo);
            let halves: Vec<f64> = dv_hi.iter().zip(&dv_lo).map(|(hi, lo)| f64::from(*hi) + f64::from(*lo)).collect();
            assert_near("dV of an fp32 output gradient, its halves' summed", &got[2], &halves, 1e-5);
        }
    }
}

/// `D`, each row's `rowsum(dO ∘ O)`, of a delta call of either form (`AttentionSurface::delta`), BF16's and fp32's, and
/// BF16's of an fp32 output gradient (`split_grads`): of `O` as it reads it, or by the backward's own walk of the products.
#[test]
fn a_delta_call_is_each_rows_output_against_its_gradient() {
    let (gpu, mut stream, target) = device();
    let all = [(QUERIES, 1), (KEYS, 2), (KEYS, 5), (QUERIES, 7)].map(|(count, seed)| (count, rows(count, seed)));
    for (dtype, split_grads) in [(MmaDType::Bf16, false), (MmaDType::Tf32, false), (MmaDType::Bf16, true)] {
        let mut operands = (all.each_ref())
            .map(|(count, values)| upload_as(&gpu, &mut stream, &sizes(&[HEADS, *count, HEAD_DIM]), values, dtype));
        if split_grads {
            operands[3] = upload_as(&gpu, &mut stream, &sizes(&[HEADS, QUERIES, HEAD_DIM]), &all[3].1, MmaDType::Tf32);
        }
        let [q, k, v, cotangent] = all.each_ref().map(|(_, values)| wide(values));
        let (weights, sums) = weights(&q, &k, |query, key| key <= query);
        let (along, _) = gradients(&weights, [&q, &k, &v, &cotangent]);
        let output: Vec<f32> = product(&weights, &v, KEYS, HEAD_DIM).iter().map(|x| *x as f32).collect();
        let stats = |stream: &mut Stream, values: &[f32]| gpu.from_host(stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), values).unwrap();
        let tail = stats(&mut stream, &tail_of(&sums));
        let sums = stats(&mut stream, &sums.iter().map(|x| *x as f32).collect::<Vec<_>>());
        let output = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES, HEAD_DIM]), &output).unwrap();
        // TF32's heads of 64 columns take 32 rows (`wide_heads`).
        let [block_q, block_kv] = if dtype == MmaDType::Tf32 { [32, 32] } else { [64, 64] };
        for products in [false, true] {
            let kernel = load(&gpu, &emit_attention_ptx(&AttentionCodegenSpec {
                symbol: "delta".into(),
                target_sm: target,
                direction: AttentionDirection::BackwardDkvDq,
                dtype,
                block_q,
                block_kv,
                head_dim: HEAD_DIM as u32,
                value_dim: HEAD_DIM as u32,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Causal,
                softcap: false,
                gqa_ratio: 1,
                swizzle: derive_gemm_swizzle(family(target, dtype), dtype, HEAD_DIM as u32),
                surface: AttentionSurface { delta: true, delta_products: products, dq_only: true, split_grads, ..AttentionSurface::default() },
                kv_splits: 1,
                packed_heads: 1,
            }).unwrap_or_else(|e| panic!("{dtype:?} delta, products {products}, fp32 gradient {split_grads}: {e}")));
            let terms = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES])).unwrap();
            let [q, k, v, cotangent] = &operands;
            let mut args = vec![q, k, v, cotangent, &sums, &tail];
            if !products {
                args.push(&output);
            }
            args.push(&terms);
            stream.run(kernel.launch(&args, &[&terms], &[scale_log2e()]).unwrap()).unwrap();
            assert_near(&format!("{dtype:?} delta, products {products}, fp32 gradient {split_grads}"), &values(&mut stream, &terms), &along, 0.01);
        }
    }
    // Coalesced subwarp-per-row gated output delta (`LDG.E.128`/`STG.E.128`): `vec_w = 8` (`narrow_output = true`,
    // `row_lanes = 4` at `Dv = 32`, `row_lanes = 16` predicated + per-head gate at `Dv = 72`, `row_lanes = 32` at `Dv = 256`),
    // `accurate = true` gated `narrow_output = true` at `Dv = 64`, plus `vec_w = 4` mixed/FP32 `O` at `Dv = 256`.
    for (dv, split_grads, narrow_output, per_head, accurate) in [
        (32usize, false, true, false, false),
        (64, false, true, false, true),
        (72, false, true, true, false),
        (256, false, true, false, false),
        (256, false, false, false, false),
        (256, true, false, false, false),
    ] {
        let (h, sq) = (2usize, 64usize);
        let gate_scale = 1.25f32;
        let gate = Gate { act: GateAct::Sigmoid, per_head, scale: gate_scale.to_bits(), keeps_ungated: false, dtype: ReductionIoDType::Bf16 };
        let g_width = if per_head { 1 } else { dv };
        let o_h = filled(h * sq * dv, 11);
        let do_h = filled(h * sq * dv, 17);
        let g_h = filled(h * sq * g_width, 23);
        let qkv_buf = upload_as(&gpu, &mut stream, &sizes(&[h, sq, dv]), &o_h, MmaDType::Bf16);
        let o_buf = if narrow_output {
            upload_as(&gpu, &mut stream, &sizes(&[h, sq, dv]), &o_h, MmaDType::Bf16)
        } else {
            gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq, dv]), &o_h).unwrap()
        };
        let g_buf = upload_as(&gpu, &mut stream, &sizes(&[h, sq, g_width]), &g_h, MmaDType::Bf16);
        let dummy = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let do_dt = if split_grads { MmaDType::Tf32 } else { MmaDType::Bf16 };
        let do_buf = upload_as(&gpu, &mut stream, &sizes(&[h, sq, dv]), &do_h, do_dt);
        let mut want_d = vec![0.0f64; h * sq];
        let mut want_dg = vec![0.0f64; h * sq * g_width];
        let mut want_de = vec![0.0f64; h * sq * dv];
        for hi in 0..h {
            for qi in 0..sq {
                let mut sum = 0.0f64;
                let mut gsum = 0.0f64;
                for ci in 0..dv {
                    let idx = (hi * sq + qi) * dv + ci;
                    let g_idx = if per_head { hi * sq + qi } else { idx };
                    let o = if narrow_output {
                        f64::from(f32::from_bits(o_h[idx].to_bits() & 0xFFFF_0000))
                    } else {
                        f64::from(o_h[idx])
                    };
                    let d_o = if split_grads { f64::from(do_h[idx]) } else { f64::from(f32::from_bits(do_h[idx].to_bits() & 0xFFFF_0000)) };
                    let g = f64::from(f32::from_bits(g_h[g_idx].to_bits() & 0xFFFF_0000));
                    let (sig, dsig) = act_of(GateAct::Sigmoid, g);
                    let scaled = d_o * f64::from(gate_scale);
                    let de = if split_grads { scaled * sig } else { bf16(scaled * sig) };
                    want_de[idx] = de;
                    let dg_term = scaled * o * dsig;
                    if per_head {
                        gsum += dg_term;
                    } else {
                        want_dg[idx] = dg_term;
                    }
                    sum += de * o;
                }
                want_d[hi * sq + qi] = sum;
                if per_head {
                    want_dg[hi * sq + qi] = gsum;
                }
            }
        }
        let block = if matches!(family(target, MmaDType::Bf16), NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma) {
            32
        } else {
            64
        };
        let spec = AttentionCodegenSpec {
            symbol: format!(
                "delta_d{dv}_sg{}_no{}_ph{}_acc{}",
                usize::from(split_grads),
                usize::from(narrow_output),
                usize::from(per_head),
                usize::from(accurate)
            ),
            target_sm: target,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: block,
            block_kv: block,
            head_dim: dv as u32,
            value_dim: dv as u32,
            stages: 1,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: derive_gemm_swizzle(family(target, MmaDType::Bf16), MmaDType::Bf16, dv as u32),
            surface: AttentionSurface {
                delta: true,
                delta_products: false,
                dq_only: true,
                split_grads,
                narrow_output,
                accurate,
                gate: Some(gate),
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        };
        let kernel = load(&gpu, &emit_attention_ptx(&spec).unwrap());
        let d_buf = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let de_buf = gpu.zeros(&mut stream, if split_grads { BufferDType::F32 } else { BufferDType::Bf16 }, &sizes(&[h, sq, dv])).unwrap();
        let dg_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &sizes(&[h, sq, g_width])).unwrap();
        stream.run(kernel.launch(&[&qkv_buf, &qkv_buf, &qkv_buf, &g_buf, &do_buf, &dummy, &dummy, &o_buf, &d_buf], &[&d_buf, &de_buf, &dg_buf], &[scale_log2e()]).unwrap()).unwrap();
        assert_near(&format!("Dv={dv} gated delta D sg={split_grads} no={narrow_output} ph={per_head} acc={accurate}"), &values(&mut stream, &d_buf), &want_d, 1e-2);
        assert_near(&format!("Dv={dv} gated delta dO_eff sg={split_grads} no={narrow_output} ph={per_head} acc={accurate}"), &values(&mut stream, &de_buf), &want_de, 2e-2);
        assert_near(&format!("Dv={dv} gated delta dgate sg={split_grads} no={narrow_output} ph={per_head} acc={accurate}"), &values(&mut stream, &dg_buf), &want_dg, 2e-2);
    }
}

/// fp32 values off TF32's grid over one key, whose weight is exactly 1: each output is its value rounded to the nearest
/// TF32 (ties away from zero), as XLA's TF32 products round their operands, where the tensor cores alone would cut it;
/// NVIDIA's canonical NaN stays a NaN.
#[test]
fn attention_rounds_fp32_operands_to_the_nearest_tf32() {
    let (gpu, mut stream, target) = device();
    let dtype = MmaDType::Tf32;
    let mut fine: Vec<f32> =
        rows(1, 3).iter().enumerate().map(|(i, x)| x + ((i * 7919 + 3) % 1013) as f32 * 9.765_625e-5).collect();
    fine[5] = f32::from_bits(0x7FFF_FFFF);
    let q = upload_as(&gpu, &mut stream, &sizes(&[HEADS, QUERIES, HEAD_DIM]), &rows(QUERIES, 1), dtype);
    let [k, v] = [rows(1, 2), fine.clone()].map(|values| upload_as(&gpu, &mut stream, &sizes(&[HEADS, 1, HEAD_DIM]), &values, dtype));
    let dims = sizes(&[HEADS, QUERIES, HEAD_DIM]);
    let forward = load(&gpu, &attention(target, (AttentionDirection::Forward, dtype, false), AttentionMask::Full, [64, 128, 1, 2]));
    let output = gpu.zeros(&mut stream, BufferDType::F32, &dims).unwrap();
    let [lse, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &dims[..2]).unwrap());
    stream.run(forward.launch(&[&q, &k, &v], &[&output, &lse, &tail], &[scale_log2e()]).unwrap()).unwrap();
    // The two TF32s around a value, the nearer of them; ties away from zero. A NaN is no number to round.
    let cut = |x: f32| f32::from_bits(x.to_bits() & 0xFFFF_E000);
    let nearest = |x: f32| {
        let (low, high) = (cut(x), f32::from_bits(cut(x).to_bits() + 0x2000));
        if x.is_nan() || (x - low).abs() < (high - x).abs() { low } else { high }
    };
    let got = values(&mut stream, &output);
    let want: Vec<f32> = (0..HEADS * QUERIES * HEAD_DIM).map(|at| nearest(fine[at / (QUERIES * HEAD_DIM) * HEAD_DIM + at % HEAD_DIM])).collect();
    assert!(fine.iter().any(|x| nearest(*x) != cut(*x)), "some value rounds up");
    for (at, (got, want)) in got.iter().zip(&want).enumerate() {
        assert!(if want.is_nan() { got.is_nan() } else { got == want }, "{at}: {got} for {want}");
    }
}

/// Prefill attention for its cycles (`NVGPU_LEAN_TIMED=rime_attn NVGPU_LEAN_VERBOSE=1` prints each launch's), at the
/// planner's tiles (and a forward's of 128 keys, and of two stages): heads of 128 (8 query heads over 2 of keys), causal
/// and full, forward and backward, a forward of heads of 256, and absorbed
/// MLA's forward (576 wide, its values the keys' leading 512, 16 query heads over one), over 1024 queries and keys. The
/// timing job runs it (`--ignored`).
#[test]
#[ignore]
fn attention_for_its_cycles() {
    const SEQ: usize = 1024;
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    for (d, dv, hq, hkv) in [(128usize, 128usize, 8usize, 2usize), (256, 256, 8, 2), (576, 512, 16, 1)] {
        let in_key = dv != d;
        for mask in [AttentionMask::Causal, AttentionMask::Full] {
            // The planner's tile, and for a forward of heads of 128 a tile of 128 keys and one of two stages beside it,
            // as `(direction, keys, stages)`.
            let tiles: &[(AttentionDirection, u32, u32)] = match d {
                128 => &[
                    (AttentionDirection::Forward, 0, 0),
                    (AttentionDirection::Forward, 128, 0),
                    (AttentionDirection::Forward, 0, 2),
                    (AttentionDirection::BackwardDkvDq, 0, 0),
                ],
                _ => &[(AttentionDirection::Forward, 0, 0)],
            };
            for &(direction, keys, stages) in tiles {
                let forward = direction == AttentionDirection::Forward;
                let kind = if forward { AttentionScheduleKind::PrefillForward } else { AttentionScheduleKind::PrefillBackward };
                let req = AttentionPlanRequest {
                    seq_kv: SEQ as u32,
                    num_kv_heads: hkv as u32,
                    head_dim: d as u32,
                    value_dim: dv as u32,
                    mask,
                    values_in_key: in_key,
                    requested_block_kv: keys,
                    requested_stages: stages,
                    ..request(kind, SEQ, hq)
                };
                let Ok(plan) = derive_attention_plan(req, facts) else {
                    eprintln!("attention rime_attn_{d}: no tile of {keys} keys");
                    continue;
                };
                let symbol = format!("rime_attn_{d}_{mask:?}_{}_{}_{}", if forward { "fwd" } else { "bwd" }, plan.block_kv, plan.stages)
                    .to_lowercase();
                eprintln!("attention {symbol}: {}x{} keys, {} stages, {} threads", plan.block_q, plan.block_kv, plan.stages, plan.threads_per_block);
                let kernel = load(
                    &gpu,
                    &emit_attention_ptx(&AttentionCodegenSpec {
                        symbol,
                        target_sm: target,
                        direction,
                        dtype: MmaDType::Bf16,
                        block_q: plan.block_q,
                        block_kv: plan.block_kv,
                        head_dim: d as u32,
                        value_dim: dv as u32,
                        stages: plan.stages,
                        cluster_ctas: plan.cluster_ctas,
                        allow_nonportable_cluster: false,
                        uses_cta_group_2: plan.uses_cta_group_2,
                        uses_pdl: false,
                        mask,
                        softcap: false,
                        gqa_ratio: (hq / hkv) as u32,
                        swizzle: plan.swizzle,
                        surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: hq as u32, values_in_key: in_key, ..AttentionSurface::default() },
                        kv_splits: 1,
                        packed_heads: 1,
                    })
                    .unwrap(),
                );
                let tensor = |stream: &mut Stream, dims: &[usize]| upload(&gpu, stream, &sizes(dims), &vec![0.0; dims.iter().product()]);
                let fp32 = |stream: &mut Stream, dims: &[usize]| gpu.zeros(stream, BufferDType::F32, &sizes(dims)).unwrap();
                let (q, k, v) = (tensor(&mut stream, &[1, SEQ, hq, d]), tensor(&mut stream, &[1, SEQ, hkv, d]), tensor(&mut stream, &[1, SEQ, hkv, dv]));
                let [sums, tail] = [(); 2].map(|()| fp32(&mut stream, &[1, hq, SEQ]));
                let scale = Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32);
                if forward {
                    let output = fp32(&mut stream, &[1, SEQ, hq, dv]);
                    let inputs: Vec<&Tensor> = if in_key { vec![&q, &k] } else { vec![&q, &k, &v] };
                    stream.run(kernel.launch(&inputs, &[&output, &sums, &tail], &[scale]).unwrap()).unwrap();
                } else {
                    let (cotangent, along) = (tensor(&mut stream, &[1, SEQ, hq, dv]), fp32(&mut stream, &[1, hq, SEQ]));
                    let [dq, dk, dval] = [(hq, d), (hkv, d), (hkv, dv)].map(|(heads, width)| fp32(&mut stream, &[1, SEQ, heads, width]));
                    let args = [&q, &k, &v, &cotangent, &sums, &tail, &along, &dq];
                    stream.run(kernel.launch(&args, &[&dq, &dk, &dval], &[scale]).unwrap()).unwrap();
                }
            }
        }
    }
}

/// Attention over `keys` keys of a batch of one, with everything about its kernel left to the planner.
fn request(kind: AttentionScheduleKind, queries: usize, heads: usize) -> AttentionPlanRequest {
    AttentionPlanRequest {
        kind,
        dtype: MmaDType::Bf16,
        batch: 1,
        seq_q: queries as u32,
        seq_kv: KEYS as u32,
        num_q_heads: heads as u32,
        num_kv_heads: HEADS as u32,
        head_dim: HEAD_DIM as u32,
        value_dim: HEAD_DIM as u32,
        page_size: 0,
        mask: AttentionMask::Full,
        softcap: false,
        has_sinks: false,
        has_doc_ids: false,
        accurate: false,
        uses_pdl: false,
        requested_block_q: 0,
        requested_block_kv: 0,
        requested_stages: 0,
        requested_splits: 0,
        keeps_probabilities: false,
        staged_key_bytes: 0,
        values_in_key: false,
        makes: GRADIENTS_MADE,
        split_grads: false,
    }
}

/// The cap on a product, which these kernels ignore.
const NO_CAP: Scalar = Scalar::F32(0.0);

/// One token of eight heads for each head of keys, of which a cache is not full: in one launch, and in parts of the keys
/// that a second launch merges.
#[test]
fn decoding_is_attention_whole_and_in_parts() {
    const SHARING: usize = 8;
    const CACHED: usize = 333;
    let (gpu, mut stream, target_sm) = device();
    let (q, k, v) = (rows(SHARING, 1), rows(KEYS, 2), rows(KEYS, 5));
    let (weights, expected_sums) = weights(&wide(&q), &wide(&k), |_, key| key < CACHED);
    let expected = product(&weights, &wide(&v), KEYS, HEAD_DIM);
    let heads = HEADS * SHARING;
    let q = upload(&gpu, &mut stream, &sizes(&[1, 1, heads, HEAD_DIM]), &q);
    let [k, v] = [k, v].map(|values| {
        let by_key = exchanged(&values, HEADS, KEYS, HEAD_DIM);
        upload(&gpu, &mut stream, &sizes(&[1, KEYS, HEADS, HEAD_DIM]), &by_key)
    });
    let cached = gpu.from_host(&mut stream, BufferDType::S32, &[1], &[CACHED as i32]).unwrap();
    let args = [&q, &k, &v, &cached];
    let spec = |kind, requested_splits| FlashDecodeSpec {
        target_sm,
        io_dtype: ReductionIoDType::Bf16,
        req: AttentionPlanRequest { requested_splits, ..request(kind, 1, heads) },
        kv_head_major_pages: false,
        has_spans: false,
    };
    let run = |stream: &mut Stream, kernel: GeneratedKernel, args: &[&Tensor], outputs: (BufferDType, &[usize]), sums: &[usize], scalars: &[Scalar]| {
        let output = gpu.zeros(stream, outputs.0, &sizes(outputs.1)).unwrap();
        let sums = gpu.zeros(stream, BufferDType::F32, &sizes(sums)).unwrap();
        let launch = load(&gpu, &kernel).launch(args, &[&output, &sums], scalars);
        stream.run(launch.unwrap()).unwrap();
        [output, sums]
    };
    let scalars = [scale_log2e(), NO_CAP];

    let whole = emit_flash_decode_direct_ptx(spec(AttentionScheduleKind::DecodeDirect, 0)).unwrap();
    let whole = run(&mut stream, whole, &args, (BufferDType::Bf16, &[1, 1, heads, HEAD_DIM]), &[1, heads, 1], &scalars);
    assert_near("whole", &values(&mut stream, &whole[0]), &expected, 0.01);
    assert_near("whole", &values(&mut stream, &whole[1]), &expected_sums, 1e-4);
    // Cover both in-warp register merge (`splits <= 32`) and multi-pass strided warp-0 merge (`splits = 40`, with empty tail splits).
    for splits in [3u32, 40u32] {
        let parts = emit_flash_decode_split_kv_ptx(spec(AttentionScheduleKind::DecodeSplitKv, splits)).unwrap();
        let parts = run(&mut stream, parts, &args, (BufferDType::F32, &[heads, 1, splits as usize, HEAD_DIM]), &[heads, 1, splits as usize], &scalars);
        let merge = emit_decode_merge_ptx(DecodeMergeSpec {
            target_sm,
            io_dtype: ReductionIoDType::Bf16,
            splits,
            value_dim: HEAD_DIM as u32,
            heads: heads as u32,
            sinks: None,
            carried: None,
            gate: None,
            accurate: false,
            uses_pdl: false,
        })
        .unwrap();
        let merged = run(&mut stream, merge, &parts.each_ref(), (BufferDType::Bf16, &[heads, 1, HEAD_DIM]), &[heads, 1], &[]);
        let tag = format!("in {splits} parts");
        assert_near(&tag, &values(&mut stream, &merged[0]), &expected, 0.01);
        assert_near(&tag, &values(&mut stream, &merged[1]), &expected_sums, 1e-4);
    }
}

/// Non-monotonic and negative document IDs packed across multiple tiles, exercising the CTA disjoint-doc interval
/// skip in `surface.rs` (`emit_key_range` and `emit_query_range`) across both forward and two-pass backward.
#[test]
fn attention_keeps_packed_documents_apart_and_goes_back() {
    let (gpu, mut stream, target_sm) = device();
    let call = Call { layout: AttentionLayout::Bshd, batch: 1, heads: HEADS, kv_heads: HEADS, queries: QUERIES, keys: KEYS, width: HEAD_DIM, value_width: HEAD_DIM };
    fn document(token: usize) -> i32 {
        if token < 90 { 10 } else if token < 190 { -5 } else if token < 280 { 3 } else { -100 }
    }
    let q_host = filled(call.queries * HEADS * HEAD_DIM, 1);
    let k_host = filled(call.keys * HEADS * HEAD_DIM, 2);
    let v_host = filled(call.keys * HEADS * HEAD_DIM, 5);
    let cotangent_host = filled(call.queries * HEADS * HEAD_DIM, 7);
    let (q_wide, k_wide, v_wide) = (wide(&q_host), wide(&k_host), wide(&v_host));
    let sees = |_: usize, query: usize, key: usize| key <= query && document(key) == document(query);
    let reference = Reference {
        call,
        sees: &sees,
        initial: &|_, _, _| None,
        values: &v_wide,
        value_heads_width: HEAD_DIM,
        bias: &|_, _, _, _| 0.0,
        fill: None,
        cap: None,
        drop: &|_, _, _, _| 1.0,
        scales: &|_, _, _, _| 1.0,
        rounds: None,
    };
    let (weights, expected_out, expected_sums) = reference.forward(&q_wide, &k_wide);
    let expected_out_bf16: Vec<f64> = expected_out.iter().map(|x| bf16(*x)).collect();
    let (along, [exp_dq, exp_dk, exp_dv], _) =
        reference.backward([&q_wide, &k_wide], (&weights, &expected_out_bf16), &wide(&cotangent_host));

    let q = upload(&gpu, &mut stream, &call.dims(HEADS, call.queries, HEAD_DIM), &q_host);
    let k = upload(&gpu, &mut stream, &call.dims(HEADS, call.keys, HEAD_DIM), &k_host);
    let v = upload(&gpu, &mut stream, &call.dims(HEADS, call.keys, HEAD_DIM), &v_host);
    let d_out = upload(&gpu, &mut stream, &call.dims(HEADS, call.queries, HEAD_DIM), &cotangent_host);
    // Full-sequence runs `[0, keys)` so ONLY CTA disjoint-doc interval skipping (`spans.ids`) narrows walked tiles.
    let spans_data = Spans {
        starts: vec![0i32; call.queries],
        ends: vec![call.keys as i32; call.queries],
        query_ids: (0..call.queries).map(document).collect(),
        key_ids: (0..call.keys).map(document).collect(),
        bits: Vec::new(),
    };
    let spans_form = KeySpans { runs: 1, ids: true, bits: false };
    let span_tensors = span_operands(&gpu, &mut stream, call, spans_form, &spans_data);
    let surface = AttentionSurface { layout: call.layout, spans: Some(spans_form), ..AttentionSurface::default() };
    let scale = Scalar::F32((scale_of(HEAD_DIM) * std::f64::consts::LOG2_E) as f32);

    let output = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(HEADS, call.queries, HEAD_DIM)).unwrap();
    let lse = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
    let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
    let causal_kernel = |dir, surf| {
        let spec = AttentionCodegenSpec {
            mask: AttentionMask::Causal,
            ..surface_spec(target_sm, dir, call, (surf, false), false)
        };
        load(&gpu, &emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("packed docs {dir:?}: {e}")))
    };
    let fwd = causal_kernel(AttentionDirection::Forward, surface);
    let mut fwd_args = vec![q.clone(), k.clone(), v.clone()];
    fwd_args.extend(span_tensors.iter().cloned());
    let fwd_refs: Vec<&Tensor> = fwd_args.iter().collect();
    stream.run(fwd.launch(&fwd_refs, &[&output, &lse, &lse_tail], &[scale]).unwrap()).unwrap();
    assert_near("outputs", &values(&mut stream, &output), &laid(call, &expected_out, HEAD_DIM), 0.01);
    assert_near("sums", &values(&mut stream, &lse), &expected_sums, 1e-4);

    // Backward: two-pass deterministic (`BackwardDq` walks keys via `emit_key_range`, `BackwardDkvDq` walks queries
    // via `emit_query_range`), verifying BOTH disjoint-doc skip paths end-to-end.
    let bwd_surface = AttentionSurface { deterministic: true, ..surface };
    let delta_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &along.iter().map(|x| *x as f32).collect::<Vec<_>>()).unwrap();
    let dq = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(HEADS, call.queries, HEAD_DIM)).unwrap();
    let dk = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(HEADS, call.keys, HEAD_DIM)).unwrap();
    let dv = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(HEADS, call.keys, HEAD_DIM)).unwrap();
    let mut bwd_args = vec![q, k, v, d_out, lse, lse_tail, delta_buf];
    bwd_args.extend(span_tensors);
    let bwd_refs: Vec<&Tensor> = bwd_args.iter().collect();
    let dq_pass = causal_kernel(AttentionDirection::BackwardDq, bwd_surface);
    let dkv_pass = causal_kernel(AttentionDirection::BackwardDkvDq, bwd_surface);
    stream.run(dq_pass.launch(&bwd_refs, &[&dq], &[scale]).unwrap()).unwrap();
    stream.run(dkv_pass.launch(&bwd_refs, &[&dk, &dv], &[scale]).unwrap()).unwrap();
    for ((name, got), want) in [("dq", &dq), ("dk", &dk), ("dv", &dv)].into_iter().zip([exp_dq, exp_dk, exp_dv]) {
        assert_near(name, &values(&mut stream, got), &want, 0.02);
    }

    // Disjoint-doc skip proof with poisoned NaN tiles and a truly unmatched CTA (AttentionMask::Full, full-sequence
    // runs `[0, 256)` so ONLY CTA-level disjoint-doc interval skipping can prevent entering MMA with NaN operands):
    // 1. Forward + BackwardDq (`emit_key_range`): q[0..128]=doc 10, q[128..256]=doc 999 (unmatched CTA);
    //    k[0..128]=doc 10 (finite), k[128..256]=doc 20 (V=NaN). If `emit_key_range` skip disappears, P@V multiplies
    //    `0 * NaN = NaN` and poisons both CTAs.
    // 2. BackwardDkvDq (`emit_query_range`): k[0..128]=doc 10, k[128..256]=doc 999 (unmatched CTA);
    //    q[0..128]=doc 10 (finite), q[128..256]=doc 20 (Q=NaN, dO=NaN). If `emit_query_range` skip disappears,
    //    P^T@dO and dS^T@Q multiply `0 * NaN = NaN` and poison both CTAs.
    {
        let skip_call = Call { layout: AttentionLayout::Bshd, batch: 1, heads: 1, kv_heads: 1, queries: 256, keys: 256, width: HEAD_DIM, value_width: HEAD_DIM };
        let base_q = filled(256 * HEAD_DIM, 11);
        let base_k = filled(256 * HEAD_DIM, 13);
        let base_v = filled(256 * HEAD_DIM, 17);
        let base_do = filled(256 * HEAD_DIM, 19);

        // Part A: `emit_key_range` (Forward) — V[128..256] poisoned with NaN; CTA 0 matches only k[0..128], CTA 1 unmatched.
        let mut v_poison = base_v.clone();
        v_poison[128 * HEAD_DIM..].fill(f32::NAN);
        let spans_key_skip = Spans {
            starts: vec![0i32; 256],
            ends: vec![256i32; 256],
            query_ids: (0..256).map(|t| if t < 128 { 10 } else { 999 }).collect(),
            key_ids: (0..256).map(|t| if t < 128 { 10 } else { 20 }).collect(),
            bits: Vec::new(),
        };
        let sp_key = span_operands(&gpu, &mut stream, skip_call, spans_form, &spans_key_skip);
        let q_t = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &base_q);
        let k_t = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &base_k);
        let v_p = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &v_poison);
        let sentinel = vec![1.25f32; 256 * HEAD_DIM];
        let out_p = gpu.from_host(&mut stream, BufferDType::F32, &skip_call.dims(1, 256, HEAD_DIM), &sentinel).unwrap();
        let lse_p = gpu.zeros(&mut stream, BufferDType::F32, &skip_call.stats()).unwrap();
        let tail_p = gpu.zeros(&mut stream, BufferDType::F32, &skip_call.stats()).unwrap();
        let fwd_full = load(&gpu, &surface_kernel(target_sm, AttentionDirection::Forward, skip_call, (surface, false), false));
        let mut args_a = vec![q_t, k_t, v_p];
        args_a.extend(sp_key);
        let refs_a: Vec<&Tensor> = args_a.iter().collect();
        stream.run(fwd_full.launch(&refs_a, &[&out_p, &lse_p, &tail_p], &[scale]).unwrap()).unwrap();
        let got_out = values(&mut stream, &out_p);
        assert!(got_out.iter().all(|x| x.is_finite()), "emit_key_range failed to skip NaN doc tile");
        assert!(got_out[128 * HEAD_DIM..].iter().all(|&x| x == 0.0), "unmatched CTA 1 must output exact 0.0");

        // Part B: `emit_query_range` (BackwardDkvDq) — Q/dO[128..256] poisoned with NaN; CTA 0 matches q[0..128], CTA 1 unmatched.
        let mut q_poison = base_q;
        let mut do_poison = base_do;
        q_poison[128 * HEAD_DIM..].fill(f32::NAN);
        do_poison[128 * HEAD_DIM..].fill(f32::NAN);
        let spans_q_skip = Spans {
            starts: vec![0i32; 256],
            ends: vec![256i32; 256],
            query_ids: (0..256).map(|t| if t < 128 { 10 } else { 20 }).collect(),
            key_ids: (0..256).map(|t| if t < 128 { 10 } else { 999 }).collect(),
            bits: Vec::new(),
        };
        let sp_q = span_operands(&gpu, &mut stream, skip_call, spans_form, &spans_q_skip);
        let qp_t = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &q_poison);
        let kp_t = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &base_k);
        let vp_t = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &base_v);
        let dop_t = upload(&gpu, &mut stream, &skip_call.dims(1, 256, HEAD_DIM), &do_poison);
        let lse_b = gpu.zeros(&mut stream, BufferDType::F32, &skip_call.stats()).unwrap();
        let tail_b = gpu.zeros(&mut stream, BufferDType::F32, &skip_call.stats()).unwrap();
        let drow_b = gpu.zeros(&mut stream, BufferDType::F32, &skip_call.stats()).unwrap();
        let dk_p = gpu.from_host(&mut stream, BufferDType::F32, &skip_call.dims(1, 256, HEAD_DIM), &sentinel).unwrap();
        let dv_p = gpu.from_host(&mut stream, BufferDType::F32, &skip_call.dims(1, 256, HEAD_DIM), &sentinel).unwrap();
        let dkv_full = load(&gpu, &surface_kernel(target_sm, AttentionDirection::BackwardDkvDq, skip_call, (bwd_surface, false), false));
        let mut args_b = vec![qp_t, kp_t, vp_t, dop_t, lse_b, tail_b, drow_b];
        args_b.extend(sp_q);
        let refs_b: Vec<&Tensor> = args_b.iter().collect();
        stream.run(dkv_full.launch(&refs_b, &[&dk_p, &dv_p], &[scale]).unwrap()).unwrap();
        for (name, buf) in [("dk", &dk_p), ("dv", &dv_p)] {
            let got = values(&mut stream, buf);
            assert!(got.iter().all(|x| x.is_finite()), "emit_query_range failed to skip NaN doc tile in {name}");
            assert!(got[128 * HEAD_DIM..].iter().all(|&x| x == 0.0), "unmatched key CTA 1 must output exact 0.0 in {name}");
        }
    }
}

/// A call of `heads` query heads to a batch row, `heads / kv_heads` of them to a head of keys, of heads `width` wide and
/// values `value_width` wide, laid out as `layout` says.
#[derive(Clone, Copy)]
struct Call {
    layout: AttentionLayout,
    batch: usize,
    heads: usize,
    kv_heads: usize,
    queries: usize,
    keys: usize,
    width: usize,
    value_width: usize,
}

impl Call {
    /// Where element `col` of token `token` of head `head` of batch row `row` of `heads` heads `width` wide lies.
    fn at(&self, (row, head, heads): (usize, usize, usize), (token, tokens): (usize, usize), (col, width): (usize, usize)) -> usize {
        match self.layout {
            AttentionLayout::Bhsd => ((row * heads + head) * tokens + token) * width + col,
            AttentionLayout::Bshd => ((row * tokens + token) * heads + head) * width + col,
        }
    }

    /// The dimensions of a tensor of `heads` heads of `tokens` tokens, `width` wide.
    fn dims(&self, heads: usize, tokens: usize, width: usize) -> Vec<u64> {
        match self.layout {
            AttentionLayout::Bhsd => sizes(&[self.batch * heads, tokens, width]),
            AttentionLayout::Bshd => sizes(&[self.batch, tokens, heads, width]),
        }
    }

    /// The statistics' dimensions: `[BH, Sq]`, or `[B, Hq, Sq]`.
    fn stats(&self) -> Vec<u64> {
        match self.layout {
            AttentionLayout::Bhsd => sizes(&[self.batch * self.heads, self.queries]),
            AttentionLayout::Bshd => sizes(&[self.batch, self.heads, self.queries]),
        }
    }
}

/// What a call states of its keys and the state it starts from, as the reference reads them.
/// The state a row starts from, with its weight: `(m, l, acc)`.
type Start = Option<(f64, f64, Vec<f64>)>;

/// Whether a batch row's query sees a key.
type Sees = dyn Fn(usize, usize, usize) -> bool;

struct Reference<'a> {
    call: Call,
    sees: &'a Sees,
    /// The logit and, where the state carries them, sum of values a row of batch row, head and query starts from, with its
    /// weight: `(m, l, acc)`.
    initial: &'a dyn Fn(usize, usize, usize) -> Start,
    /// The values: their own, or the keys' leading columns.
    values: &'a [f64],
    value_heads_width: usize,
    /// The bias of each batch row, head, query and key, which a key it sees adds to its logit.
    bias: &'a dyn Fn(usize, usize, usize, usize) -> f64,
    /// The logit of a key a row does not see, where the call states one.
    fill: Option<f64>,
    /// The cap of the scaled logits (`cap * tanh(logit / cap)`), before the bias.
    cap: Option<f64>,
    /// The weight of each batch row, head, query and key in the output: what a dropout keeps it at, 1 without one.
    drop: &'a dyn Fn(usize, usize, usize, usize) -> f64,
    /// The factor of each batch row, head, query and key's product before the cap: a quantized call's query's and key's
    /// scales, 1 without them.
    scales: &'a dyn Fn(usize, usize, usize, usize) -> f64,
    /// The bound of the codes the values take of each weight at its row's maximum, where the call rounds them.
    rounds: Option<f64>,
}

impl Reference<'_> {
    /// The weights of each key and the start (`P`, `[B, Hq, Sq, Skv]`, and the start's share), the output
    /// (`[B, Hq, Sq, Dv]`) and `log2` of what each row's weights were divided by.
    #[allow(clippy::type_complexity)]
    fn forward(&self, q: &[f64], k: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let c = self.call;
        let group = c.heads / c.kv_heads;
        let (mut weights, mut out, mut sums) = (Vec::new(), Vec::new(), Vec::new());
        for (row, head, query) in iproduct(c.batch, c.heads, c.queries) {
            let logits: Vec<Option<f64>> = (0..c.keys)
                .map(|key| {
                    if !(self.sees)(row, query, key) {
                        return self.fill;
                    }
                    Some(self.capped(q, k, (row, head, query, key)).0 + (self.bias)(row, head, query, key))
                })
                .collect();
            let start = (self.initial)(row, head, query);
            let peak = logits.iter().flatten().chain(start.as_ref().map(|s| &s.0)).fold(f64::NEG_INFINITY, |a, b| a.max(*b));
            let total: f64 = logits.iter().flatten().map(|l| (l - peak).exp()).sum::<f64>()
                + start.as_ref().map_or(0.0, |s| s.1 * (s.0 - peak).exp());
            let mut acc = vec![0.0; c.value_width];
            if let Some((m, _, values)) = &start {
                acc.iter_mut().zip(values).for_each(|(a, v)| *a += v * (m - peak).exp());
            }
            for (key, logit) in logits.iter().enumerate() {
                let weight = logit.map_or(0.0, |l| (l - peak).exp() / total);
                weights.push(weight);
                let taken = match self.rounds {
                    Some(bound) => (bound * weight * total).round_ties_even().min(bound.floor()),
                    None => weight * total * (self.drop)(row, head, query, key),
                };
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += taken * self.values[c.at((row, head / group, c.kv_heads), (key, c.keys), (d, self.value_heads_width))];
                }
            }
            out.extend(acc.iter().map(|a| if total > 0.0 { a / total } else { 0.0 }));
            sums.push(total.log2() + peak * std::f64::consts::LOG2_E);
        }
        (weights, out, sums)
    }

    /// The scaled and capped logit of a batch row, head, query and key, before the bias, and its derivative by the scaled
    /// one.
    fn capped(&self, q: &[f64], k: &[f64], (row, head, query, key): (usize, usize, usize, usize)) -> (f64, f64) {
        let c = self.call;
        let dot: f64 = (0..c.width)
            .map(|d| {
                q[c.at((row, head, c.heads), (query, c.queries), (d, c.width))]
                    * k[c.at((row, head / (c.heads / c.kv_heads), c.kv_heads), (key, c.keys), (d, c.width))]
            })
            .sum();
        let scaled = dot * scale_of(c.width) * (self.scales)(row, head, query, key);
        match self.cap {
            None => (scaled, 1.0),
            Some(cap) => {
                let t = (scaled / cap).tanh();
                (cap * t, 1.0 - t * t)
            }
        }
    }

    /// `D` of each row (its output, with the start's share, against the cotangent), the gradients of
    /// `sum(cotangent * output)` by the queries, keys and values of the call, laid out as it is, as `cotangent` is too,
    /// and by each logit a row sees (`[B, Hq, Sq, Skv]`), which a bias takes.
    #[allow(clippy::type_complexity)]
    fn backward(
        &self,
        [q, k]: [&[f64]; 2],
        (weights, out): (&[f64], &[f64]),
        cotangent: &[f64],
    ) -> (Vec<f64>, [Vec<f64>; 3], Vec<f64>) {
        let c = self.call;
        let group = c.heads / c.kv_heads;
        let mut dout = vec![0.0; cotangent.len()];
        for (row, head, token) in iproduct(c.batch, c.heads, c.queries) {
            for d in 0..c.value_width {
                dout[((row * c.heads + head) * c.queries + token) * c.value_width + d] =
                    cotangent[c.at((row, head, c.heads), (token, c.queries), (d, c.value_width))];
            }
        }
        let along: Vec<f64> = out.chunks(c.value_width).zip(dout.chunks(c.value_width))
            .map(|(o, g)| o.iter().zip(g).map(|(o, g)| o * g).sum()).collect();
        let (mut dq, mut dk, mut dv) = (vec![0.0; q.len()], vec![0.0; k.len()], vec![0.0; c.batch * c.kv_heads * c.keys * c.value_width]);
        let mut dlogit = vec![0.0; weights.len()];
        for (at, (row, head, query)) in iproduct(c.batch, c.heads, c.queries).enumerate() {
            for key in 0..c.keys {
                let p = weights[at * c.keys + key];
                if p == 0.0 {
                    continue;
                }
                let kv = (row, head / group, c.kv_heads);
                let weight = (self.drop)(row, head, query, key);
                for d in 0..c.value_width {
                    dv[c.at(kv, (key, c.keys), (d, c.value_width))] += p * weight * dout[at * c.value_width + d];
                }
                // A hidden key's logit is the fill, which depends on neither the queries nor the keys.
                if !(self.sees)(row, query, key) {
                    continue;
                }
                let dp: f64 = (0..c.value_width)
                    .map(|d| dout[at * c.value_width + d] * self.values[c.at(kv, (key, c.keys), (d, self.value_heads_width))])
                    .sum();
                dlogit[at * c.keys + key] = p * (weight * dp - along[at]);
                let ds = dlogit[at * c.keys + key] * self.capped(q, k, (row, head, query, key)).1 * scale_of(c.width);
                for d in 0..c.width {
                    dq[c.at((row, head, c.heads), (query, c.queries), (d, c.width))] += ds * k[c.at(kv, (key, c.keys), (d, c.width))];
                    dk[c.at(kv, (key, c.keys), (d, c.width))] += ds * q[c.at((row, head, c.heads), (query, c.queries), (d, c.width))];
                }
            }
        }
        (along, [dq, dk, dv], dlogit)
    }
}

/// A deterministic backward of a bias that batch rows or heads share: its two passes gather each batch row's and query
/// head's part of the bias's gradient in their launch's scratch, and the launch after them adds those into the gradient's
/// zeros in their order (`AttentionSurface::gathers_bias_grads`, `emit_gathered_bias_sum`). Every gradient against
/// 64-bit arithmetic, the same bits run after run: a key's bias of each head, a dense one of each batch row, and a band of
/// each head's queries.
#[test]
fn a_deterministic_call_sums_a_shared_bias_gradient_in_order() {
    let (gpu, mut stream, target_sm) = device();
    let call = Call { layout: AttentionLayout::Bshd, batch: 2, heads: 4, kv_heads: 2, queries: 160, keys: 160, width: 64, value_width: 64 };
    let (b, h, sq, sk, d) = (call.batch, call.heads, call.queries, call.keys, call.width);
    let [q_host, k_host, v_host, cotangent] =
        [(b * sq * h, 1), (b * sk * call.kv_heads, 2), (b * sk * call.kv_heads, 5), (b * sq * h, 9)].map(|(rows, seed)| filled(rows * d, seed));
    let [q, k, v, d_out] = [(h, sq, &q_host), (call.kv_heads, sk, &k_host), (call.kv_heads, sk, &v_host), (h, sq, &cotangent)]
        .map(|(heads, tokens, values)| upload(&gpu, &mut stream, &call.dims(heads, tokens, d), values));
    let (q_wide, k_wide, v_wide) = (wide(&q_host), wide(&k_host), wide(&v_host));
    // Every key, as the surface's kernels take them (`surface_spec`).
    let sees = |_: usize, _: usize, _: usize| true;
    let scale = Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32);
    let forms = [
        Bias::Key { rows: false, heads: true },
        Bias::Dense { rows: true, heads: false },
        Bias::Band { width: BAND as u32, rows: false, heads: true, queries: true, origin_rows: false, bf16: false },
        Bias::Band { width: BAND as u32, rows: false, heads: true, queries: false, origin_rows: false, bf16: false },
        Bias::Band { width: BAND as u32, rows: true, heads: true, queries: false, origin_rows: true, bf16: false },
    ];
    for form in forms {
        let bias = BiasCase::new(form, call);
        let bias_of = |row: usize, head: usize, query: usize, key: usize| bias.of(row, head, query, key);
        let reference = Reference {
            call,
            sees: &sees,
            initial: &|_, _, _| None,
            values: &v_wide,
            value_heads_width: d,
            bias: &bias_of,
            fill: None,
            cap: None,
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (weights, out, sums) = reference.forward(&q_wide, &k_wide);
        let (along, grads, dlogit) = reference.backward([&q_wide, &k_wide], (&weights, &out), &wide(&cotangent));
        let surface = AttentionSurface { layout: AttentionLayout::Bshd, bias: Some(form), bias_grads: true, deterministic: true, ..AttentionSurface::default() };
        let specs = [AttentionDirection::BackwardDq, AttentionDirection::BackwardDkvDq]
            .map(|direction| surface_spec(target_sm, direction, call, (surface, false), false));
        let [queries_pass, keys_pass] = specs.each_ref().map(|spec| load(&gpu, &emit_attention_ptx(spec).unwrap()));
        // Rows of the bias's terms for each batch row and head: a dense bias's and a band's of each query; a
        // query-shared band gathers one slice per key-tile CTA.
        let (dims, _) = &bias.terms[0];
        let (queries, terms) = if dims.len() == 4 { (dims[2], dims[3]) } else { (1, dims[2]) };
        let slices = match form {
            Bias::Band { queries: false, .. } => sk.div_ceil(specs[1].block_kv as usize),
            _ => 1,
        };
        let sum = emit_gathered_bias_sum(form, (b as u32, h as u32), (queries as u32, slices as u32, terms as u32), &sizes(dims), target_sm);
        let sum = load(&gpu, &sum.unwrap());
        let stats = |stream: &mut Stream, values: &[f32]| gpu.from_host(stream, BufferDType::F32, &call.stats(), values).unwrap();
        let lse = stats(&mut stream, &sums.iter().map(|x| *x as f32).collect::<Vec<f32>>());
        let tail = stats(&mut stream, &tail_of(&sums));
        let along = stats(&mut stream, &along.iter().map(|x| *x as f32).collect::<Vec<f32>>());
        let operands = bias.operands(&gpu, &mut stream);
        let mut runs: Vec<[Vec<f32>; 4]> = Vec::new();
        for _ in 0..2 {
            let zeros = |stream: &mut Stream, dims: &[u64]| gpu.zeros(stream, BufferDType::F32, dims).unwrap();
            let made = [(h, sq), (call.kv_heads, sk), (call.kv_heads, sk)].map(|(heads, tokens)| zeros(&mut stream, &call.dims(heads, tokens, d)));
            let dbias = zeros(&mut stream, &sizes(dims));
            let mut step = Step::new();
            let args: Vec<Value> = [&q, &k, &v, &d_out, &lse, &tail, &along].into_iter().chain(&operands).map(|tensor| step.tensor(tensor)).collect();
            let [dq, dk, dv] = made.each_ref().map(|tensor| step.tensor(tensor));
            let gradient = step.tensor(&dbias);
            let gathered = step.workspace(BufferDType::F32, &[(b * h * queries * slices * terms) as u64]).unwrap();
            step.zero(gathered).unwrap();
            step.launch_with_scratch(&queries_pass, &args, &[dq], &[(gathered, 0)], &[scale]).unwrap();
            step.launch_with_scratch(&keys_pass, &args, &[dk, dv], &[(gathered, 0)], &[scale]).unwrap();
            step.launch_with_scratch(&sum, &[gradient], &[gradient], &[(gathered, 0)], &[]).unwrap();
            let mut graph = gpu.compile(&mut stream, step).unwrap();
            stream.replay(&mut graph).unwrap();
            stream.synchronize().unwrap();
            let [dq, dk, dv] = made.each_ref().map(|tensor| values(&mut stream, tensor));
            runs.push([dq, dk, dv, values(&mut stream, &dbias)]);
        }
        let want = [grads[0].clone(), grads[1].clone(), grads[2].clone(), bias.grads(call, &dlogit).remove(0)];
        for (at, name) in ["dq", "dk", "dv", "dbias"].into_iter().enumerate() {
            assert_near(&format!("{form:?} {name}"), &runs[0][at], &want[at], 0.02);
            let same = runs[0][at].iter().zip(&runs[1][at]).all(|(first, again)| first.to_bits() == again.to_bits());
            assert!(same, "{form:?}: a deterministic call's {name} differs between runs");
        }
    }
}

fn iproduct(a: usize, b: usize, c: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..a).flat_map(move |i| (0..b).flat_map(move |j| (0..c).map(move |l| (i, j, l))))
}

/// The factor of a product of heads `width` wide.
fn scale_of(width: usize) -> f64 {
    1.0 / (width as f64).sqrt()
}

/// `len` numbers in multiples of 1/8, which BF16 holds.
fn filled(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 37 + i / 64 * 11 + seed) % 23) as f32 / 8.0 - 1.375).collect()
}

/// `values` of a call laid out `[B, Hq, Sq, W]`, laid out as the call is.
fn laid(call: Call, values: &[f64], width: usize) -> Vec<f64> {
    let mut out = vec![0.0; values.len()];
    for (at, value) in values.iter().enumerate() {
        let (col, token, head, row) =
            (at % width, at / width % call.queries, at / width / call.queries % call.heads, at / width / call.queries / call.heads);
        out[call.at((row, head, call.heads), (token, call.queries), (col, width))] = *value;
    }
    out
}

/// The spans' operands of `call`: each query's `runs` intervals (`[B, Sq, runs]`), ids of queries and keys and packed bits
/// (`[B, ceil(Skv / 32), Sq]`) where given.
struct Spans {
    starts: Vec<i32>,
    ends: Vec<i32>,
    query_ids: Vec<i32>,
    key_ids: Vec<i32>,
    bits: Vec<i32>,
}

/// Packed documents, a padded tail and two forms of their bounds: batch row 0 bounds each query to its document's keys up
/// to it; batch row 1 bounds it to the keys up to it, and its ids keep its documents apart.
fn documents(call: Call) -> (Spans, impl Fn(usize, usize, usize) -> bool) {
    let cut = |row: usize| if row == 0 { 70 } else { 100 };
    let id = move |row: usize, token: usize| -> i32 {
        if row == 1 && token >= call.queries - 10 { 0 } else if token < cut(row) { 1 } else { 2 }
    };
    let mut spans = Spans { starts: vec![], ends: vec![], query_ids: vec![], key_ids: vec![], bits: vec![] };
    for row in 0..call.batch {
        for query in 0..call.queries {
            let (start, end) = match (row, id(row, query)) {
                (_, 0) => (0, 0),
                (0, doc) => (if doc == 1 { 0 } else { cut(0) }, query + 1),
                _ => (0, query + 1),
            };
            spans.starts.push(start as i32);
            spans.ends.push(end as i32);
            spans.query_ids.push(id(row, query));
        }
        spans.key_ids.extend((0..call.keys).map(|key| id(row, key)));
    }
    let sees = move |row: usize, query: usize, key: usize| {
        let doc = id(row, query);
        doc != 0 && key <= query && id(row, key) == doc
    };
    (spans, sees)
}

/// Two runs, a prefix of 32 keys and the 48 up to the query, of which the bits keep about seven in ten.
fn selected(call: Call) -> (Spans, impl Fn(usize, usize, usize) -> bool) {
    let kept = |query: usize, key: usize| (query * 7 + key * 13) % 10 < 7;
    let runs = |query: usize| [(0, 32), (query.saturating_sub(47), query + 1)];
    let mut spans = Spans { starts: vec![], ends: vec![], query_ids: vec![], key_ids: vec![], bits: vec![] };
    let words = call.keys.div_ceil(32);
    for _ in 0..call.batch {
        for query in 0..call.queries {
            for (start, end) in runs(query) {
                spans.starts.push(start as i32);
                spans.ends.push(end as i32);
            }
        }
        for word in 0..words {
            for query in 0..call.queries {
                let bits = (0..32).filter(|b| word * 32 + b < call.keys && kept(query, word * 32 + b));
                spans.bits.push(bits.fold(0u32, |w, b| w | 1 << b) as i32);
            }
        }
    }
    let sees = move |_: usize, query: usize, key: usize| {
        runs(query).iter().any(|&(start, end)| start <= key && key < end) && kept(query, key)
    };
    (spans, sees)
}

/// A forward or backward of `call` with `surface` on a tile of `target_sm`: on a Blackwell forward, a CTA of 128 rows or
/// a `pair` of them.
fn surface_kernel(
    target_sm: TargetSm,
    direction: AttentionDirection,
    call: Call,
    (surface, softcap): (AttentionSurface, bool),
    pair: bool,
) -> GeneratedKernel {
    emit_attention_ptx(&surface_spec(target_sm, direction, call, (surface, softcap), pair)).unwrap()
}

/// The spec of `surface_kernel`.
fn surface_spec(
    target_sm: TargetSm,
    direction: AttentionDirection,
    call: Call,
    (surface, softcap): (AttentionSurface, bool),
    pair: bool,
) -> AttentionCodegenSpec {
    let family = NvidiaTargetFacts::for_sm(target_sm).unwrap().family;
    // Heads wider than 128 take tiles as the planner has them with `mma.sync`, whose shared memory holds as many stages as
    // it does: a backward's 32 rows, four column groups of warps taking each gradient's columns in parts.
    let wide_heads = call.width.max(call.value_width) > 128 && !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem | NvidiaIsaFamily::HopperWgmmaTma);
    // The planner's tile, or its stages of a tile of `tile` queries and keys.
    let planned = |tile: u32| {
        let kind = match direction {
            AttentionDirection::Forward => AttentionScheduleKind::PrefillForward,
            AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq => AttentionScheduleKind::PrefillBackward,
        };
        let req = AttentionPlanRequest {
            batch: call.batch as u32,
            seq_kv: call.keys as u32,
            num_kv_heads: call.kv_heads as u32,
            head_dim: call.width as u32,
            value_dim: call.value_width as u32,
            softcap,
            requested_block_q: tile,
            requested_block_kv: tile,
            ..request(kind, call.queries, call.heads)
        };
        let plan = derive_attention_plan(req, NvidiaTargetFacts::for_sm(target_sm).unwrap()).unwrap();
        [plan.block_q, plan.block_kv, 1, plan.stages]
    };
    let [block_q, block_kv, cluster_ctas, stages] = match (target_sm, direction) {
        (TargetSm::Sm100a | TargetSm::Sm103a, AttentionDirection::Forward) if pair => [256, 128, 2, 2],
        (TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm90a, AttentionDirection::Forward) => [128, 64, 1, 2],
        _ if wide_heads => planned(0),
        // A backward's tile of 64 queries and keys, at the stages its shared memory holds: Hopper's of heads 256 wide
        // beside its tile of `dQ` (`bwd::reduces_dq`), one.
        (_, AttentionDirection::BackwardDkvDq | AttentionDirection::BackwardDq) => planned(64),
        _ => [64, 64, 1, 2],
    };
    AttentionCodegenSpec {
        symbol: "surface".into(),
        target_sm,
        direction,
        dtype: MmaDType::Bf16,
        block_q,
        block_kv,
        head_dim: call.width as u32,
        value_dim: call.value_width as u32,
        stages,
        cluster_ctas,
        allow_nonportable_cluster: false,
        uses_cta_group_2: cluster_ctas == 2,
        uses_pdl: false,
        mask: AttentionMask::Full,
        softcap,
        gqa_ratio: (call.heads / call.kv_heads) as u32,
        // The swizzle of the tiles' rows, whose columns pass a narrower head (`checked_tile_cols`).
        swizzle: derive_gemm_swizzle(family, MmaDType::Bf16, checked_tile_cols(MmaDType::Bf16, call.width as u32).unwrap()),
        surface: AttentionSurface { heads: call.heads as u32, ..surface },
        kv_splits: 1,
        packed_heads: 1,
    }
}

/// Uploads the spans' operands that `spans` states.
fn span_operands(gpu: &Gpu, stream: &mut Stream, call: Call, spans: KeySpans, operands: &Spans) -> Vec<Tensor> {
    let i32s = |stream: &mut Stream, dims: &[usize], values: &[i32]| {
        gpu.from_host(stream, BufferDType::S32, &sizes(dims), values).unwrap()
    };
    let bounds: &[usize] = if spans.runs == 1 { &[call.batch, call.queries] } else { &[call.batch, call.queries, spans.runs as usize] };
    let mut tensors = vec![i32s(stream, bounds, &operands.starts), i32s(stream, bounds, &operands.ends)];
    if spans.ids {
        tensors.push(i32s(stream, &[call.batch, call.queries], &operands.query_ids));
        tensors.push(i32s(stream, &[call.batch, call.keys], &operands.key_ids));
    }
    if spans.bits {
        tensors.push(i32s(stream, &[call.batch, call.keys.div_ceil(32), call.queries], &operands.bits));
    }
    tensors
}

/// The key a band of [`BAND`] keys starts at for each query: one apart, so that bands begin inside every group of four
/// keys a gradient adds at once.
fn band_origin(query: usize) -> i32 {
    (query as i32 - 41).max(0)
}

/// The keys a band holds.
const BAND: usize = 48;

/// A bias of one form over a call: each term operand's dims, `1` where the operand is shared, and values; and a band's
/// first key of each query.
struct BiasCase {
    bias: Bias,
    terms: Vec<(Vec<usize>, Vec<f32>)>,
    origins: Option<(Vec<usize>, Vec<i32>)>,
}

impl BiasCase {
    fn new(bias: Bias, call: Call) -> Self {
        let (b, h, sq, sk) = (call.batch, call.heads, call.queries, call.keys);
        let eighths = |dims: Vec<usize>, m: usize, less: f32| {
            let n = dims.iter().product::<usize>();
            (dims, (0..n).map(|i| ((i * 7 + i / 5) % m) as f32 / 8.0 - less).collect::<Vec<f32>>())
        };
        let (terms, origins) = match bias {
            Bias::Key { .. } => (vec![eighths(vec![1, h, sk], 11, 0.5)], None),
            Bias::Dense { .. } => (vec![eighths(vec![b, 1, sq, sk], 13, 0.75)], None),
            Bias::Separable => (vec![eighths(vec![b, h, sq], 9, 1.0), eighths(vec![b, h, sk], 7, 0.0)], None),
            Bias::Band { width, rows, heads, queries, origin_rows, .. } => {
                let w = width as usize;
                let dims = vec![if rows { b } else { 1 }, if heads { h } else { 1 }, if queries { sq } else { 1 }, w];
                let orows = if origin_rows { b } else { 1 };
                let origins: Vec<i32> = (0..orows)
                    .flat_map(|row| (0..sq).map(move |q| band_origin(q) + (row as i32) * 3))
                    .collect();
                (vec![eighths(dims, 5, 0.25)], Some((vec![orows, sq], origins)))
            }
        };
        Self { bias, terms, origins }
    }

    /// Where an operand of `dims` holds batch row, head, query and key (or column) `index`.
    fn place(dims: &[usize], index: [usize; 4]) -> usize {
        dims.iter().zip(index).fold(0, |flat, (&extent, i)| flat * extent + if extent == 1 { 0 } else { i })
    }

    /// The operands and places a logit's bias reads: a band's only for the keys it holds.
    fn places(&self, row: usize, head: usize, query: usize, key: usize) -> Vec<(usize, usize)> {
        let dims = |operand: usize| self.terms[operand].0.as_slice();
        match self.bias {
            Bias::Key { .. } => vec![(0, Self::place(dims(0), [row, head, key, 0]))],
            Bias::Dense { .. } => vec![(0, Self::place(dims(0), [row, head, query, key]))],
            Bias::Separable => {
                vec![(0, Self::place(dims(0), [row, head, query, 0])), (1, Self::place(dims(1), [row, head, key, 0]))]
            }
            Bias::Band { width, origin_rows, .. } => {
                let (odims, odata) = self.origins.as_ref().unwrap();
                let orig = odata[(if origin_rows { row } else { 0 }) * odims[1] + query];
                let column = key as i64 - i64::from(orig);
                let held = (0..width as i64).contains(&column);
                held.then(|| (0, Self::place(dims(0), [row, head, query, column as usize]))).into_iter().collect()
            }
        }
    }

    fn of(&self, row: usize, head: usize, query: usize, key: usize) -> f64 {
        self.places(row, head, query, key).into_iter().map(|(operand, at)| f64::from(self.terms[operand].1[at])).sum()
    }

    /// The terms' gradients from the logits' (`[B, Hq, Sq, Skv]`), summed over each axis an operand shares.
    fn grads(&self, call: Call, dlogit: &[f64]) -> Vec<Vec<f64>> {
        let (h, sq, sk) = (call.heads, call.queries, call.keys);
        let mut grads: Vec<Vec<f64>> = self.terms.iter().map(|(_, values)| vec![0.0; values.len()]).collect();
        for (flat, g) in dlogit.iter().enumerate() {
            for (operand, at) in self.places(flat / (h * sq * sk), flat / (sq * sk) % h, flat / sk % sq, flat % sk) {
                grads[operand][at] += g;
            }
        }
        grads
    }

    fn operands(&self, gpu: &Gpu, stream: &mut Stream) -> Vec<Tensor> {
        let mut tensors: Vec<Tensor> =
            self.terms.iter().map(|(dims, values)| gpu.from_host(stream, BufferDType::F32, &sizes(dims), values).unwrap()).collect();
        if let Some((dims, values)) = &self.origins {
            tensors.push(gpu.from_host(stream, BufferDType::S32, &sizes(dims), values).unwrap());
        }
        tensors
    }
}

/// murmur3's 32-bit finaliser, as Dew's `fmix32`.
fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// A dropout of `rate` as Dew draws it (`Draw`): its seed, the places of its batch rows and heads and, where it states
/// them, of its queries and keys.
struct DropCase {
    form: Dropout,
    seed: [u32; 2],
    rows: Vec<u32>,
    heads: Vec<u32>,
    queries: Option<Vec<u32>>,
    keys: Option<Vec<u32>>,
}

impl DropCase {
    fn new(rate: f64, call: Call, places: bool) -> Self {
        let seed = [0x1234_5678, 0x9ABC_DEF0];
        let at = |n: usize, step: u32, from: u32| (0..n as u32).map(|i| i * step + from).collect::<Vec<u32>>();
        let (queries, keys) = if places { (Some(at(call.queries, 3, 7)), Some(at(call.keys, 5, 11))) } else { (None, None) };
        let form = Dropout::of_rate(rate, places, places);
        Self { form, seed, rows: at(call.batch, 4, 5), heads: at(call.heads, 2, 3), queries, keys }
    }

    /// The weight of a batch row, head, query and key: the dropout's `1 / (1 - rate)` where it keeps the key, 0 otherwise.
    fn weight(&self, row: usize, head: usize, query: usize, key: usize) -> f64 {
        let query = self.queries.as_ref().map_or(query as u32, |places| places[query]);
        let key = self.keys.as_ref().map_or(key as u32, |places| places[key]);
        let word = [self.seed[1], self.rows[row], self.heads[head], query]
            .into_iter()
            .fold(fmix32(self.seed[0] ^ 0x6A09_E667), |word, place| fmix32(word ^ place));
        if fmix32(word ^ key) >= self.form.keep_above { f64::from(f32::from_bits(self.form.scale)) } else { 0.0 }
    }

    fn operands(&self, gpu: &Gpu, stream: &mut Stream) -> Vec<Tensor> {
        let mut places = vec![&self.seed[..], &self.rows[..], &self.heads[..]];
        places.extend(self.queries.as_deref());
        places.extend(self.keys.as_deref());
        places.into_iter().map(|values| gpu.from_host(stream, BufferDType::U32, &sizes(&[values.len()]), values).unwrap()).collect()
    }
}

/// Every form a call states beside its tiles, forward and back, against 64-bit arithmetic:
/// - heads of tokens laid out `[B, S, H, D]` over packed documents with their ids and values half as wide as the keys: a
///   band of biases with a dropout that reads the places of its queries and keys and JAX's mask fill, which a padded
///   row's LSE holds only saturated, then a separable bias under a cap with a dropout and sinks a head, each with its
///   gradients;
/// - `[BH, S, D]` with two runs and packed bits, values the keys' leading columns, a carried state and a backward of
///   `dQ` alone; a dense bias and its gradients, and a fill for the keys the spans hide; then a quantized forward: codes
///   with their queries' and keys' scales, a bias of each key under a cap, and the weights rounded to codes at each
///   row's maximum;
/// - heads 256 wide as Qwen-class models train, whose backward on Blackwell gives each tile of keys two CTAs, `dV` in
///   one and `dK` with `dQ` in the other, with `mma.sync` four column groups of warps a tile of 32 rows, and on Hopper
///   walks its queries twice, `dV` and then `dK` with `dQ`; a bias of each key and its gradients, under a cap with a
///   dropout; and heads 192 wide over values of 128, as DeepSeek's latent heads train.
#[test]
fn attention_takes_its_whole_surface() {
    let (gpu, mut stream, target_sm) = device();
    let call = Call { layout: AttentionLayout::Bshd, batch: 2, heads: 4, kv_heads: 2, queries: 160, keys: 160, width: 64, value_width: 32 };
    let band = Bias::Band { width: BAND as u32, rows: false, heads: true, queries: true, origin_rows: false, bf16: false };
    // Each call with its bias, fill, cap, dropout (its rate, and whether it reads places of the queries and keys),
    // whether it carries query/key scales (`quantized`, exercising rolled `!in_regs` on Blackwell), and optional rounding.
    let qwen = (Call { width: 256, value_width: 256, ..call }, Bias::Key { rows: false, heads: true }, None, Some(20.0f32), Some((0.1, false)), false, None);
    // Query and key heads 192 wide over values of 128, as DeepSeek's latent heads train.
    let latent = (Call { width: 192, value_width: 128, ..call }, Bias::Separable, None, None, None, false, None);
    // Heads 72 wide, as DiT-XL's 1152 over 16 heads: tiles of 80 columns, the 8 past each head zeros.
    let dit = (Call { width: 72, value_width: 72, ..call }, Bias::Key { rows: false, heads: true }, None, Some(20.0f32), None, false, None);
    // Scaled BSHD documents (`spans.ids`) + dropout without rounds exercises rolled `!in_regs` key-id + dropout paths.
    let scaled_docs = (call, Bias::Separable, None, None, Some((0.25, true)), true, None);
    let bhsd = Call { layout: AttentionLayout::Bhsd, ..call };
    let cases = [
        (call, band, Some(-0.7 * f32::MAX), None, Some((0.25, true)), false, None),
        (call, Bias::Separable, None, Some(30.0), Some((0.1, false)), false, None),
        (bhsd, Bias::Dense { rows: true, heads: false }, Some(-1.5f32), None, None, false, None),
        (bhsd, Bias::Key { rows: false, heads: true }, None, Some(20.0), None, true, Some(127.5)),
    ];
    for (call, bias, fill, cap, dropout, quantized, rounds) in cases.into_iter().chain([qwen, latent, dit, scaled_docs]) {
        let layout = call.layout;
        let (b, h, sq) = (call.batch, call.heads, call.queries);
        let bias = BiasCase::new(bias, call);
        let dropout = dropout.map(|(rate, places)| DropCase::new(rate, call, places));
        let scale = Scalar::F32((scale_of(call.width) * std::f64::consts::LOG2_E) as f32);
        let scalars: Vec<Scalar> = [scale].into_iter().chain(cap.map(Scalar::F32)).chain(fill.map(Scalar::F32)).collect();
        let bshd = layout == AttentionLayout::Bshd;
        // Packed documents with sinks on `[B, S, H, D]`; two runs of selected keys over values in the keys with a
        // carried state on `[BH, S, D]`.
        let (spans_form, operands, sees): (KeySpans, Spans, Box<Sees>) = if bshd {
            let (operands, sees) = documents(call);
            (KeySpans { runs: 1, ids: true, bits: false }, operands, Box::new(sees))
        } else {
            let (operands, sees) = selected(call);
            (KeySpans { runs: 2, ids: false, bits: true }, operands, Box::new(sees))
        };
        let values_in_key = !bshd;
        // A quantized call's operands are codes, with scales of each batch row, head and query or key.
        let coded = |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(|x| if quantized { x * 64.0 } else { x }).collect() };
        let q_host = coded(filled(b * h * sq * call.width, 1));
        let k_host = coded(filled(b * call.kv_heads * call.keys * call.width, 2));
        let v_host = coded(filled(b * call.kv_heads * call.keys * call.value_width, 5));
        let query_scales: Vec<f32> = (0..b * h * sq).map(|i| (1.0 + (i % 5) as f32 * 0.25) / 64.0).collect();
        let key_scales: Vec<f32> = (0..b * h * call.keys).map(|i| (1.0 + (i % 3) as f32 * 0.5) / 64.0).collect();
        let scales_of = |row: usize, head: usize, query: usize, key: usize| {
            if !quantized {
                return 1.0;
            }
            let at = row * h + head;
            f64::from(query_scales[at * sq + query]) * f64::from(key_scales[at * call.keys + key])
        };
        let upload_at = |stream: &mut Stream, heads: usize, tokens: usize, width: usize, values: &[f32]| {
            upload(&gpu, stream, &call.dims(heads, tokens, width), values)
        };
        let q = upload_at(&mut stream, h, sq, call.width, &q_host);
        let k = upload_at(&mut stream, call.kv_heads, call.keys, call.width, &k_host);
        let v = upload_at(&mut stream, call.kv_heads, call.keys, call.value_width, &v_host);
        let (q_wide, k_wide) = (wide(&q_host), wide(&k_host));
        let (values_wide, value_heads_width) = if values_in_key { (k_wide.clone(), call.width) } else { (wide(&v_host), call.value_width) };
        let sinks = [-1.0f32, 0.5, 2.0, -0.25];
        let carried_m: Vec<f32> = (0..b * h * sq).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
        let carried_l: Vec<f32> = (0..carried_m.len()).map(|i| 0.5 + (i % 3) as f32 * 0.5).collect();
        let carried_acc = filled(carried_m.len() * call.value_width, 9);
        // A call over tokens with a fill starts empty, so that a padded row's logits are all the fill: its statistics
        // then hold what of `log2(l)` the rounded LSE loses (`lse_tail`).
        let sinks_here = bshd && fill.is_none();
        let initial = |row: usize, head: usize, query: usize| -> Start {
            if bshd {
                sinks_here.then(|| (f64::from(sinks[head]), 1.0, vec![0.0; call.value_width]))
            } else {
                let at = (row * h + head) * sq + query;
                let acc = (0..call.value_width).map(|d| f64::from(carried_acc[at * call.value_width + d])).collect();
                Some((f64::from(carried_m[at]), f64::from(carried_l[at]), acc))
            }
        };
        let bias_of = |row: usize, head: usize, query: usize, key: usize| bias.of(row, head, query, key);
        let drop_of = |row: usize, head: usize, query: usize, key: usize| {
            dropout.as_ref().map_or(1.0, |dropout| dropout.weight(row, head, query, key))
        };
        let reference = Reference {
            call,
            sees: &sees,
            initial: &initial,
            values: &values_wide,
            value_heads_width,
            bias: &bias_of,
            fill: fill.map(f64::from),
            cap: cap.map(f64::from),
            drop: &drop_of,
            scales: &scales_of,
            rounds,
        };
        let (weights, out, sums) = reference.forward(&q_wide, &k_wide);
        let form = dropout.as_ref().map(|dropout| dropout.form);
        let what = format!("{layout:?} {} wide, {:?} fill {fill:?} cap {cap:?} dropout {form:?} rounds {rounds:?},", call.width, bias.bias);

        // Forward.
        let surface = AttentionSurface {
            layout,
            spans: Some(spans_form),
            sinks: (bshd && sinks_here).then_some(Sinks::Head),
            carried: (!bshd).then_some(Carried { values: true }),
            values_in_key,
            accurate: !bshd,
            bias: Some(bias.bias),
            fill: fill.is_some(),
            dropout: form,
            query_scales: quantized,
            key_scales: quantized,
            rounds: rounds.map(Rounds::of),
            ..AttentionSurface::default()
        };
        let forward = load(&gpu, &surface_kernel(target_sm, AttentionDirection::Forward, call, (surface, cap.is_some()), !bshd));
        let mut args = vec![q.clone(), k.clone()];
        if !values_in_key {
            args.push(v.clone());
        }
        args.extend(span_operands(&gpu, &mut stream, call, spans_form, &operands));
        args.extend(bias.operands(&gpu, &mut stream));
        let drop_operands = |stream: &mut Stream| dropout.as_ref().map_or(Vec::new(), |dropout| dropout.operands(&gpu, stream));
        args.extend(drop_operands(&mut stream));
        let f32s = |stream: &mut Stream, dims: &[u64], values: &[f32]| gpu.from_host(stream, BufferDType::F32, dims, values).unwrap();
        if quantized {
            args.push(f32s(&mut stream, &sizes(&[b, h, sq]), &query_scales));
            args.push(f32s(&mut stream, &sizes(&[b, h, call.keys]), &key_scales));
        }
        if sinks_here {
            args.push(f32s(&mut stream, &sizes(&[h]), &sinks));
        } else if !bshd {
            let acc = laid(call, &wide(&carried_acc), call.value_width);
            let acc: Vec<f32> = acc.iter().map(|x| *x as f32).collect();
            args.push(f32s(&mut stream, &call.stats(), &carried_m));
            args.push(f32s(&mut stream, &call.stats(), &carried_l));
            args.push(f32s(&mut stream, &call.dims(h, sq, call.value_width), &acc));
        }
        let output = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(h, sq, call.value_width)).unwrap();
        let lse = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
        let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
        let arg_refs: Vec<&Tensor> = args.iter().collect();
        let rets: Vec<&Tensor> = vec![&output, &lse, &lse_tail];
        stream.run(forward.launch(&arg_refs, &rets, &scalars).unwrap()).unwrap();
        assert_near(&format!("{what} outputs"), &values(&mut stream, &output), &laid(call, &out, call.value_width), 0.01);
        // A row that sees no key sums the fill's logits, which f32 holds only to its rounding (the tail keeps the rest).
        let (got_sums, sees_any) = (values(&mut stream, &lse), |(row, _, query): &(usize, usize, usize)| (0..call.keys).any(|key| sees(*row, *query, key)));
        for (seeing, share) in [(true, 1e-4), (false, 1e-5)] {
            let rows = iproduct(b, h, sq).zip(got_sums.iter().zip(&sums)).filter(|(at, _)| sees_any(at) == seeing);
            // A row of fills past what f32 holds weighed by powers of 2 holds the saturated fill; its tail, the rest.
            let saturated = |want: f64| if seeing { want } else { want.max(-f64::from(f32::MAX)) };
            let (got, want): (Vec<f32>, Vec<f64>) = rows.map(|(_, (got, want))| (*got, saturated(*want))).unzip();
            assert_near(&format!("{what} sums of rows that see keys: {seeing}"), &got, &want, share);
        }
        // Dew differentiates a quantized call straight through, by the dense one's backward.
        if quantized {
            continue;
        }

        // Backward, from the forward's statistics, with the bias's gradients: of every operand on `[B, S, H, D]`, of
        // the queries alone on `[BH, S, D]`.
        let cotangent_host = filled(b * h * sq * call.value_width, 7);
        let (along, [dq, dk, dv], dlogit) = reference.backward([&q_wide, &k_wide], (&weights, &out), &wide(&cotangent_host));
        // The call of a separable bias is deterministic, of two passes (`two_passes`): its pass of the queries' gradient
        // writes `dQ` and its queries' terms whole, its walk of the queries adds each key's term in the order of its warps,
        // and every gradient is the same bits launch after launch.
        let deterministic = bias.bias == Bias::Separable;
        let surface = AttentionSurface {
            layout,
            spans: Some(spans_form),
            values_in_key,
            dq_only: !bshd,
            bias: Some(bias.bias),
            bias_grads: true,
            fill: fill.is_some(),
            dropout: form,
            deterministic,
            ..AttentionSurface::default()
        };
        // A call of two passes' pass of the queries' gradient, and unless it makes the queries' gradient alone, its walk of the
        // queries; a call of one pass, its walk of the queries alone.
        let two = two_passes(&surface);
        let queries_pass = two.then(|| {
            let queries = AttentionSurface { dq_only: false, ..surface };
            load(&gpu, &surface_kernel(target_sm, AttentionDirection::BackwardDq, call, (queries, cap.is_some()), false))
        });
        let back = (!(two && surface.dq_only)).then(|| load(&gpu, &surface_kernel(target_sm, AttentionDirection::BackwardDkvDq, call, (surface, cap.is_some()), false)));
        let d_out = upload_at(&mut stream, h, sq, call.value_width, &cotangent_host);
        // `D` alone by the backward's own products (a delta call on the backward's layout: the other terms in `dQ`'s zeros',
        // which `D` adds into), against the reference's: from `O` in `D`'s place, and by the walk's products (`Σ P z dP`,
        // which reads no `O`), a dropout's only form, whose other terms carry a carried state's part of `D`, as a caller
        // adds it: `⟨dO, acc⟩ e^(m - ln 2 LSE)` of each row (none of `[B, S, H, D]`'s sinks, whose values are none).
        let carried_part: Vec<f32> = iproduct(b, h, sq)
            .map(|(row, head, query)| {
                let at = (row * h + head) * sq + query;
                let Some((m, _, acc)) = initial(row, head, query) else { return 0.0 };
                let dot: f64 = acc
                    .iter()
                    .enumerate()
                    .map(|(c, a)| a * f64::from(cotangent_host[call.at((row, head, h), (query, sq), (c, call.value_width))]))
                    .sum();
                (dot * (m - std::f64::consts::LN_2 * sums[at]).exp()) as f32
            })
            .collect();
        let mut along_got = None;
        // Each form's largest error of `D` and the row, query and head it falls at, which a gradient's failure states.
        let mut d_errors = Vec::new();
        for products in [false, true].into_iter().filter(|products| *products || surface.dropout.is_none()) {
            // A deterministic call's walk of products adds its column groups' sums in order too (`bwd::emit_ordered_rows`).
            let delta_surface = AttentionSurface { delta: true, delta_products: products, dq_only: true, bias_grads: false, deterministic: deterministic && products, ..surface };
            // With `mma.sync` and no TMA, the 128-byte swizzle the public emitter defaults to: copies land plain rows.
            let delta_spec = surface_spec(target_sm, AttentionDirection::BackwardDkvDq, call, (delta_surface, cap.is_some()), false);
            let copies = matches!(NvidiaTargetFacts::for_sm(target_sm).unwrap().family, NvidiaIsaFamily::AmpereAdaMmaSync);
            let delta_spec = AttentionCodegenSpec { swizzle: if copies { SwizzleMode::B128 } else { delta_spec.swizzle }, ..delta_spec };
            let delta = load(&gpu, &emit_attention_ptx(&delta_spec).unwrap());
            let got = if products {
                f32s(&mut stream, &call.stats(), &carried_part)
            } else {
                gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap()
            };
            let mut delta_args = vec![q.clone(), k.clone()];
            if !values_in_key {
                delta_args.push(v.clone());
            }
            delta_args.extend([d_out.clone(), lse.clone(), lse_tail.clone()]);
            if !products {
                delta_args.push(output.clone());
            }
            delta_args.push(got.clone());
            // Its turns, a word a head and tile of queries, and its ticket, counted up from zeros: operands it returns too.
            let delta_counters: Vec<Tensor> = if delta_surface.deterministic {
                [call.stats(), vec![1]].iter().map(|dims| gpu.zeros(&mut stream, BufferDType::S32, dims).unwrap()).collect()
            } else {
                Vec::new()
            };
            delta_args.extend(delta_counters.iter().cloned());
            delta_args.extend(span_operands(&gpu, &mut stream, call, spans_form, &operands));
            delta_args.extend(bias.operands(&gpu, &mut stream));
            delta_args.extend(drop_operands(&mut stream));
            let delta_refs: Vec<&Tensor> = delta_args.iter().collect();
            let delta_rets: Vec<&Tensor> = std::iter::once(&got).chain(&delta_counters).collect();
            stream.run(delta.launch(&delta_refs, &delta_rets, &scalars).unwrap()).unwrap();
            let got_d = values(&mut stream, &got);
            let (at, error) = got_d.iter().zip(&along).map(|(g, w)| (f64::from(*g) - w).abs()).enumerate().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
            let (row, rest) = (at / (h * sq), at % (h * sq));
            let (head, query) = (rest / sq, rest % sq);
            // The reference's `P z dP` of that row over each 32 keys, where a tile the kernel missed or took twice shows.
            let kv = (row, head / (h / call.kv_heads), call.kv_heads);
            let stat = (row * h + head) * sq + query;
            let parts: Vec<String> = (0..call.keys.div_ceil(32))
                .map(|part| {
                    let sum: f64 = (part * 32..call.keys.min(part * 32 + 32))
                        .map(|key| {
                            let dp: f64 = (0..call.value_width)
                                .map(|c| f64::from(cotangent_host[call.at((row, head, h), (query, sq), (c, call.value_width))]) * values_wide[call.at(kv, (key, call.keys), (c, value_heads_width))])
                                .sum();
                            weights[stat * call.keys + key] * drop_of(row, head, query, key) * dp
                        })
                        .sum();
                    format!("{sum:.4}")
                })
                .collect();
            d_errors.push(format!(
                "D (products: {products}) off by up to {error} at row {row} head {head} query {query}, {} of {}, its 32 keys' parts {parts:?}",
                got_d[at],
                along[at]
            ));
            assert_near(&format!("{what} D (products: {products})"), &got_d, &along, 1e-2);
            along_got = Some(got);
        }
        let along_want = along;
        let along = along_got.expect("a delta of either form");
        // Each row's LSE tail and `D`, which a row of one key's `dQ` follows from.
        let (got_tails, got_deltas) = (values(&mut stream, &lse_tail), values(&mut stream, &along));
        let zeros = |stream: &mut Stream, dims: &[u64]| gpu.zeros(stream, BufferDType::F32, dims).unwrap();
        // A deterministic call's launches, two of them, give the same bits.
        let mut runs: Vec<Vec<Vec<f32>>> = Vec::new();
        for _ in 0..if deterministic { 2 } else { 1 } {
            let dq_got = zeros(&mut stream, &call.dims(h, sq, call.width));
            let dbias: Vec<Tensor> = bias.terms.iter().map(|(dims, _)| zeros(&mut stream, &sizes(dims))).collect();
            let mut args = vec![q.clone(), k.clone()];
            if !values_in_key {
                args.push(v.clone());
            }
            args.extend([d_out.clone(), lse.clone(), lse_tail.clone(), along.clone()]);
            // `dQ` added up from zeros by a walk of the queries of one pass; a call of two passes writes it whole.
            if !two {
                args.push(dq_got.clone());
            }
            args.extend(span_operands(&gpu, &mut stream, call, spans_form, &operands));
            args.extend(bias.operands(&gpu, &mut stream));
            args.extend(drop_operands(&mut stream));
            args.extend(dbias.iter().cloned());
            let arg_refs: Vec<&Tensor> = args.iter().collect();
            let mut gots = vec![dq_got];
            if bshd {
                gots.push(zeros(&mut stream, &call.dims(call.kv_heads, call.keys, call.width)));
                gots.push(zeros(&mut stream, &call.dims(call.kv_heads, call.keys, call.value_width)));
            }
            if let Some(queries) = &queries_pass {
                let rets: Vec<&Tensor> = std::iter::once(&gots[0]).chain(&dbias).collect();
                stream.run(queries.launch(&arg_refs, &rets, &scalars).unwrap()).unwrap();
            }
            if let Some(back) = &back {
                let made = if two { &gots[1..] } else { &gots[..] };
                let rets: Vec<&Tensor> = made.iter().chain(&dbias).collect();
                stream.run(back.launch(&arg_refs, &rets, &scalars).unwrap()).unwrap();
            }
            runs.push(gots.iter().chain(&dbias).map(|got| values(&mut stream, got)).collect());
        }
        let mut wants = vec![("dq".to_string(), dq)];
        if bshd {
            wants.extend([("dk".to_string(), dk), ("dv".to_string(), dv)]);
        }
        // A band's gradient of each query's keys (`[1, Hq, Sq, BAND]`), whose keys a row's logits took gradients at.
        let band_grads = matches!(bias.bias, Bias::Band { .. }).then(|| runs[0][wants.len()].clone());
        wants.extend(bias.grads(call, &dlogit).into_iter().enumerate().map(|(i, want)| (format!("dbias{i}"), want)));
        for (at, (name, want)) in wants.iter().enumerate() {
            let got = &runs[0][at];
            assert_near(&format!("{what} backward {name} ({})", d_errors.join("; ")), got, want, 0.02);
            if let Some(again) = runs.get(1) {
                let same = got.iter().zip(&again[at]).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{what}: a deterministic call's {name} differs between launches");
            }
            // A row whose keys but one weigh nothing (none hidden, or hidden under a fill no power of 2 holds) and that no
            // sink weighs beside them weighs that one 1 exactly, so its `D` is the key's `dP` by the same products and its
            // `dQ` exactly nothing (A2b). A sink's row weighs its one key below 1, and its `dQ` is `P dP (1 - P)`.
            let one_hot = |row: usize, query: usize| (0..call.keys).filter(|key| sees(row, query, *key)).count() == 1;
            let sinkless = !(bshd && sinks_here);
            if name == "dq" && sinkless && fill.is_none_or(|fill| f64::from(fill) * std::f64::consts::LOG2_E < -150.0) {
                // Each such row's largest `dQ`, with what it follows from: its key's dropout weight and `dP`, and `D`, the
                // kernel's and the reference's.
                let mut off = Vec::new();
                for (row, query, head) in iproduct(b, sq, h).filter(|&(row, query, _)| one_hot(row, query)) {
                    let largest = (0..call.width).map(|col| got[call.at((row, head, h), (query, sq), (col, call.width))].abs()).fold(0.0f32, f32::max);
                    if largest == 0.0 {
                        continue;
                    }
                    let key = (0..call.keys).find(|key| sees(row, query, *key)).unwrap_or(0);
                    let stat = (row * h + head) * sq + query;
                    let kv_head = head / (h / call.kv_heads);
                    let dp: f64 = (0..call.value_width)
                        .map(|c| {
                            f64::from(cotangent_host[call.at((row, head, h), (query, sq), (c, call.value_width))])
                                * values_wide[call.at((row, kv_head, call.kv_heads), (key, call.keys), (c, value_heads_width))]
                        })
                        .sum();
                    let band_keys: Vec<(i64, f32)> = band_grads.as_ref().map_or(Vec::new(), |grads| {
                        (0..BAND).map(|c| (i64::from(band_origin(query)) + c as i64, grads[(head * sq + query) * BAND + c])).filter(|(_, g)| *g != 0.0).collect()
                    });
                    off.push(format!(
                        "row {row} query {query} head {head}: dQ up to {largest}, key {key} weighs {} and its dP {dp}, D {} of {}, LSE {} of {}, tail {}; the band's keys with gradients {band_keys:?}",
                        drop_of(row, head, query, key),
                        got_deltas[stat],
                        along_want[stat],
                        got_sums[stat],
                        sums[stat],
                        got_tails[stat],
                    ));
                }
                assert!(off.is_empty(), "{what}: rows of one key with a dQ ({} of them): {}", off.len(), off.iter().take(6).cloned().collect::<Vec<_>>().join("; "));
            }
        }
    }
}

/// Absorbed MLA on the forward: 16 query heads over one head of keys 576 wide whose leading columns are the values,
/// causal, as the planner tiles it: each CTA multiplies the whole scores by a part of the values (`value_part`), from
/// its keys' tile where the parts start on its atoms.
#[test]
fn attention_takes_mla_heads() {
    // DeepSeek's 576 and 512, two parts of 256; and values 400 wide, whose second part of 208 starts at 192 and leaves the
    // first's 16 columns.
    for (d, dv) in [(576, 512), (576, 400)] {
        mla_heads(d, dv);
    }
}

/// A forward of value heads whose half no swizzle atom divides (72, 80 and 112 columns, halves of 40, 40 and 56): on
/// Blackwell a pair of CTAs sharing each tile of 256 queries, each CTA's half of the values whole 32-byte atoms
/// (`plan::pair_value_cols`), the columns past the head no store writes; elsewhere one CTA a tile. Every output, and
/// each row's LSE, as 64-bit arithmetic has them.
#[test]
fn a_pair_of_ctas_takes_value_heads_whose_halves_no_atom_divides() {
    const SEQ: usize = 300;
    const D: usize = 64;
    let (gpu, mut stream, target) = device();
    let pair = matches!(target, TargetSm::Sm100a | TargetSm::Sm103a);
    let q: Vec<f32> = filled(SEQ * D, 3).iter().map(|x| x / 4.0).collect();
    let k: Vec<f32> = filled(SEQ * D, 9).iter().map(|x| x / 4.0).collect();
    let (qw, kw) = (wide(&q), wide(&k));
    let scale = scale_of(D);
    let (q_t, k_t) = (upload(&gpu, &mut stream, &sizes(&[1, SEQ, D]), &q), upload(&gpu, &mut stream, &sizes(&[1, SEQ, D]), &k));
    for dv in [72usize, 80, 112] {
        let v: Vec<f32> = filled(SEQ * dv, 5).iter().map(|x| x / 4.0).collect();
        let vw = wide(&v);
        let family = family(target, MmaDType::Bf16);
        let [block_q, block_kv, cluster_ctas] = if pair { [256, 128, 2] } else { [64, 64, 1] };
        let kernel = load(&gpu, &emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "pair".into(),
            target_sm: target,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q,
            block_kv,
            head_dim: D as u32,
            value_dim: dv as u32,
            stages: 2,
            cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: pair,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: derive_gemm_swizzle(family, MmaDType::Bf16, D as u32),
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        }).unwrap_or_else(|e| panic!("values {dv} wide, pair {pair}: {e}")));
        let (mut want_out, mut want_sums) = (vec![0.0; SEQ * dv], vec![0.0; SEQ]);
        for t in 0..SEQ {
            let row = &qw[t * D..][..D];
            let logits: Vec<f64> = (0..=t).map(|j| row.iter().zip(&kw[j * D..][..D]).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
            let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = logits.iter().map(|logit| (logit - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            want_sums[t] = (peak + total.ln()) * std::f64::consts::LOG2_E;
            let out = &mut want_out[t * dv..][..dv];
            for (j, weight) in weights.iter().enumerate() {
                out.iter_mut().zip(&vw[j * dv..][..dv]).for_each(|(o, v)| *o += weight / total * v);
            }
        }
        let v_t = upload(&gpu, &mut stream, &sizes(&[1, SEQ, dv]), &v);
        let output = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, SEQ, dv])).unwrap();
        let [sums, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, SEQ])).unwrap());
        let scale_log2e = Scalar::F32((scale * std::f64::consts::LOG2_E) as f32);
        stream.run(kernel.launch(&[&q_t, &k_t, &v_t], &[&output, &sums, &tail], &[scale_log2e]).unwrap()).unwrap();
        assert_near(&format!("values {dv} wide, pair {pair}: outputs"), &values(&mut stream, &output), &want_out, 0.01);
        assert_near(&format!("values {dv} wide, pair {pair}: sums"), &values(&mut stream, &sums), &want_sums, 1e-4);
    }
}

/// An MLA forward of heads `d` wide over the keys' leading `dv` columns as values.
fn mla_heads(d: usize, dv: usize) {
    const SEQ: usize = 80;
    const HQ: usize = 16;
    let (gpu, mut stream, target) = device();
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let req = AttentionPlanRequest {
        seq_kv: SEQ as u32,
        num_kv_heads: 1,
        head_dim: d as u32,
        value_dim: dv as u32,
        mask: AttentionMask::Causal,
        values_in_key: true,
        ..request(AttentionScheduleKind::PrefillForward, SEQ, HQ)
    };
    let plan = derive_attention_plan(req, facts).unwrap();
    let kernel = load(
        &gpu,
        &emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "mla".into(),
            target_sm: target,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: plan.block_q,
            block_kv: plan.block_kv,
            head_dim: d as u32,
            value_dim: dv as u32,
            stages: plan.stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: HQ as u32,
            swizzle: plan.swizzle,
            surface: AttentionSurface { layout: AttentionLayout::Bshd, heads: HQ as u32, values_in_key: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        })
        .unwrap(),
    );
    // `[1, S, Hq, D]` queries and `[1, S, 1, D]` keys, in multiples of 1/32.
    let q: Vec<f32> = filled(SEQ * HQ * d, 3).iter().map(|x| x / 4.0).collect();
    let k: Vec<f32> = filled(SEQ * d, 9).iter().map(|x| x / 4.0).collect();
    let (qw, kw) = (wide(&q), wide(&k));
    let scale = scale_of(d);
    let mut want_out = vec![0.0; SEQ * HQ * dv];
    let mut want_sums = vec![0.0; HQ * SEQ];
    for t in 0..SEQ {
        for h in 0..HQ {
            let row = &qw[(t * HQ + h) * d..][..d];
            let logits: Vec<f64> = (0..=t).map(|j| row.iter().zip(&kw[j * d..][..d]).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
            let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = logits.iter().map(|logit| (logit - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            want_sums[h * SEQ + t] = (peak + total.ln()) * std::f64::consts::LOG2_E;
            let out = &mut want_out[(t * HQ + h) * dv..][..dv];
            for (j, weight) in weights.iter().enumerate() {
                out.iter_mut().zip(&kw[j * d..][..dv]).for_each(|(o, v)| *o += weight / total * v);
            }
        }
    }
    let q = upload(&gpu, &mut stream, &sizes(&[1, SEQ, HQ, d]), &q);
    let k = upload(&gpu, &mut stream, &sizes(&[1, SEQ, 1, d]), &k);
    let output = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, SEQ, HQ, dv])).unwrap();
    let [sums, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, HQ, SEQ])).unwrap());
    let scale_log2e = Scalar::F32((scale * std::f64::consts::LOG2_E) as f32);
    stream.run(kernel.launch(&[&q, &k], &[&output, &sums, &tail], &[scale_log2e]).unwrap()).unwrap();
    assert_near(&format!("MLA {d}/{dv} outputs"), &values(&mut stream, &output), &want_out, 0.01);
    assert_near(&format!("MLA {d}/{dv} sums"), &values(&mut stream, &sums), &want_sums, 1e-4);
}

/// A server's decode on the forward, over each cache it keeps: two batch rows of 16 query heads over 2 of keys (a tile
/// packs a key head's 8), each row its own number of keys. Its own rows, causal; rows the batch rows choose, three
/// queries each with sinks of each query and a carried state, split and merged; head-major pages of 64 keys with spans
/// and sinks of each head; pages of 16 keys split; pages of one key that it gathers, the values the keys' leading half.
/// Under a bias of each query head that the packed rows each read their own of: a band from each query's origin with
/// spans, sinks of each query and a cap (a speculative verify's); a key's over pages; a dense one over the cache's whole
/// reach, which rows of their own lengths walk, split.
#[test]
fn decoding_reads_every_cache_on_the_forward() {
    const B: usize = 2;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const CAP: usize = 192;
    #[derive(Clone, Copy)]
    struct Case {
        what: &'static str,
        queries: usize,
        pages: Option<Pages>,
        sources: bool,
        kv_lens: [i32; B],
        causal: bool,
        spans: bool,
        sinks: Option<Sinks>,
        carried: Option<Carried>,
        splits: u32,
        values_in_key: bool,
        codes: Option<Codes>,
        bias: Option<Bias>,
        cap: Option<f32>,
        width: usize,
        dtype: MmaDType,
    }
    let base = Case {
        what: "",
        queries: 1,
        pages: None,
        sources: false,
        kv_lens: [190, 37],
        causal: false,
        spans: false,
        sinks: None,
        carried: None,
        splits: 1,
        values_in_key: false,
        codes: None,
        bias: None,
        cap: None,
        width: HEAD_DIM,
        dtype: MmaDType::Bf16,
    };
    let (s8_token, e4m3_blocks, e5m2_token) = (
        Codes { kind: CodeKind::S8, scales: CodeScales::Token },
        Codes { kind: CodeKind::E4m3, scales: CodeScales::Block32 },
        Codes { kind: CodeKind::E5m2, scales: CodeScales::Token },
    );
    let cases = [
        Case { what: "own rows", causal: true, ..base },
        Case {
            what: "chosen rows, split",
            queries: 3,
            sources: true,
            kv_lens: [150, 100],
            causal: true,
            sinks: Some(Sinks::Query),
            carried: Some(Carried { values: true }),
            splits: 3,
            ..base
        },
        Case {
            what: "pages of 64",
            pages: Some(Pages { size: 64, head_major: true }),
            kv_lens: [190, 64],
            spans: true,
            sinks: Some(Sinks::Head),
            ..base
        },
        Case { what: "pages of 16, split", queries: 2, pages: Some(Pages { size: 16, head_major: false }), kv_lens: [100, 192], causal: true, splits: 2, ..base },
        Case { what: "pages of 1", pages: Some(Pages { size: 1, head_major: true }), kv_lens: [37, 190], values_in_key: true, ..base },
        // Caches of codes: `int8` pages of 16 with each token's scales and sinks; `e4m3` own rows with scales of each 32
        // columns, split; `e5m2` token-major pages of 64 with each token's scales; `int8` pages of one key holding the
        // values.
        Case { what: "int8 pages of 16", pages: Some(Pages { size: 16, head_major: true }), sinks: Some(Sinks::Head), codes: Some(s8_token), ..base },
        Case { what: "e4m3 rows by blocks, split", queries: 2, causal: true, splits: 2, codes: Some(e4m3_blocks), ..base },
        Case { what: "e5m2 pages of 64 by tokens", pages: Some(Pages { size: 64, head_major: false }), codes: Some(e5m2_token), ..base },
        Case {
            what: "int8 pages of 1 in the keys",
            pages: Some(Pages { size: 1, head_major: true }),
            kv_lens: [37, 190],
            values_in_key: true,
            codes: Some(s8_token),
            ..base
        },
        Case {
            what: "band, sinks of each query, capped",
            queries: 4,
            spans: true,
            sinks: Some(Sinks::Query),
            bias: Some(Bias::Band { width: BAND as u32, rows: false, heads: true, queries: true, origin_rows: false, bf16: false }),
            cap: Some(20.0),
            ..base
        },
        Case { what: "a key's bias over pages of 16", pages: Some(Pages { size: 16, head_major: true }), bias: Some(Bias::Key { rows: false, heads: true }), ..base },
        Case { what: "a dense bias, split", queries: 2, causal: true, splits: 2, bias: Some(Bias::Dense { rows: true, heads: false }), ..base },
        // Heads 72 wide (DiT-XL's), whose tiles' 8 columns past each head the loads fill with zeros.
        Case { what: "heads 72 wide over pages of 16", pages: Some(Pages { size: 16, head_major: true }), sinks: Some(Sinks::Head), width: 72, ..base },
        Case { what: "heads 72 wide, split", queries: 3, causal: true, splits: 2, width: 72, ..base },
        // fp32, its products TF32 on `mma.sync` wherever the forward runs.
        Case {
            what: "fp32 pages of 64 with spans",
            pages: Some(Pages { size: 64, head_major: true }),
            kv_lens: [190, 64],
            spans: true,
            sinks: Some(Sinks::Head),
            dtype: MmaDType::Tf32,
            ..base
        },
        Case { what: "fp32 values in the keys, split", queries: 2, causal: true, splits: 2, values_in_key: true, dtype: MmaDType::Tf32, ..base },
    ];
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let f32s = |stream: &mut Stream, dims: &[usize], values: &[f32]| gpu.from_host(stream, BufferDType::F32, &sizes(dims), values).unwrap();
    let i32s = |stream: &mut Stream, dims: &[usize], values: &[i32]| gpu.from_host(stream, BufferDType::S32, &sizes(dims), values).unwrap();
    for case in cases {
        let (t, d) = (case.queries, case.width);
        let scale = Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32);
        let dv = if case.values_in_key { d / 2 } else { d };
        let call = Call { layout: AttentionLayout::Bshd, batch: B, heads: HQ, kv_heads: HKV, queries: t, keys: CAP, width: d, value_width: dv };
        let q = filled(B * t * HQ * d, 3);
        // A cache of codes: each key's and value's codes and scales (`[B, CAP, HKV]` and their columns, or blocks of 32),
        // and what the kernel takes them to, each code times its scale rounded to BF16, which the reference reads.
        let coded = |seed: usize, width: usize| -> (Vec<u8>, Vec<f32>, Vec<f32>) {
            let codes = case.codes.expect("coded cases");
            let bytes: Vec<u8> = (0..B * CAP * HKV * width)
                .map(|i| match codes.kind {
                    CodeKind::S8 => ((i * 29 + seed) % 255) as u8,
                    // Every finite `e4m3` but NaN's two.
                    CodeKind::E4m3 => ((i * 31 + seed) % 126) as u8 | if (i + seed).is_multiple_of(3) { 0x80 } else { 0 },
                    // `e5m2`s of exponents up to 18 (to 14), subnormals among them.
                    CodeKind::E5m2 => ((i * 37 + seed) % 76) as u8 | if (i + seed).is_multiple_of(3) { 0x80 } else { 0 },
                })
                .collect();
            let per = match codes.scales {
                CodeScales::Token => 1,
                CodeScales::Block32 => width / 32,
            };
            let scales: Vec<f32> = (0..B * CAP * HKV * per)
                .map(|i| match codes.scales {
                    CodeScales::Token => (1 + (i * 7 + seed) % 5) as f32 / 64.0,
                    CodeScales::Block32 => f32::from_bits(((124 + (i * 3 + seed) % 6) as u32) << 23),
                })
                .collect();
            let values = bytes
                .iter()
                .enumerate()
                .map(|(i, &byte)| {
                    let code = match codes.kind {
                        CodeKind::S8 => f64::from(byte as i8),
                        CodeKind::E4m3 => e4m3_value(byte),
                        CodeKind::E5m2 => e5m2_value(byte),
                    };
                    let scale = f64::from(scales[i / width * per + i % width / (width / per)]);
                    bf16(f64::from((code * scale) as f32)) as f32
                })
                .collect();
            (bytes, scales, values)
        };
        let (k_coded, v_coded) = match case.codes {
            Some(_) => (Some(coded(7, d)), (!case.values_in_key).then(|| coded(11, dv))),
            None => (None, None),
        };
        let k = k_coded.as_ref().map_or_else(|| filled(B * CAP * HKV * d, 7), |coded| coded.2.clone());
        let v = v_coded.as_ref().map_or_else(|| filled(B * CAP * HKV * dv, 11), |coded| coded.2.clone());
        // Each query's keys: its row's, past its spans' start (and to their end), up to its place among them.
        let kv_lens = case.kv_lens;
        let starts: Vec<i32> = (0..B * t).map(|at| (at * 5 % 9) as i32).collect();
        let ends: Vec<i32> = (0..B * t).map(|at| kv_lens[at / t] - (at % 3) as i32).collect();
        let (first, last) = (starts.clone(), ends.clone());
        let sees = move |row: usize, query: usize, key: usize| {
            let len = kv_lens[row] as usize;
            key < len
                && (!case.causal || key + t <= len + query)
                && (!case.spans || (first[row * t + query] as usize..last[row * t + query] as usize).contains(&key))
        };
        // Sinks of each head or query and a carried state (natural logits), as one start: a sink joins as one more key.
        let sink_of = |row: usize, head: usize, query: usize| match case.sinks {
            Some(Sinks::Head) => Some(head as f64 * 0.25 - 1.5),
            Some(Sinks::Query) => Some(((row * 7 + query * 3 + head) % 11) as f64 * 0.25 - 1.0),
            None => None,
        };
        let carried_of = |row: usize, head: usize, query: usize| {
            let m = ((row + head + query) % 5) as f64 * 0.5 - 1.0;
            let l = 1.0 + ((row * 3 + head + query) % 4) as f64;
            let acc: Vec<f64> = (0..dv).map(|col| ((row + head * 3 + query + col) % 13) as f64 * 0.125 - 0.75).collect();
            (m, l, acc)
        };
        let initial = |row: usize, head: usize, query: usize| -> Start {
            let carried = case.carried.map(|_| carried_of(row, head, query));
            match (carried, sink_of(row, head, query)) {
                (None, None) => None,
                (Some(start), None) => Some(start),
                (None, Some(s)) => Some((s, 1.0, vec![0.0; dv])),
                (Some((m, l, acc)), Some(s)) => {
                    let peak = m.max(s);
                    let alpha = (m - peak).exp();
                    Some((peak, l * alpha + (s - peak).exp(), acc.iter().map(|a| a * alpha).collect()))
                }
            }
        };
        let (k_wide, v_wide) = (wide(&k), wide(&v));
        let bias = case.bias.map(|bias| BiasCase::new(bias, call));
        let bias_of = |row: usize, head: usize, query: usize, key: usize| bias.as_ref().map_or(0.0, |bias| bias.of(row, head, query, key));
        let reference = Reference {
            call,
            sees: &sees,
            initial: &initial,
            values: if case.values_in_key { &k_wide } else { &v_wide },
            value_heads_width: if case.values_in_key { d } else { dv },
            bias: &bias_of,
            fill: None,
            cap: case.cap.map(f64::from),
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (_, out, sums) = reference.forward(&wide(&q), &k_wide);

        // The cache as the call lays it: its rows, rows the batch rows choose (row 1 nobody's), or pages, a spare among them.
        fn laid_pool<T: Copy>(
            case: Case,
            logical: &[T],
            width: usize,
            spare: &dyn Fn(usize) -> Vec<T>,
            head_major: bool,
        ) -> (Vec<T>, Vec<usize>, Option<Vec<i32>>) {
            let at = |row: usize, key: usize, head: usize| ((row * CAP + key) * HKV + head) * width;
            match (case.pages, case.sources) {
                (Some(pages), _) => {
                    let (size, per_row) = (pages.size as usize, CAP / pages.size as usize);
                    let pool = B * per_row + 1;
                    let table: Vec<i32> = (0..B * per_row).map(|j| (B * per_row - j) as i32).collect();
                    let mut laid = spare(pool * size * HKV * width);
                    let pages = Pages { head_major, ..pages };
                    for (row, key, head) in iproduct(B, CAP, HKV) {
                        let (page, within) = (table[row * per_row + key / size] as usize, key % size);
                        let to = if pages.head_major { ((head * pool + page) * size + within) * width } else { ((page * size + within) * HKV + head) * width };
                        laid[to..to + width].copy_from_slice(&logical[at(row, key, head)..at(row, key, head) + width]);
                    }
                    let dims = if pages.head_major { vec![HKV, pool, size, width] } else { vec![pool, size, HKV, width] };
                    (laid, dims, Some(table))
                }
                (None, true) => {
                    // Batch row 0 reads cache row 2, batch row 1 cache row 0.
                    let mut laid = spare(3 * CAP * HKV * width);
                    for (row, cache_row) in [(0, 2), (1, 0)] {
                        let span = CAP * HKV * width;
                        laid[cache_row * span..(cache_row + 1) * span].copy_from_slice(&logical[row * span..(row + 1) * span]);
                    }
                    (laid, vec![3, CAP, HKV, width], None)
                }
                (None, false) => (logical.to_vec(), vec![B, CAP, HKV, width], None),
            }
        }
        let spare_values = |len: usize| filled(len, 13);
        let (k_laid, k_dims, table) = laid_pool(case, &k, d, &spare_values, case.pages.is_some_and(|pages| pages.head_major));
        let mut args = vec![upload_as(&gpu, &mut stream, &sizes(&[B, t, HQ, d]), &q, case.dtype)];
        match &k_coded {
            None => args.push(upload_as(&gpu, &mut stream, &sizes(&k_dims), &k_laid, case.dtype)),
            Some(coded) => {
                let code_dtype = match case.codes.map(|codes| codes.kind) {
                    Some(CodeKind::E4m3) => BufferDType::F8E4M3Fn,
                    Some(CodeKind::E5m2) => BufferDType::F8E5M2,
                    _ => BufferDType::U8,
                };
                let head_major = case.pages.is_some_and(|pages| pages.head_major);
                let (k_bytes, k_dims, _) = laid_pool(case, &coded.0, d, &|len| vec![0u8; len], head_major);
                args.push(gpu.from_host(&mut stream, code_dtype, &sizes(&k_dims), &k_bytes).unwrap());
                if let Some(v) = &v_coded {
                    let (v_bytes, v_dims, _) = laid_pool(case, &v.0, dv, &|len| vec![0u8; len], head_major);
                    args.push(gpu.from_host(&mut stream, code_dtype, &sizes(&v_dims), &v_bytes).unwrap());
                }
            }
        }
        if !case.values_in_key && k_coded.is_none() {
            let (v_laid, v_dims, _) = laid_pool(case, &v, dv, &spare_values, case.pages.is_some_and(|pages| pages.head_major));
            args.push(upload_as(&gpu, &mut stream, &sizes(&v_dims), &v_laid, case.dtype));
        }
        if case.spans {
            args.extend([i32s(&mut stream, &[B, t], &starts), i32s(&mut stream, &[B, t], &ends)]);
        }
        args.push(i32s(&mut stream, &[B], &kv_lens));
        match (&table, case.sources) {
            (Some(table), _) => args.push(i32s(&mut stream, &[B, table.len() / B], table)),
            (None, true) => args.push(i32s(&mut stream, &[B], &[2, 0])),
            (None, false) => {}
        }
        // The codes' scales, the keys' then the values' (in the keys, the keys' twice), head-major in every layout.
        if let (Some(codes), Some(k_coded)) = (case.codes, &k_coded) {
            let v_scales = v_coded.as_ref().map_or(&k_coded.1, |coded| &coded.1);
            for (scales, width) in [(&k_coded.1, d), (v_scales, if case.values_in_key { d } else { dv })] {
                let per = match codes.scales {
                    CodeScales::Token => 1,
                    CodeScales::Block32 => width / 32,
                };
                // `[B, CAP, HKV, per]` laid as the codes are, head-major.
                let (laid, dims, _) = laid_pool(case, scales, per, &|len| vec![1.0f32; len], true);
                let dims: Vec<usize> = match (case.pages, codes.scales) {
                    (Some(_), CodeScales::Token) => dims[..3].to_vec(),
                    (Some(_), CodeScales::Block32) => dims,
                    // Rows `[R, CAP, HKV, per]` to `[R, HKV, CAP(, per)]`.
                    (None, _) => vec![dims[0], HKV, CAP, per],
                };
                let laid = match case.pages {
                    Some(_) => laid,
                    None => {
                        let rows = dims[0];
                        let mut moved = vec![0.0f32; laid.len()];
                        for (row, key, head) in iproduct(rows, CAP, HKV) {
                            for j in 0..per {
                                moved[((row * HKV + head) * CAP + key) * per + j] = laid[((row * CAP + key) * HKV + head) * per + j];
                            }
                        }
                        moved
                    }
                };
                let dims: Vec<usize> = if codes.scales == CodeScales::Token { dims.into_iter().take(3).collect() } else { dims };
                args.push(match codes.scales {
                    CodeScales::Token => f32s(&mut stream, &dims, &laid),
                    CodeScales::Block32 => {
                        let exponents: Vec<u8> = laid.iter().map(|s| (s.to_bits() >> 23) as u8).collect();
                        gpu.from_host(&mut stream, BufferDType::U8, &sizes(&dims), &exponents).unwrap()
                    }
                });
            }
        }
        if let Some(bias) = &bias {
            args.extend(bias.operands(&gpu, &mut stream));
        }
        // A split call's starts join at the merge.
        let mut starting: Vec<Tensor> = Vec::new();
        match case.sinks {
            Some(Sinks::Head) => starting.push(f32s(&mut stream, &[HQ], &(0..HQ).map(|h| sink_of(0, h, 0).unwrap() as f32).collect::<Vec<_>>())),
            Some(Sinks::Query) => {
                let sinks: Vec<f32> = iproduct(B, t, HQ).map(|(row, query, head)| sink_of(row, head, query).unwrap() as f32).collect();
                starting.push(f32s(&mut stream, &[B, t, HQ], &sinks));
            }
            None => {}
        }
        if case.carried.is_some() {
            let stats = |pick: fn(&(f64, f64, Vec<f64>)) -> f64| -> Vec<f32> {
                iproduct(B, HQ, t).map(|(row, head, query)| pick(&carried_of(row, head, query)) as f32).collect()
            };
            let acc: Vec<f32> = iproduct(B, t, HQ).flat_map(|(row, query, head)| carried_of(row, head, query).2.into_iter().map(|a| a as f32)).collect();
            starting.extend([
                f32s(&mut stream, &[B, HQ, t], &stats(|s| s.0)),
                f32s(&mut stream, &[B, HQ, t], &stats(|s| s.1)),
                f32s(&mut stream, &[B, t, HQ, dv], &acc),
            ]);
        }
        let split = case.splits > 1;
        if !split {
            args.extend(starting.iter().cloned());
        }

        // The planner's tile, packing and splits for this call; the forward over the cache.
        let req = AttentionPlanRequest {
            kind: if split { AttentionScheduleKind::DecodeSplitKv } else { AttentionScheduleKind::DecodeDirect },
            dtype: case.dtype,
            seq_q: t as u32,
            seq_kv: CAP as u32,
            num_q_heads: HQ as u32,
            num_kv_heads: HKV as u32,
            head_dim: d as u32,
            value_dim: dv as u32,
            page_size: case.pages.map_or(0, |pages| pages.size),
            mask: if case.causal { AttentionMask::Causal } else { AttentionMask::Full },
            softcap: case.cap.is_some(),
            requested_splits: case.splits,
            batch: B as u32,
            // A cache of codes lands them in each stage too.
            staged_key_bytes: AttentionSurface {
                cache: Some(KeyCache { pages: None, sources: false, partials: false, codes: case.codes }),
                values_in_key: case.values_in_key,
                ..AttentionSurface::default()
            }
            .staged_key_bytes(d as u32, dv as u32),
            values_in_key: case.values_in_key,
            ..request(AttentionScheduleKind::DecodeDirect, t, HQ)
        };
        let plan = derive_attention_plan(req, facts).unwrap();
        let surface = AttentionSurface {
            layout: AttentionLayout::Bshd,
            heads: HQ as u32,
            spans: case.spans.then_some(KeySpans { runs: 1, ids: false, bits: false }),
            sinks: case.sinks.filter(|_| !split),
            carried: case.carried.filter(|_| !split),
            cache: Some(KeyCache { pages: case.pages, sources: case.sources, partials: split, codes: case.codes }),
            values_in_key: case.values_in_key,
            bias: case.bias,
            ..AttentionSurface::default()
        };
        let scalars: Vec<Scalar> = [scale].into_iter().chain(case.cap.map(Scalar::F32)).collect();
        let kernel = emit_attention_ptx(&AttentionCodegenSpec::decoding("decode".into(), target_sm, &req, &plan, surface))
        .unwrap_or_else(|e| panic!("{}: {e}", case.what));
        let refs: Vec<&Tensor> = args.iter().collect();
        // The output in the queries' type.
        let fp32 = case.dtype == MmaDType::Tf32;
        let out_dtype = if fp32 { BufferDType::F32 } else { BufferDType::Bf16 };
        let (output, lse) = if split {
            let splits = plan.kv_splits as usize;
            let parts = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[B * HQ, t, splits, dv])).unwrap();
            let part_sums = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[B * HQ, t, splits])).unwrap();
            stream.run(load(&gpu, &kernel).launch(&refs, &[&parts, &part_sums], &scalars).unwrap()).unwrap();
            let merge = emit_decode_merge_ptx(DecodeMergeSpec {
                target_sm,
                io_dtype: if fp32 { ReductionIoDType::F32 } else { ReductionIoDType::Bf16 },
                splits: plan.kv_splits,
                value_dim: dv as u32,
                heads: HQ as u32,
                sinks: case.sinks,
                carried: case.carried,
                gate: None,
                accurate: false,
                uses_pdl: false,
            })
            .unwrap();
            let output = gpu.zeros(&mut stream, out_dtype, &sizes(&[B * HQ, t, dv])).unwrap();
            let lse = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[B * HQ, t])).unwrap();
            let mut merged = vec![&parts, &part_sums];
            merged.extend(starting.iter());
            stream.run(load(&gpu, &merge).launch(&merged, &[&output, &lse], &[]).unwrap()).unwrap();
            (values(&mut stream, &output), values(&mut stream, &lse))
        } else {
            let output = gpu.zeros(&mut stream, out_dtype, &sizes(&[B, t, HQ, dv])).unwrap();
            let lse = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[B, HQ, t])).unwrap();
            stream.run(load(&gpu, &kernel).launch(&refs, &[&output, &lse], &scalars).unwrap()).unwrap();
            (values(&mut stream, &output), values(&mut stream, &lse))
        };
        let want = if split { out.clone() } else { laid(call, &out, dv) };
        assert_near(&format!("{} output", case.what), &output, &want, 0.01);
        assert_near(&format!("{} LSE", case.what), &lse, &sums, 1e-3);
    }
}


/// The value of an `e4m3` code (finite: neither of NaN's two).
fn e4m3_value(byte: u8) -> f64 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (i32::from((byte >> 3) & 15), f64::from(byte & 7));
    sign * if exponent == 0 { mantissa / 8.0 * 2f64.powi(-6) } else { (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7) }
}

/// The value of an `e5m2` code (finite: no exponent of all ones).
fn e5m2_value(byte: u8) -> f64 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let (exponent, mantissa) = (i32::from((byte >> 2) & 31), f64::from(byte & 3));
    sign * if exponent == 0 { mantissa / 4.0 * 2f64.powi(-14) } else { (1.0 + mantissa / 4.0) * 2f64.powi(exponent - 15) }
}

/// What of each of `sums` its rounding to `f32` loses: the tail a forward keeps beside its LSE.
fn tail_of(sums: &[f64]) -> Vec<f32> {
    sums.iter().map(|&s| (s - f64::from(s as f32)) as f32).collect()
}

/// `x` rounded to BF16, as a kernel stores it.
fn bf16(x: f64) -> f64 {
    let bits = (x as f32).to_bits();
    f64::from(f32::from_bits(bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000))
}

/// A gate's activation and its derivative.
fn act_of(act: GateAct, x: f64) -> (f64, f64) {
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    match act {
        GateAct::Sigmoid => (sigmoid(x), sigmoid(x) * (1.0 - sigmoid(x))),
        GateAct::Silu => (x * sigmoid(x), sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)))),
        GateAct::Softplus => (x.max(0.0) + (-x.abs()).exp().ln_1p(), sigmoid(x)),
        GateAct::Softplus2 => (x.max(0.0) + (-x.abs()).exp2().ln_1p() / std::f64::consts::LN_2, sigmoid(x * std::f64::consts::LN_2)),
    }
}

/// The pairs `rope` turns in a head `width` wide: `(a, b)` of pair `p`.
fn pairs(rope: Rope, width: usize) -> Vec<(usize, usize)> {
    let start = if rope.trailing { width - rope.rotary_dim as usize } else { 0 };
    let half = rope.rotary_dim as usize / 2;
    (0..half).map(|p| if rope.interleaved { (start + 2 * p, start + 2 * p + 1) } else { (start + p, start + p + half) }).collect()
}

/// A call's edges, forward and back, against 64-bit arithmetic: an output gated by each activation, of each column and
/// of each head, kept ungated too, over queries normed and turned in either order (half and interleaved pairs, the
/// trailing or leading channels), kept as they were multiplied; the backward's pullback of the rotations of `dQ` and
/// `dK`, `dQ`'s partials added in the order of their key tiles, the same bits twice; and a gated delta call's `D`, output
/// gradient through the gate and the gate's own.
#[test]
fn attention_takes_its_edges() {
    let (gpu, mut stream, target_sm) = device();
    let call = Call { layout: AttentionLayout::Bshd, batch: 2, heads: 4, kv_heads: 2, queries: 96, keys: 96, width: 64, value_width: 64 };
    let (b, h, sq, d, dv) = (call.batch, call.heads, call.queries, call.width, call.value_width);
    let f32s = |stream: &mut Stream, dims: &[usize], values: &[f32]| gpu.from_host(stream, BufferDType::F32, &sizes(dims), values).unwrap();
    let q_host = filled(b * sq * h * d, 1);
    let k_host = filled(b * call.keys * call.kv_heads * d, 2);
    let v_host = filled(b * call.keys * call.kv_heads * dv, 5);
    let weight: Vec<f32> = (0..d).map(|i| 0.75 + (i % 7) as f32 * 0.125).collect();
    let sees = |_: usize, query: usize, key: usize| key <= query;
    let (q, k, v) = (upload(&gpu, &mut stream, &call.dims(h, sq, d), &q_host), upload(&gpu, &mut stream, &call.dims(call.kv_heads, call.keys, d), &k_host), upload(&gpu, &mut stream, &call.dims(call.kv_heads, call.keys, dv), &v_host));
    let scale = scale_log2e();
    for (act, per_head, norm, rope, rope_first) in [
        (GateAct::Sigmoid, false, true, Rope { rotary_dim: 32, interleaved: false, trailing: true, rows: true }, false),
        (GateAct::Silu, true, true, Rope { rotary_dim: 64, interleaved: true, trailing: false, rows: true }, true),
        (GateAct::Softplus, false, false, Rope { rotary_dim: 48, interleaved: false, trailing: false, rows: false }, false),
        (GateAct::Softplus2, true, true, Rope { rotary_dim: 16, interleaved: true, trailing: true, rows: false }, false),
    ] {
        let what = format!("{act:?} gate{} over {rope:?}", if per_head { " a head" } else { "" });
        let half = rope.rotary_dim as usize / 2;
        let table_rows = if rope.rows { b } else { 1 };
        let angle = |row: usize, token: usize, p: usize| (token as f64 + 1.0) * (p as f64 + 1.0) * 0.013 + row as f64 * 0.21;
        let (cos, sin): (Vec<f32>, Vec<f32>) = iproduct(table_rows, sq, half).map(|(row, token, p)| (angle(row, token, p).cos() as f32, angle(row, token, p).sin() as f32)).unzip();
        let gate_width = if per_head { 1 } else { dv };
        let gate_host: Vec<f32> = (0..b * sq * h * gate_width).map(|i| ((i * 13 % 29) as f32 - 14.0) / 6.0).collect();
        let (eps, scale_out) = (1e-6f64, 0.75f64);
        // The queries the products take: normed and turned in the stated order, each rounded once.
        let mut q_prime = vec![0.0; q_host.len()];
        for (row, token, head) in iproduct(b, sq, h) {
            let at = |col: usize| call.at((row, head, h), (token, sq), (col, d));
            let x: Vec<f64> = (0..d).map(|col| f64::from(q_host[at(col)])).collect();
            let r = if norm { 1.0 / (x.iter().map(|x| x * x).sum::<f64>() / d as f64 + eps).sqrt() } else { 1.0 };
            let normed = |col: usize, value: f64| if norm { value * r * f64::from(weight[col]) } else { value };
            let mut y: Vec<f64> = x.clone();
            if !rope_first {
                y = y.iter().enumerate().map(|(col, value)| normed(col, *value)).collect();
            }
            let trow = if rope.rows { row } else { 0 };
            let mut turned = y.clone();
            for (p, (a, c)) in pairs(rope, d).into_iter().enumerate() {
                let (cs, sn) = (f64::from(cos[(trow * sq + token) * half + p]), f64::from(sin[(trow * sq + token) * half + p]));
                turned[a] = y[a] * cs - y[c] * sn;
                turned[c] = y[c] * cs + y[a] * sn;
            }
            if rope_first {
                turned = turned.iter().enumerate().map(|(col, value)| normed(col, *value)).collect();
            }
            for col in 0..d {
                q_prime[at(col)] = bf16(turned[col]);
            }
        }
        let reference = Reference {
            call,
            sees: &sees,
            initial: &|_, _, _| None,
            values: &wide(&v_host),
            value_heads_width: dv,
            bias: &|_, _, _, _| 0.0,
            fill: None,
            cap: None,
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (weights_ref, ungated, sums) = reference.forward(&q_prime, &wide(&k_host));
        let gate_of = |row: usize, token: usize, head: usize, col: usize| f64::from(gate_host[((row * sq + token) * h + head) * gate_width + if per_head { 0 } else { col }]);
        let mut gated = vec![0.0; ungated.len()];
        for (at, (row, head, token)) in iproduct(b, h, sq).enumerate() {
            for col in 0..dv {
                gated[at * dv + col] = ungated[at * dv + col] * scale_out * act_of(act, gate_of(row, token, head, col)).0;
            }
        }

        // The forward: `O`, its LSE, `O_u` and `Q'`.
        let surface = AttentionSurface {
            layout: AttentionLayout::Bshd,
            gate: Some(Gate { act, per_head, scale: (scale_out as f32).to_bits(), keeps_ungated: true, dtype: ReductionIoDType::Bf16 }),
            query_prologue: Some(QueryPrologue { norm_eps: norm.then_some((eps as f32).to_bits()), rope: Some(rope), rope_first, keeps: true }),
            ..AttentionSurface::default()
        };
        let spec = AttentionCodegenSpec { mask: AttentionMask::Causal, ..surface_spec(target_sm, AttentionDirection::Forward, call, (surface, false), false) };
        let forward = load(&gpu, &emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("{what}: {e}")));
        let gate = upload(&gpu, &mut stream, &sizes(&[b, sq, h, gate_width]), &gate_host);
        let mut args = vec![q.clone(), k.clone(), v.clone(), gate.clone()];
        if norm {
            args.push(f32s(&mut stream, &[d], &weight));
        }
        args.extend([f32s(&mut stream, &[table_rows, sq, half], &cos), f32s(&mut stream, &[table_rows, sq, half], &sin)]);
        let out_dims = sizes(&[b, sq, h, dv]);
        let [o, o_u] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &out_dims).unwrap());
        let [lse, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap());
        let q_kept = gpu.zeros(&mut stream, BufferDType::Bf16, &call.dims(h, sq, d)).unwrap();
        let refs: Vec<&Tensor> = args.iter().collect();
        stream.run(forward.launch(&refs, &[&o, &lse, &tail, &o_u, &q_kept], &[scale]).unwrap()).unwrap();
        assert_near(&format!("{what} output"), &values(&mut stream, &o), &laid(call, &gated, dv), 0.01);
        assert_near(&format!("{what} ungated output"), &values(&mut stream, &o_u), &laid(call, &ungated, dv), 0.01);
        assert_near(&format!("{what} LSE"), &values(&mut stream, &lse), &sums, 1e-3);
        assert_near(&format!("{what} queries"), &values(&mut stream, &q_kept), &q_prime, 0.01);

        // The backward over `Q'` and `K'`, of two passes: `dQ` turned back by the queries' rotations in its pass, `dK` by
        // the keys' (their tables the queries') in the walk of the queries, twice the same bits.
        let cotangent = filled(b * sq * h * dv, 9);
        let (along, [dq_turned, dk_turned, dv_ref], _) = reference.backward([&q_prime, &wide(&k_host)], (&weights_ref, &ungated), &wide(&cotangent));
        let turned_back = |grads: &[f64], heads: usize| {
            let mut out = grads.to_vec();
            for (row, token, head) in iproduct(b, sq, heads) {
                let trow = if rope.rows { row } else { 0 };
                for (p, (a, c)) in pairs(rope, d).into_iter().enumerate() {
                    let at = |col: usize| call.at((row, head, heads), (token, sq), (col, d));
                    let (cs, sn) = (f64::from(cos[(trow * sq + token) * half + p]), f64::from(sin[(trow * sq + token) * half + p]));
                    let (ga, gc) = (grads[at(a)], grads[at(c)]);
                    out[at(a)] = cs * ga + sn * gc;
                    out[at(c)] = cs * gc - sn * ga;
                }
            }
            out
        };
        let back_surface = AttentionSurface {
            layout: AttentionLayout::Bshd,
            rope_pullback: Some(RopePullback { rope, query: true, key: true }),
            deterministic: true,
            ..AttentionSurface::default()
        };
        let back_spec = AttentionCodegenSpec { mask: AttentionMask::Causal, ..surface_spec(target_sm, AttentionDirection::BackwardDkvDq, call, (back_surface, false), false) };
        // A window wider than any sequence sees what the causal mask does.
        let wide_spec = AttentionCodegenSpec { mask: AttentionMask::SlidingWindow { window_size: u32::MAX }, ..back_spec.clone() };
        let passes = |spec: &AttentionCodegenSpec| {
            let queries = AttentionCodegenSpec { direction: AttentionDirection::BackwardDq, ..spec.clone() };
            [&queries, spec].map(|spec| load(&gpu, &emit_attention_ptx(spec).unwrap_or_else(|e| panic!("{what} backward {:?}: {e}", spec.direction))))
        };
        let (back, wide) = (passes(&back_spec), passes(&wide_spec));
        let q_prime_t = upload(&gpu, &mut stream, &call.dims(h, sq, d), &q_prime.iter().map(|x| *x as f32).collect::<Vec<_>>());
        let d_out = upload(&gpu, &mut stream, &call.dims(h, sq, dv), &cotangent);
        let lse_t = f32s(&mut stream, &[b, h, sq], &sums.iter().map(|x| *x as f32).collect::<Vec<_>>());
        let tail_t = f32s(&mut stream, &[b, h, sq], &tail_of(&sums));
        let along_t = f32s(&mut stream, &[b, h, sq], &along.iter().map(|x| *x as f32).collect::<Vec<_>>());
        let mut runs = Vec::new();
        for [queries, keys] in [&back, &back, &wide] {
            // `dQ` written whole over garbage, which no zeros precede.
            let dq = gpu.from_host(&mut stream, BufferDType::F32, &call.dims(h, sq, d), &vec![f32::NAN; b * h * sq * d]).unwrap();
            let dk = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(call.kv_heads, call.keys, d)).unwrap();
            let dvt = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(call.kv_heads, call.keys, dv)).unwrap();
            let tables = [f32s(&mut stream, &[table_rows, sq, half], &cos), f32s(&mut stream, &[table_rows, sq, half], &sin)];
            let back_args = [&q_prime_t, &k, &v, &d_out, &lse_t, &tail_t, &along_t, &tables[0], &tables[1], &tables[0], &tables[1]];
            stream.run(queries.launch(&back_args, &[&dq], &[scale]).unwrap()).unwrap();
            stream.run(keys.launch(&back_args, &[&dk, &dvt], &[scale]).unwrap()).unwrap();
            runs.push((values(&mut stream, &dq), values(&mut stream, &dk), values(&mut stream, &dvt)));
        }
        let (dq_got, dk_got, dv_got) = &runs[0];
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same(&runs[1].0, dq_got), "{what}: a deterministic dQ differs between runs");
        let (dq_wide, dk_wide, dv_wide) = &runs[2];
        assert!(same(dq_wide, dq_got) && same(dk_wide, dk_got) && same(dv_wide, dv_got), "{what}: the widest window's gradients are not the causal's");
        assert_near(&format!("{what} dQ"), dq_got, &turned_back(&dq_turned, h), 0.02);
        assert_near(&format!("{what} dK"), dk_got, &turned_back(&dk_turned, call.kv_heads), 0.02);
        assert_near(&format!("{what} dV"), dv_got, &dv_ref, 0.02);

        // The gated delta call: `D` of the output gradient through the gate, that gradient, and the gate's.
        let delta_surface = AttentionSurface {
            layout: AttentionLayout::Bshd,
            gate: Some(Gate { act, per_head, scale: (scale_out as f32).to_bits(), keeps_ungated: false, dtype: ReductionIoDType::Bf16 }),
            dq_only: true,
            delta: true,
            ..AttentionSurface::default()
        };
        let delta_spec = AttentionCodegenSpec { mask: AttentionMask::Causal, ..surface_spec(target_sm, AttentionDirection::BackwardDkvDq, call, (delta_surface, false), false) };
        let delta = load(&gpu, &emit_attention_ptx(&delta_spec).unwrap_or_else(|e| panic!("{what} delta: {e}")));
        let terms = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
        let d_eff = gpu.zeros(&mut stream, BufferDType::Bf16, &call.dims(h, sq, dv)).unwrap();
        let d_gate = gpu.zeros(&mut stream, BufferDType::Bf16, &sizes(&[b, sq, h, gate_width])).unwrap();
        let o_u_t = f32s(&mut stream, &[b, sq, h, dv], &laid(call, &ungated, dv).iter().map(|x| *x as f32).collect::<Vec<_>>());
        stream.run(delta.launch(&[&q_prime_t, &k, &v, &gate, &d_out, &lse_t, &tail_t, &o_u_t, &terms], &[&terms, &d_eff, &d_gate], &[scale]).unwrap()).unwrap();
        let (mut want_eff, mut want_gate, mut want_d) = (vec![0.0; b * sq * h * dv], vec![0.0; b * sq * h * gate_width], vec![0.0; b * h * sq]);
        for (row, token, head) in iproduct(b, sq, h) {
            let at_ou = ((row * h + head) * sq + token) * dv;
            for col in 0..dv {
                let at = call.at((row, head, h), (token, sq), (col, dv));
                let (a, slope) = act_of(act, gate_of(row, token, head, col));
                let g = f64::from(cotangent[at]) * scale_out;
                want_eff[at] = bf16(g * a);
                want_gate[((row * sq + token) * h + head) * gate_width + if per_head { 0 } else { col }] += g * ungated[at_ou + col] * slope;
                want_d[(row * h + head) * sq + token] += want_eff[at] * bf16(ungated[at_ou + col]);
            }
        }
        assert_near(&format!("{what} delta D"), &values(&mut stream, &terms), &want_d, 0.02);
        assert_near(&format!("{what} delta dO through the gate"), &values(&mut stream, &d_eff), &want_eff, 0.01);
        assert_near(&format!("{what} delta gate's gradient"), &values(&mut stream, &d_gate), &want_gate, 0.02);

        // The same call of an output gradient in fp32 (`split_grads`): that gradient through the gate in fp32, unrounded,
        // and `D = <dO_eff, O_u>` accumulated directly in fp32 against the fp32 ungated output.
        let split_spec = AttentionCodegenSpec { surface: AttentionSurface { split_grads: true, ..delta_spec.surface }, ..delta_spec.clone() };
        let split = load(&gpu, &emit_attention_ptx(&split_spec).unwrap_or_else(|e| panic!("{what} fp32 delta: {e}")));
        let d_out32 = f32s(&mut stream, &[b, sq, h, dv], &cotangent);
        let terms32 = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
        let d_eff32 = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(h, sq, dv)).unwrap();
        let d_gate32 = gpu.zeros(&mut stream, BufferDType::Bf16, &sizes(&[b, sq, h, gate_width])).unwrap();
        let split_args = [&q_prime_t, &k, &v, &gate, &d_out32, &lse_t, &tail_t, &o_u_t, &terms32];
        stream.run(split.launch(&split_args, &[&terms32, &d_eff32, &d_gate32], &[scale]).unwrap()).unwrap();
        let (mut want_eff32, mut want_d32) = (vec![0.0; b * sq * h * dv], vec![0.0; b * h * sq]);
        for (row, token, head) in iproduct(b, sq, h) {
            let at_ou = ((row * h + head) * sq + token) * dv;
            for col in 0..dv {
                let at = call.at((row, head, h), (token, sq), (col, dv));
                // The gate as its BF16 operand holds it: `upload` cuts each value's low 16 bits.
                let held = f64::from(f32::from_bits((gate_of(row, token, head, col) as f32).to_bits() & 0xFFFF_0000));
                want_eff32[at] = f64::from(cotangent[at]) * scale_out * act_of(act, held).0;
                want_d32[(row * h + head) * sq + token] += want_eff32[at] * ungated[at_ou + col];
            }
        }
        assert_near(&format!("{what} fp32 delta dO through the gate"), &values(&mut stream, &d_eff32), &want_eff32, 1e-3);
        assert_near(&format!("{what} fp32 delta D"), &values(&mut stream, &terms32), &want_d32, 1e-3);
        assert_near(&format!("{what} fp32 delta gate's gradient"), &values(&mut stream, &d_gate32), &want_gate, 0.02);
    }
}

/// Nonpositive runtime scales (`scale = 0.0` uniform mean and negative scale) on causal-masked BF16 forward must
/// never produce NaN from `(-inf) * 0` or invert the row max (`fused_softmax_scale`).
#[test]
fn attention_forward_handles_zero_and_negative_scales_under_causal_mask() {
    let (gpu, mut stream, target) = device();
    let dtype = MmaDType::Bf16;
    let (h, seq, d) = (2usize, 128usize, 64usize);
    let q_host = filled(h * seq * d, 11);
    let k_host = filled(h * seq * d, 17);
    let v_host = filled(h * seq * d, 23);
    let dims = sizes(&[h, seq, d]);
    let [q, k, v] = [&q_host, &k_host, &v_host].map(|src| upload_as(&gpu, &mut stream, &dims, src, dtype));
    let forward = load(&gpu, &attention(target, (AttentionDirection::Forward, dtype, false), AttentionMask::Causal, [64, 64, 1, 2]));
    for scale_nat in [0.0f64, -0.125f64] {
        let out = gpu.zeros(&mut stream, BufferDType::F32, &dims).unwrap();
        let [lse, tail] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, seq])).unwrap());
        let scale_log2e = (scale_nat * std::f64::consts::LOG2_E) as f32;
        stream.run(forward.launch(&[&q, &k, &v], &[&out, &lse, &tail], &[Scalar::F32(scale_log2e)]).unwrap()).unwrap();
        let got = values(&mut stream, &out);
        let got_lse = values(&mut stream, &lse);
        assert!(got.iter().all(|x| x.is_finite()), "scale={scale_nat}: non-finite output");
        assert!(got_lse.iter().all(|x| x.is_finite()), "scale={scale_nat}: non-finite lse");
        let mut want = vec![0.0f64; h * seq * d];
        let mut want_lse = vec![0.0f64; h * seq];
        for head in 0..h {
            for qi in 0..seq {
                let mut logits = vec![f64::NEG_INFINITY; qi + 1];
                let mut m = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    let mut s = 0.0f64;
                    for c in 0..d {
                        s += f64::from(bf16(f64::from(q_host[(head * seq + qi) * d + c])) as f32)
                            * f64::from(bf16(f64::from(k_host[(head * seq + ki) * d + c])) as f32);
                    }
                    logits[ki] = s * scale_nat;
                    m = m.max(logits[ki]);
                }
                let mut denom = 0.0f64;
                let mut weights = vec![0.0f64; qi + 1];
                for ki in 0..=qi {
                    let w = (logits[ki] - m).exp();
                    weights[ki] = w;
                    denom += w;
                }
                want_lse[head * seq + qi] = (m + denom.ln()) * std::f64::consts::LOG2_E;
                for c in 0..d {
                    let mut acc = 0.0f64;
                    for ki in 0..=qi {
                        acc += (weights[ki] / denom) * f64::from(bf16(f64::from(v_host[(head * seq + ki) * d + c])) as f32);
                    }
                    want[(head * seq + qi) * d + c] = acc;
                }
            }
        }
        assert_near(&format!("forward scale={scale_nat} out"), &got, &want, 0.02);
        assert_near(&format!("forward scale={scale_nat} lse"), &got_lse, &want_lse, 1e-3);
    }
}

/// Wide-head (`D=Dv=256`, `64x64`, `split_grads=true`, `spans.bits=true`, `128` queries with only tile 0 active)
/// exercises Hopper's `two_walk_wide && skip_bits` per-pass sentinel boundary so Pass 0 (`dV`) stops at its own
/// sentinel rather than consuming Pass 1 (`dK`/`dQ`).
#[test]
fn attention_bwd_wide_split_grads_with_skipped_bit_tiles_keeps_passes_apart() {
    let (gpu, mut stream, target) = device();
    let (b, h) = (1usize, 1usize);
    // Cover both wide `two_walk_wide` (`D=256, st=1`) and narrow Hopper-overlapped `overlapped_next`
    // (`D=64, st=3`, 5 active tiles with skipped gaps wrapping the 3-stage ring).
    for (tag, sq, skv, d, stages, active_tiles) in [
        ("wide", 128usize, 64usize, 256usize, 1u32, &[0usize][..]),
        ("overlapped", 448, 64, 64, 3, &[0, 2, 3, 5, 6][..]),
    ] {
        let q_host = filled(h * sq * d, 31);
        let k_host = filled(h * skv * d, 37);
        let v_host = filled(h * skv * d, 41);
        let do_host = filled(h * sq * d, 43);
        let start_host = vec![0i32; b * sq];
        let end_host = vec![skv as i32; b * sq];
        let words = skv.div_ceil(32);
        let mut bits_host = vec![0i32; b * words * sq];
        let mut active_q = vec![false; sq];
        for &tile in active_tiles {
            for qi in tile * 64..((tile + 1) * 64).min(sq) {
                active_q[qi] = true;
                for w in 0..words {
                    bits_host[w * sq + qi] = -1i32;
                }
            }
        }
        let scale_nat = (d as f64).powf(-0.5);
        let scale_log2e = (scale_nat * std::f64::consts::LOG2_E) as f32;

        // Exact reference in f64 over visible pairs.
        let mut lse_host = vec![f32::NEG_INFINITY; b * h * sq];
        let mut drow_host = vec![0.0f32; b * h * sq];
        let mut want_dq = vec![0.0f64; sq * d];
        let mut want_dk = vec![0.0f64; skv * d];
        let mut want_dv = vec![0.0f64; skv * d];
        for qi in 0..sq {
            if !active_q[qi] {
                continue;
            }
            let mut logits = vec![0.0f64; skv];
            let mut m = f64::NEG_INFINITY;
            for ki in 0..skv {
                let mut s = 0.0f64;
                for c in 0..d {
                    s += bf16(f64::from(q_host[qi * d + c])) * bf16(f64::from(k_host[ki * d + c]));
                }
                logits[ki] = s * scale_nat;
                m = m.max(logits[ki]);
            }
            let mut denom = 0.0f64;
            let mut probs = vec![0.0f64; skv];
            for ki in 0..skv {
                probs[ki] = (logits[ki] - m).exp();
                denom += probs[ki];
            }
            lse_host[qi] = ((m + denom.ln()) * std::f64::consts::LOG2_E) as f32;
            let mut out_q = vec![0.0f64; d];
            for ki in 0..skv {
                probs[ki] /= denom;
                for c in 0..d {
                    out_q[c] += probs[ki] * bf16(f64::from(v_host[ki * d + c]));
                }
            }
            let mut drow = 0.0f64;
            for c in 0..d {
                drow += f64::from(do_host[qi * d + c]) * out_q[c];
            }
            drow_host[qi] = drow as f32;
            for ki in 0..skv {
                let mut dp = 0.0f64;
                for c in 0..d {
                    dp += f64::from(do_host[qi * d + c]) * bf16(f64::from(v_host[ki * d + c]));
                }
                let ds = probs[ki] * (dp - drow) * scale_nat;
                for c in 0..d {
                    want_dv[ki * d + c] += probs[ki] * f64::from(do_host[qi * d + c]);
                    want_dk[ki * d + c] += ds * bf16(f64::from(q_host[qi * d + c]));
                    want_dq[qi * d + c] += ds * bf16(f64::from(k_host[ki * d + c]));
                }
            }
        }

        let surface = AttentionSurface {
            layout: AttentionLayout::Bshd,
            heads: h as u32,
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            split_grads: true,
            ..AttentionSurface::default()
        };
        let tile = if d > 128
            && matches!(family(target, MmaDType::Bf16), NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma)
        {
            32
        } else {
            64
        };
        let spec = AttentionCodegenSpec {
            symbol: format!("{tag}_split_skip_bits_bwd"), target_sm: target,
            direction: AttentionDirection::BackwardDkvDq, dtype: MmaDType::Bf16,
            block_q: tile, block_kv: tile, head_dim: d as u32, value_dim: d as u32, stages,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
            mask: AttentionMask::Full, softcap: false, gqa_ratio: 1,
            swizzle: derive_gemm_swizzle(family(target, MmaDType::Bf16), MmaDType::Bf16, d as u32),
            surface, kv_splits: 1, packed_heads: 1,
        };
        let bwd = load(&gpu, &emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("emit {tag} skip_bits: {e}")));
        let q = upload_as(&gpu, &mut stream, &sizes(&[b, sq, h, d]), &q_host, MmaDType::Bf16);
        let k = upload_as(&gpu, &mut stream, &sizes(&[b, skv, h, d]), &k_host, MmaDType::Bf16);
        let v = upload_as(&gpu, &mut stream, &sizes(&[b, skv, h, d]), &v_host, MmaDType::Bf16);
        let d_out = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, sq, h, d]), &do_host).unwrap();
        let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, h, sq]), &lse_host).unwrap();
        let tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, h, sq])).unwrap();
        let drow = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, h, sq]), &drow_host).unwrap();
        let dq = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, sq, h, d])).unwrap();
        let dk = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, skv, h, d])).unwrap();
        let dv = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, skv, h, d])).unwrap();
        let st = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &start_host).unwrap();
        let en = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &end_host).unwrap();
        let bt = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, words, sq]), &bits_host).unwrap();
        stream
            .run(bwd.launch(&[&q, &k, &v, &d_out, &lse, &tail, &drow, &dq, &st, &en, &bt], &[&dq, &dk, &dv], &[Scalar::F32(scale_log2e)]).unwrap())
            .unwrap();
        assert_near(&format!("{tag} split_grads skip_bits dV"), &values(&mut stream, &dv), &want_dv, 0.02);
        assert_near(&format!("{tag} split_grads skip_bits dK"), &values(&mut stream, &dk), &want_dk, 0.02);
        assert_near(&format!("{tag} split_grads skip_bits dQ"), &values(&mut stream, &dq), &want_dq, 0.02);
    }
}

/// Vector `DecodeDirect` with head-major pages (`page_size=16`), 1-run `spans`, `softcap=0.5`, and head `sinks`
/// (`B=2, Sq=1, Hq=4, Hkv=2, D ∈ {64, 256}`) keeps `P @ V` in FP32 and matches 64-bit truth closely across both
/// windowed (`spans=true`) and non-windowed (`kv_lens`-only) calls.
#[test]
fn decoding_with_head_major_pages_spans_softcap_and_sinks_matches_fp64() {
    let (gpu, mut stream, target_sm) = device();
    let decode_req = |dtype: MmaDType,
                      [batch, seq_q, seq_kv, num_q_heads, num_kv_heads, head_dim, page_size]: [usize; 7],
                      softcap: bool,
                      has_sinks: bool| AttentionPlanRequest {
        kind: AttentionScheduleKind::DecodeDirect,
        dtype,
        batch: batch as u32,
        seq_q: seq_q as u32,
        seq_kv: seq_kv as u32,
        num_q_heads: num_q_heads as u32,
        num_kv_heads: num_kv_heads as u32,
        head_dim: head_dim as u32,
        value_dim: head_dim as u32,
        page_size: page_size as u32,
        mask: AttentionMask::Full,
        softcap,
        has_sinks,
        has_doc_ids: false,
        accurate: false,
        uses_pdl: false,
        requested_block_q: 0,
        requested_block_kv: 0,
        requested_stages: 0,
        requested_splits: 1,
        keeps_probabilities: false,
        staged_key_bytes: 0,
        values_in_key: false,
        makes: GRADIENTS_MADE,
        split_grads: false,
    };
    let make_fwd = |symbol: &str,
                    [block_q, block_kv, d, stages, gqa_ratio, packed_heads]: [u32; 6],
                    mask: AttentionMask,
                    swizzle: SwizzleMode,
                    surface: AttentionSurface| AttentionCodegenSpec {
        symbol: symbol.into(),
        target_sm,
        direction: AttentionDirection::Forward,
        dtype: MmaDType::Bf16,
        block_q,
        block_kv,
        head_dim: d,
        value_dim: d,
        stages,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_cta_group_2: false,
        uses_pdl: false,
        mask,
        softcap: false,
        gqa_ratio,
        swizzle,
        surface,
        kv_splits: 1,
        packed_heads,
    };
    let (b, sq, hkv, pg, pool, max_pg) = (2usize, 1usize, 2usize, 16usize, 4usize, 2usize);
    let page_table_host: [i32; 4] = [2, 0, 0, 3];
    let kv_lens_host: [i32; 2] = [21, 32];
    let span_start_host: [i32; 2] = [5, 17];
    // Row 0 ends before kv_len (18 < 21); row 1 ends past kv_len (40 > 32), exercising both sides of min(kv_len, end).
    let span_end_host: [i32; 2] = [18, 40];
    for (io_dtype, mma_dtype, buf_dtype, hq, d, has_spans, cap_opt, has_sinks, out_tol, lse_tol) in [
        (ReductionIoDType::Bf16, MmaDType::Bf16, BufferDType::Bf16, 4usize, 256usize, true, Some(0.5f32), true, 0.006, 1e-3),
        (ReductionIoDType::Bf16, MmaDType::Bf16, BufferDType::Bf16, 4usize, 256usize, false, Some(0.5f32), false, 0.006, 1e-3),
        (ReductionIoDType::Bf16, MmaDType::Bf16, BufferDType::Bf16, 4usize, 64usize, true, None, true, 0.006, 1e-3),
        (ReductionIoDType::Bf16, MmaDType::Bf16, BufferDType::Bf16, 4usize, 64usize, false, None, false, 0.006, 1e-3),
        // GQA=8 D=128 BF16 (`g_blk * vec_elems == 64`): exercises vectorized SMEM Q (`!q_in_regs`) + same-page carry (`subwarps=8, page_size=16`).
        (ReductionIoDType::Bf16, MmaDType::Bf16, BufferDType::Bf16, 16usize, 128usize, true, Some(0.5f32), true, 0.006, 1e-3),
        // FP32 softcap (both small-|z| polynomial cap=30.0 and large-|z| exp branch cap=0.5) must hold FP32 accuracy.
        (ReductionIoDType::F32, MmaDType::Tf32, BufferDType::F32, 4usize, 128usize, false, Some(30.0f32), false, 1e-6, 1e-5),
        (ReductionIoDType::F32, MmaDType::Tf32, BufferDType::F32, 4usize, 128usize, true, Some(0.5f32), true, 1e-6, 1e-5),
    ] {
        let sinks_host: Vec<f32> = (0..hq).map(|i| [-0.75, 0.25, -0.125, 0.5][i % 4] + 0.05 * (i / 4) as f32).collect();
        let q_host = filled(b * sq * hq * d, 19);
        let k_host = filled(hkv * pool * pg * d, 29);
        let v_host = filled(hkv * pool * pg * d, 43);
        let scale_nat = (d as f64).powf(-0.5);
        let scale_log2e = (scale_nat * std::f64::consts::LOG2_E) as f32;
        let spec = FlashDecodeSpec {
            target_sm,
            io_dtype,
            req: decode_req(mma_dtype, [b, sq, max_pg * pg, hq, hkv, d, pg], cap_opt.is_some(), has_sinks),
            kv_head_major_pages: true,
            has_spans,
        };
        let kernel = load(&gpu, &emit_flash_decode_direct_ptx(spec).unwrap());
        let q = upload_as(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &q_host, mma_dtype);
        let k = upload_as(&gpu, &mut stream, &sizes(&[hkv, pool, pg, d]), &k_host, mma_dtype);
        let v = upload_as(&gpu, &mut stream, &sizes(&[hkv, pool, pg, d]), &v_host, mma_dtype);
        let sstart = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &span_start_host).unwrap();
        let send = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &span_end_host).unwrap();
        let lens = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &kv_lens_host).unwrap();
        let pt = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, max_pg]), &page_table_host).unwrap();
        let sinks = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[hq]), &sinks_host).unwrap();
        let mut args: Vec<&Tensor> = vec![&q, &k, &v];
        if has_spans {
            args.extend([&sstart, &send]);
        }
        args.extend([&lens, &pt]);
        if has_sinks {
            args.push(&sinks);
        }
        let out = gpu.zeros(&mut stream, buf_dtype, &sizes(&[b, sq, hq, d])).unwrap();
        let lse = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, hq, sq])).unwrap();
        let scalars = [Scalar::F32(scale_log2e), Scalar::F32(cap_opt.unwrap_or(0.0))];
        stream.run(kernel.launch(&args, &[&out, &lse], &scalars).unwrap()).unwrap();

        let quant = |x: f32| if io_dtype == ReductionIoDType::F32 { f64::from(x) } else { bf16(f64::from(x)) };
        let mut want_out = vec![0.0f64; b * sq * hq * d];
        let mut want_lse = vec![0.0f64; b * hq * sq];
        let gqa = hq / hkv;
        for row in 0..b {
            let klo = if has_spans { span_start_host[row].max(0) as usize } else { 0 };
            let khi = if has_spans {
                (kv_lens_host[row].min(span_end_host[row])).max(0) as usize
            } else {
                kv_lens_host[row].max(0) as usize
            };
            for head in 0..hq {
                let kh = head / gqa;
                let mut logits = Vec::with_capacity(khi.saturating_sub(klo));
                let mut m = if has_sinks { f64::from(sinks_host[head]) } else { f64::NEG_INFINITY };
                for ki in klo..khi {
                    let phys = page_table_host[row * max_pg + ki / pg] as usize;
                    let poff = ki % pg;
                    let mut dot = 0.0f64;
                    for c in 0..d {
                        let qv = quant(q_host[(row * hq + head) * d + c]);
                        let kv = quant(k_host[((kh * pool + phys) * pg + poff) * d + c]);
                        dot += qv * kv;
                    }
                    let logit = match cap_opt {
                        Some(cap) => f64::from(cap) * (dot * scale_nat / f64::from(cap)).tanh(),
                        None => dot * scale_nat,
                    };
                    m = m.max(logit);
                    logits.push((phys, poff, logit));
                }
                let mut denom = if has_sinks { (f64::from(sinks_host[head]) - m).exp() } else { 0.0 };
                let mut acc = vec![0.0f64; d];
                for &(phys, poff, logit) in &logits {
                    let w = (logit - m).exp();
                    denom += w;
                    for c in 0..d {
                        let vv = quant(v_host[((kh * pool + phys) * pg + poff) * d + c]);
                        acc[c] += w * vv;
                    }
                }
                want_lse[row * hq + head] = (m + denom.ln()) * std::f64::consts::LOG2_E;
                for c in 0..d {
                    want_out[(row * hq + head) * d + c] = acc[c] / denom;
                }
            }
        }
        let what = format!("decode paged {io_dtype:?} d={d} spans={has_spans} cap={cap_opt:?} sinks={has_sinks}");
        assert_near(&format!("{what} out"), &values(&mut stream, &out), &want_out, out_tol);
        assert_near(&format!("{what} lse"), &values(&mut stream, &lse), &want_lse, lse_tol);
    }

    // Mixed paged forward (`RXF4`) exercising zero-TMA empty-CTA fast exit (`kv_lens=0` AND empty spans),
    // warp-active softmax skip (`1` active token in `32`-token lane with non-zero padded `Q`), and full active lane,
    // with NaN-prefilled `O`/`LSE` so any missed store surfaces immediately on all 3 GPUs.
    {
        use rime_ptx::codegen::attention::{KeyCache, Pages};
        let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
        let (b, sq, hq, hkv, d, pg, max_pg, pool) = (4usize, 32usize, 8usize, 2usize, 128usize, 64usize, 4usize, 16usize);
        let q_h: Vec<f32> = (0..b * sq * hq * d).map(|i| (((i * 31 + 7) % 19) as f32 - 9.0) * 0.05).collect();
        let k_h: Vec<f32> = (0..hkv * pool * pg * d).map(|i| (((i * 23 + 3) % 17) as f32 - 8.0) * 0.05).collect();
        let v_h: Vec<f32> = (0..hkv * pool * pg * d).map(|i| (((i * 19 + 5) % 15) as f32 - 7.0) * 0.05).collect();
        // Slot 0: kv_lens=0 (Jump 1); Slot 1: kv_lens=96, all spans empty (Jump 2);
        // Slot 2: kv_lens=96, only t=0 active (warps 1..7 skipped); Slot 3: kv_lens=96, all 32 tokens active.
        let lens_h = vec![0i32, 96, 96, 96];
        let sstart_h = vec![0i32; b * sq];
        let mut send_h = vec![0i32; b * sq];
        send_h[2 * sq] = 96;
        for t in 0..sq {
            send_h[3 * sq + t] = 64 + t as i32 + 1;
        }
        let pt_h: Vec<i32> = (0..b * max_pg).map(|i| (i % pool) as i32).collect();
        let req = decode_req(MmaDType::Bf16, [b, sq, max_pg * pg, hq, hkv, d, pg], false, false);
        let plan = derive_attention_plan(req, facts).unwrap();
        let spec = make_fwd(
            "rime_test_wave4_mixed_empty_warp_skip",
            [plan.block_q, plan.block_kv, d as u32, plan.stages, (hq / hkv) as u32, plan.gqa_group_tile],
            AttentionMask::Full,
            plan.swizzle,
            AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: hq as u32,
                spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                cache: Some(KeyCache {
                    pages: Some(Pages { size: pg as u32, head_major: true }),
                    sources: false,
                    partials: false,
                    codes: None,
                }),
                ..AttentionSurface::default()
            },
        );
        let emitted = emit_attention_ptx(&spec).unwrap();
        let kernel = load(&gpu, &emitted);
        let q = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &q_h);
        let k = upload(&gpu, &mut stream, &sizes(&[hkv, pool, pg, d]), &k_h);
        let v = upload(&gpu, &mut stream, &sizes(&[hkv, pool, pg, d]), &v_h);
        let sstart = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &sstart_h).unwrap();
        let send = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &send_h).unwrap();
        let lens = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &lens_h).unwrap();
        let pt = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, max_pg]), &pt_h).unwrap();
        let nan_out = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &vec![f32::NAN; b * sq * hq * d]);
        let nan_lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, hq, sq]), &vec![f32::NAN; b * hq * sq]).unwrap();
        let scale_nat = scale_of(d);
        let scale = Scalar::F32((scale_nat * std::f64::consts::LOG2_E) as f32);
        stream.run(kernel.launch(&[&q, &k, &v, &sstart, &send, &lens, &pt], &[&nan_out, &nan_lse], &[scale]).unwrap()).unwrap();

        let got_o = values(&mut stream, &nan_out);
        let got_lse = values(&mut stream, &nan_lse);
        let gqa = hq / hkv;
        let mut want_o = vec![0.0f64; b * sq * hq * d];
        for bi in 0..b {
            for t in 0..sq {
                let khi = (lens_h[bi].min(send_h[bi * sq + t])).max(0) as usize;
                for h in 0..hq {
                    let lse_idx = (bi * hq + h) * sq + t;
                    if khi == 0 {
                        assert!(
                            got_lse[lse_idx].is_infinite() && got_lse[lse_idx].is_sign_negative(),
                            "empty slot b={bi} t={t} h={h} lse must be -inf, got {}",
                            got_lse[lse_idx]
                        );
                        continue;
                    }
                    let kh = h / gqa;
                    let mut logits = Vec::with_capacity(khi);
                    let mut m = f64::NEG_INFINITY;
                    for ki in 0..khi {
                        let phys = pt_h[bi * max_pg + ki / pg] as usize;
                        let poff = ki % pg;
                        let mut dot = 0.0f64;
                        for c in 0..d {
                            dot += bf16(f64::from(q_h[((bi * sq + t) * hq + h) * d + c]))
                                * bf16(f64::from(k_h[((kh * pool + phys) * pg + poff) * d + c]));
                        }
                        let s = dot * scale_nat;
                        m = m.max(s);
                        logits.push((phys, poff, s));
                    }
                    let mut denom = 0.0f64;
                    let mut acc = vec![0.0f64; d];
                    for &(phys, poff, s) in &logits {
                        let w = (s - m).exp();
                        denom += w;
                        for c in 0..d {
                            acc[c] += w * bf16(f64::from(v_h[((kh * pool + phys) * pg + poff) * d + c]));
                        }
                    }
                    let want_l = (m + denom.ln()) * std::f64::consts::LOG2_E;
                    assert!((f64::from(got_lse[lse_idx]) - want_l).abs() <= 5e-2, "b={bi} t={t} h={h} lse got={} want={want_l}", got_lse[lse_idx]);
                    for c in 0..d {
                        want_o[((bi * sq + t) * hq + h) * d + c] = acc[c] / denom;
                    }
                }
            }
        }
        assert_near("wave4 mixed empty+warp_skip out", &got_o, &want_o, 2e-2);
    }

    // Prefill `narrow_output = true` (direct BF16 output from forward registers without FP32 cast).
    {
        let (b, s, hq, hkv, d) = (1usize, 64usize, 4usize, 2usize, 64usize);
        let q_h: Vec<f32> = (0..b * s * hq * d).map(|i| (((i * 17 + 5) % 13) as f32 - 6.0) * 0.08).collect();
        let k_h: Vec<f32> = (0..b * s * hkv * d).map(|i| (((i * 29 + 3) % 11) as f32 - 5.0) * 0.08).collect();
        let v_h: Vec<f32> = (0..b * s * hkv * d).map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.08).collect();
        let spec = make_fwd(
            "rime_test_narrow_prefill_fwd",
            [64, 64, d as u32, 2, (hq / hkv) as u32, 1],
            AttentionMask::Causal,
            if target_sm == TargetSm::Sm80 { SwizzleMode::None } else { SwizzleMode::B128 },
            AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: hq as u32,
                narrow_output: true,
                ..AttentionSurface::default()
            },
        );
        let emitted = emit_attention_ptx(&spec).unwrap();
        let kernel = load(&gpu, &emitted);
        let q = upload(&gpu, &mut stream, &sizes(&[b, s, hq, d]), &q_h);
        let k = upload(&gpu, &mut stream, &sizes(&[b, s, hkv, d]), &k_h);
        let v = upload(&gpu, &mut stream, &sizes(&[b, s, hkv, d]), &v_h);
        let out = gpu.zeros(&mut stream, BufferDType::Bf16, &sizes(&[b, s, hq, d])).unwrap();
        let lse = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, hq, s])).unwrap();
        let tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, hq, s])).unwrap();
        let scale_nat = scale_of(d);
        let scale = Scalar::F32((scale_nat * std::f64::consts::LOG2_E) as f32);
        stream.run(kernel.launch(&[&q, &k, &v], &[&out, &lse, &tail], &[scale]).unwrap()).unwrap();
        let mut want_o = vec![0.0f64; b * s * hq * d];
        for t in 0..s {
            for h in 0..hq {
                let kh = h / (hq / hkv);
                let mut logits = Vec::with_capacity(t + 1);
                let mut m = f64::NEG_INFINITY;
                for ki in 0..=t {
                    let mut dot = 0.0f64;
                    for c in 0..d {
                        dot += bf16(f64::from(q_h[(t * hq + h) * d + c])) * bf16(f64::from(k_h[(ki * hkv + kh) * d + c]));
                    }
                    let sc = dot * scale_nat;
                    m = m.max(sc);
                    logits.push((ki, sc));
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; d];
                for &(ki, sc) in &logits {
                    let w = (sc - m).exp();
                    denom += w;
                    for c in 0..d {
                        acc[c] += w * bf16(f64::from(v_h[(ki * hkv + kh) * d + c]));
                    }
                }
                for c in 0..d {
                    want_o[(t * hq + h) * d + c] = bf16(acc[c] / denom);
                }
            }
        }
        assert_near("narrow_output BF16 prefill out", &values(&mut stream, &out), &want_o, 2e-2);

        // Output-form delta consuming BF16 `out` directly (both fast vector and accurate tensor-core paths).
        let do_h: Vec<f32> = (0..b * s * hq * d).map(|i| (((i * 23 + 11) % 15) as f32 - 7.0) * 0.06).collect();
        let d_init_h: Vec<f32> = (0..b * hq * s).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let d_out = upload(&gpu, &mut stream, &sizes(&[b, s, hq, d]), &do_h);
        let mut want_d = vec![0.0f64; b * hq * s];
        let got_o = values(&mut stream, &out);
        for t in 0..s {
            for h in 0..hq {
                let mut sum = f64::from(d_init_h[h * s + t]);
                for c in 0..d {
                    sum += bf16(f64::from(do_h[(t * hq + h) * d + c])) * f64::from(got_o[(t * hq + h) * d + c]);
                }
                want_d[h * s + t] = sum;
            }
        }
        for accurate in [false, true] {
            let delta_spec = AttentionCodegenSpec {
                symbol: format!("rime_test_narrow_delta_{accurate}"),
                direction: AttentionDirection::BackwardDkvDq,
                stages: 1,
                surface: AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: hq as u32,
                    delta: true,
                    dq_only: true,
                    accurate,
                    narrow_output: true,
                    ..AttentionSurface::default()
                },
                ..spec.clone()
            };
            let delta_emitted = emit_attention_ptx(&delta_spec).unwrap();
            let delta_kernel = load(&gpu, &delta_emitted);
            let d_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, hq, s]), &d_init_h).unwrap();
            stream
                .run(delta_kernel.launch(&[&q, &k, &v, &d_out, &lse, &tail, &out, &d_buf], &[&d_buf], &[scale]).unwrap())
                .unwrap();
            assert_near(
                &format!("narrow_output BF16 delta accurate={accurate}"),
                &values(&mut stream, &d_buf),
                &want_d,
                1e-2,
            );
        }
    }

    // Paged / persistent decode across Hopper (`sm_90a`, 32-page partitioned + rolled tail) and Blackwell
    // (`sm_100a`/`sm_103a`, `persistent_batch_ctas = 2`, `B = 7` -> 3..4 items/CTA across `pg = 64`,
    // `pg = 128` carry, `pg = 16` batch, `pg = 8` 16-page & 32-page partitioned + rolled tail, and sourced).
    if matches!(target_sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a) {
        use rime_ptx::codegen::attention::{KeyCache, Pages};
        let is_bw = matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a);
        let (b, sq, hq, hkv, d) = (7usize, 1usize, 8usize, 2usize, 128usize);
        let q_h: Vec<f32> = (0..b * sq * hq * d).map(|i| (((i * 19 + 7) % 17) as f32 - 8.0) * 0.06).collect();
        let q = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &q_h);
        let scale_nat = scale_of(d);
        let scale = Scalar::F32((scale_nat * std::f64::consts::LOG2_E) as f32);
        let nan_o: Vec<f32> = vec![f32::NAN; b * sq * hq * d];
        let nan_lse: Vec<f32> = vec![f32::NAN; b * hq * sq];
        let check_decode_ref = |tag: &str,
                                q_ref: &[f32],
                                dim: usize,
                                sc_nat: f64,
                                lens_h: &[i32],
                                got_o: &[f32],
                                got_lse: &[f32],
                                k_at: &dyn Fn(usize, usize, usize, usize) -> f32,
                                v_at: &dyn Fn(usize, usize, usize, usize) -> f32| {
            let mut want_o = vec![0.0f64; b * sq * hq * dim];
            for (bi, &klen) in lens_h.iter().enumerate() {
                for h in 0..hq {
                    let kh = h / (hq / hkv);
                    if klen == 0 {
                        assert!(
                            got_lse[bi * hq + h].is_infinite() && got_lse[bi * hq + h].is_sign_negative(),
                            "{tag} empty item {bi} h={h} must have -inf LSE"
                        );
                        continue;
                    }
                    let mut m = f64::NEG_INFINITY;
                    let mut logits = Vec::with_capacity(klen as usize);
                    for ki in 0..klen as usize {
                        let mut dot = 0.0f64;
                        for c in 0..dim {
                            dot += bf16(f64::from(q_ref[(bi * hq + h) * dim + c])) * bf16(f64::from(k_at(bi, kh, ki, c)));
                        }
                        let sc = dot * sc_nat;
                        m = m.max(sc);
                        logits.push((ki, sc));
                    }
                    let mut denom = 0.0f64;
                    let mut acc = vec![0.0f64; dim];
                    for &(ki, sc) in &logits {
                        let w = (sc - m).exp();
                        denom += w;
                        for (c, slot) in acc.iter_mut().enumerate() {
                            *slot += w * bf16(f64::from(v_at(bi, kh, ki, c)));
                        }
                    }
                    let want_l = (m + denom.ln()) * std::f64::consts::LOG2_E;
                    assert!((f64::from(got_lse[bi * hq + h]) - want_l).abs() < 2e-2, "{tag} bi={bi} h={h} lse mismatch");
                    for (c, &v) in acc.iter().enumerate() {
                        want_o[(bi * hq + h) * dim + c] = v / denom;
                    }
                }
            }
            assert_near(&format!("paged decode {tag} out"), got_o, &want_o, 2e-2);
        };
        if is_bw {
        for &(tag, bkv, pg, max_pg, pool, persistent_ctas, lens_h) in &[
            ("pg64", 64u32, 64usize, 5usize, 16usize, 2u32, [0i32, 37, 0, 195, 64, 260, 13]),
            ("pg128_carry", 64, 128, 3, 12, 2, [0, 195, 64, 260, 0, 128, 300]),
            ("pg16_batch", 64, 16, 17, 24, 2, [0, 37, 0, 195, 64, 260, 13]),
            ("pg8_bkv128_16pg", 128, 8, 33, 40, 2, [0, 37, 0, 195, 128, 260, 13]),
            ("pg128_nonpersist", 64, 128, 3, 12, 0, [0, 195, 64, 260, 0, 128, 300]),
        ] {
            let k_h: Vec<f32> = (0..hkv * pool * pg * d).map(|i| (((i * 23 + 11) % 15) as f32 - 7.0) * 0.05).collect();
            let v_h: Vec<f32> = (0..hkv * pool * pg * d).map(|i| (((i * 29 + 5) % 13) as f32 - 6.0) * 0.05).collect();
            let pt_h: Vec<i32> = (0..b * max_pg).map(|i| ((i * 5 + 3) % pool) as i32).collect();
            let spec = make_fwd(
                &format!("rime_test_bw_paged_decode_{tag}"),
                [64, bkv, d as u32, 3, (hq / hkv) as u32, (hq / hkv) as u32],
                AttentionMask::Full,
                SwizzleMode::B128,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: hq as u32,
                    cache: Some(KeyCache {
                        pages: Some(Pages { size: pg as u32, head_major: true }),
                        sources: false,
                        partials: false,
                        codes: None,
                    }),
                    persistent_batch_ctas: persistent_ctas,
                    ..AttentionSurface::default()
                },
            );
            let emitted = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("paged decode {tag} emit: {e}"));
            let kernel = load(&gpu, &emitted);
            let k = upload(&gpu, &mut stream, &sizes(&[hkv, pool, pg, d]), &k_h);
            let v = upload(&gpu, &mut stream, &sizes(&[hkv, pool, pg, d]), &v_h);
            let lens = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &lens_h).unwrap();
            let pt = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, max_pg]), &pt_h).unwrap();
            let out = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &nan_o);
            let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, hq, sq]), &nan_lse).unwrap();
            stream.run(kernel.launch(&[&q, &k, &v, &lens, &pt], &[&out, &lse], &[scale]).unwrap()).unwrap();
            let got_o = values(&mut stream, &out);
            let got_lse = values(&mut stream, &lse);
            check_decode_ref(
                tag,
                &q_h,
                d,
                scale_nat,
                &lens_h,
                &got_o,
                &got_lse,
                &|bi, kh, ki, c| {
                    let phys = pt_h[bi * max_pg + ki / pg] as usize;
                    k_h[((kh * pool + phys) * pg + ki % pg) * d + c]
                },
                &|bi, kh, ki, c| {
                    let phys = pt_h[bi * max_pg + ki / pg] as usize;
                    v_h[((kh * pool + phys) * pg + ki % pg) * d + c]
                },
            );
        }
        }

        // 32-page decode (`bkv = 256, page_size = 8, D = 64`: 15 hoisted + 17 rolled on Hopper `sm_90a`
        // `setmaxnreg 40`, all 32 hoisted on 1-CTA persistent Blackwell `sm_100a`/`sm_103a` `(96, 232)`)
        // with distinct K/V across 48 physical pages and `max_pg = 35` (`280` tokens) crossing page 15 on
        // tile 0 and clamping logical pages `35..63` to `table_last = 34` on tile 1.
        {
            let (d32, bkv32, pg32, max_pg32, pool32) = (64usize, 256u32, 8usize, 35usize, 48usize);
            let q32_h: Vec<f32> = (0..b * sq * hq * d32).map(|i| (((i * 19 + 7) % 17) as f32 - 8.0) * 0.06).collect();
            let k32_h: Vec<f32> = (0..hkv * pool32 * pg32 * d32).map(|i| (((i * 23 + 11) % 19) as f32 - 9.0) * 0.05).collect();
            let v32_h: Vec<f32> = (0..hkv * pool32 * pg32 * d32).map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.05).collect();
            let lens32 = [0i32, 37, 131, 200, 260, 275, 19];
            let pt32_h: Vec<i32> = (0..b * max_pg32).map(|i| ((i * 7 + 3) % pool32) as i32).collect();
            let spec32 = make_fwd(
                "rime_test_paged_pg8_bkv256_32pg_num",
                [64, bkv32, d32 as u32, if is_bw { 3 } else { 2 }, (hq / hkv) as u32, (hq / hkv) as u32],
                AttentionMask::Full,
                SwizzleMode::B128,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: hq as u32,
                    cache: Some(KeyCache {
                        pages: Some(Pages { size: pg32 as u32, head_major: true }),
                        sources: false,
                        partials: false,
                        codes: None,
                    }),
                    persistent_batch_ctas: if is_bw { 2 } else { 0 },
                    ..AttentionSurface::default()
                },
            );
            let em32 = emit_attention_ptx(&spec32).expect("32-page partitioned decode emit");
            let q32 = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d32]), &q32_h);
            let k32 = upload(&gpu, &mut stream, &sizes(&[hkv, pool32, pg32, d32]), &k32_h);
            let v32 = upload(&gpu, &mut stream, &sizes(&[hkv, pool32, pg32, d32]), &v32_h);
            let lens32_b = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &lens32).unwrap();
            let pt32_b = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, max_pg32]), &pt32_h).unwrap();
            let out32 = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d32]), &vec![f32::NAN; b * sq * hq * d32]);
            let lse32 = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, hq, sq]), &nan_lse).unwrap();
            let scale32_nat = scale_of(d32);
            let scale32 = Scalar::F32((scale32_nat * std::f64::consts::LOG2_E) as f32);
            stream.run(load(&gpu, &em32).launch(&[&q32, &k32, &v32, &lens32_b, &pt32_b], &[&out32, &lse32], &[scale32]).unwrap()).unwrap();
            let got_o32 = values(&mut stream, &out32);
            let got_lse32 = values(&mut stream, &lse32);
            check_decode_ref(
                "pg8_bkv256_32pg",
                &q32_h,
                d32,
                scale32_nat,
                &lens32,
                &got_o32,
                &got_lse32,
                &|bi, kh, ki, c| {
                    let phys = pt32_h[bi * max_pg32 + ki / pg32] as usize;
                    k32_h[((kh * pool32 + phys) * pg32 + ki % pg32) * d32 + c]
                },
                &|bi, kh, ki, c| {
                    let phys = pt32_h[bi * max_pg32 + ki / pg32] as usize;
                    v32_h[((kh * pool32 + phys) * pg32 + ki % pg32) * d32 + c]
                },
            );
        }

        if is_bw {
        // Persistent sourced decode (`sources = true`, `pool_rows = 4`, out-of-range source index `9` clamped to `3`,
        // mixed empty + aliased multi-tile items) verifies next-batch `%r_pf_src` + `%r_pf_len` prefetch end-to-end.
        {
            let (pool_rows, skv) = (4usize, 192usize);
            let ks_h: Vec<f32> = (0..pool_rows * skv * hkv * d).map(|i| (((i * 17 + 3) % 15) as f32 - 7.0) * 0.05).collect();
            let vs_h: Vec<f32> = (0..pool_rows * skv * hkv * d).map(|i| (((i * 31 + 7) % 13) as f32 - 6.0) * 0.05).collect();
            let lens_s = [0i32, 37, 130, 0, 192, 65, 19];
            let srcs_h = [2i32, 0, 3, 2, 1, 9, 0];
            let sspec = make_fwd(
                "rime_test_bw_persistent_sourced_num",
                [64, 64, d as u32, 3, (hq / hkv) as u32, (hq / hkv) as u32],
                AttentionMask::Full,
                SwizzleMode::B128,
                AttentionSurface {
                    layout: AttentionLayout::Bshd,
                    heads: hq as u32,
                    cache: Some(KeyCache { pages: None, sources: true, partials: false, codes: None }),
                    persistent_batch_ctas: 2,
                    ..AttentionSurface::default()
                },
            );
            let sem = emit_attention_ptx(&sspec).expect("persistent sourced decode emit");
            let ks = upload(&gpu, &mut stream, &sizes(&[pool_rows, skv, hkv, d]), &ks_h);
            let vs = upload(&gpu, &mut stream, &sizes(&[pool_rows, skv, hkv, d]), &vs_h);
            let lens = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &lens_s).unwrap();
            let srcs = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &srcs_h).unwrap();
            let out = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &nan_o);
            let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, hq, sq]), &nan_lse).unwrap();
            stream.run(load(&gpu, &sem).launch(&[&q, &ks, &vs, &lens, &srcs], &[&out, &lse], &[scale]).unwrap()).unwrap();
            let got_o = values(&mut stream, &out);
            let got_lse = values(&mut stream, &lse);
            check_decode_ref(
                "persistent_sourced",
                &q_h,
                d,
                scale_nat,
                &lens_s,
                &got_o,
                &got_lse,
                &|bi, kh, ki, c| ks_h[(((srcs_h[bi] as usize).min(pool_rows - 1) * skv + ki) * hkv + kh) * d + c],
                &|bi, kh, ki, c| vs_h[(((srcs_h[bi] as usize).min(pool_rows - 1) * skv + ki) * hkv + kh) * d + c],
            );
        }

        // Mixed empty + nonempty `window_size = 1`, `Hq=64, Hkv=1, packed=64` persistent decode (`most_tiles = 1`,
        // ring stages preserved across batch items): `kv_lens = [0, 17, 0, 5, 64, 1]` over `persistent_batch_ctas = 2`.
        let (bw, hqw, hkvw, skvw) = (6usize, 64usize, 1usize, 64usize);
        let qw_h: Vec<f32> = (0..bw * hqw * d).map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.05).collect();
        let kw_h: Vec<f32> = (0..bw * skvw * hkvw * d).map(|i| (((i * 19 + 3) % 15) as f32 - 7.0) * 0.05).collect();
        let vw_h: Vec<f32> = (0..bw * skvw * hkvw * d).map(|i| (((i * 11 + 7) % 13) as f32 - 6.0) * 0.05).collect();
        let klw_h = [0i32, 17, 0, 5, 64, 1];
        let spec_w1 = AttentionCodegenSpec {
            symbol: "rime_bw_persistent_decode_win1_pack64".into(),
            target_sm, direction: AttentionDirection::Forward, dtype: MmaDType::Bf16,
            block_q: 64, block_kv: 64, head_dim: d as u32, value_dim: d as u32, stages: 3,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
            mask: AttentionMask::SlidingWindow { window_size: 1 }, softcap: false, gqa_ratio: 64,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd, heads: hqw as u32,
                cache: Some(KeyCache { pages: None, sources: false, partials: false, codes: None }),
                persistent_batch_ctas: 2, ..AttentionSurface::default()
            },
            kv_splits: 1, packed_heads: 64,
        };
        let em_w1 = emit_attention_ptx(&spec_w1).unwrap();
        let qw_buf = upload_as(&gpu, &mut stream, &sizes(&[bw, 1, hqw, d]), &qw_h, MmaDType::Bf16);
        let kw_buf = upload_as(&gpu, &mut stream, &sizes(&[bw, skvw, hkvw, d]), &kw_h, MmaDType::Bf16);
        let vw_buf = upload_as(&gpu, &mut stream, &sizes(&[bw, skvw, hkvw, d]), &vw_h, MmaDType::Bf16);
        let klw_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[bw]), &klw_h).unwrap();
        let ow_buf = upload_as(&gpu, &mut stream, &sizes(&[bw, 1, hqw, d]), &vec![f32::NAN; bw * hqw * d], MmaDType::Bf16);
        let lw_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[bw, hqw, 1]), &vec![f32::NAN; bw * hqw]).unwrap();
        let sc_w1 = Scalar::F32(((1.0 / (d as f64).sqrt()) * std::f64::consts::LOG2_E) as f32);
        stream.run(load(&gpu, &em_w1).launch(&[&qw_buf, &kw_buf, &vw_buf, &klw_buf], &[&ow_buf, &lw_buf], &[sc_w1]).unwrap()).unwrap();
        let got_ow = values(&mut stream, &ow_buf);
        let got_lw = values(&mut stream, &lw_buf);
        for (bi, &klen) in klw_h.iter().enumerate() {
            for h in 0..hqw {
                let ob = (bi * hqw + h) * d;
                if klen == 0 {
                    assert!(got_lw[bi * hqw + h].is_infinite() && got_lw[bi * hqw + h].is_sign_negative());
                    assert!(got_ow[ob..ob + d].iter().all(|&x| x == 0.0));
                } else {
                    let ki = (klen - 1) as usize;
                    for c in 0..d {
                        let want = bf16(f64::from(vw_h[(bi * skvw + ki) * d + c]));
                        assert!((f64::from(got_ow[ob + c]) - want).abs() < 2e-2, "win1 bi={bi} h={h} c={c}");
                    }
                }
            }
        }
        }
    }
}

/// P0-1 + P0-2 behavioral witnesses across Ampere, Hopper, and Blackwell (both one-pass and two-pass):
/// 1. Mask-eligible row with all-`-inf` additive bias produces finite zero gradients (no `(-inf) - (-inf) = NaN`).
/// 2. FP16 backward with `D=64`, `Q=0.25`, `K=+-0.125`, `V=+-3`, `dO=8192` (`|dS|=98304 > 65504` FP16 max while
///    `|dQ|=|dK|=24576` are finite) produces exact finite gradients without FP16 narrowing overflow.
#[test]
fn backward_handles_all_neg_inf_bias_and_fp16_ds_overflow() {
    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let d = 64usize;
    let scale_nat = 1.0f64 / (d as f64).sqrt(); // 0.125
    let scale_s = Scalar::F32((scale_nat * std::f64::consts::LOG2_E) as f32);

    // 1. P0-1: Dense additive bias where row 0..32 have all `-inf` bias (valid keys under Full mask -> LSE = -inf)
    //    while rows 32..64 have finite bias 0.0; backward must produce finite 0.0 for masked rows and exact finite
    //    gradients for unmasked rows with zero NaNs.
    {
        let (sq, skv, h) = (64usize, 64usize, 1usize);
        let q_h = filled(sq * d, 11);
        let k_h = filled(skv * d, 13);
        let v_h = filled(skv * d, 17);
        let do_h = filled(sq * d, 19);
        let mut bias_h = vec![0.0f32; sq * skv];
        for r in 0..32 {
            for c in 0..skv {
                bias_h[r * skv + c] = f32::NEG_INFINITY;
            }
        }
        let q = upload_as(&gpu, &mut stream, &sizes(&[h, sq, d]), &q_h, MmaDType::Bf16);
        let k = upload_as(&gpu, &mut stream, &sizes(&[h, skv, d]), &k_h, MmaDType::Bf16);
        let v = upload_as(&gpu, &mut stream, &sizes(&[h, skv, d]), &v_h, MmaDType::Bf16);
        let d_out = upload_as(&gpu, &mut stream, &sizes(&[h, sq, d]), &do_h, MmaDType::Bf16);
        let bias_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[1, 1, sq, skv]), &bias_h).unwrap();
        let surf = AttentionSurface {
            bias: Some(Bias::Dense { rows: false, heads: false }),
            ..AttentionSurface::default()
        };
        let call = Call { layout: AttentionLayout::Bhsd, batch: 1, heads: h, kv_heads: h, queries: sq, keys: skv, width: d, value_width: d };
        let fwd_spec = AttentionCodegenSpec {
            mask: AttentionMask::Full,
            ..surface_spec(target_sm, AttentionDirection::Forward, call, (surf, false), false)
        };
        let fwd = load(&gpu, &emit_attention_ptx(&fwd_spec).unwrap());
        let out = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq, d])).unwrap();
        let lse = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        stream.run(fwd.launch(&[&q, &k, &v, &bias_buf], &[&out, &lse, &lse_tail], &[scale_s]).unwrap()).unwrap();
        let got_lse = values(&mut stream, &lse);
        assert!(got_lse[0].is_infinite() && got_lse[0].is_sign_negative(), "all--inf bias row must have -inf LSE");
        let got_out = values(&mut stream, &out);
        let mut d_row_h = vec![0.0f32; sq];
        for r in 0..sq {
            d_row_h[r] = (0..d).map(|c| got_out[r * d + c] * do_h[r * d + c]).sum();
        }
        let d_row = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &d_row_h).unwrap();

        for deterministic in [false, true] {
            let b_surf = AttentionSurface { deterministic, ..surf };
            let dq = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq, d])).unwrap();
            let dk = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, d])).unwrap();
            let dv = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, d])).unwrap();
            if deterministic {
                let dq_spec = AttentionCodegenSpec {
                    mask: AttentionMask::Full,
                    ..surface_spec(target_sm, AttentionDirection::BackwardDq, call, (b_surf, false), false)
                };
                let dkv_spec = AttentionCodegenSpec {
                    mask: AttentionMask::Full,
                    ..surface_spec(target_sm, AttentionDirection::BackwardDkvDq, call, (b_surf, false), false)
                };
                stream.run(load(&gpu, &emit_attention_ptx(&dq_spec).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row, &bias_buf], &[&dq], &[scale_s]).unwrap()).unwrap();
                stream.run(load(&gpu, &emit_attention_ptx(&dkv_spec).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row, &bias_buf], &[&dk, &dv], &[scale_s]).unwrap()).unwrap();
            } else {
                let bwd_spec = AttentionCodegenSpec {
                    mask: AttentionMask::Full,
                    ..surface_spec(target_sm, AttentionDirection::BackwardDkvDq, call, (b_surf, false), false)
                };
                stream.run(load(&gpu, &emit_attention_ptx(&bwd_spec).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row, &dq, &bias_buf], &[&dq, &dk, &dv], &[scale_s]).unwrap()).unwrap();
            }
            for (name, buf) in [("dq", &dq), ("dk", &dk), ("dv", &dv)] {
                let got = values(&mut stream, buf);
                assert!(got.iter().all(|v| v.is_finite()), "P0-1 {name} (det={deterministic}) had NaN/Inf");
                if name == "dq" {
                    assert!(got[..32 * d].iter().all(|&v| v == 0.0), "P0-1 masked rows dQ must be 0");
                }
            }
        }
    }

    // 2. P0-2: FP16 `D=64`, `Sq=Skv=128` (2 tiles -> tests monotonic rescale across tiles too!).
    //    Tile 0 (keys 0..64): equal scores, `V[0..2] = +-3`, `V[2..] = 0`, `dO = 8192`, `Q = 0.25`, `K = +-0.125`:
    //    Wait: use `Skv = 2` (or masked to 2 keys via Causal on row 1, or Full `Skv = 2` with `Sq = 64`) so `P = 0.5`:
    //    `dP = 64 * (+-3) * 8192 = +-1_572_864`, `D = 0`, `|dS| = 0.5 * 1_572_864 * 0.125 = 98_304 > 65_504` (FP16 max!),
    //    while `|dQ| = 2 * 98_304 * 0.125 = 24_576` and `|dK| = 64 * 98_304 * 0.25 = 1_572_864` (per query row `24_576`).
    {
        let (sq, skv, h) = (64usize, 2usize, 1usize);
        let q_h = vec![0.25f32; sq * d];
        let mut k_h = vec![0.0f32; skv * d];
        let mut v_h = vec![0.0f32; skv * d];
        for c in 0..d {
            k_h[c] = 0.125;
            k_h[d + c] = -0.125;
            v_h[c] = 3.0;
            v_h[d + c] = -3.0;
        }
        // Choose Q so Q@K = 0 for both keys: alternating +0.25, -0.25 on Q with constant +0.125 / -0.125 on K!
        let mut q_zero_dot = vec![0.0f32; sq * d];
        for r in 0..sq {
            for c in 0..d {
                q_zero_dot[r * d + c] = if c % 2 == 0 { 0.25 } else { -0.25 };
            }
        }
        let do_h = vec![8192.0f32; sq * d];
        // Analytic f64 truth: Q@K_0 = 0, Q@K_1 = 0 => P = [0.5, 0.5], O = 0, D = 0.
        // dP_0 = +1_572_864, dP_1 = -1_572_864 => dS_0 = +98_304, dS_1 = -98_304.
        // dQ[r, c] = dS_0 * K_0[c] + dS_1 * K_1[c] = 98_304 * 0.125 + (-98_304) * (-0.125) = +24_576.
        // dK[0, c] = sum_r dS_0 * Q[r, c] = 64 * 98_304 * (+-0.25) = +-1_572_864; dK[1, c] = -dK[0, c].
        // dV[0, c] = dV[1, c] = 64 * 0.5 * 8192 = 262_144.
        let want_dq = vec![24_576.0f64; sq * d];
        let mut want_dk = vec![0.0f64; skv * d];
        for c in 0..d {
            let sgn = if c % 2 == 0 { 1.0 } else { -1.0 };
            want_dk[c] = 64.0 * 98_304.0 * 0.25 * sgn;
            want_dk[d + c] = -want_dk[c];
        }
        let want_dv = vec![262_144.0f64; skv * d];
        let lse_h = vec![1.0f32; sq]; // log2(2) = 1.0
        let d_row_h = vec![0.0f32; sq];

        let q = upload_as(&gpu, &mut stream, &sizes(&[h, sq, d]), &q_zero_dot, MmaDType::F16);
        let k = upload_as(&gpu, &mut stream, &sizes(&[h, skv, d]), &k_h, MmaDType::F16);
        let v = upload_as(&gpu, &mut stream, &sizes(&[h, skv, d]), &v_h, MmaDType::F16);
        let d_out = upload_as(&gpu, &mut stream, &sizes(&[h, sq, d]), &do_h, MmaDType::F16);
        let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &lse_h).unwrap();
        let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let d_row = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &d_row_h).unwrap();
        let swizzle = if matches!(facts.family, NvidiaIsaFamily::AmpereAdaMmaSync) {
            SwizzleMode::None
        } else {
            SwizzleMode::B128
        };

        for deterministic in [false, true] {
            let surf = AttentionSurface { deterministic, ..AttentionSurface::default() };
            let make_spec = |dir| AttentionCodegenSpec {
                symbol: format!("rime_p02_fp16_{dir:?}_{deterministic}").to_lowercase(),
                target_sm,
                direction: dir,
                dtype: MmaDType::F16,
                block_q: 64,
                block_kv: 64,
                head_dim: d as u32,
                value_dim: d as u32,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle,
                surface: surf,
                kv_splits: 1,
                packed_heads: 1,
            };
            let dq = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq, d])).unwrap();
            let dk = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, d])).unwrap();
            let dv = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, d])).unwrap();
            if deterministic {
                stream.run(load(&gpu, &emit_attention_ptx(&make_spec(AttentionDirection::BackwardDq)).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row], &[&dq], &[scale_s]).unwrap()).unwrap();
                stream.run(load(&gpu, &emit_attention_ptx(&make_spec(AttentionDirection::BackwardDkvDq)).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row], &[&dk, &dv], &[scale_s]).unwrap()).unwrap();
            } else {
                stream.run(load(&gpu, &emit_attention_ptx(&make_spec(AttentionDirection::BackwardDkvDq)).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row, &dq], &[&dq, &dk, &dv], &[scale_s]).unwrap()).unwrap();
            }
            for (name, buf, want) in [("dq", &dq, &want_dq), ("dk", &dk, &want_dk), ("dv", &dv, &want_dv)] {
                let got = values(&mut stream, buf);
                assert!(got.iter().all(|x| x.is_finite()), "P0-2 FP16 {name} (det={deterministic}) overflowed to Inf/NaN");
                assert_near(&format!("P0-2 FP16 {name} det={deterministic}"), &got, want, 1e-3);
            }
        }
        let _ = q_h;
    }

    // 3. P0-2 Multi-tile mid-walk rescale: `Sq = Skv = 128` (2 Q tiles × 2 KV tiles).
    //    Tile 0 has small `|dS|` (`scale = 1.0`); Tile 1 has `|dS| = 131_072 > 65_504`, forcing dynamic
    //    monotonic scaling mid-walk to rescale Tile 0's accumulated `dK` (in `BackwardDkvDq`) AND `dQ` (in `BackwardDq`).
    {
        let (sq, skv, h) = (128usize, 128usize, 1usize);
        let mut q_h = vec![0.0f32; sq * d];
        let mut k_h = vec![0.0f32; skv * d];
        let mut v_h = vec![0.0f32; skv * d];
        let mut do_h = vec![0.0f32; sq * d];
        for r in 0..sq {
            let do_mag = if r < 64 { 1.0f32 } else { 16_384.0f32 };
            for c in 0..d {
                q_h[r * d + c] = if c % 2 == 0 { 0.25 } else { -0.25 };
                do_h[r * d + c] = do_mag;
            }
        }
        let k_mag = 1.0f32 / 512.0f32; // exact power of 2 in F16
        for c in 0..d {
            k_h[c] = k_mag;
            k_h[d + c] = -k_mag;
            v_h[c] = 1.0;
            v_h[d + c] = -1.0;
            k_h[64 * d + c] = k_mag;
            k_h[65 * d + c] = -k_mag;
            v_h[64 * d + c] = 128.0;
            v_h[65 * d + c] = -128.0;
        }
        // Equal Q@K = 0 for all 128 keys -> P = 1/128, O = 0, D = 0, LSE = log2(128) = 7.0.
        // For r < 64 (`dO = 1`): dP[0..2] = +-64 -> dS = +-64/128 * 0.125 = +-0.0625; dP[64..66] = +-8192 -> dS = +-8.
        // For r >= 64 (`dO = 16384`): dP[0..2] = +-1_048_576 -> dS = +-1024; dP[64..66] = +-134_217_728 -> dS = +-131_072!
        let mut want_dq = vec![0.0f64; sq * d];
        let mut want_dk = vec![0.0f64; skv * d];
        let mut want_dv = vec![0.0f64; skv * d];
        let p = 1.0f64 / 128.0;
        for r in 0..sq {
            let do_mag = if r < 64 { 1.0f64 } else { 16_384.0f64 };
            let ds0 = p * (64.0 * 1.0 * do_mag) * 0.125;
            let ds64 = p * (64.0 * 128.0 * do_mag) * 0.125;
            let dq_val = 2.0 * (ds0 + ds64) * f64::from(k_mag);
            for c in 0..d {
                let q_val = if c % 2 == 0 { 0.25 } else { -0.25 };
                want_dq[r * d + c] = dq_val;
                want_dk[c] += ds0 * q_val;
                want_dk[d + c] -= ds0 * q_val;
                want_dk[64 * d + c] += ds64 * q_val;
                want_dk[65 * d + c] -= ds64 * q_val;
            }
        }
        let sum_do = 64.0 * 1.0 + 64.0 * 16_384.0;
        for ki in 0..skv {
            for c in 0..d {
                want_dv[ki * d + c] = p * sum_do;
            }
        }
        let lse_h = vec![7.0f32; sq];
        let d_row_h = vec![0.0f32; sq];
        let q = upload_as(&gpu, &mut stream, &sizes(&[h, sq, d]), &q_h, MmaDType::F16);
        let k = upload_as(&gpu, &mut stream, &sizes(&[h, skv, d]), &k_h, MmaDType::F16);
        let v = upload_as(&gpu, &mut stream, &sizes(&[h, skv, d]), &v_h, MmaDType::F16);
        let d_out = upload_as(&gpu, &mut stream, &sizes(&[h, sq, d]), &do_h, MmaDType::F16);
        let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &lse_h).unwrap();
        let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let d_row = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &d_row_h).unwrap();
        let swizzle = if matches!(facts.family, NvidiaIsaFamily::AmpereAdaMmaSync) {
            SwizzleMode::None
        } else {
            SwizzleMode::B128
        };
        for deterministic in [false, true] {
            let surf = AttentionSurface { deterministic, ..AttentionSurface::default() };
            let make_spec = |dir| AttentionCodegenSpec {
                symbol: format!("rime_p02_multi_{dir:?}_{deterministic}").to_lowercase(),
                target_sm,
                direction: dir,
                dtype: MmaDType::F16,
                block_q: 64,
                block_kv: 64,
                head_dim: d as u32,
                value_dim: d as u32,
                stages: 2,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle,
                surface: surf,
                kv_splits: 1,
                packed_heads: 1,
            };
            let dq = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq, d])).unwrap();
            let dk = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, d])).unwrap();
            let dv = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, d])).unwrap();
            if deterministic {
                stream.run(load(&gpu, &emit_attention_ptx(&make_spec(AttentionDirection::BackwardDq)).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row], &[&dq], &[scale_s]).unwrap()).unwrap();
                stream.run(load(&gpu, &emit_attention_ptx(&make_spec(AttentionDirection::BackwardDkvDq)).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row], &[&dk, &dv], &[scale_s]).unwrap()).unwrap();
            } else {
                stream.run(load(&gpu, &emit_attention_ptx(&make_spec(AttentionDirection::BackwardDkvDq)).unwrap()).launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row, &dq], &[&dq, &dk, &dv], &[scale_s]).unwrap()).unwrap();
            }
            for (name, buf, want) in [("dq", &dq, &want_dq), ("dk", &dk, &want_dk), ("dv", &dv, &want_dv)] {
                let got = values(&mut stream, buf);
                assert!(got.iter().all(|x| x.is_finite()), "P0-2 multi-tile {name} (det={deterministic}) overflowed");
                assert_near(&format!("P0-2 multi-tile {name} det={deterministic}"), &got, want, 1e-2);
            }
        }
    }

    // 3b. Blackwell Layout D (`block_q = 128`) F16 `dS` scale growth via `%laneid` warp-leader publication:
    //     ONLY warp 3 (`r in 96..127`) has large `dO = 16384`, triggering `|dS| = 131_072 > 65_504` on tile 1,
    //     proving warp 3 publishes its max and warps 0..2 rescale accumulated tile 0 gradients identically.
    //     Covers BOTH `128x64 D=256 stages=1` (`dq_asym`) `BackwardDq` AND `128x128 D=64 stages=2` plain `dKV`.
    if matches!(facts.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        for &(hd, bq, bkv, stages, is_dq_only) in &[
            (256usize, 128u32, 64u32, 1u32, true),
            (64usize, 128u32, 128u32, 2u32, false),
        ] {
            let (sq, skv, h) = (128usize, 128usize, 1usize);
            let sc_nat = 1.0f64 / (hd as f64).sqrt();
            let sc_s = Scalar::F32((sc_nat * std::f64::consts::LOG2_E) as f32);
            let mut q_h = vec![0.0f32; sq * hd];
            let mut k_h = vec![0.0f32; skv * hd];
            let mut v_h = vec![0.0f32; skv * hd];
            let mut do_h = vec![0.0f32; sq * hd];
            for r in 0..sq {
                let do_mag = if r >= 96 { 16_384.0f32 } else { 1.0f32 };
                for c in 0..hd {
                    q_h[r * hd + c] = if c % 2 == 0 { 0.25 } else { -0.25 };
                    do_h[r * hd + c] = do_mag;
                }
            }
            let k_mag = 1.0f32 / 512.0f32;
            let v1_mag = if hd == 256 { 64.0f32 } else { 128.0f32 };
            for c in 0..hd {
                k_h[c] = k_mag;
                k_h[hd + c] = -k_mag;
                v_h[c] = 1.0;
                v_h[hd + c] = -1.0;
                k_h[64 * hd + c] = k_mag;
                k_h[65 * hd + c] = -k_mag;
                v_h[64 * hd + c] = v1_mag;
                v_h[65 * hd + c] = -v1_mag;
            }
            let p = 1.0f64 / 128.0;
            let mut want_dq = vec![0.0f64; sq * hd];
            let mut want_dk = vec![0.0f64; skv * hd];
            let mut want_dv = vec![0.0f64; skv * hd];
            for r in 0..sq {
                let do_mag = if r >= 96 { 16_384.0f64 } else { 1.0f64 };
                let ds0 = p * ((hd as f64) * 1.0 * do_mag) * sc_nat;
                let ds64 = p * ((hd as f64) * f64::from(v1_mag) * do_mag) * sc_nat;
                let dq_val = 2.0 * (ds0 + ds64) * f64::from(k_mag);
                for c in 0..hd {
                    let q_val = if c % 2 == 0 { 0.25 } else { -0.25 };
                    want_dq[r * hd + c] = dq_val;
                    want_dk[c] += ds0 * q_val;
                    want_dk[hd + c] -= ds0 * q_val;
                    want_dk[64 * hd + c] += ds64 * q_val;
                    want_dk[65 * hd + c] -= ds64 * q_val;
                }
            }
            let sum_do = 96.0 * 1.0 + 32.0 * 16_384.0;
            for ki in 0..skv {
                for c in 0..hd {
                    want_dv[ki * hd + c] = p * sum_do;
                }
            }
            let q = upload_as(&gpu, &mut stream, &sizes(&[h, sq, hd]), &q_h, MmaDType::F16);
            let k = upload_as(&gpu, &mut stream, &sizes(&[h, skv, hd]), &k_h, MmaDType::F16);
            let v = upload_as(&gpu, &mut stream, &sizes(&[h, skv, hd]), &v_h, MmaDType::F16);
            let d_out = upload_as(&gpu, &mut stream, &sizes(&[h, sq, hd]), &do_h, MmaDType::F16);
            let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &vec![7.0f32; sq]).unwrap();
            let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
            let d_row = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
            let spec = AttentionCodegenSpec {
                symbol: format!("rime_p02_layoutd_d{hd}_bq{bq}_bkv{bkv}_st{stages}"),
                target_sm,
                direction: if is_dq_only { AttentionDirection::BackwardDq } else { AttentionDirection::BackwardDkvDq },
                dtype: MmaDType::F16,
                block_q: bq,
                block_kv: bkv,
                head_dim: hd as u32,
                value_dim: hd as u32,
                stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle: SwizzleMode::B128,
                surface: AttentionSurface { deterministic: is_dq_only, ..AttentionSurface::default() },
                kv_splits: 1,
                packed_heads: 1,
            };
            let kern = load(&gpu, &emit_attention_ptx(&spec).unwrap());
            let dq = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq, hd])).unwrap();
            if is_dq_only {
                stream.run(kern.launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row], &[&dq], &[sc_s]).unwrap()).unwrap();
                let got = values(&mut stream, &dq);
                assert!(got.iter().all(|x| x.is_finite()), "Layout D D256 dq_asym F16 dQ overflowed");
                // Check warps 0..2 (`rows 0..96`, small `dO=1`) and warp 3 (`rows 96..128`, large `dO=16384`)
                // independently so warp 3's magnitude cannot hide rescaling errors in warps 0..2.
                assert_near("Layout D D256 dq_asym F16 dQ warps 0..2", &got[..96 * hd], &want_dq[..96 * hd], 1e-2);
                assert_near("Layout D D256 dq_asym F16 dQ warp 3", &got[96 * hd..], &want_dq[96 * hd..], 1e-2);
            } else {
                let dk = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, hd])).unwrap();
                let dv = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, hd])).unwrap();
                stream.run(kern.launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row, &dq], &[&dq, &dk, &dv], &[sc_s]).unwrap()).unwrap();
                let got_dq = values(&mut stream, &dq);
                assert!(got_dq.iter().all(|x| x.is_finite()), "Layout D 128x128 F16 dq overflowed");
                assert_near("Layout D 128x128 F16 dq warps 0..2", &got_dq[..96 * hd], &want_dq[..96 * hd], 1e-2);
                assert_near("Layout D 128x128 F16 dq warp 3", &got_dq[96 * hd..], &want_dq[96 * hd..], 1e-2);
                for (name, buf, want) in [("dk", &dk, &want_dk), ("dv", &dv, &want_dv)] {
                    let got = values(&mut stream, buf);
                    assert!(got.iter().all(|x| x.is_finite()), "Layout D 128x128 F16 {name} overflowed");
                    assert_near(&format!("Layout D 128x128 F16 {name}"), &got, want, 1e-2);
                }
            }
        }
    }

    // 3c. Hopper asymmetric F16 deterministic `dKV` (`D=256, Dv=64`, `v_parts=[64,0]`, `d_parts=[128,128]`):
    //     tile 0 keeps scale=1 while tile 1 warp 3 triggers `f16_ds_scale` growth (`dS = 65536 > 32768`),
    //     rescaling `%f_dk` on both WG0 and WG1; WG1 skips `dV` yet still fences before `dK` WGMMA.
    if target_sm == TargetSm::Sm90a {
        let (h, sq, skv, hd, vd) = (1usize, 128usize, 64usize, 256usize, 64usize);
        let sc = scale_of(hd);
        let sc_s = Scalar::F32((sc * std::f64::consts::LOG2_E) as f32);
        let mut q_h = vec![0.0f32; h * sq * hd];
        for qi in 0..sq {
            for c in 0..hd {
                q_h[qi * hd + c] = if c < 128 { 1.0 } else { 0.5 };
            }
        }
        let k_h = vec![0.0f32; h * skv * hd];
        let v_h = vec![64.0f32; h * skv * vd];
        // Baseline `dO = 128` keeps tile 0 below growth (`dS = 512 <= 32768`) while giving tile 0
        // a 2.96% share of `sum_do` (above the 1% tolerance if tile-0 rescaling were lost).
        let mut do_h = vec![128.0f32; h * sq * vd];
        for qi in 112..128 {
            for c in 0..vd {
                do_h[qi * vd + c] = 16384.0;
            }
        }
        let p = 1.0f64 / (skv as f64);
        let sum_do = 112.0f64 * 128.0 + 16.0f64 * 16384.0;
        let sum_ds = p * (vd as f64) * 64.0 * sc * sum_do;
        let mut want_dk = vec![0.0f64; h * skv * hd];
        for ki in 0..skv {
            for c in 0..hd {
                want_dk[ki * hd + c] = sum_ds * if c < 128 { 1.0 } else { 0.5 };
            }
        }
        let want_dv = vec![p * sum_do; h * skv * vd];
        let q = upload_as(&gpu, &mut stream, &sizes(&[h, sq, hd]), &q_h, MmaDType::F16);
        let k = upload_as(&gpu, &mut stream, &sizes(&[h, skv, hd]), &k_h, MmaDType::F16);
        let v = upload_as(&gpu, &mut stream, &sizes(&[h, skv, vd]), &v_h, MmaDType::F16);
        let d_out = upload_as(&gpu, &mut stream, &sizes(&[h, sq, vd]), &do_h, MmaDType::F16);
        let lse = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[h, sq]), &vec![6.0f32; sq]).unwrap();
        let lse_tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let d_row = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let spec = AttentionCodegenSpec {
            symbol: "rime_hopper_asym_f16_dkv_d256_dv64".into(),
            target_sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::F16,
            block_q: 64,
            block_kv: 64,
            head_dim: hd as u32,
            value_dim: vd as u32,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface { deterministic: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        let kern = load(&gpu, &emit_attention_ptx(&spec).unwrap());
        let dk = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, hd])).unwrap();
        let dv = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, skv, vd])).unwrap();
        stream.run(kern.launch(&[&q, &k, &v, &d_out, &lse, &lse_tail, &d_row], &[&dk, &dv], &[sc_s]).unwrap()).unwrap();
        let got_dk = values(&mut stream, &dk);
        let got_dv = values(&mut stream, &dv);
        assert!(got_dk.iter().all(|x| x.is_finite()) && got_dv.iter().all(|x| x.is_finite()), "Hopper asym F16 dKV overflowed");
        let wg0_got: Vec<f32> = (0..skv).flat_map(|ki| got_dk[ki * hd..ki * hd + 128].iter().copied()).collect();
        let wg0_want: Vec<f64> = (0..skv).flat_map(|ki| want_dk[ki * hd..ki * hd + 128].iter().copied()).collect();
        let wg1_got: Vec<f32> = (0..skv).flat_map(|ki| got_dk[ki * hd + 128..(ki + 1) * hd].iter().copied()).collect();
        let wg1_want: Vec<f64> = (0..skv).flat_map(|ki| want_dk[ki * hd + 128..(ki + 1) * hd].iter().copied()).collect();
        assert_near("Hopper asym F16 D256/Dv64 dK WG0", &wg0_got, &wg0_want, 1e-2);
        assert_near("Hopper asym F16 D256/Dv64 dK WG1", &wg1_got, &wg1_want, 1e-2);
        assert_near("Hopper asym F16 D256/Dv64 dV", &got_dv, &want_dv, 1e-2);
    }

    // 4. P1-4: Forward `spans.bits` active-tile compaction (only KV tile 1 = keys 64..128 active, tile 0 skipped).
    //    Poison skipped V rows (`ki < 64`) with NaN while keeping the oracle over `ki >= 64` finite so a full walk
    //    that fails to skip tile 0 cannot pass.
    {
        let (sq, skv, h) = (64usize, 128usize, 1usize);
        let q_h = filled(h * sq * d, 53);
        let k_h = filled(h * skv * d, 59);
        let v_clean = filled(h * skv * d, 61);
        let mut v_h = v_clean.clone();
        for ki in 0..64 {
            for ci in 0..d {
                v_h[ki * d + ci] = f32::NAN;
            }
        }
        let start_h = vec![0i32; sq];
        let end_h = vec![skv as i32; sq];
        let words = skv.div_ceil(32); // 4 words: words 0..2 = 0 (skip tile 0), words 2..4 = -1 (tile 1 active)
        let mut bits_h = vec![0i32; words * sq];
        for w in 2..4 {
            for qi in 0..sq {
                bits_h[w * sq + qi] = -1i32;
            }
        }
        let call = Call { layout: AttentionLayout::Bhsd, batch: 1, heads: h, kv_heads: h, queries: sq, keys: skv, width: d, value_width: d };
        let surf = AttentionSurface {
            spans: Some(KeySpans { runs: 1, ids: false, bits: true }),
            ..AttentionSurface::default()
        };
        let fwd_spec = AttentionCodegenSpec {
            mask: AttentionMask::Full,
            ..surface_spec(target_sm, AttentionDirection::Forward, call, (surf, false), false)
        };
        let q = upload(&gpu, &mut stream, &sizes(&[h, sq, d]), &q_h);
        let k = upload(&gpu, &mut stream, &sizes(&[h, skv, d]), &k_h);
        let v = upload(&gpu, &mut stream, &sizes(&[h, skv, d]), &v_h);
        let starts = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[1, sq]), &start_h).unwrap();
        let ends = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[1, sq]), &end_h).unwrap();
        let bits = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[1, words, sq]), &bits_h).unwrap();
        let out = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq, d])).unwrap();
        let lse = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        let tail = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[h, sq])).unwrap();
        stream
            .run(load(&gpu, &emit_attention_ptx(&fwd_spec).unwrap()).launch(&[&q, &k, &v, &starts, &ends, &bits], &[&out, &lse, &tail], &[scale_s]).unwrap())
            .unwrap();
        let v_oracle = wide(&v_clean);
        let reference = Reference {
            call,
            sees: &|_, _, ki| ki >= 64,
            initial: &|_, _, _| None,
            values: &v_oracle,
            value_heads_width: d,
            bias: &|_, _, _, _| 0.0,
            fill: None,
            cap: None,
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (_, want_out, want_lse) = reference.forward(&wide(&q_h), &wide(&k_h));
        assert_near("P1-4 spans.bits compacted fwd out", &values(&mut stream, &out), &want_out, 0.02);
        assert_near("P1-4 spans.bits compacted fwd lse", &values(&mut stream, &lse), &want_lse, 1e-3);
    }

    // 5. P1-5 & P1-6: Qwen 28/4 (GQA=7, packed_heads=7) decode forward with swapped grid (`grid.x = batch`,
    //    `grid.y = q_tiles`, `grid.z = kv_heads`) and `seq_q = 10` crossing the `tile_tokens = 9` boundary
    //    (exercising the `valid_q_rows = 63 < 64` tail padding zeroing and row clamping on all families).
    {
        let (b, sq, skv, hq, hkv, hd) = (2usize, 10usize, 70usize, 14usize, 2usize, 64usize);
        let q_h = filled(b * sq * hq * hd, 71);
        let k_h = filled(b * skv * hkv * hd, 73);
        let v_h = filled(b * skv * hkv * hd, 79);
        let lens_h = [55i32, 70i32];
        let call = Call { layout: AttentionLayout::Bshd, batch: b, heads: hq, kv_heads: hkv, queries: sq, keys: skv, width: hd, value_width: hd };
        let surf = AttentionSurface {
            layout: AttentionLayout::Bshd,
            heads: hq as u32,
            cache: Some(KeyCache { pages: None, sources: false, partials: false, codes: None }),
            batch_on_x: true,
            ..AttentionSurface::default()
        };
        let dec_spec = AttentionCodegenSpec {
            symbol: "rime_p16_gqa7_decode".into(),
            target_sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: hd as u32,
            value_dim: hd as u32,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 7,
            swizzle: if matches!(target_sm, TargetSm::Sm80 | TargetSm::Sm86 | TargetSm::Sm89) { SwizzleMode::None } else { SwizzleMode::B128 },
            surface: surf,
            kv_splits: 1,
            packed_heads: 7,
        };
        let emitted = emit_attention_ptx(&dec_spec).unwrap();
        let q_buf = upload(&gpu, &mut stream, &sizes(&[b, sq, hq, hd]), &q_h);
        let k_buf = upload(&gpu, &mut stream, &sizes(&[b, skv, hkv, hd]), &k_h);
        let v_buf = upload(&gpu, &mut stream, &sizes(&[b, skv, hkv, hd]), &v_h);
        let lens_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &lens_h).unwrap();
        let out_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &sizes(&[b, sq, hq, hd])).unwrap();
        let lse_buf = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[b, hq, sq])).unwrap();
        let launch = load(&gpu, &emitted).launch(&[&q_buf, &k_buf, &v_buf, &lens_buf], &[&out_buf, &lse_buf], &[scale_s]).unwrap();
        // Verify P1-5 swapped grid (`grid.x = batch`, `grid.y = ceil(seq_q / 9)`, `grid.z = hkv = 2`).
        assert_eq!(
            emitted.formal_abi.grid_rules,
            [
                rime_ptx::codegen::abi::GridDimRule::EqArgDim { arg: 0, dim: 0 },
                rime_ptx::codegen::abi::GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: 9, mul: 1 },
                rime_ptx::codegen::abi::GridDimRule::Fixed(hkv as u32),
            ]
        );
        stream.run(launch).unwrap();
        let dec_sees = move |bi: usize, _: usize, ki: usize| (ki as i32) < lens_h[bi];
        let v_w = wide(&v_h);
        let reference = Reference {
            call,
            sees: &dec_sees,
            initial: &|_, _, _| None,
            values: &v_w,
            value_heads_width: hd,
            bias: &|_, _, _, _| 0.0,
            fill: None,
            cap: None,
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (_, want_out_bhsd, want_lse) = reference.forward(&wide(&q_h), &wide(&k_h));
        let mut want_out = vec![0.0f64; b * sq * hq * hd];
        for bi in 0..b {
            for hi in 0..hq {
                for qi in 0..sq {
                    for ci in 0..hd {
                        want_out[call.at((bi, hi, hq), (qi, sq), (ci, hd))] =
                            want_out_bhsd[((bi * hq + hi) * sq + qi) * hd + ci];
                    }
                }
            }
        }
        assert_near("P1-6 GQA=7 decode out", &values(&mut stream, &out_buf), &want_out, 0.025);
        assert_near("P1-6 GQA=7 decode lse", &values(&mut stream, &lse_buf), &want_lse, 2e-3);
    }

    // 6. P1-8: Single-pass (`deterministic = false`, `zeroed_ret_indices = [0]`) `BackwardDkvDq` with
    //    `query_rope = true, key_rope = true` across: (a) split-half `rotary_dim = 8` (`half == 4` quad-shuffle),
    //    (b) interleaved `rotary_dim = 32`, and (c) Qwen3.5-4B `D=256, split_grads=true, spans/ids, rotary_dim=64`.
    {
        let rotate_back_ref = |call: Call, rope: Rope, grads: &[f64], cos: &[f32], sin: &[f32], heads: usize, seq: usize| -> Vec<f64> {
            let mut out = grads.to_vec();
            let d = call.width;
            let half = rope.rotary_dim as usize / 2;
            let first = if rope.trailing { d - rope.rotary_dim as usize } else { 0 };
            for row in 0..call.batch {
                let trow = if rope.rows { row } else { 0 };
                for head in 0..heads {
                    for token in 0..seq {
                        for p in 0..half {
                            let (a, c) = if rope.interleaved {
                                (first + 2 * p, first + 2 * p + 1)
                            } else {
                                (first + p, first + half + p)
                            };
                            let at = |col: usize| call.at((row, head, heads), (token, seq), (col, d));
                            let (cs, sn) = (f64::from(cos[(trow * seq + token) * half + p]), f64::from(sin[(trow * seq + token) * half + p]));
                            let (ga, gc) = (grads[at(a)], grads[at(c)]);
                            out[at(a)] = cs * ga + sn * gc;
                            out[at(c)] = cs * gc - sn * ga;
                        }
                    }
                }
            }
            out
        };
        for (tag, hd, split_grads, with_spans, gqa_splits, layout, sq, skv, hq, hkv, rope) in [
            ("half4", 64usize, false, false, 0u32, AttentionLayout::Bshd, 64usize, 64usize, 4usize, 2usize, Rope { rotary_dim: 8, interleaved: false, trailing: false, rows: false }),
            ("interleaved32", 64usize, false, false, 0, AttentionLayout::Bshd, 64, 64, 4, 2, Rope { rotary_dim: 32, interleaved: true, trailing: true, rows: true }),
            ("d256_qwen35", 256usize, true, true, 0, AttentionLayout::Bshd, 64, 64, 4, 2, Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true }),
            ("d256_qwen35_gqa_split4_bshd", 256usize, false, true, 4, AttentionLayout::Bshd, 64, 64, 8, 2, Rope { rotary_dim: 64, interleaved: false, trailing: false, rows: true }),
            ("d64_gqa_split4_bhsd", 64usize, false, false, 4, AttentionLayout::Bhsd, 64, 64, 8, 2, Rope { rotary_dim: 32, interleaved: true, trailing: false, rows: false }),
            // Proper divisor (`gqa_ratio = 4, gqa_splits = 2 -> group = 2`) over 2 Q tiles (`sq = 128`) exercising
            // multi-tile stepped `(qt, g)` origins on Hopper/Blackwell/`mma.sync`.
            ("d64_gqa_split2_multi_q_bshd", 64usize, false, true, 2, AttentionLayout::Bshd, 128, 128, 8, 2, Rope { rotary_dim: 32, interleaved: false, trailing: false, rows: true }),
        ] {
            let b = 2usize;
            let call = Call { layout, batch: b, heads: hq, kv_heads: hkv, queries: sq, keys: skv, width: hd, value_width: hd };
            let q_h = filled(b * sq * hq * hd, 83);
            let k_h = filled(b * skv * hkv * hd, 89);
            let v_h = filled(b * skv * hkv * hd, 97);
            let do_h = filled(b * sq * hq * hd, 101);
            let half = rope.rotary_dim as usize / 2;
            let trows = if rope.rows { b } else { 1 };
            let mut cos_h = vec![0.0f32; trows * sq * half];
            let mut sin_h = vec![0.0f32; trows * sq * half];
            for i in 0..cos_h.len() {
                let ang = (i as f64) * 0.13 - 1.7;
                cos_h[i] = ang.cos() as f32;
                sin_h[i] = ang.sin() as f32;
            }
            let starts_h = vec![0i32; b * sq];
            let ends_h = vec![skv as i32; b * sq];
            let mut qids_h = vec![0i32; b * sq];
            let mut kids_h = vec![0i32; b * skv];
            for bi in 0..b {
                for t in 0..sq {
                    qids_h[bi * sq + t] = if t < 32 { 0 } else { 1 };
                    kids_h[bi * skv + t] = if t < 32 { 0 } else { 1 };
                }
            }
            let sc_log2e = (scale_of(hd) * std::f64::consts::LOG2_E) as f32;
            let bwd_sees = move |_bi: usize, qi: usize, ki: usize| !with_spans || (qi < 32) == (ki < 32);
            let v_w = wide(&v_h);
            let reference = Reference {
                call,
                sees: &bwd_sees,
                initial: &|_, _, _| None,
                values: &v_w,
                value_heads_width: hd,
                bias: &|_, _, _, _| 0.0,
                fill: None,
                cap: None,
                drop: &|_, _, _, _| 1.0,
                scales: &|_, _, _, _| 1.0,
                rounds: None,
            };
            let q_w = wide(&q_h);
            let k_w = wide(&k_h);
            let (probs, want_out, want_lse) = reference.forward(&q_w, &k_w);
            let do_w: Vec<f64> = if split_grads {
                do_h.iter().map(|&x| f64::from(x)).collect()
            } else {
                wide(&do_h)
            };
            let (along, [want_dq_raw, want_dk_raw, want_dv], _) =
                reference.backward([&q_w, &k_w], (&probs, &want_out), &do_w);
            let want_dq = rotate_back_ref(call, rope, &want_dq_raw, &cos_h, &sin_h, hq, sq);
            let want_dk = rotate_back_ref(call, rope, &want_dk_raw, &cos_h, &sin_h, hkv, skv);
            let d_row_h: Vec<f32> = along.iter().map(|&x| x as f32).collect();
            let surf = AttentionSurface {
                layout,
                heads: hq as u32,
                spans: with_spans.then_some(KeySpans { runs: 1, ids: true, bits: false }),
                rope_pullback: Some(RopePullback { rope, query: true, key: true }),
                deterministic: false,
                split_grads,
                gqa_splits,
                ..AttentionSurface::default()
            };
            let (block_q, block_kv, stages) = if hd == 256 && matches!(target_sm, TargetSm::Sm80 | TargetSm::Sm86 | TargetSm::Sm89) {
                (32, 32, 2)
            } else if hd == 256 && split_grads {
                (64, 64, 1)
            } else {
                (64, 64, 2)
            };
            let bwd_spec = AttentionCodegenSpec {
                symbol: format!("rime_p18_{tag}"),
                target_sm,
                direction: AttentionDirection::BackwardDkvDq,
                dtype: MmaDType::Bf16,
                block_q,
                block_kv,
                head_dim: hd as u32,
                value_dim: hd as u32,
                stages,
                cluster_ctas: 1,
                allow_nonportable_cluster: false,
                uses_cta_group_2: false,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: (hq / hkv) as u32,
                swizzle: if matches!(target_sm, TargetSm::Sm80 | TargetSm::Sm86 | TargetSm::Sm89) { SwizzleMode::None } else { SwizzleMode::B128 },
                surface: surf,
                kv_splits: 1,
                packed_heads: 1,
            };
            let emitted = emit_attention_ptx(&bwd_spec).unwrap_or_else(|e| panic!("P1-8 {tag}: {e}"));
            let want_zeroed = if gqa_splits > 1 { vec![0, 1, 2] } else { vec![0] };
            assert_eq!(emitted.formal_abi.zeroed_ret_indices, want_zeroed, "P1-8 {tag} zeroed_ret_indices");
            let f32s = |stream: &mut rime_runtime::Stream, dims: &[usize], data: &[f32]| {
                gpu.from_host(stream, BufferDType::F32, &sizes(dims), data).unwrap()
            };
            let q_dims = call.dims(hq, sq, hd);
            let k_dims = call.dims(hkv, skv, hd);
            let q_buf = upload(&gpu, &mut stream, &q_dims, &q_h);
            let k_buf = upload(&gpu, &mut stream, &k_dims, &k_h);
            let v_buf = upload(&gpu, &mut stream, &k_dims, &v_h);
            let do_buf = if split_grads {
                gpu.from_host(&mut stream, BufferDType::F32, &q_dims, &do_h).unwrap()
            } else {
                upload(&gpu, &mut stream, &q_dims, &do_h)
            };
            let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &want_lse.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap();
            let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &tail_of(&want_lse)).unwrap();
            let drow_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &d_row_h).unwrap();
            let starts_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &starts_h).unwrap();
            let ends_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &ends_h).unwrap();
            let qids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &qids_h).unwrap();
            let kids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, skv]), &kids_h).unwrap();
            let cos_buf = f32s(&mut stream, &[trows, sq, half], &cos_h);
            let sin_buf = f32s(&mut stream, &[trows, sq, half], &sin_h);
            // Seed `dq` (and `dk`/`dv` when `gqa_splits > 1`) with NaN so `zeroed_ret_indices` is proven end-to-end!
            let dq_buf = gpu.from_host(&mut stream, BufferDType::F32, &q_dims, &vec![f32::NAN; b * sq * hq * hd]).unwrap();
            let dk_init = if gqa_splits > 1 { f32::NAN } else { 0.0 };
            let dk_buf = gpu.from_host(&mut stream, BufferDType::F32, &k_dims, &vec![dk_init; b * skv * hkv * hd]).unwrap();
            let dv_buf = gpu.from_host(&mut stream, BufferDType::F32, &k_dims, &vec![dk_init; b * skv * hkv * hd]).unwrap();
            let mut args: Vec<&Tensor> = vec![&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &drow_buf];
            if with_spans {
                args.extend([&starts_buf, &ends_buf, &qids_buf, &kids_buf]);
            }
            args.extend([&cos_buf, &sin_buf, &cos_buf, &sin_buf]);
            stream.run(load(&gpu, &emitted).launch(&args, &[&dq_buf, &dk_buf, &dv_buf], &[rime_runtime::Scalar::F32(sc_log2e)]).unwrap()).unwrap();
            assert_near(&format!("P1-8 {tag} dQ"), &values(&mut stream, &dq_buf), &want_dq, 0.05);
            assert_near(&format!("P1-8 {tag} dK"), &values(&mut stream, &dk_buf), &want_dk, 0.05);
            assert_near(&format!("P1-8 {tag} dV"), &values(&mut stream, &dv_buf), &want_dv, 0.05);
        }
    }
}

/// Emulated Blackwell `cta_group::2` Layout B (`M=128`) 128×128 single-pass backward (`D=256` Causal BHSD
/// and `D=128` GQA=4 SlidingWindow + softcap BSHD, non-multiple sequence lengths exercising OOB tails and
/// multi-tile iteration) matches FP64 reference across `dQ`, `dK`, and `dV`.
#[test]
fn blackwell_pair_128x128_single_pass_backward_matches_fp64() {
    let (gpu, mut stream, target_sm) = device();
    if !matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a) {
        return;
    }
    for (tag, hd, dv, layout, hq, hkv, sq, skv, mask, cap_opt) in [
        ("d256_causal_bhsd", 256usize, 256usize, AttentionLayout::Bhsd, 2usize, 2usize, 193usize, 193usize, AttentionMask::Causal, None),
        ("d128_full_bhsd", 128, 128, AttentionLayout::Bhsd, 2, 2, 260, 260, AttentionMask::Full, None),
        ("d128_causal_empty_kv_bhsd", 128, 128, AttentionLayout::Bhsd, 1, 1, 64, 192, AttentionMask::Causal, None),
        ("d128_gqa4_sw96_cap_bshd", 128, 128, AttentionLayout::Bshd, 4, 1, 193, 193, AttentionMask::SlidingWindow { window_size: 96 }, Some(15.0f64)),
    ] {
        let b = 1usize;
        let call = Call { layout, batch: b, heads: hq, kv_heads: hkv, queries: sq, keys: skv, width: hd, value_width: dv };
        let q_h = filled(b * sq * hq * hd, 31);
        let k_h = filled(b * skv * hkv * hd, 37);
        let v_h = filled(b * skv * hkv * dv, 41);
        let do_h = filled(b * sq * hq * dv, 43);
        let q_w = wide(&q_h);
        let k_w = wide(&k_h);
        let v_w = wide(&v_h);
        let do_w = wide(&do_h);
        let sees = move |_bi: usize, qi: usize, ki: usize| match mask {
            AttentionMask::Full => true,
            AttentionMask::Causal => ki <= qi,
            AttentionMask::SlidingWindow { window_size } => ki <= qi && qi < ki + (window_size as usize),
        };
        let reference = Reference {
            call,
            sees: &sees,
            initial: &|_, _, _| None,
            values: &v_w,
            value_heads_width: dv,
            bias: &|_, _, _, _| 0.0,
            fill: None,
            cap: cap_opt,
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (probs, want_out, want_lse) = reference.forward(&q_w, &k_w);
        let (along, [want_dq, want_dk, want_dv], _) = reference.backward([&q_w, &k_w], (&probs, &want_out), &do_w);
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_pair_bwd_{tag}"),
            target_sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 128,
            block_kv: 128,
            head_dim: hd as u32,
            value_dim: dv as u32,
            stages: if hd == 128 { 2 } else { 1 },
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: true,
            uses_pdl: false,
            mask,
            softcap: cap_opt.is_some(),
            gqa_ratio: (hq / hkv) as u32,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface { layout, heads: hq as u32, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        let emitted = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("pair bwd {tag}: {e}"));
        let q_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, hd), &q_h);
        let k_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, hd), &k_h);
        let v_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, dv), &v_h);
        let do_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, dv), &do_h);
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &want_lse.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &tail_of(&want_lse)).unwrap();
        let drow_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &along.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap();
        let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hq, sq, hd)).unwrap();
        let dk_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.dims(hkv, skv, hd), &vec![7.5f32; b * skv * hkv * hd]).unwrap();
        let dv_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.dims(hkv, skv, dv), &vec![-3.25f32; b * skv * hkv * dv]).unwrap();
        let mut scalars = vec![Scalar::F32((scale_of(hd) * std::f64::consts::LOG2_E) as f32)];
        if let Some(c) = cap_opt {
            scalars.push(Scalar::F32(c as f32));
        }
        stream
            .run(
                load(&gpu, &emitted)
                    .launch(&[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &drow_buf, &dq_buf], &[&dq_buf, &dk_buf, &dv_buf], &scalars)
                    .unwrap(),
            )
            .unwrap();
        let got_dk = values(&mut stream, &dk_buf);
        let got_dv = values(&mut stream, &dv_buf);
        assert_near(&format!("pair bwd {tag} dQ"), &values(&mut stream, &dq_buf), &want_dq, 0.05);
        assert_near(&format!("pair bwd {tag} dK"), &got_dk, &want_dk, 0.05);
        assert_near(&format!("pair bwd {tag} dV"), &got_dv, &want_dv, 0.05);
        let empty_start = sq.div_ceil(128) * 128;
        if mask == AttentionMask::Causal && empty_start < skv {
            // Keys past the last query's 128-token KV cluster belong to empty causal clusters (`!%p_acc_kv`)
            // and must overwrite the nonzero sentinels with exact 0.0.
            for bi in 0..b {
                for hi in 0..hkv {
                    for ki in empty_start..skv {
                        let k_off = match layout {
                            AttentionLayout::Bhsd => ((bi * hkv + hi) * skv + ki) * hd,
                            AttentionLayout::Bshd => ((bi * skv + ki) * hkv + hi) * hd,
                        };
                        let v_off = match layout {
                            AttentionLayout::Bhsd => ((bi * hkv + hi) * skv + ki) * dv,
                            AttentionLayout::Bshd => ((bi * skv + ki) * hkv + hi) * dv,
                        };
                        assert!(
                            got_dk[k_off..k_off + hd].iter().all(|&v| v == 0.0),
                            "pair bwd {tag} dK (b={bi}, h={hi}, k={ki}) must overwrite sentinel with exact 0.0"
                        );
                        assert!(
                            got_dv[v_off..v_off + dv].iter().all(|&v| v == 0.0),
                            "pair bwd {tag} dV (b={bi}, h={hi}, k={ki}) must overwrite sentinel with exact 0.0"
                        );
                    }
                }
            }
        }
    }

    // Non-zero `lse_tail` witness: uniform large logits `s = 2^24` across 2 identical keys yield
    // `lse = 2^24` (rounded f32) and `lse_tail = 1.0`, so `p = 2^((s - lse) - lse_tail) = 0.5`;
    // omitting `ptr_lse_tail` would double `dV` from `0.5 * sq` to `1.0 * sq`.
    {
        let (hd, sq, skv) = (128usize, 128usize, 2usize);
        let q_val = 256.0f32;
        let k_val = (1u32 << 24) as f32 / (hd as f32 * q_val);
        let q_buf = upload(&gpu, &mut stream, &sizes(&[1, sq, hd]), &vec![q_val; sq * hd]);
        let k_buf = upload(&gpu, &mut stream, &sizes(&[1, skv, hd]), &vec![k_val; skv * hd]);
        let v_buf = upload(&gpu, &mut stream, &sizes(&[1, skv, hd]), &vec![1.0; skv * hd]);
        let do_buf = upload(&gpu, &mut stream, &sizes(&[1, sq, hd]), &vec![1.0; sq * hd]);
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[1, sq]), &vec![(1u32 << 24) as f32; sq]).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[1, sq]), &vec![1.0f32; sq]).unwrap();
        let drow_buf = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, sq])).unwrap();
        let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, sq, hd])).unwrap();
        let dk_buf = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, skv, hd])).unwrap();
        let dv_buf = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, skv, hd])).unwrap();
        let spec = AttentionCodegenSpec {
            symbol: "rime_pair_bwd_lse_tail".into(),
            target_sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 128,
            block_kv: 128,
            head_dim: hd as u32,
            value_dim: hd as u32,
            stages: 2,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: true,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let em = emit_attention_ptx(&spec).unwrap();
        let sc = Scalar::F32(1.0f32);
        stream
            .run(load(&gpu, &em).launch(&[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &drow_buf, &dq_buf], &[&dq_buf, &dk_buf, &dv_buf], &[sc]).unwrap())
            .unwrap();
        let want_dv = vec![0.5 * sq as f64; skv * hd];
        assert_near("pair bwd lse_tail dV", &values(&mut stream, &dv_buf), &want_dv, 1e-2);

        // `output_only` singleton exact-zero witness: even with perturbed rounded `D = 99.0`,
        // `Causal` row 0 and `SlidingWindow(1)` must produce exact `0.0` `dQ`/`dK`.
        let bad_drow = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[1, sq]), &vec![99.0f32; sq]).unwrap();
        for (otag, omask) in [("causal_row0", AttentionMask::Causal), ("window1", AttentionMask::SlidingWindow { window_size: 1 })] {
            let dq_z = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, sq, hd])).unwrap();
            let dk_z = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, skv, hd])).unwrap();
            let dv_z = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, skv, hd])).unwrap();
            let ospec = AttentionCodegenSpec {
                symbol: format!("rime_pair_bwd_outonly_{otag}"),
                mask: omask,
                surface: AttentionSurface { output_only: true, ..AttentionSurface::default() },
                ..spec.clone()
            };
            let oem = emit_attention_ptx(&ospec).unwrap();
            stream
                .run(load(&gpu, &oem).launch(&[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &bad_drow, &dq_z], &[&dq_z, &dk_z, &dv_z], &[sc]).unwrap())
                .unwrap();
            let got_dq = values(&mut stream, &dq_z);
            assert!(got_dq[..hd].iter().all(|&x| x == 0.0), "pair bwd output_only {otag}: row 0 dQ must be exact 0");
            if omask == (AttentionMask::SlidingWindow { window_size: 1 }) {
                assert!(got_dq.iter().all(|&x| x == 0.0), "pair bwd output_only window=1: all dQ must be exact 0");
                assert!(values(&mut stream, &dk_z).iter().all(|&x| x == 0.0), "pair bwd output_only window=1: all dK must be exact 0");
            }
        }
    }
}

/// Emulated Blackwell `split_kv_d256` (`3xK + 2xV`, `lookahead=2`) and `fwd_sparse_meta` (SMEM `v_bits`/`v_kids`/
/// `v_uni` + unified 64-bit visibility mask) match FP64 truth across dense multi-wrap tiles, sparse skipped tiles,
/// uniform-doc tiles, mixed-doc boundary tiles, all-masked rows, sinks, causal, and sliding window masks.
#[test]
fn blackwell_split_kv_d256_and_fwd_sparse_meta_match_fp64() {
    let (gpu, mut stream, target_sm) = device();
    if !matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a) {
        return;
    }
    let (b, hq, hkv, sq, skv) = (1usize, 4usize, 1usize, 325usize, 325usize);
    let words = skv.div_ceil(32);
    // Construct rich sparse geometry: tile 0 (0..64) uniform doc 0, tile 1 (64..128) completely skipped by bits,
    // tile 2 (128..192) mixed doc boundary (0 -> 1 at key 160), tile 3 (192..256) uniform doc 1,
    // tile 4 (256..320) uniform doc 1 (triggers 3xK + 2xV ring wraps on bid_q=2!), tile 5 (320..325) OOB tail.
    let mut starts_h = vec![0i32; sq];
    let mut ends_h = vec![skv as i32; sq];
    let mut qids_h = vec![0i32; sq];
    let mut kids_h = vec![0i32; skv];
    let mut bits_h = vec![0i32; words * sq];
    for (ki, slot) in kids_h.iter_mut().enumerate() {
        *slot = if ki < 160 { 0 } else { 1 };
    }
    for qi in 0..sq {
        qids_h[qi] = if qi < 70 { 0 } else { 1 };
        // Row 5 is all-masked via empty span; row 130 has a narrow span cutting inside tiles.
        if qi == 5 {
            starts_h[qi] = 200;
            ends_h[qi] = 200;
        } else if qi == 130 {
            starts_h[qi] = 135;
            ends_h[qi] = 310;
        } else {
            starts_h[qi] = 3;
            ends_h[qi] = skv as i32;
        }
        for ki in 0..skv {
            // Skip entire tile 1 (64..128) for all queries, and pattern-mask individual keys elsewhere.
            if (64..128).contains(&ki) {
                continue;
            }
            if ((qi * 7 + ki * 13) % 5) != 0 {
                bits_h[(ki / 32) * sq + qi] |= 1i32 << (ki % 32);
            }
        }
    }

    for (tag, hd, stages, mask, with_spans, with_sinks) in [
        ("d256_dense_causal", 256usize, 2u32, AttentionMask::Causal, false, false),
        ("d256_sparse_causal_sinks", 256, 2, AttentionMask::Causal, true, true),
        ("d128_sparse_sw192", 128, 3, AttentionMask::SlidingWindow { window_size: 192 }, true, false),
    ] {
        let layout = if with_spans { AttentionLayout::Bshd } else { AttentionLayout::Bhsd };
        let call = Call { layout, batch: b, heads: hq, kv_heads: hkv, queries: sq, keys: skv, width: hd, value_width: hd };
        let q_h = filled(b * sq * hq * hd, 53);
        let k_h = filled(b * skv * hkv * hd, 59);
        let v_h = filled(b * skv * hkv * hd, 61);
        let sinks_h: Vec<f32> = (0..hq).map(|h| -0.5 + 0.3 * (h as f32)).collect();
        let q_w = wide(&q_h);
        let k_w = wide(&k_h);
        let v_w = wide(&v_h);
        let (starts_c, ends_c, qids_c, kids_c, bits_c) =
            (starts_h.clone(), ends_h.clone(), qids_h.clone(), kids_h.clone(), bits_h.clone());
        let sees = move |_: usize, qi: usize, ki: usize| {
            let m_ok = match mask {
                AttentionMask::Full => true,
                AttentionMask::Causal => ki <= qi,
                AttentionMask::SlidingWindow { window_size } => ki <= qi && qi < ki + (window_size as usize),
            };
            if !m_ok {
                return false;
            }
            if !with_spans {
                return true;
            }
            let in_run = (ki as i32) >= starts_c[qi] && (ki as i32) < ends_c[qi];
            let id_ok = kids_c[ki] == qids_c[qi];
            let bit_ok = ((bits_c[(ki / 32) * sq + qi] as u32) >> (ki % 32)) & 1 != 0;
            in_run && id_ok && bit_ok
        };
        let sinks_c = sinks_h.clone();
        let initial = move |_: usize, hi: usize, _: usize| -> Start {
            with_sinks.then(|| (f64::from(sinks_c[hi]), 1.0, vec![0.0; hd]))
        };
        let reference = Reference {
            call, sees: &sees, initial: &initial, values: &v_w, value_heads_width: hd,
            bias: &|_, _, _, _| 0.0, fill: None, cap: None, drop: &|_, _, _, _| 1.0, scales: &|_, _, _, _| 1.0, rounds: None,
        };
        let (_, want_out, want_lse) = reference.forward(&q_w, &k_w);
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_qsa_fwd_{tag}"),
            target_sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 128,
            block_kv: 64,
            head_dim: hd as u32,
            value_dim: hd as u32,
            stages,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask,
            softcap: false,
            gqa_ratio: (hq / hkv) as u32,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface {
                layout,
                heads: hq as u32,
                spans: with_spans.then_some(KeySpans { runs: 1, ids: true, bits: true }),
                sinks: with_sinks.then_some(Sinks::Head),
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        };
        let emitted = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("qsa fwd {tag}: {e}"));
        let q_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, hd), &q_h);
        let k_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, hd), &k_h);
        let v_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, hd), &v_h);
        let sinks_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[hq]), &sinks_h).unwrap();
        let starts_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &starts_h).unwrap();
        let ends_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &ends_h).unwrap();
        let qids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &qids_h).unwrap();
        let kids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, skv]), &kids_h).unwrap();
        let bits_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, words, sq]), &bits_h).unwrap();
        let out_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.dims(hq, sq, hd), &vec![f32::NAN; b * sq * hq * hd]).unwrap();
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &vec![f32::NAN; b * hq * sq]).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &vec![f32::NAN; b * hq * sq]).unwrap();
        let mut args: Vec<&Tensor> = vec![&q_buf, &k_buf, &v_buf];
        if with_spans {
            args.extend([&starts_buf, &ends_buf, &qids_buf, &kids_buf, &bits_buf]);
        }
        if with_sinks {
            args.push(&sinks_buf);
        }
        let sc = Scalar::F32((scale_of(hd) * std::f64::consts::LOG2_E) as f32);
        stream.run(load(&gpu, &emitted).launch(&args, &[&out_buf, &lse_buf, &tail_buf], &[sc]).unwrap()).unwrap();
        assert_near(&format!("qsa fwd {tag} O"), &values(&mut stream, &out_buf), &laid(call, &want_out, hd), 0.03);
        let got_lse = values(&mut stream, &lse_buf);
        for (i, (&g, &w)) in got_lse.iter().zip(want_lse.iter()).enumerate() {
            if w.is_infinite() && w.is_sign_negative() {
                assert!(g.is_infinite() && g.is_sign_negative(), "qsa fwd {tag} LSE[{i}] expected -inf got {g}");
            } else {
                assert!((f64::from(g) - w).abs() < 2e-2 * w.abs().max(1.0), "qsa fwd {tag} LSE[{i}] got={g} want={w}");
            }
        }
    }
}

/// Emulated GPU FP64 witness for `rime.indexer_scores`: dense BF16 prefill (`S=64, H=8, D=64`) with `live`
/// fast-skip + `offset` + sliced `chunk`, and head-packed F16 decode (`S=1, H=8, D=128`) over a paged pool.
#[test]
fn indexer_scores_dense_paged_and_decode_match_fp64() {
    use rime_ptx::codegen::attention::indexer::{
        IndexerIntKind, IndexerOffset, IndexerPages, IndexerScoresSpec, emit_indexer_scores_ptx_with_facts,
    };
    use rime_ptx::codegen::legalize::NvidiaTargetFacts;

    let (gpu, mut stream, target_sm) = device();
    let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let cases = [
        ("prefill_dense_bf16", MmaDType::Bf16, 2usize, 64usize, 8usize, 64usize, 192usize, 160usize, None, &[16i32][..]),
        // 128-row paged prefill (`D=128`, `H=8`): exercises native `tcgen05` (Blackwell) and `wgmma` (Hopper) 128x128 K-resident with per-row offsets.
        ("prefill_paged_128x128_bf16", MmaDType::Bf16, 2, 132, 8, 128, 160, 144, Some((2usize, 16usize)), &[4, 24]),
        // Non-divisible `per=6, size=32` (`entries/page = ceil(32/6) = 6`): runs cross page boundaries with per-row offsets (incl. negative & skip).
        ("decode_paged_f16", MmaDType::F16, 4, 1, 8, 128, 120, 112, Some((6usize, 32usize)), &[-2, 0, 8, 120]),
    ];
    for &(tag, dtype, b, sq, hq, d, total, chunk, page_cfg, offsets) in &cases {
        let paged = page_cfg.map(|(per, size)| {
            let page_size = size.div_ceil(per);
            let max_pages = (total * per).div_ceil(size);
            IndexerPages {
                num_pages: (b * max_pages + 1) as u32,
                page_size: page_size as u32,
                max_pages: max_pages as u32,
                per: per as u32,
                size: size as u32,
                table_kind: IndexerIntKind::S32,
            }
        });
        let per_row_off = offsets.len() == b && b > 1;
        let off_spec = if per_row_off {
            IndexerOffset::per_row(IndexerIntKind::S32)
        } else {
            IndexerOffset::broadcast(IndexerIntKind::S32)
        };
        let spec = IndexerScoresSpec::new(
            target_sm,
            dtype,
            (b as u32, sq as u32, hq as u32, d as u32),
            (total as u32, chunk as u32),
            paged,
            (Some(IndexerIntKind::S32), Some(off_spec), false),
        );
        let emitted = emit_indexer_scores_ptx_with_facts(spec, facts).unwrap();
        let scale = 0.125f32;
        let q_h: Vec<f32> = (0..b * sq * hq * d).map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.125).collect();
        let q_buf = upload_as(&gpu, &mut stream, &sizes(&[b, sq, hq, d]), &q_h, dtype);
        let live_h: Vec<i32> = (0..b).map(|r| if r == 0 { 12 } else { (total - 9 * r) as i32 }).collect();
        let live_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b]), &live_h).unwrap();
        let off_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[offsets.len()]), offsets).unwrap();
        let out_buf = gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[b, sq, chunk]), &vec![f32::NAN; b * sq * chunk]).unwrap();

        let dense_k: Vec<f32>;
        let k_buf: Tensor;
        let tbl_buf: Option<Tensor>;
        if let Some(p) = paged {
            let (np, ps, mp) = (p.num_pages as usize, p.page_size as usize, p.max_pages as usize);
            let pool_h: Vec<f32> = (0..np * ps * d).map(|i| (((i * 19 + 3) % 15) as f32 - 7.0) * 0.125).collect();
            let mut tbl_h = vec![0i32; b * mp];
            for r in 0..b {
                for c in 0..mp {
                    tbl_h[r * mp + c] = (r * mp + (mp - 1 - c) + 1) as i32;
                }
            }
            let mut dk = vec![0.0f32; b * total * d];
            for r in 0..b {
                for t in 0..total {
                    let owning = t * p.per as usize + p.per as usize - 1;
                    let col = owning / p.size as usize;
                    let ipg = (owning % p.size as usize) / p.per as usize;
                    let pg = tbl_h[r * mp + col] as usize;
                    dk[(r * total + t) * d..(r * total + t + 1) * d]
                        .copy_from_slice(&pool_h[(pg * ps + ipg) * d..(pg * ps + ipg + 1) * d]);
                }
            }
            dense_k = dk;
            k_buf = upload_as(&gpu, &mut stream, &sizes(&[np, ps, d]), &pool_h, dtype);
            tbl_buf = Some(gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, mp]), &tbl_h).unwrap());
        } else {
            dense_k = (0..b * total * d).map(|i| (((i * 19 + 3) % 15) as f32 - 7.0) * 0.125).collect();
            k_buf = upload_as(&gpu, &mut stream, &sizes(&[b, total, d]), &dense_k, dtype);
            tbl_buf = None;
        }
        let mut args: Vec<&Tensor> = vec![&q_buf, &k_buf];
        if let Some(ref tb) = tbl_buf {
            args.push(tb);
        }
        args.extend([&live_buf, &off_buf]);
        stream.run(load(&gpu, &emitted).launch(&args, &[&out_buf], &[Scalar::F32(scale)]).unwrap()).unwrap();
        let got = values(&mut stream, &out_buf);
        let mut want = vec![0.0f64; b * sq * chunk];
        for r in 0..b {
            let row_off = if per_row_off { i64::from(offsets[r]) } else { i64::from(offsets[0]) };
            for s in 0..sq {
                for lk in 0..chunk {
                    let key = row_off + lk as i64;
                    if key < 0 || key >= total as i64 || key >= i64::from(live_h[r]) {
                        let actual = got[(r * sq + s) * chunk + lk];
                        assert_eq!(actual, 0.0, "{tag}: OOB r={r} s={s} lk={lk} must be exact 0.0, got {actual}");
                        continue;
                    }
                    let ku = key as usize;
                    let mut acc = 0.0f64;
                    for h in 0..hq {
                        let mut dot = 0.0f64;
                        for c in 0..d {
                            dot += f64::from(q_h[(((r * sq + s) * hq + h) * d) + c])
                                * f64::from(dense_k[(r * total + ku) * d + c]);
                        }
                        if dot > 0.0 {
                            acc += dot;
                        }
                    }
                    want[(r * sq + s) * chunk + lk] = acc * f64::from(scale);
                }
            }
        }
        assert_near(&format!("indexer_scores {tag}"), &got, &want, 0.02);
    }
}

/// Behavioral witness for precomputed per-row sparse `output_only` support (`emit_attention_row_support_ptx` +
/// `AttentionSurface::precomputed_support = true`): verifies exact singleton `dQ = dK = 0` and FP64-accurate
/// multi-key gradients across late-starting packed documents, `spans.bits` with empty words and partial word edges,
/// overlapping `runs = 2` hitting one vs two distinct keys, and `[B, Hq, K]` per-head `key_id_heads`.
#[test]
fn precomputed_row_support_sparse_output_only_backward_matches_fp64() {
    let (gpu, mut stream, target_sm) = device();
    if !matches!(target_sm, TargetSm::Sm90a | TargetSm::Sm100a | TargetSm::Sm103a) {
        return;
    }
    let (b, hq, hkv, sq, skv, d) = (1usize, 4usize, 2usize, 192usize, 192usize, 64usize);
    let words = skv.div_ceil(32);
    let q_h: Vec<f32> = (0..b * sq * hq * d).map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.08).collect();
    let k_h: Vec<f32> = (0..b * skv * hkv * d).map(|i| (((i * 19 + 3) % 15) as f32 - 7.0) * 0.08).collect();
    let v_h: Vec<f32> = (0..b * skv * hkv * d).map(|i| (((i * 13 + 7) % 11) as f32 - 5.0) * 0.08).collect();
    let do_h: Vec<f32> = (0..b * sq * hq * d).map(|i| (((i * 23 + 11) % 19) as f32 - 9.0) * 0.08).collect();
    let call = Call {
        layout: AttentionLayout::Bshd, batch: b, heads: hq, kv_heads: hkv,
        queries: sq, keys: skv, width: d, value_width: d,
    };
    let bhsd = |buf: &[f32], heads: usize, rows: usize| -> Vec<f64> {
        let mut out = vec![0.0; b * heads * rows * d];
        for bi in 0..b {
            for t in 0..rows {
                for h in 0..heads {
                    for c in 0..d {
                        out[((bi * heads + h) * rows + t) * d + c] =
                            f64::from(buf[((bi * rows + t) * heads + h) * d + c]);
                    }
                }
            }
        }
        out
    };
    let (q64, k64, v64, do64) = (bhsd(&q_h, hq, sq), bhsd(&k_h, hkv, skv), bhsd(&v_h, hkv, skv), bhsd(&do_h, hq, sq));
    let q_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, d), &q_h);
    let k_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, d), &k_h);
    let v_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, d), &v_h);
    let do_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, d), &do_h);
    let sc = Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32);

    let kv_call = Call { heads: hkv, queries: skv, ..call };
    // Verify all three `emit_attention_row_support_ptx` execution paths against FP64:
    // (1) `ids + bits` (`runs=2`, per-head `[B, Hq, K]` doc IDs, empty bitmask word),
    // (2) `bits`-only (`runs=2`, overlapping single-bit singleton vs multi-bit rows, empty bitmask word),
    // (3) intervals-only (`runs=2`, overlapping singleton `[3,4) U [3,4)` vs distinct `[3,4) U [160,161)`).
    let cases = [
        ("ids_bits", KeySpans { runs: 2, ids: true, bits: true }, Some(hq as u32)),
        ("bits_only", KeySpans { runs: 2, ids: false, bits: true }, None),
        ("runs_only", KeySpans { runs: 2, ids: false, bits: false }, None),
    ];
    for (tag, spans, kid_heads) in cases {
        let mut starts_h = vec![0i32; b * sq * 2];
        let mut ends_h = vec![skv as i32; b * sq * 2];
        let mut qids_h = vec![0i32; b * sq];
        let mut kids_h = vec![0i32; b * hq * skv];
        let mut bits_h = vec![0i32; b * words * sq];
        for qi in 0..sq {
            if !spans.ids && !spans.bits {
                // Singleton rows q<160: run 0 & run 1 both cover [3, 4); q>=160 adds distinct key 160 in run 1.
                starts_h[qi * 2] = 3;
                ends_h[qi * 2] = 4;
                starts_h[qi * 2 + 1] = if qi < 160 { 3 } else { 160 };
                ends_h[qi * 2 + 1] = if qi < 160 { 4 } else { 161 };
            } else {
                // Overlapping runs: run 0 covers [3, skv), run 1 covers [160, skv) (overlaps run 0 on key 160).
                starts_h[qi * 2] = 3;
                ends_h[qi * 2] = skv as i32;
                starts_h[qi * 2 + 1] = 160;
                ends_h[qi * 2 + 1] = skv as i32;
            }
            qids_h[qi] = if qi < 160 { 0 } else { 1 };
            for w in 0..words {
                // Word 2 (keys 64..95) completely zeroed to exercise empty-word skip; bits-only isolates key 160 on q==160.
                bits_h[w * sq + qi] = if !spans.ids && qi == 160 {
                    if w == 5 { 0b01 } else { 0 }
                } else if w == 2 {
                    0
                } else {
                    0x5555_5555u32 as i32
                };
            }
            if spans.ids || qi != 160 {
                bits_h[5 * sq + qi] |= 0b11;
            }
        }
        for h in 0..hq {
            for ki in 0..skv {
                kids_h[h * skv + ki] = if ki < 160 {
                    0
                } else if h == 0 && ki == 161 {
                    2
                } else {
                    1
                };
            }
        }
        let vis = |h: usize, qi: usize, ki: usize| -> bool {
            if ki > qi {
                return false;
            }
            let in_r0 = ki >= starts_h[qi * 2] as usize && ki < ends_h[qi * 2] as usize;
            let in_r1 = ki >= starts_h[qi * 2 + 1] as usize && ki < ends_h[qi * 2 + 1] as usize;
            if !(in_r0 || in_r1) {
                return false;
            }
            if spans.bits && ((bits_h[(ki / 32) * sq + qi] as u32) >> (ki % 32)) & 1 == 0 {
                return false;
            }
            !spans.ids || kids_h[h * skv + ki] == qids_h[qi]
        };
        let mut want_lse = vec![0.0f64; b * hq * sq];
        let mut want_drow = vec![0.0f64; b * hq * sq];
        let mut want_dq = vec![0.0f64; b * hq * sq * d];
        let mut want_dk = vec![0.0f64; b * hkv * skv * d];
        let mut want_dv = vec![0.0f64; b * hkv * skv * d];
        let mut row_single = vec![false; b * hq * sq];
        for h in 0..hq {
            let kh = h / (hq / hkv);
            for qi in 0..sq {
                let mut scores = vec![f64::NEG_INFINITY; skv];
                let mut n_vis = 0usize;
                for ki in 0..skv {
                    if vis(h, qi, ki) {
                        n_vis += 1;
                        let mut dot = 0.0;
                        for c in 0..d {
                            dot += q64[(h * sq + qi) * d + c] * k64[(kh * skv + ki) * d + c];
                        }
                        scores[ki] = dot * scale_of(d);
                    }
                }
                row_single[h * sq + qi] = n_vis <= 1;
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if m.is_infinite() {
                    want_lse[h * sq + qi] = f64::NEG_INFINITY;
                    continue;
                }
                let exps: Vec<f64> = scores.iter().map(|&s| if s.is_finite() { (s - m).exp() } else { 0.0 }).collect();
                let sum: f64 = exps.iter().sum();
                want_lse[h * sq + qi] = (m + sum.ln()) * std::f64::consts::LOG2_E;
                let mut drow = 0.0;
                for c in 0..d {
                    let mut o = 0.0;
                    for ki in 0..skv {
                        o += (exps[ki] / sum) * v64[(kh * skv + ki) * d + c];
                    }
                    drow += o * do64[(h * sq + qi) * d + c];
                }
                // Perturb `D` on singletons to prove `output_only` reads `ptr_row_support` and zeroes `dQ`/`dK`.
                want_drow[h * sq + qi] = if row_single[h * sq + qi] { drow + 0.25 } else { drow };
                for ki in 0..skv {
                    let p = exps[ki] / sum;
                    if p == 0.0 {
                        continue;
                    }
                    let mut dp = 0.0;
                    for c in 0..d {
                        let dv_c = do64[(h * sq + qi) * d + c];
                        want_dv[(kh * skv + ki) * d + c] += p * dv_c;
                        dp += dv_c * v64[(kh * skv + ki) * d + c];
                    }
                    let ds = if row_single[h * sq + qi] { 0.0 } else { p * (dp - drow) * scale_of(d) };
                    for c in 0..d {
                        want_dq[(h * sq + qi) * d + c] += ds * k64[(kh * skv + ki) * d + c];
                        want_dk[(kh * skv + ki) * d + c] += ds * q64[(h * sq + qi) * d + c];
                    }
                }
            }
        }
        let scan_em = emit_attention_row_support_ptx(AttentionMask::Causal, spans, kid_heads, hq as u32, target_sm).unwrap();
        let bwd_spec = AttentionCodegenSpec {
            symbol: format!("rime_test_precomputed_support_bwd_{tag}"), target_sm,
            direction: AttentionDirection::BackwardDkvDq, dtype: MmaDType::Bf16,
            block_q: 64, block_kv: 64, head_dim: d as u32, value_dim: d as u32, stages: 2,
            cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false, uses_pdl: false,
            mask: AttentionMask::Causal, softcap: false, gqa_ratio: (hq / hkv) as u32, swizzle: SwizzleMode::B128,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd, heads: hq as u32, spans: Some(spans),
                key_id_heads: kid_heads, output_only: true, precomputed_support: true,
                ..AttentionSurface::default()
            },
            kv_splits: 1, packed_heads: 1,
        };
        let bwd_em = emit_attention_ptx(&bwd_spec).unwrap();
        let scan_k = load(&gpu, &scan_em);
        let bwd_k = load(&gpu, &bwd_em);
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &want_lse.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &tail_of(&want_lse)).unwrap();
        let drow_buf = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &want_drow.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap();
        let starts_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq, 2]), &starts_h).unwrap();
        let ends_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq, 2]), &ends_h).unwrap();
        let qids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &qids_h).unwrap();
        let kids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, hq, skv]), &kids_h).unwrap();
        let bits_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, words, sq]), &bits_h).unwrap();
        let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hq, sq, d)).unwrap();
        let dk_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hkv, skv, d)).unwrap();
        let dv_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hkv, skv, d)).unwrap();
        let mut step = Step::new();
        let mut span_args = vec![step.tensor(&starts_buf), step.tensor(&ends_buf)];
        if spans.ids {
            span_args.push(step.tensor(&qids_buf));
            span_args.push(step.tensor(&kids_buf));
        }
        if spans.bits {
            span_args.push(step.tensor(&bits_buf));
        }
        let mut bwd_args = vec![
            step.tensor(&q_buf), step.tensor(&k_buf), step.tensor(&v_buf), step.tensor(&do_buf),
            step.tensor(&lse_buf), step.tensor(&tail_buf), step.tensor(&drow_buf), step.tensor(&dq_buf),
        ];
        bwd_args.extend_from_slice(&span_args);
        let bwd_rets = [step.tensor(&dq_buf), step.tensor(&dk_buf), step.tensor(&dv_buf)];
        let h_eff = usize::try_from(bwd_spec.surface.support_heads()).unwrap();
        let support_ws = step.workspace(BufferDType::U32, &[(b * h_eff * sq) as u64]).unwrap();
        step.zero(support_ws).unwrap();
        let scan_scalars = if spans.ids { vec![] } else { vec![Scalar::U32(skv as u32)] };
        step.launch_with_scratch(&scan_k, &span_args, &[], &[(support_ws, 0)], &scan_scalars).unwrap();
        step.launch_with_scratch(&bwd_k, &bwd_args, &bwd_rets, &[(support_ws, 0)], &[sc]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        let got_dq = values(&mut stream, &dq_buf);
        let got_dk = values(&mut stream, &dk_buf);
        let got_dv = values(&mut stream, &dv_buf);
        for h in 0..hq {
            for qi in 0..sq {
                if row_single[h * sq + qi] {
                    for c in 0..d {
                        let v = got_dq[(qi * hq + h) * d + c];
                        assert_eq!(v, 0.0, "{tag}: singleton row h={h} q={qi} c={c} must produce exact 0 dQ, got {v}");
                    }
                }
            }
        }
        assert_near(&format!("row_support {tag} dQ"), &got_dq, &laid(call, &want_dq, d), 0.03);
        assert_near(&format!("row_support {tag} dK"), &got_dk, &laid(kv_call, &want_dk, d), 0.03);
        assert_near(&format!("row_support {tag} dV"), &got_dv, &laid(kv_call, &want_dv, d), 0.03);
    }
}

/// Emulated GPU FP64 witness for Blackwell sparse GQA `packed_heads = 8` (`Forward` `fwd_sparse_meta` +
/// two-pass `BackwardDq` + `BackwardDkvDq` at `D=256`, `block_q=128`, `block_kv=64`) and Blackwell
/// `cta_group::2` `256x128 D=256` `3K+2V` forward (`lookahead=2` + causal cluster-Q reversal).
#[test]
fn blackwell_packed_sparse_gqa_and_pair_d256_3k2v_match_fp64() {
    let (gpu, mut stream, target_sm) = device();
    if !matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a) {
        return;
    }

    // 1. Sparse GQA=8 (`packed_heads=8`) Forward + 2-pass Backward (`dQ` + `dKV`) at `D=256`, `spans.bits + ids`,
    //    across 2 KV groups (`Hq=16, Hkv=2`) with reachable late word 4 (`keys 128..159`), empty skipped middle
    //    KV tile (`keys 64..127`), query-varying bitmasks (validating `local_q / packed_heads` routing), and
    //    end-to-end forward `lse_buf`/`tail_buf` verification + consumption in backward.
    let (b, hq, hkv, sq, skv, d) = (1usize, 16usize, 2usize, 160usize, 192usize, 256usize);
    let words = skv.div_ceil(32);
    let q_h = filled(b * sq * hq * d, 3);
    let k_h = filled(b * skv * hkv * d, 5);
    let v_h = filled(b * skv * hkv * d, 7);
    let do_h = filled(b * sq * hq * d, 11);
    let call = Call { layout: AttentionLayout::Bshd, batch: b, heads: hq, kv_heads: hkv, queries: sq, keys: skv, width: d, value_width: d };
    let (q64, k64, v64, do64) = (wide(&q_h), wide(&k_h), wide(&v_h), wide(&do_h));
    let starts_h = vec![0i32; b * sq];
    let ends_h = vec![skv as i32; b * sq];
    let doc_of = |pos: usize| if pos < 20 { 0 } else if pos < 140 { 1 } else { 2 };
    let qids_h: Vec<i32> = (0..sq).map(doc_of).collect();
    let kids_h: Vec<i32> = (0..skv).map(doc_of).collect();
    let mut bits_h = vec![0i32; b * words * sq];
    for qi in 0..sq {
        // Vary bitmasks per query token across word 0 (`0..31`) and reachable word 4 (`128..159`) while
        // leaving words 1..3 (`32..127`, covering the entire middle KV tile `64..127`) completely empty.
        let m0 = 0x5555_5555u32.rotate_left((qi % 4) as u32) | 0x0010_0001;
        bits_h[qi] = m0 as i32;
        if qi >= 128 {
            let m4 = 0x0f0f_0f0fu32.rotate_left((qi % 4) as u32) | 0x0001_0001;
            bits_h[4 * sq + qi] = m4 as i32;
        }
    }
    let (qids_c, kids_c, bits_c) = (qids_h.clone(), kids_h.clone(), bits_h.clone());
    let sees = move |_: usize, qi: usize, ki: usize| -> bool {
        ki <= qi && kids_c[ki] == qids_c[qi] && (((bits_c[(ki / 32) * sq + qi] as u32) >> (ki % 32)) & 1 != 0)
    };
    let reference = Reference {
        call,
        sees: &sees,
        initial: &|_, _, _| None,
        values: &v64,
        value_heads_width: d,
        bias: &|_, _, _, _| 0.0,
        fill: None,
        cap: None,
        drop: &|_, _, _, _| 1.0,
        scales: &|_, _, _, _| 1.0,
        rounds: None,
    };
    let (weights, want_out, want_lse) = reference.forward(&q64, &k64);
    let (want_d, want_grads, _) = reference.backward([&q64, &k64], (&weights, &want_out), &do64);

    let q_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, d), &q_h);
    let k_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, d), &k_h);
    let v_buf = upload(&gpu, &mut stream, &call.dims(hkv, skv, d), &v_h);
    let do_buf = upload(&gpu, &mut stream, &call.dims(hq, sq, d), &do_h);
    let starts_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &starts_h).unwrap();
    let ends_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &ends_h).unwrap();
    let qids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, sq]), &qids_h).unwrap();
    let kids_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, skv]), &kids_h).unwrap();
    let bits_buf = gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[b, words, sq]), &bits_h).unwrap();
    let sc = Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32);
    let base_surf = AttentionSurface {
        layout: AttentionLayout::Bshd,
        heads: hq as u32,
        spans: Some(KeySpans { runs: 1, ids: true, bits: true }),
        ..AttentionSurface::default()
    };
    let make_packed_spec = |sym: &str, direction, block_q, surface| AttentionCodegenSpec {
        symbol: sym.into(), target_sm, direction, dtype: MmaDType::Bf16, block_q, block_kv: 64,
        head_dim: d as u32, value_dim: d as u32, stages: 2, cluster_ctas: 1, allow_nonportable_cluster: false,
        uses_cta_group_2: false, uses_pdl: false, mask: AttentionMask::Causal, softcap: false,
        gqa_ratio: (hq / hkv) as u32, swizzle: SwizzleMode::B128, surface, kv_splits: 1,
        packed_heads: (hq / hkv) as u32,
    };

    let fwd_em = emit_attention_ptx(&make_packed_spec(
        "packed_qsa_fwd",
        AttentionDirection::Forward,
        128,
        AttentionSurface { narrow_output: true, ..base_surf },
    ))
    .unwrap();
    let out_buf = gpu.zeros(&mut stream, BufferDType::Bf16, &call.dims(hq, sq, d)).unwrap();
    let lse_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
    let tail_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
    stream
        .run(
            load(&gpu, &fwd_em)
                .launch(
                    &[&q_buf, &k_buf, &v_buf, &starts_buf, &ends_buf, &qids_buf, &kids_buf, &bits_buf],
                    &[&out_buf, &lse_buf, &tail_buf],
                    &[sc],
                )
                .unwrap(),
        )
        .unwrap();
    assert_near("packed_qsa_fwd O", &values(&mut stream, &out_buf), &laid(call, &want_out, d), 0.03);
    let got_lse = values(&mut stream, &lse_buf);
    for (i, (&g, &w)) in got_lse.iter().zip(want_lse.iter()).enumerate() {
        if w.is_infinite() && w.is_sign_negative() {
            assert!(g.is_infinite() && g.is_sign_negative(), "packed_qsa_fwd LSE[{i}] expected -inf got {g}");
        } else {
            assert!((f64::from(g) - w).abs() < 2e-2 * w.abs().max(1.0), "packed_qsa_fwd LSE[{i}] got={g} want={w}");
        }
    }

    let d_in = gpu.from_host(&mut stream, BufferDType::F32, &call.stats(), &want_d.iter().map(|&x| x as f32).collect::<Vec<_>>()).unwrap();
    let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hq, sq, d)).unwrap();
    let dk_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hkv, skv, d)).unwrap();
    let dv_buf = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(hkv, skv, d)).unwrap();
    let sep_surf = AttentionSurface { separate_dq: true, ..base_surf };
    let dq_em = emit_attention_ptx(&make_packed_spec("packed_qsa_dq", AttentionDirection::BackwardDq, 64, sep_surf)).unwrap();
    let dkv_em = emit_attention_ptx(&make_packed_spec("packed_qsa_dkv", AttentionDirection::BackwardDkvDq, 64, sep_surf)).unwrap();
    stream
        .run(
            load(&gpu, &dq_em)
                .launch(
                    &[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &d_in, &starts_buf, &ends_buf, &qids_buf, &kids_buf, &bits_buf],
                    &[&dq_buf],
                    &[sc],
                )
                .unwrap(),
        )
        .unwrap();
    stream
        .run(
            load(&gpu, &dkv_em)
                .launch(
                    &[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &d_in, &starts_buf, &ends_buf, &qids_buf, &kids_buf, &bits_buf],
                    &[&dk_buf, &dv_buf],
                    &[sc],
                )
                .unwrap(),
        )
        .unwrap();
    assert_near("packed_qsa_bwd dQ", &values(&mut stream, &dq_buf), &want_grads[0], 0.03);
    assert_near("packed_qsa_bwd dK", &values(&mut stream, &dk_buf), &want_grads[1], 0.03);
    assert_near("packed_qsa_bwd dV", &values(&mut stream, &dv_buf), &want_grads[2], 0.03);

    // 2. Blackwell `cta_group::2` `256x128 D=256` `3K+2V` (`225 KiB`, `lookahead=2`) Causal & Full forward.
    let p_call = Call { layout: AttentionLayout::Bhsd, batch: 1, heads: 2, kv_heads: 2, queries: 300, keys: 400, width: 256, value_width: 256 };
    let pq = filled(2 * 300 * 256, 13);
    let pk = filled(2 * 400 * 256, 17);
    let pv = filled(2 * 400 * 256, 19);
    let pq_b = upload(&gpu, &mut stream, &sizes(&[2, 300, 256]), &pq);
    let pk_b = upload(&gpu, &mut stream, &sizes(&[2, 400, 256]), &pk);
    let pv_b = upload(&gpu, &mut stream, &sizes(&[2, 400, 256]), &pv);
    let (pq64, pk64, pv64) = (wide(&pq), wide(&pk), wide(&pv));
    for mask in [AttentionMask::Causal, AttentionMask::Full] {
        let sees_p = move |_: usize, qi: usize, ki: usize| mask == AttentionMask::Full || ki <= qi;
        let pref = Reference {
            call: p_call,
            sees: &sees_p,
            initial: &|_, _, _| None,
            values: &pv64,
            value_heads_width: 256,
            bias: &|_, _, _, _| 0.0,
            fill: None,
            cap: None,
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (_, p_want_o, p_want_lse) = pref.forward(&pq64, &pk64);
        let p_spec = AttentionCodegenSpec {
            symbol: format!("pair_d256_3k2v_{mask:?}").replace(' ', ""),
            target_sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: 256,
            block_kv: 128,
            head_dim: 256,
            value_dim: 256,
            stages: 2,
            cluster_ctas: 2,
            allow_nonportable_cluster: false,
            uses_cta_group_2: true,
            uses_pdl: false,
            mask,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface { narrow_output: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        };
        let p_em = emit_attention_ptx(&p_spec).unwrap();
        assert_eq!(
            p_em.smem_bytes,
            225 * 1024,
            "256x128 D=256 pair forward must select the 3K+2V ring"
        );
        let po = gpu.zeros(&mut stream, BufferDType::Bf16, &sizes(&[2, 300, 256])).unwrap();
        let pl = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[2, 300])).unwrap();
        let pt = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[2, 300])).unwrap();
        stream.run(load(&gpu, &p_em).launch(&[&pq_b, &pk_b, &pv_b], &[&po, &pl, &pt], &[sc]).unwrap()).unwrap();
        assert_near(&format!("pair_d256_3k2v {mask:?} O"), &values(&mut stream, &po), &p_want_o, 0.02);
        assert_near(&format!("pair_d256_3k2v {mask:?} LSE"), &values(&mut stream, &pl), &p_want_lse, 1e-3);
    }
}

/// FP64 accuracy witness for the `sm_80` / `AmpereAdaMmaSync` FA2 forward (`128x128 D=64 st=1` and
/// `128x64 D=128 st=1` 4-warp 2-fragment split K-then-V) and 8-warp backward (`128x128 D=64 st=2` and
/// `64x128 D=128 st=2` separate Q/KV warp grids) with bank-conflict-free row-major XOR swizzle,
/// double-buffered `ldmatrix.x4`, and whole-interior backward mask skip.
#[test]
fn mma_sync_fa2_tiles_and_row_bank_swizzle_match_fp64() {
    let (gpu, mut stream, _device_sm) = device();
    let target_sm = TargetSm::Sm80;
    let sm80_spec = |symbol: String,
                     direction,
                     dtype,
                     (block_q, block_kv, head_dim, stages): (u32, u32, u32, u32),
                     mask,
                     softcap,
                     gqa_ratio,
                     surface| {
        AttentionCodegenSpec {
            symbol, target_sm, direction, dtype, block_q, block_kv, head_dim, value_dim: head_dim,
            stages, cluster_ctas: 1, allow_nonportable_cluster: false, uses_cta_group_2: false,
            uses_pdl: false, mask, softcap, gqa_ratio, swizzle: SwizzleMode::None, surface,
            kv_splits: 1, packed_heads: 1,
        }
    };
    for (tag, layout, b, hq, hkv, sq, skv, d, fwd_bkv, bwd_bq, mask, softcap, narrow) in [
        ("d64_bhsd_causal", AttentionLayout::Bhsd, 1usize, 4usize, 2usize, 150usize, 150usize, 64usize, 128u32, 128u32, AttentionMask::Causal, false, true),
        ("d64_bshd_full_sc", AttentionLayout::Bshd, 2, 4, 4, 140, 140, 64, 128, 128, AttentionMask::Full, true, false),
        ("d128_bshd_gqa_causal", AttentionLayout::Bshd, 1, 4, 2, 150, 150, 128, 64, 64, AttentionMask::Causal, false, true),
    ] {
        let call = Call { layout, batch: b, heads: hq, kv_heads: hkv, queries: sq, keys: skv, width: d, value_width: d };
        let q = filled(b * hq * sq * d, 31 + d);
        let k = filled(b * hkv * skv * d, 37 + d);
        let v = filled(b * hkv * skv * d, 41 + d);
        let d_out = filled(b * hq * sq * d, 43 + d);
        let (q64, k64, v64, do64) = (wide(&q), wide(&k), wide(&v), wide(&d_out));
        let cap_val = softcap.then_some(30.0f64);
        let sees = move |_: usize, qi: usize, ki: usize| mask == AttentionMask::Full || ki <= qi;
        let reference = Reference {
            call, sees: &sees, initial: &|_, _, _| None, values: &v64, value_heads_width: d,
            bias: &|_, _, _, _| 0.0, fill: None, cap: cap_val, drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0, rounds: None,
        };
        let (weights, want_o, want_lse) = reference.forward(&q64, &k64);
        let (want_d, want_grads, _) = reference.backward([&q64, &k64], (&weights, &want_o), &do64);

        let q_dims = match layout {
            AttentionLayout::Bhsd => sizes(&[b * hq, sq, d]),
            AttentionLayout::Bshd => sizes(&[b, sq, hq, d]),
        };
        let kv_dims = match layout {
            AttentionLayout::Bhsd => sizes(&[b * hkv, skv, d]),
            AttentionLayout::Bshd => sizes(&[b, skv, hkv, d]),
        };
        let lse_dims = match layout {
            AttentionLayout::Bhsd => sizes(&[b * hq, sq]),
            AttentionLayout::Bshd => sizes(&[b, hq, sq]),
        };
        let q_buf = upload(&gpu, &mut stream, &q_dims, &q);
        let k_buf = upload(&gpu, &mut stream, &kv_dims, &k);
        let v_buf = upload(&gpu, &mut stream, &kv_dims, &v);
        let do_buf = upload(&gpu, &mut stream, &q_dims, &d_out);
        let sc = Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32);
        let fwd_scalars: Vec<Scalar> = if softcap { vec![sc, Scalar::F32(30.0)] } else { vec![sc] };

        let fwd_surf = AttentionSurface {
            layout,
            heads: if layout == AttentionLayout::Bshd { hq as u32 } else { 1 },
            narrow_output: narrow,
            ..AttentionSurface::default()
        };
        let fwd_spec = sm80_spec(
            format!("mma_fa2_fwd_{tag}"),
            AttentionDirection::Forward,
            MmaDType::Bf16,
            (128, fwd_bkv, d as u32, 1),
            mask,
            softcap,
            (hq / hkv) as u32,
            fwd_surf,
        );
        let fwd_em = emit_attention_ptx(&fwd_spec).unwrap();
        assert_eq!(fwd_em.threads_per_block, 128, "{tag} FA2 split-KV fwd must use 4 warps");
        let o_dt = if narrow { BufferDType::Bf16 } else { BufferDType::F32 };
        let o_buf = gpu.zeros(&mut stream, o_dt, &q_dims).unwrap();
        let lse_buf = gpu.zeros(&mut stream, BufferDType::F32, &lse_dims).unwrap();
        let tail_buf = gpu.zeros(&mut stream, BufferDType::F32, &lse_dims).unwrap();
        stream.run(load(&gpu, &fwd_em).launch(&[&q_buf, &k_buf, &v_buf], &[&o_buf, &lse_buf, &tail_buf], &fwd_scalars).unwrap()).unwrap();
        assert_near(&format!("{tag} fwd O"), &values(&mut stream, &o_buf), &laid(call, &want_o, d), 0.02);
        assert_near(&format!("{tag} fwd LSE"), &values(&mut stream, &lse_buf), &want_lse, 2e-3);

        let d_row: Vec<f32> = want_d.iter().map(|&x| x as f32).collect();
        let d_row_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &d_row).unwrap();
        // Exercise `q_2frag` (`128x128` / `64x128`), `gqa_splits = 2` (looped coalesced atomic `dK`/`dV`),
        // `64x64 D=64` (1-frag coalesced `dK`/`dV` + `coalesced_smem_dq`), and `64x64 D=128` (`split_sdp_halves`
        // + 4-slice `dQ`) against the same FP64 truth.
        let mut bwd_variants: Vec<(&str, u32, u32, u32, u32)> = vec![("", bwd_bq, 128, 256, 0)];
        if !softcap && d == 128 && hq / hkv >= 2 {
            bwd_variants.push(("_gs2", bwd_bq, 128, 256, 2));
        }
        if !softcap {
            bwd_variants.push(("_64x64", 64, 64, 128, 0));
        }
        for (vtag, vbq, vbkv, want_thr, gqa_splits) in bwd_variants {
            let bwd_surf = AttentionSurface {
                layout,
                heads: if layout == AttentionLayout::Bshd { hq as u32 } else { 1 },
                gqa_splits,
                ..AttentionSurface::default()
            };
            let bwd_spec = sm80_spec(
                format!("mma_fa2_bwd_{tag}{vtag}"),
                AttentionDirection::BackwardDkvDq,
                MmaDType::Bf16,
                (vbq, vbkv, d as u32, 2),
                mask,
                softcap,
                (hq / hkv) as u32,
                bwd_surf,
            );
            let bwd_em = emit_attention_ptx(&bwd_spec).unwrap();
            assert_eq!(bwd_em.threads_per_block, want_thr, "{tag}{vtag} bwd thread count");
            let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
            let dk_buf = gpu.zeros(&mut stream, BufferDType::F32, &kv_dims).unwrap();
            let dv_buf = gpu.zeros(&mut stream, BufferDType::F32, &kv_dims).unwrap();
            stream
                .run(
                    load(&gpu, &bwd_em)
                        .launch(
                            &[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &d_row_buf, &dq_buf],
                            &[&dq_buf, &dk_buf, &dv_buf],
                            &fwd_scalars,
                        )
                        .unwrap(),
                )
                .unwrap();
            assert_near(&format!("{tag}{vtag} bwd dQ"), &values(&mut stream, &dq_buf), &want_grads[0], 0.03);
            assert_near(&format!("{tag}{vtag} bwd dK"), &values(&mut stream, &dk_buf), &want_grads[1], 0.03);
            assert_near(&format!("{tag}{vtag} bwd dV"), &values(&mut stream, &dv_buf), &want_grads[2], 0.03);
        }
    }

    // Regression witness 1: `split_sdp` with finite `fill = 0.0` on `sm_80` `128x128` BF16 causal backward.
    // Hidden key `k1` keeps probability mass `0.5` for `dV[1, 0] = 0.5`, while its constant logit must yield
    // exact zero `dS[0, 1] = 0`, `dK[1, 0] = 0`, `dQ[0, 2] = 0` (and visible `k0` gives `dQ[0, 1] = dK[0, 0] = -0.25`).
    {
        let (sq, skv, d) = (2usize, 2usize, 64usize);
        let q_dims = sizes(&[1, sq, d]);
        let lse_dims = sizes(&[1, sq]);
        let mut q_h = vec![0.0f32; sq * d];
        let mut k_h = vec![0.0f32; skv * d];
        let mut v_h = vec![0.0f32; skv * d];
        let mut do_h = vec![0.0f32; sq * d];
        q_h[0] = 1.0;
        k_h[1] = 1.0;
        k_h[d + 2] = 1.0;
        v_h[d] = 1.0;
        do_h[0] = 1.0;
        let lse_h = vec![1.0f32, 1.0f32];
        let tail_h = vec![0.0f32, 0.0f32];
        let d_row_h = vec![0.5f32, 0.0f32];
        let q_buf = upload(&gpu, &mut stream, &q_dims, &q_h);
        let k_buf = upload(&gpu, &mut stream, &q_dims, &k_h);
        let v_buf = upload(&gpu, &mut stream, &q_dims, &v_h);
        let do_buf = upload(&gpu, &mut stream, &q_dims, &do_h);
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &lse_h).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &tail_h).unwrap();
        let d_row_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &d_row_h).unwrap();
        let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let dk_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let dv_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let fill_spec = sm80_spec(
            "mma_fa2_bwd_fill_mask_128x128".into(),
            AttentionDirection::BackwardDkvDq,
            MmaDType::Bf16,
            (128, 128, 64, 2),
            AttentionMask::Causal,
            false,
            1,
            AttentionSurface { fill: true, ..AttentionSurface::default() },
        );
        let fill_em = emit_attention_ptx(&fill_spec).unwrap();
        let fill_scalars = [Scalar::F32(std::f32::consts::LOG2_E), Scalar::F32(0.0)];
        stream
            .run(
                load(&gpu, &fill_em)
                    .launch(
                        &[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &d_row_buf, &dq_buf],
                        &[&dq_buf, &dk_buf, &dv_buf],
                        &fill_scalars,
                    )
                    .unwrap(),
            )
            .unwrap();
        let got_dq = values(&mut stream, &dq_buf);
        let got_dk = values(&mut stream, &dk_buf);
        let got_dv = values(&mut stream, &dv_buf);
        assert!((got_dv[d] - 0.5).abs() < 1e-3, "fill dV[1, 0] must be 0.5, got {}", got_dv[d]);
        assert!(got_dk[d].abs() < 1e-6, "hidden fill key must give dK[1, 0] = 0, got {}", got_dk[d]);
        assert!(got_dq[2].abs() < 1e-6, "hidden fill key must give dQ[0, 2] = 0, got {}", got_dq[2]);
        assert!((got_dq[1] + 0.25).abs() < 1e-3, "visible key must give dQ[0, 1] = -0.25, got {}", got_dq[1]);
        assert!((got_dk[0] + 0.25).abs() < 1e-3, "visible key must give dK[0, 0] = -0.25, got {}", got_dk[0]);
    }

    // Regression witness 2: `F16 BackwardDq` `128x128` D=64 `softcap + Separable bias_grads` (`split_keys_halves`)
    // where Half 0 (`keys 0..64`, `K` on cols `0..32`) keeps `%f_ds_scale == 1.0` while Half 1 (`keys 64..128`,
    // `K` on cols `32..64`) overflows FP16 `dS` (`> 65504`), triggering dynamic scale growth on Half 1 and
    // in-place rescaling of Half 0's stored `dS` in SMEM.
    {
        let (sq, skv, d) = (128usize, 128usize, 64usize);
        let call = Call {
            layout: AttentionLayout::Bhsd,
            batch: 1,
            heads: 1,
            kv_heads: 1,
            queries: sq,
            keys: skv,
            width: d,
            value_width: d,
        };
        let mut q_h = vec![0.0f32; sq * d];
        let mut k_h = vec![0.0f32; skv * d];
        let mut v_h = vec![0.0f32; skv * d];
        let mut do_h = vec![0.0f32; sq * d];
        for i in 0..sq {
            for c in 0..d {
                q_h[i * d + c] = if ((i + c) & 1) == 0 { 0.125 } else { -0.125 };
                do_h[i * d + c] = 1024.0;
            }
        }
        for k_idx in 0..skv {
            let sign = if (k_idx & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let v_mag = if k_idx < 64 { 0.5f32 } else { 4096.0f32 };
            for c in 0..d {
                v_h[k_idx * d + c] = sign * v_mag;
            }
            let col_range = if k_idx < 64 { 0..32 } else { 32..64 };
            for c in col_range {
                k_h[k_idx * d + c] = if ((k_idx + c) & 1) == 0 { 0.25 } else { -0.25 };
            }
        }
        let bias = BiasCase::new(Bias::Separable, call);
        let (q64, k64, v64, do64) = (wide(&q_h), wide(&k_h), wide(&v_h), wide(&do_h));
        let sees = |_: usize, qi: usize, ki: usize| ki <= qi;
        let bias_of = |row: usize, head: usize, qi: usize, ki: usize| bias.of(row, head, qi, ki);
        let reference = Reference {
            call,
            sees: &sees,
            initial: &|_, _, _| None,
            values: &v64,
            value_heads_width: d,
            bias: &bias_of,
            fill: None,
            cap: Some(30.0f64),
            drop: &|_, _, _, _| 1.0,
            scales: &|_, _, _, _| 1.0,
            rounds: None,
        };
        let (weights, want_o, want_lse) = reference.forward(&q64, &k64);
        let (want_d, want_grads, want_dlogit) = reference.backward([&q64, &k64], (&weights, &want_o), &do64);
        let q_dims = sizes(&[1, sq, d]);
        let lse_dims = sizes(&[1, sq]);
        let q_buf = upload_as(&gpu, &mut stream, &q_dims, &q_h, MmaDType::F16);
        let k_buf = upload_as(&gpu, &mut stream, &q_dims, &k_h, MmaDType::F16);
        let v_buf = upload_as(&gpu, &mut stream, &q_dims, &v_h, MmaDType::F16);
        let do_buf = upload_as(&gpu, &mut stream, &q_dims, &do_h, MmaDType::F16);
        let lse_f32: Vec<f32> = want_lse.iter().map(|&x| x as f32).collect();
        let tail_f32: Vec<f32> = want_lse.iter().zip(&lse_f32).map(|(&w, &f)| (w - f64::from(f)) as f32).collect();
        let d_f32: Vec<f32> = want_d.iter().map(|&x| x as f32).collect();
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &lse_f32).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &tail_f32).unwrap();
        let d_row_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &d_f32).unwrap();
        let bias_ops = bias.operands(&gpu, &mut stream);
        let dbias: Vec<Tensor> = bias.terms.iter().map(|(dims, _)| gpu.zeros(&mut stream, BufferDType::F32, &sizes(dims)).unwrap()).collect();
        let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let f16_dq_spec = sm80_spec(
            "mma_fa2_bwd_dq_f16_split_halves".into(),
            AttentionDirection::BackwardDq,
            MmaDType::F16,
            (128, 128, 64, 2),
            AttentionMask::Causal,
            true,
            1,
            AttentionSurface {
                deterministic: true,
                bias: Some(Bias::Separable),
                bias_grads: true,
                ..AttentionSurface::default()
            },
        );
        let f16_dq_em = emit_attention_ptx(&f16_dq_spec).unwrap();
        let mut args: Vec<&Tensor> = vec![&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &d_row_buf];
        args.extend(bias_ops.iter());
        args.extend(dbias.iter());
        let rets: Vec<&Tensor> = std::iter::once(&dq_buf).chain(dbias.iter()).collect();
        let scalars = [Scalar::F32((scale_of(d) * std::f64::consts::LOG2_E) as f32), Scalar::F32(30.0)];
        stream.run(load(&gpu, &f16_dq_em).launch(&args, &rets, &scalars).unwrap()).unwrap();
        let got_dq = values(&mut stream, &dq_buf);
        // Check BOTH Half-0-dependent columns (`0..32`, rescaled in SMEM) and Half-1-dependent columns (`32..64`).
        let got_dq_h0: Vec<f32> = (64..sq).flat_map(|q| got_dq[q * d..q * d + 32].iter().copied()).collect();
        let want_dq_h0: Vec<f64> = (64..sq).flat_map(|q| want_grads[0][q * d..q * d + 32].iter().copied()).collect();
        assert_near("f16 split_keys_halves dQ half0 (rescaled)", &got_dq_h0, &want_dq_h0, 0.05);
        assert_near("f16 split_keys_halves dQ full", &got_dq, &want_grads[0], 0.05);
        // Softmax shift-invariance makes exact `dbias_row[q] = sum_k dS[q, k] == 0` with large `|dS|`
        // terms cancelling; verify each row's residual stays within `1e-4` of `sum_k |dS[q, k]|`.
        let want_dbias = bias.grads(call, &want_dlogit);
        let got_dbias = values(&mut stream, &dbias[0]);
        for q in 0..sq {
            let row_l1: f64 = (0..skv).map(|k| want_dlogit[q * skv + k].abs()).sum();
            let err = (f64::from(got_dbias[q]) - want_dbias[0][q]).abs();
            assert!(
                got_dbias[q].is_finite() && err <= 1e-4 * row_l1.max(1.0),
                "f16 split_keys_halves dbias_row[{q}]={} want={} row_l1={row_l1}",
                got_dbias[q],
                want_dbias[0][q]
            );
        }
    }

    // Regression witness 3: `spans` interval-only partial run `[0, 1)` on a geometrically full tile
    // (`Sm80 BF16 64x64 D=64 st=2 Full`, `Sq=Skv=64`, `split_sdp=false`, `Q=K=0`, `dO=e0`, `LSE=0`).
    // Whole-tile fast path in `emit_two_row_bwd_ds_stage` must fold span run containment (`emit_span_cut`)
    // into its ballot so hidden keys `j >= 1` get `dV[j, 0] == 0` and visible `j == 0` gets `dV[0, 0] == 64`.
    {
        let (sq, skv, d) = (64usize, 64usize, 64usize);
        let q_dims = sizes(&[1, sq, d]);
        let lse_dims = sizes(&[1, sq]);
        let span_dims = sizes(&[1, sq]);
        let q_h = vec![0.0f32; sq * d];
        let k_h = vec![0.0f32; skv * d];
        let v_h = vec![0.0f32; skv * d];
        let mut do_h = vec![0.0f32; sq * d];
        for i in 0..sq {
            do_h[i * d] = 1.0;
        }
        let lse_h = vec![0.0f32; sq];
        let tail_h = vec![0.0f32; sq];
        let d_row_h = vec![0.0f32; sq];
        let span_start_h = vec![0i32; sq];
        let span_end_h = vec![1i32; sq];
        let q_buf = upload(&gpu, &mut stream, &q_dims, &q_h);
        let k_buf = upload(&gpu, &mut stream, &q_dims, &k_h);
        let v_buf = upload(&gpu, &mut stream, &q_dims, &v_h);
        let do_buf = upload(&gpu, &mut stream, &q_dims, &do_h);
        let lse_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &lse_h).unwrap();
        let tail_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &tail_h).unwrap();
        let d_row_buf = gpu.from_host(&mut stream, BufferDType::F32, &lse_dims, &d_row_h).unwrap();
        let start_buf = gpu.from_host(&mut stream, BufferDType::S32, &span_dims, &span_start_h).unwrap();
        let end_buf = gpu.from_host(&mut stream, BufferDType::S32, &span_dims, &span_end_h).unwrap();
        let dq_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let dk_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let dv_buf = gpu.zeros(&mut stream, BufferDType::F32, &q_dims).unwrap();
        let span_spec = sm80_spec(
            "mma_fa2_bwd_span_cut_64x64".into(),
            AttentionDirection::BackwardDkvDq,
            MmaDType::Bf16,
            (64, 64, 64, 2),
            AttentionMask::Full,
            false,
            1,
            AttentionSurface {
                spans: Some(KeySpans { runs: 1, ids: false, bits: false }),
                ..AttentionSurface::default()
            },
        );
        let span_em = emit_attention_ptx(&span_spec).unwrap();
        let scalars = [Scalar::F32(std::f32::consts::LOG2_E)];
        stream
            .run(
                load(&gpu, &span_em)
                    .launch(
                        &[&q_buf, &k_buf, &v_buf, &do_buf, &lse_buf, &tail_buf, &d_row_buf, &dq_buf, &start_buf, &end_buf],
                        &[&dq_buf, &dk_buf, &dv_buf],
                        &scalars,
                    )
                    .unwrap(),
            )
            .unwrap();
        let got_dv = values(&mut stream, &dv_buf);
        assert!((got_dv[0] - 64.0).abs() < 1e-2, "span [0,1) visible key dV[0,0] must be 64, got {}", got_dv[0]);
        for j in 1..skv {
            assert!(
                got_dv[j * d].abs() < 1e-6,
                "span [0,1) hidden key dV[{j},0] must be 0, got {}",
                got_dv[j * d]
            );
        }
    }
}
