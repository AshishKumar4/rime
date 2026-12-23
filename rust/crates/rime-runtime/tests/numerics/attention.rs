//! Attention, against 64-bit arithmetic.

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    FlashDecodeSpec, QsaAttentionSpec, emit_attention_ptx, emit_flash_decode_direct_ptx, emit_flash_decode_merge_ptx,
    emit_flash_decode_split_kv_ptx, emit_qsa_attention_bwd_ptx, emit_qsa_attention_fwd_ptx,
};
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Scalar, Tensor};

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

fn attention(
    target_sm: TargetSm,
    direction: AttentionDirection,
    mask: AttentionMask,
    [block_q, block_kv, cluster_ctas, stages]: [u32; 4],
) -> GeneratedKernel {
    let family = NvidiaTargetFacts::for_sm(target_sm).unwrap().family;
    emit_attention_ptx(&AttentionCodegenSpec {
        symbol: "attention".into(),
        target_sm,
        direction,
        dtype: MmaDType::Bf16,
        block_q,
        block_kv,
        head_dim: HEAD_DIM as u32,
        stages,
        cluster_ctas,
        allow_nonportable_cluster: false,
        uses_cta_group_2: cluster_ctas == 2,
        uses_pdl: false,
        mask,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, MmaDType::Bf16, HEAD_DIM as u32),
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
    let operands = [(QUERIES, &q), (KEYS, &k), (KEYS, &v)]
        .map(|(rows, values)| upload(&gpu, &mut stream, &sizes(&[HEADS, rows, HEAD_DIM]), values));
    let tiles: &[[u32; 4]] = match target {
        TargetSm::Sm100a | TargetSm::Sm103a => &[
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
        TargetSm::Sm90a => &[[64, 128, 1, 2], [128, 128, 1, 2], [128, 64, 1, 2], [128, 64, 1, 3]],
        _ => &[[64, 128, 1, 2]],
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
            let kernel = load(&gpu, &attention(target, AttentionDirection::Forward, mask, *tile));
            let output = gpu.zeros(&mut stream, BufferDType::F32, &dims).unwrap();
            let sums = gpu.zeros(&mut stream, BufferDType::F32, &dims[..2]).unwrap();
            let launch = kernel.launch(&operands.each_ref(), &[&output, &sums], &[scale_log2e()]);
            stream.run(launch.unwrap()).unwrap();
            let what = format!("{mask:?}, {tile:?}");
            assert_near(&what, &values(&mut stream, &output), &expected, 0.01);
            assert_near(&what, &values(&mut stream, &sums), &expected_sums, 1e-4);
        }
    }
}

#[test]
fn attention_goes_back_to_the_gradients_of_its_operands() {
    let (gpu, mut stream, target) = device();
    let all = [(QUERIES, 1), (KEYS, 2), (KEYS, 5), (QUERIES, 7)].map(|(count, seed)| (count, rows(count, seed)));
    let operands = (all.each_ref())
        .map(|(count, values)| upload(&gpu, &mut stream, &sizes(&[HEADS, *count, HEAD_DIM]), values));
    let [q, k, v, cotangent] = all.map(|(_, values)| wide(&values));
    for mask in [AttentionMask::Full, AttentionMask::Causal] {
        let sees = |query: usize, key: usize| mask == AttentionMask::Full || key <= query;
        let (weights, sums) = weights(&q, &k, sees);
        let (along, expected) = gradients(&weights, [&q, &k, &v, &cotangent]);
        let kernel = load(&gpu, &attention(target, AttentionDirection::BackwardDkvDq, mask, [64, 64, 1, 2]));
        let [sums, along] = [sums, along].map(|values| {
            let values: Vec<f32> = values.iter().map(|x| *x as f32).collect();
            gpu.from_host(&mut stream, BufferDType::F32, &sizes(&[HEADS, QUERIES]), &values).unwrap()
        });
        let [dq, dk, dv] = [QUERIES, KEYS, KEYS]
            .map(|rows| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[HEADS, rows, HEAD_DIM])).unwrap());
        let [q, k, v, cotangent] = &operands;
        let args = [q, k, v, cotangent, &sums, &along, &dq];
        stream.run(kernel.launch(&args, &[&dq, &dk, &dv], &[scale_log2e()]).unwrap()).unwrap();
        for ((name, got), want) in [("dq", &dq), ("dk", &dk), ("dv", &dv)].into_iter().zip(&expected) {
            assert_near(&format!("{mask:?} {name}"), &values(&mut stream, got), want, 0.01);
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
    };
    let mut run = |kernel: GeneratedKernel, args: &[&Tensor], outputs: (BufferDType, &[usize]), sums: &[usize], scalars: &[Scalar]| {
        let output = gpu.zeros(&mut stream, outputs.0, &sizes(outputs.1)).unwrap();
        let sums = gpu.zeros(&mut stream, BufferDType::F32, &sizes(sums)).unwrap();
        let launch = load(&gpu, &kernel).launch(args, &[&output, &sums], scalars);
        stream.run(launch.unwrap()).unwrap();
        [output, sums]
    };
    let scalars = [scale_log2e(), NO_CAP];

    let whole = emit_flash_decode_direct_ptx(spec(AttentionScheduleKind::DecodeDirect, 0)).unwrap();
    let whole = run(whole, &args, (BufferDType::Bf16, &[1, 1, heads, HEAD_DIM]), &[1, heads, 1], &scalars);
    let parts = emit_flash_decode_split_kv_ptx(spec(AttentionScheduleKind::DecodeSplitKv, 3)).unwrap();
    let parts = run(parts, &args, (BufferDType::F32, &[heads, 1, 3, HEAD_DIM]), &[heads, 1, 3], &scalars);
    let merge = emit_flash_decode_merge_ptx(spec(AttentionScheduleKind::DecodeMerge, 3)).unwrap();
    let merged = run(merge, &parts.each_ref(), (BufferDType::Bf16, &[heads, 1, HEAD_DIM]), &[heads, 1], &[]);
    for (what, [output, sums]) in [("whole", whole), ("in parts", merged)] {
        assert_near(what, &values(&mut stream, &output), &expected, 0.01);
        assert_near(what, &values(&mut stream, &sums), &expected_sums, 1e-4);
    }
}

/// Documents of 130 tokens packed in a sequence, whose queries see only the keys of their own up to them, and back.
#[test]
fn attention_keeps_packed_documents_apart_and_goes_back() {
    let (gpu, mut stream, target_sm) = device();
    let document = |token: usize| token / 130;
    let all = [(QUERIES, 1), (KEYS, 2), (KEYS, 5), (QUERIES, 7)].map(|(count, seed)| (count, rows(count, seed)));
    // Heads come after the tokens here.
    let [q, k, v, cotangent] = (all.each_ref()).map(|(count, values)| {
        let by_token = exchanged(values, HEADS, *count, HEAD_DIM);
        upload(&gpu, &mut stream, &sizes(&[1, *count, HEADS, HEAD_DIM]), &by_token)
    });
    let [of_query, of_key] = [QUERIES, KEYS].map(|count| {
        let documents: Vec<i32> = (0..count).map(|token| document(token) as i32).collect();
        gpu.from_host(&mut stream, BufferDType::S32, &sizes(&[1, count]), &documents).unwrap()
    });
    let wide = all.map(|(_, values)| wide(&values));
    let (weights, expected_sums) =
        weights(&wide[0], &wide[1], |query, key| key <= query && document(key) == document(query));
    let expected = product(&weights, &wide[2], KEYS, HEAD_DIM);
    let spec = |kind| QsaAttentionSpec {
        target_sm,
        io_dtype: ReductionIoDType::Bf16,
        req: AttentionPlanRequest {
            mask: AttentionMask::Causal,
            has_doc_ids: true,
            ..request(kind, QUERIES, HEADS)
        },
    };
    let by_token = sizes(&[1, QUERIES, HEADS, HEAD_DIM]);
    let output = gpu.zeros(&mut stream, BufferDType::Bf16, &by_token).unwrap();
    let sums = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, HEADS, QUERIES])).unwrap();
    let forward = emit_qsa_attention_fwd_ptx(spec(AttentionScheduleKind::QsaForward)).unwrap();
    let launch = load(&gpu, &forward).launch(
        &[&q, &k, &v, &of_query, &of_key],
        &[&output, &sums],
        &[scale_log2e(), NO_CAP],
    );
    stream.run(launch.unwrap()).unwrap();
    let by_head = |values: Vec<f32>, count: usize| exchanged(&values, count, HEADS, HEAD_DIM);
    assert_near("outputs", &by_head(values(&mut stream, &output), QUERIES), &expected, 0.01);
    assert_near("sums", &values(&mut stream, &sums), &expected_sums, 1e-4);

    let (_, expected) = gradients(&weights, wide.each_ref().map(|values| &values[..]));
    let dq = gpu.zeros(&mut stream, BufferDType::Bf16, &by_token).unwrap();
    let [dk, dv] = [(); 2]
        .map(|()| gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, KEYS, HEADS, HEAD_DIM])).unwrap());
    let back = emit_qsa_attention_bwd_ptx(spec(AttentionScheduleKind::QsaBackward)).unwrap();
    let launch = load(&gpu, &back).launch(
        &[&q, &k, &v, &output, &cotangent, &sums, &of_query, &of_key, &dk, &dv],
        &[&dq, &dk, &dv],
        &[scale_log2e(), NO_CAP],
    );
    stream.run(launch.unwrap()).unwrap();
    let results = [("dq", &dq, QUERIES), ("dk", &dk, KEYS), ("dv", &dv, KEYS)];
    for ((name, got, count), want) in results.into_iter().zip(&expected) {
        assert_near(name, &by_head(values(&mut stream, got), count), want, 0.02);
    }
}
