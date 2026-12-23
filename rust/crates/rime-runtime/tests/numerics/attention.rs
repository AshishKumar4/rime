//! Attention, against 64-bit arithmetic.

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    AttentionSurface, FlashDecodeSpec, GateActivation, InitialState, KeySpans, OutputGate, QsaAttentionSpec, emit_attention_ptx, emit_flash_decode_direct_ptx, emit_flash_decode_merge_ptx,
    emit_flash_decode_split_kv_ptx, emit_qsa_attention_bwd_ptx, emit_qsa_attention_fwd_ptx,
};
use rime_ptx::codegen::gemm::derive_gemm_swizzle;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Scalar, Stream, Tensor};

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
        value_dim: HEAD_DIM as u32,
        stages,
        cluster_ctas,
        allow_nonportable_cluster: false,
        uses_cta_group_2: cluster_ctas == 2,
        uses_pdl: false,
        mask,
        softcap: false,
        gqa_ratio: 1,
        swizzle: derive_gemm_swizzle(family, MmaDType::Bf16, HEAD_DIM as u32),
        surface: Default::default(),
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
struct Reference<'a> {
    call: Call,
    sees: &'a dyn Fn(usize, usize, usize) -> bool,
    /// The logit and, where the state carries them, sum of values a row of batch row, head and query starts from, with its
    /// weight: `(m, l, acc)`.
    initial: &'a dyn Fn(usize, usize, usize) -> Option<(f64, f64, Vec<f64>)>,
    /// The values: their own, or the keys' leading columns.
    values: &'a [f64],
    value_heads_width: usize,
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
                    (self.sees)(row, query, key).then(|| {
                        let dot: f64 = (0..c.width)
                            .map(|d| {
                                q[c.at((row, head, c.heads), (query, c.queries), (d, c.width))]
                                    * k[c.at((row, head / group, c.kv_heads), (key, c.keys), (d, c.width))]
                            })
                            .sum();
                        dot * scale_of(c.width)
                    })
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
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += weight * total
                        * self.values[c.at((row, head / group, c.kv_heads), (key, c.keys), (d, self.value_heads_width))];
                }
            }
            out.extend(acc.iter().map(|a| if total > 0.0 { a / total } else { 0.0 }));
            sums.push(total.log2() + peak * std::f64::consts::LOG2_E);
        }
        (weights, out, sums)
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
    surface: AttentionSurface,
    pair: bool,
) -> GeneratedKernel {
    let family = NvidiaTargetFacts::for_sm(target_sm).unwrap().family;
    let [block_q, block_kv, cluster_ctas, stages] = match (target_sm, direction) {
        (TargetSm::Sm100a | TargetSm::Sm103a, AttentionDirection::Forward) if pair => [256, 128, 2, 2],
        (TargetSm::Sm100a | TargetSm::Sm103a | TargetSm::Sm90a, AttentionDirection::Forward) => [128, 64, 1, 2],
        _ => [64, 64, 1, 2],
    };
    emit_attention_ptx(&AttentionCodegenSpec {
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
        softcap: false,
        gqa_ratio: (call.heads / call.kv_heads) as u32,
        swizzle: derive_gemm_swizzle(family, MmaDType::Bf16, call.width as u32),
        surface: AttentionSurface { heads: call.heads as u32, ..surface },
    })
    .unwrap()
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

/// Heads of tokens laid out `[B, S, H, D]`, packed documents with their ids, sinks a head, values half as wide as the keys
/// and a gate on the output; then `[BH, S, D]` with two runs and packed bits, values the keys' leading columns and a
/// carried state: every form a call states beside its tiles, forward and back, against 64-bit arithmetic.
#[test]
fn attention_takes_its_whole_surface() {
    let (gpu, mut stream, target_sm) = device();
    let call = Call { layout: AttentionLayout::Bshd, batch: 2, heads: 4, kv_heads: 2, queries: 160, keys: 160, width: 64, value_width: 32 };
    let group = call.heads / call.kv_heads;
    let scale = Scalar::F32((scale_of(call.width) * std::f64::consts::LOG2_E) as f32);
    for layout in [AttentionLayout::Bshd, AttentionLayout::Bhsd] {
        let call = Call { layout, ..call };
        let bshd = layout == AttentionLayout::Bshd;
        // Packed documents with sinks and a gate on `[B, S, H, D]`; two runs of selected keys over values in the keys
        // with a carried state on `[BH, S, D]`.
        let (spans_form, operands, sees): (KeySpans, Spans, Box<dyn Fn(usize, usize, usize) -> bool>) = if bshd {
            let (operands, sees) = documents(call);
            (KeySpans { runs: 1, ids: true, bits: false }, operands, Box::new(sees))
        } else {
            let (operands, sees) = selected(call);
            (KeySpans { runs: 2, ids: false, bits: true }, operands, Box::new(sees))
        };
        let values_in_key = !bshd;
        let q_host = filled(call.batch * call.heads * call.queries * call.width, 1);
        let k_host = filled(call.batch * call.kv_heads * call.keys * call.width, 2);
        let v_host = filled(call.batch * call.kv_heads * call.keys * call.value_width, 5);
        let upload_at = |stream: &mut Stream, heads: usize, tokens: usize, width: usize, values: &[f32]| {
            upload(&gpu, stream, &call.dims(heads, tokens, width), values)
        };
        let q = upload_at(&mut stream, call.heads, call.queries, call.width, &q_host);
        let k = upload_at(&mut stream, call.kv_heads, call.keys, call.width, &k_host);
        let v = upload_at(&mut stream, call.kv_heads, call.keys, call.value_width, &v_host);
        let (q_wide, k_wide) = (wide(&q_host), wide(&k_host));
        let (values_wide, value_heads_width) = if values_in_key { (k_wide.clone(), call.width) } else { (wide(&v_host), call.value_width) };
        let sinks = [-1.0f32, 0.5, 2.0, -0.25];
        let carried_m: Vec<f32> = (0..call.batch * call.heads * call.queries).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
        let carried_l: Vec<f32> = (0..carried_m.len()).map(|i| 0.5 + (i % 3) as f32 * 0.5).collect();
        let carried_acc = filled(carried_m.len() * call.value_width, 9);
        let initial = |row: usize, head: usize, query: usize| -> Option<(f64, f64, Vec<f64>)> {
            if bshd {
                Some((f64::from(sinks[head]), 1.0, vec![0.0; call.value_width]))
            } else {
                let at = (row * call.heads + head) * call.queries + query;
                let acc = (0..call.value_width).map(|d| f64::from(carried_acc[at * call.value_width + d])).collect();
                Some((f64::from(carried_m[at]), f64::from(carried_l[at]), acc))
            }
        };
        let reference = Reference { call, sees: &sees, initial: &initial, values: &values_wide, value_heads_width };
        let (weights, out, sums) = reference.forward(&q_wide, &k_wide);

        // Forward.
        let gate_host = filled(call.batch * call.heads * call.queries * call.value_width, 3);
        let surface = AttentionSurface {
            layout,
            spans: Some(spans_form),
            initial: Some(if bshd { InitialState::Sinks { per_query: false } } else { InitialState::Carried { values: true } }),
            gate: bshd.then_some(OutputGate { activation: GateActivation::Sigmoid, per_channel: true, dtype: ReductionIoDType::Bf16 }),
            values_in_key,
            accurate: !bshd,
            ..AttentionSurface::default()
        };
        let forward = load(&gpu, &surface_kernel(target_sm, AttentionDirection::Forward, call, surface, !bshd));
        let mut args = vec![q.clone(), k.clone()];
        if !values_in_key {
            args.push(v.clone());
        }
        args.extend(span_operands(&gpu, &mut stream, call, spans_form, &operands));
        let f32s = |stream: &mut Stream, dims: &[u64], values: &[f32]| gpu.from_host(stream, BufferDType::F32, dims, values).unwrap();
        if bshd {
            args.push(f32s(&mut stream, &sizes(&[call.heads]), &sinks));
            args.push(upload_at(&mut stream, call.heads, call.queries, call.value_width, &gate_host));
        } else {
            let acc = laid(call, &wide(&carried_acc), call.value_width);
            let acc: Vec<f32> = acc.iter().map(|x| *x as f32).collect();
            args.push(f32s(&mut stream, &call.stats(), &carried_m));
            args.push(f32s(&mut stream, &call.stats(), &carried_l));
            args.push(f32s(&mut stream, &call.dims(call.heads, call.queries, call.value_width), &acc));
        }
        let output = gpu.zeros(&mut stream, BufferDType::F32, &call.dims(call.heads, call.queries, call.value_width)).unwrap();
        let lse = gpu.zeros(&mut stream, BufferDType::F32, &call.stats()).unwrap();
        let arg_refs: Vec<&Tensor> = args.iter().collect();
        stream.run(forward.launch(&arg_refs, &[&output, &lse], &[scale]).unwrap()).unwrap();
        let gated: Vec<f64> = if bshd {
            // The gate lies as the output does.
            let out = laid(call, &out, call.value_width);
            out.iter().zip(wide(&gate_host)).map(|(o, g)| o / (1.0 + (-g).exp())).collect()
        } else {
            laid(call, &out, call.value_width)
        };
        let what = format!("{layout:?} forward");
        assert_near(&format!("{what} outputs"), &values(&mut stream, &output), &gated, 0.01);
        assert_near(&format!("{what} sums"), &values(&mut stream, &lse), &sums, 1e-4);

        // Backward, from the forward's statistics: of every operand on `[B, S, H, D]`, of the queries alone on `[BH, S, D]`.
        let cotangent_host = filled(call.batch * call.heads * call.queries * call.value_width, 7);
        let cotangent = wide(&cotangent_host);
        let by_head = |laid_out: &[f64], width: usize| -> Vec<f64> {
            let mut out = vec![0.0; laid_out.len()];
            for (row, head, token) in iproduct(call.batch, call.heads, call.queries) {
                for d in 0..width {
                    out[((row * call.heads + head) * call.queries + token) * width + d] =
                        laid_out[call.at((row, head, call.heads), (token, call.queries), (d, width))];
                }
            }
            out
        };
        let dout = by_head(&cotangent, call.value_width);
        // `D` of each row, its output (with the start's share) against the cotangent.
        let along: Vec<f64> = out.chunks(call.value_width).zip(dout.chunks(call.value_width))
            .map(|(o, c)| o.iter().zip(c).map(|(o, c)| o * c).sum()).collect();
        let (mut dq, mut dk, mut dv) = (
            vec![0.0; q_wide.len()],
            vec![0.0; k_wide.len()],
            vec![0.0; call.batch * call.kv_heads * call.keys * call.value_width],
        );
        for (at, (row, head, query)) in iproduct(call.batch, call.heads, call.queries).enumerate() {
            for key in 0..call.keys {
                let p = weights[at * call.keys + key];
                if p == 0.0 {
                    continue;
                }
                let kv = (row, head / group, call.kv_heads);
                let dp: f64 = (0..call.value_width)
                    .map(|d| dout[at * call.value_width + d] * values_wide[call.at(kv, (key, call.keys), (d, value_heads_width))])
                    .sum();
                let ds = p * (dp - along[at]) * scale_of(call.width);
                for d in 0..call.width {
                    dq[call.at((row, head, call.heads), (query, call.queries), (d, call.width))] +=
                        ds * k_wide[call.at(kv, (key, call.keys), (d, call.width))];
                    dk[call.at(kv, (key, call.keys), (d, call.width))] +=
                        ds * q_wide[call.at((row, head, call.heads), (query, call.queries), (d, call.width))];
                }
                for d in 0..call.value_width {
                    dv[call.at(kv, (key, call.keys), (d, call.value_width))] += p * dout[at * call.value_width + d];
                }
            }
        }
        let surface = AttentionSurface {
            layout,
            spans: Some(spans_form),
            values_in_key,
            dq_only: !bshd,
            ..AttentionSurface::default()
        };
        let back = load(&gpu, &surface_kernel(target_sm, AttentionDirection::BackwardDkvDq, call, surface, false));
        let d_out = upload_at(&mut stream, call.heads, call.queries, call.value_width, &cotangent_host);
        let along: Vec<f32> = along.iter().map(|x| *x as f32).collect();
        let along = f32s(&mut stream, &call.stats(), &along);
        let zeros = |stream: &mut Stream, heads: usize, tokens: usize, width: usize| {
            gpu.zeros(stream, BufferDType::F32, &call.dims(heads, tokens, width)).unwrap()
        };
        let dq_got = zeros(&mut stream, call.heads, call.queries, call.width);
        let mut args = vec![q.clone(), k.clone()];
        if !values_in_key {
            args.push(v.clone());
        }
        args.extend([d_out, lse, along, dq_got.clone()]);
        args.extend(span_operands(&gpu, &mut stream, call, spans_form, &operands));
        let arg_refs: Vec<&Tensor> = args.iter().collect();
        let what = format!("{layout:?} backward");
        if bshd {
            let dk_got = zeros(&mut stream, call.kv_heads, call.keys, call.width);
            let dv_got = zeros(&mut stream, call.kv_heads, call.keys, call.value_width);
            stream.run(back.launch(&arg_refs, &[&dq_got, &dk_got, &dv_got], &[scale]).unwrap()).unwrap();
            assert_near(&format!("{what} dk"), &values(&mut stream, &dk_got), &dk, 0.02);
            assert_near(&format!("{what} dv"), &values(&mut stream, &dv_got), &dv, 0.02);
        } else {
            stream.run(back.launch(&arg_refs, &[&dq_got], &[scale]).unwrap()).unwrap();
        }
        assert_near(&format!("{what} dq"), &values(&mut stream, &dq_got), &dq, 0.02);
    }
}
