//! A recurrence by chunks of its sequence, against 64-bit arithmetic: the solve within a chunk, the state after each and
//! the outputs, without decay, with one for each head and with one for each dimension of the keys.

use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, RecurrenceCodegenSpec, RecurrenceKernelKind, RecurrencePlanRequest,
    RecurrenceStage, derive_chunked_swizzle, emit_recurrence_chunk_bwd_dq_dh_ptx,
    emit_recurrence_chunk_bwd_wy_key_ptx, emit_recurrence_ptx,
};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::BufferDType;

use crate::common::load;
use crate::{assert_near, device, sizes, upload, values};

const HEADS: usize = 2;
const CHUNKS: usize = 3;
/// Rows of a chunk, dimensions of a key and columns of the state.
const SIDE: usize = 64;

/// `SIDE` rows of `SIDE` for each chunk of each head, in multiples of 1/64, which BF16 holds.
fn rows(seed: usize) -> Vec<f32> {
    (0..HEADS * CHUNKS * SIDE * SIDE)
        .map(|i| ((i * 37 + i / SIDE * 11 + seed) % 23) as f32 / 64.0 - 0.171875)
        .collect()
}

/// The base-2 logarithm of what is left at a row, of the state its chunk starts with, in a dimension of the keys.
fn decayed(decay: DecayKind, head: usize, row: usize, dim: usize) -> f64 {
    let rate = match decay {
        DecayKind::None => 0,
        DecayKind::PerHead => 1 + head,
        DecayKind::PerKeyDim => 1 + head + dim % 5,
    };
    -((row + 1) as f64) * rate as f64 / 128.0
}

fn beta(chunk: usize, row: usize) -> f64 {
    ((row * 13 + chunk * 5) % 8 + 1) as f64 / 8.0
}

/// What `stage` makes of each chunk of `k` and `v`, whose rows are those of `SIDE` elements.
fn expected(stage: RecurrenceStage, decay: DecayKind, k: &[f32], v: &[f32]) -> Vec<f64> {
    let mut all = Vec::new();
    for head in 0..HEADS {
        let left = |row, dim| decayed(decay, head, row, dim);
        let mut state = vec![0.0; SIDE * SIDE];
        for chunk in 0..CHUNKS {
            let first = (head * CHUNKS + chunk) * SIDE * SIDE;
            let k = |row: usize, col: usize| f64::from(k[first + row * SIDE + col]);
            let v = |row: usize, col: usize| f64::from(v[first + row * SIDE + col]);
            let sum = |term: &dyn Fn(usize) -> f64| (0..SIDE).map(term).sum::<f64>();
            match stage {
                // The inverse of 1 + the products of each row and the rows before it.
                RecurrenceStage::IntraChunkSolve => {
                    let mut inverse = vec![0.0; SIDE * SIDE];
                    for row in 0..SIDE {
                        inverse[row * SIDE + row] = 1.0;
                        for before in 0..row {
                            let product = beta(chunk, row)
                                * sum(&|dim| k(row, dim) * k(before, dim) * (left(row, dim) - left(before, dim)).exp2());
                            for col in 0..=before {
                                inverse[row * SIDE + col] -= product * inverse[before * SIDE + col];
                            }
                        }
                    }
                    all.extend(inverse);
                }
                RecurrenceStage::InterChunkState => {
                    for (at, state) in state.iter_mut().enumerate() {
                        let (dim, col) = (at / SIDE, at % SIDE);
                        let end = left(SIDE - 1, dim);
                        *state = *state * end.exp2()
                            + sum(&|row| k(row, dim) * (end - left(row, dim)).exp2() * v(row, col));
                    }
                    all.extend_from_slice(&state);
                }
                RecurrenceStage::ChunkOutput => {
                    let outputs = (0..SIDE * SIDE).map(|at| {
                        let (row, col) = (at / SIDE, at % SIDE);
                        sum(&|dim| k(row, dim) * left(row, dim).exp2() * v(dim, col))
                    });
                    all.extend(outputs);
                }
            }
        }
    }
    all
}

#[test]
fn a_recurrence_by_chunks_is_what_it_says() {
    let (gpu, mut stream, target_sm) = device();
    let family = NvidiaTargetFacts::for_sm(target_sm).unwrap().family;
    let [heads, chunks, side] = [HEADS, CHUNKS, SIDE].map(|size| size as u64);
    let (k, v) = (rows(1), rows(2));
    let [k_there, v_there] =
        [&k, &v].map(|values| upload(&gpu, &mut stream, &[heads, chunks * side, side], values));
    let betas: Vec<f32> = (0..HEADS * CHUNKS * SIDE).map(|at| beta(at / SIDE % CHUNKS, at % SIDE) as f32).collect();
    let betas = gpu.from_host(&mut stream, BufferDType::F32, &[heads, chunks, side], &betas).unwrap();
    for decay in [DecayKind::None, DecayKind::PerHead, DecayKind::PerKeyDim] {
        let dims: &[u64] = match decay {
            DecayKind::None => &[1],
            DecayKind::PerHead => &[heads, chunks, side],
            DecayKind::PerKeyDim => &[heads, chunks, side, side],
        };
        let of_row = if decay == DecayKind::PerKeyDim { SIDE } else { 1 };
        let left: Vec<f32> = (0..dims.iter().product::<u64>() as usize)
            .map(|at| {
                let row = at / of_row;
                decayed(decay, row / (CHUNKS * SIDE), row % SIDE, at % of_row) as f32
            })
            .collect();
        let left = gpu.from_host(&mut stream, BufferDType::F32, dims, &left).unwrap();
        for stage in [RecurrenceStage::IntraChunkSolve, RecurrenceStage::InterChunkState, RecurrenceStage::ChunkOutput] {
            let delta_rule = stage == RecurrenceStage::IntraChunkSolve;
            let kernel = emit_recurrence_ptx(&RecurrenceCodegenSpec {
                symbol: "recurrence".into(),
                target_sm,
                stage,
                decay,
                delta_rule,
                dtype: MmaDType::Bf16,
                chunk_size: SIDE as u32,
                key_dim: SIDE as u32,
                value_block: SIDE as u32,
                stages: 2,
                uses_pdl: false,
                swizzle: derive_chunked_swizzle(family, MmaDType::Bf16, SIDE as u32),
            });
            let kernel = load(&gpu, &kernel.unwrap());
            let result = gpu.zeros(&mut stream, BufferDType::F32, &[heads, chunks, side, side]).unwrap();
            let args = [&k_there, &v_there, &left, &betas];
            let args = if delta_rule { &args[..] } else { &args[..3] };
            stream.run(kernel.launch(args, &[&result], &[]).unwrap()).unwrap();
            let result = values(&mut stream, &result);
            assert_near(&format!("{stage:?}, {decay:?}"), &result, &expected(stage, decay, &k, &v), 0.01);
        }
    }
}

/// `SIDE` rows and columns of what `element` says of each.
fn square(element: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    (0..SIDE * SIDE).map(|at| element(at / SIDE, at % SIDE)).collect()
}

/// The sum over `i` of `a(i) * b(i)`.
fn sum(a: impl Fn(usize) -> f64, b: impl Fn(usize) -> f64) -> f64 {
    (0..SIDE).map(|i| a(i) * b(i)).sum()
}

/// The gradients of `sum(cotangent * output)` by the states between chunks, and by the queries, keys, values and decays
/// of each, from two launches: one back over the chunks, one for each of them.
#[test]
fn a_recurrence_by_chunks_goes_back_to_its_gradients() {
    let (gpu, mut stream, target_sm) = device();
    let [q, k, v, cotangent] = [3, 1, 2, 4].map(rows);
    let exits = expected(RecurrenceStage::InterChunkState, DecayKind::PerHead, &k, &v);
    let mut into_state = vec![0.0; exits.len()];
    let mut into_first = Vec::new();
    let [mut dq, mut dk, mut dv] = [(); 3].map(|()| vec![0.0; exits.len()]);
    let mut decays = vec![0.0; HEADS * CHUNKS * SIDE];
    for head in 0..HEADS {
        let mut exit = vec![0.0; SIDE * SIDE];
        for chunk in (0..CHUNKS).rev() {
            let first = (head * CHUNKS + chunk) * SIDE * SIDE;
            let [q, k, v, c] = [&q, &k, &v, &cotangent]
                .map(|of| move |row: usize, col: usize| f64::from(of[first + row * SIDE + col]));
            let entry = |dim: usize, col: usize| {
                if chunk == 0 { 0.0 } else { exits[first - SIDE * SIDE + dim * SIDE + col] }
            };
            let left = |row| decayed(DecayKind::PerHead, head, row, 0);
            let end = left(SIDE - 1);
            // What a row keeps of one before it, or of its own.
            let kept = |row: usize, before: usize| if before <= row { (left(row) - left(before)).exp2() } else { 0.0 };
            let scores = square(|row, before| kept(row, before) * sum(|dim| q(row, dim), |dim| k(before, dim)));
            let gains = square(|row, before| kept(row, before) * sum(|col| c(row, col), |col| v(before, col)));
            let by_state = square(|row, dim| {
                (end - left(row)).exp2() * sum(|col| v(row, col), |col| exit[dim * SIDE + col])
            });
            let of_v = square(|row, col| {
                sum(|after| scores[after * SIDE + row], |after| c(after, col))
                    + (end - left(row)).exp2() * sum(|dim| k(row, dim), |dim| exit[dim * SIDE + col])
            });
            let of_q = square(|row, dim| {
                left(row).exp2() * sum(|col| c(row, col), |col| entry(dim, col))
                    + sum(|before| gains[row * SIDE + before], |before| k(before, dim))
            });
            let of_k = square(|row, dim| {
                by_state[row * SIDE + dim] + sum(|after| gains[after * SIDE + row], |after| q(after, dim))
            });
            for row in 0..SIDE {
                let of_row = |of: &[f64], dim: usize| of[row * SIDE + dim];
                decays[first / SIDE + row] = sum(|dim| q(row, dim), |dim| of_row(&of_q, dim))
                    - sum(|dim| k(row, dim), |dim| of_row(&of_k, dim));
            }
            let through: f64 = (0..SIDE)
                .map(|i| {
                    end.exp2() * sum(|col| entry(i, col), |col| exit[i * SIDE + col])
                        + sum(|dim| k(i, dim), |dim| by_state[i * SIDE + dim])
                })
                .sum();
            decays[first / SIDE + SIDE - 1] += through;
            into_state[first..][..SIDE * SIDE].copy_from_slice(&exit);
            for (all, of_chunk) in [(&mut dq, of_q), (&mut dk, of_k), (&mut dv, of_v)] {
                all[first..][..SIDE * SIDE].copy_from_slice(&of_chunk);
            }
            exit = square(|dim, col| {
                end.exp2() * exit[dim * SIDE + col] + sum(|row| q(row, dim) * left(row).exp2(), |row| c(row, col))
            });
        }
        into_first.extend(exit);
    }
    decays.iter_mut().for_each(|decay| *decay *= std::f64::consts::LN_2);

    let spec = |kind| ChunkRecurrenceBwdSpec {
        target_sm,
        io_dtype: ReductionIoDType::Bf16,
        requested_key_heads: 0,
        req: RecurrencePlanRequest {
            kind,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerHead,
            delta_rule: false,
            batch: HEADS as u32,
            seq_len: (CHUNKS * SIDE) as u32,
            num_heads: 1,
            key_dim: SIDE as u32,
            value_dim: SIDE as u32,
            conv_width: 0,
            has_skip: false,
            has_state_in: false,
            has_state_out: false,
            has_silu: false,
            has_bias: false,
            accurate: false,
            uses_pdl: false,
            requested_chunk_size: SIDE as u32,
            requested_value_block: 0,
        },
    };
    // Each head a row of the batch, `[B, T, H, D]` of one head each.
    let (sequence, states) = (sizes(&[HEADS, CHUNKS * SIDE, 1, SIDE]), sizes(&[HEADS, 1, CHUNKS, SIDE, SIDE]));
    let [q, k, v, cotangent] = [&q, &k, &v, &cotangent].map(|values| upload(&gpu, &mut stream, &sequence, values));
    let left: Vec<f32> = (0..HEADS * CHUNKS * SIDE)
        .map(|at| decayed(DecayKind::PerHead, at / (CHUNKS * SIDE), at % SIDE, 0) as f32)
        .collect();
    let left = gpu.from_host(&mut stream, BufferDType::F32, &sequence[..3], &left).unwrap();
    // Each chunk's entering state, the forward's exit state before it (`ChunkFwdH`'s), the first chunk's zero.
    let entering: Vec<f32> = (0..exits.len())
        .map(|at| if at / (SIDE * SIDE) % CHUNKS == 0 { 0.0 } else { exits[at - SIDE * SIDE] as f32 })
        .collect();
    let entering = gpu.from_host(&mut stream, BufferDType::F32, &states, &entering).unwrap();
    let back = emit_recurrence_chunk_bwd_dq_dh_ptx(spec(RecurrenceKernelKind::ChunkBwdDqDh)).unwrap();
    let state = gpu.zeros(&mut stream, BufferDType::F32, &states).unwrap();
    let first = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[HEADS, 1, SIDE, SIDE])).unwrap();
    let [of_q, of_k, of_v] = [(); 3].map(|()| gpu.zeros(&mut stream, BufferDType::Bf16, &sequence).unwrap());
    let launch = load(&gpu, &back).launch(&[&q, &k, &cotangent, &left], &[&state, &first, &of_v], &[]);
    stream.run(launch.unwrap()).unwrap();
    let each = emit_recurrence_chunk_bwd_wy_key_ptx(spec(RecurrenceKernelKind::ChunkBwdWyKey)).unwrap();
    let of_left = gpu.zeros(&mut stream, BufferDType::F32, &sequence[..3]).unwrap();
    let launch = load(&gpu, &each).launch(
        &[&q, &k, &v, &cotangent, &entering, &state, &left],
        &[&of_q, &of_k, &of_left],
        &[],
    );
    stream.run(launch.unwrap()).unwrap();
    for (name, got, want) in [
        ("states", &state, &into_state),
        ("first state", &first, &into_first),
        ("values", &of_v, &dv),
        ("queries", &of_q, &dq),
        ("keys", &of_k, &dk),
        ("decays", &of_left, &decays),
    ] {
        assert_near(name, &values(&mut stream, got), want, 0.02);
    }
}
