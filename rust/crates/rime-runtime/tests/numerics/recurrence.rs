//! A recurrence by chunks of its sequence, against 64-bit arithmetic: the solve within a chunk, the state after each and
//! the outputs, without decay, with one for each head and with one for each dimension of the keys.

use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::recurrence::{
    ChunkReadout, ChunkRecurrenceBwdSpec, ChunkSlots, DecayKind, RecurrenceCodegenSpec, RecurrenceKernelKind,
    RecurrencePlanRequest, RecurrenceStage, derive_chunked_swizzle, emit_recurrence_chunk_bwd_dq_dh_ptx,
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

/// The value heads and key heads of `a_recurrence_by_chunks_goes_back_to_its_gradients`, each key head read by two
/// value heads, and its tokens: short of three whole chunks, so its last chunk is a tail.
const VALUE_HEADS: usize = 4;
const KEY_HEADS: usize = 2;
const TOKENS: usize = CHUNKS * SIDE - 17;

/// `len` values from -0.17 to 0.17, other ones for each seed, each element its own (heads interleaved, so a head's
/// values are none of another's).
fn drawn(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 37 + i / SIDE * 11 + seed) % 23) as f32 / 64.0 - 0.171875).collect()
}

/// The gradients of `sum(cotangent * output)` by the states between chunks, the entering state, and the queries, keys,
/// values and decays of a `[1, T, H, D]` recurrence of four value heads over two key heads, from two launches: one
/// back over the chunks, one for each of them. Its tokens end in a tail chunk, its entering state is not zero, and
/// each value head's gradient is held to that head's own VJP, computed in float64 chunk by chunk from its key head's
/// queries and keys (a grouped head reading contiguous rows, or a first chunk reading no entering state, is off).
#[test]
fn a_recurrence_by_chunks_goes_back_to_its_gradients() {
    let (gpu, mut stream, target_sm) = device();
    let (q, k) = (drawn(TOKENS * KEY_HEADS * SIDE, 3), drawn(TOKENS * KEY_HEADS * SIDE, 1));
    let (v, cotangent) = (drawn(TOKENS * VALUE_HEADS * SIDE, 2), drawn(TOKENS * VALUE_HEADS * SIDE, 4));
    let h0: Vec<f32> = drawn(VALUE_HEADS * SIDE * SIDE, 9).iter().map(|x| x / 4.0).collect();
    let valid = |chunk: usize| (TOKENS - chunk * SIDE).min(SIDE);
    let left = |head: usize, row: usize| decayed(DecayKind::PerHead, head, row, 0);
    let square_len = SIDE * SIDE;
    let [mut entering, mut into_state] = [(); 2].map(|()| vec![0.0; VALUE_HEADS * CHUNKS * square_len]);
    let mut into_first = vec![0.0; VALUE_HEADS * square_len];
    let [mut dq, mut dk, mut dv] = [(); 3].map(|()| vec![0.0; TOKENS * VALUE_HEADS * SIDE]);
    let mut decays = vec![0.0; TOKENS * VALUE_HEADS];
    for head in 0..VALUE_HEADS {
        let key_head = head / (VALUE_HEADS / KEY_HEADS);
        // A chunk's row of a `[1, T, H, D]` operand at its head, zero past the chunk's tokens.
        let at = |of: &[f32], heads: usize, head: usize, chunk: usize, row: usize, col: usize| {
            if row < valid(chunk) { f64::from(of[((chunk * SIDE + row) * heads + head) * SIDE + col]) } else { 0.0 }
        };
        let q = |chunk, row, dim| at(&q, KEY_HEADS, key_head, chunk, row, dim);
        let k = |chunk, row, dim| at(&k, KEY_HEADS, key_head, chunk, row, dim);
        let v = |chunk, row, col| at(&v, VALUE_HEADS, head, chunk, row, col);
        let c = |chunk, row, col| at(&cotangent, VALUE_HEADS, head, chunk, row, col);
        // A chunk's exponent at a row, a tail's past its last token its last one's.
        let left = |chunk: usize, row: usize| left(head, row.min(valid(chunk) - 1));
        let state = |chunk: usize| (head * CHUNKS + chunk) * square_len;
        // The forward's state entering each chunk, the first the entering state.
        let mut carried: Vec<f64> = h0[head * square_len..][..square_len].iter().map(|x| f64::from(*x)).collect();
        for chunk in 0..CHUNKS {
            entering[state(chunk)..][..square_len].copy_from_slice(&carried);
            let end = left(chunk, SIDE - 1);
            carried = square(|dim, col| {
                end.exp2() * carried[dim * SIDE + col]
                    + sum(|row| k(chunk, row, dim) * (end - left(chunk, row)).exp2(), |row| v(chunk, row, col))
            });
        }
        let mut exit = vec![0.0; square_len];
        for chunk in (0..CHUNKS).rev() {
            let entry = |dim: usize, col: usize| entering[state(chunk) + dim * SIDE + col];
            let end = left(chunk, SIDE - 1);
            // What a row keeps of one before it, or of its own.
            let kept = |row: usize, before: usize| {
                if before <= row { (left(chunk, row) - left(chunk, before)).exp2() } else { 0.0 }
            };
            let scores =
                square(|row, before| kept(row, before) * sum(|dim| q(chunk, row, dim), |dim| k(chunk, before, dim)));
            let gains =
                square(|row, before| kept(row, before) * sum(|col| c(chunk, row, col), |col| v(chunk, before, col)));
            let by_state = square(|row, dim| {
                (end - left(chunk, row)).exp2() * sum(|col| v(chunk, row, col), |col| exit[dim * SIDE + col])
            });
            let of_v = square(|row, col| {
                sum(|after| scores[after * SIDE + row], |after| c(chunk, after, col))
                    + (end - left(chunk, row)).exp2() * sum(|dim| k(chunk, row, dim), |dim| exit[dim * SIDE + col])
            });
            let of_q = square(|row, dim| {
                left(chunk, row).exp2() * sum(|col| c(chunk, row, col), |col| entry(dim, col))
                    + sum(|before| gains[row * SIDE + before], |before| k(chunk, before, dim))
            });
            let of_k = square(|row, dim| {
                by_state[row * SIDE + dim] + sum(|after| gains[after * SIDE + row], |after| q(chunk, after, dim))
            });
            let through: f64 = (0..SIDE)
                .map(|i| {
                    end.exp2() * sum(|col| entry(i, col), |col| exit[i * SIDE + col])
                        + sum(|dim| k(chunk, i, dim), |dim| by_state[i * SIDE + dim])
                })
                .sum();
            into_state[state(chunk)..][..square_len].copy_from_slice(&exit);
            for row in 0..valid(chunk) {
                let token = chunk * SIDE + row;
                let of_row = |of: &[f64], dim: usize| of[row * SIDE + dim];
                decays[token * VALUE_HEADS + head] = sum(|dim| q(chunk, row, dim), |dim| of_row(&of_q, dim))
                    - sum(|dim| k(chunk, row, dim), |dim| of_row(&of_k, dim))
                    + if row + 1 == valid(chunk) { through } else { 0.0 };
                for (all, of_chunk) in [(&mut dq, &of_q), (&mut dk, &of_k), (&mut dv, &of_v)] {
                    all[(token * VALUE_HEADS + head) * SIDE..][..SIDE].copy_from_slice(&of_chunk[row * SIDE..][..SIDE]);
                }
            }
            exit = square(|dim, col| {
                end.exp2() * exit[dim * SIDE + col]
                    + sum(|row| q(chunk, row, dim) * left(chunk, row).exp2(), |row| c(chunk, row, col))
            });
        }
        into_first[head * square_len..][..square_len].copy_from_slice(&exit);
    }
    decays.iter_mut().for_each(|decay| *decay *= std::f64::consts::LN_2);

    let spec = |kind, token_tape| ChunkRecurrenceBwdSpec {
        target_sm,
        io_dtype: ReductionIoDType::Bf16,
        requested_key_heads: KEY_HEADS as u32,
        requested_chunks: 0,
        reads: false,
        slots: ChunkSlots::NONE,
        gated: false,
        readout: ChunkReadout::After,
        token_tape,
        score_tape: false,
        wide: false,
        own: false,
        req: RecurrencePlanRequest {
            kind,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerHead,
            delta_rule: false,
            batch: 1,
            seq_len: TOKENS as u32,
            num_heads: VALUE_HEADS as u32,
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
    let keys = sizes(&[1, TOKENS, KEY_HEADS, SIDE]);
    let tokens = sizes(&[1, TOKENS, VALUE_HEADS, SIDE]);
    let states = sizes(&[1, VALUE_HEADS, CHUNKS, SIDE, SIDE]);
    let [q, k] = [&q, &k].map(|values| upload(&gpu, &mut stream, &keys, values));
    let [v, cotangent] = [&v, &cotangent].map(|values| upload(&gpu, &mut stream, &tokens, values));
    let exponents: Vec<f32> =
        (0..TOKENS * VALUE_HEADS).map(|at| left(at % VALUE_HEADS, at / VALUE_HEADS % SIDE) as f32).collect();
    let exponents = gpu.from_host(&mut stream, BufferDType::F32, &tokens[..3], &exponents).unwrap();
    // Each chunk's entering state (`ChunkFwdH`'s), the first chunk's the entering state, on a tape of fp32 or, as
    // the tensor cores read it, of the tokens' dtype: the states' and the adjoints' alike.
    let entering: Vec<f32> = entering.iter().map(|x| *x as f32).collect();
    for (token_tape, tape) in [(false, BufferDType::F32), (true, BufferDType::Bf16)] {
        let entering = if token_tape {
            upload(&gpu, &mut stream, &states, &entering)
        } else {
            gpu.from_host(&mut stream, tape, &states, &entering).unwrap()
        };
        let back = emit_recurrence_chunk_bwd_dq_dh_ptx(spec(RecurrenceKernelKind::ChunkBwdDqDh, token_tape)).unwrap();
        let state = gpu.zeros(&mut stream, tape, &states).unwrap();
        let first = gpu.zeros(&mut stream, BufferDType::F32, &sizes(&[1, VALUE_HEADS, SIDE, SIDE])).unwrap();
        let [of_q, of_k, of_v] = [(); 3].map(|()| gpu.zeros(&mut stream, BufferDType::Bf16, &tokens).unwrap());
        let launch = load(&gpu, &back).launch(&[&q, &k, &cotangent, &exponents], &[&state, &first, &of_v], &[]);
        stream.run(launch.unwrap()).unwrap();
        let each = emit_recurrence_chunk_bwd_wy_key_ptx(spec(RecurrenceKernelKind::ChunkBwdWyKey, token_tape)).unwrap();
        let of_exponents = gpu.zeros(&mut stream, BufferDType::F32, &tokens[..3]).unwrap();
        let launch = load(&gpu, &each).launch(
            &[&q, &k, &v, &cotangent, &entering, &state, &exponents],
            &[&of_q, &of_k, &of_exponents],
            &[],
        );
        stream.run(launch.unwrap()).unwrap();
        for (name, got, want) in [
            ("states", &state, &into_state),
            ("entering state", &first, &into_first),
            ("values", &of_v, &dv),
            ("queries", &of_q, &dq),
            ("keys", &of_k, &dk),
            ("decays", &of_exponents, &decays),
        ] {
            assert_near(&format!("{name} (token tape {token_tape})"), &values(&mut stream, got), want, 0.02);
        }
    }
}
