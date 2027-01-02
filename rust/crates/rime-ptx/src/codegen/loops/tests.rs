use std::collections::HashMap;

use rime_facts::TargetSm;

use super::*;
use crate::codegen::numbers::{self, Argument, reduced};
use crate::codegen::machine::launch::{f16_to_f32, f32_to_bf16, f32_to_f16};

const TARGETS: [TargetSm; 6] =
    [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a];

/// Runs the kernel for `loops` on buffers that start `shift` bytes past an aligned address. Outputs start as `0xa5`.
fn run(loops: &Loops, inputs: &[Vec<u8>], shift: u64) -> Vec<Vec<u8>> {
    let out_slots = loops.outputs.len() - loops.in_place.len();
    run_shifted(loops, inputs, &vec![shift; inputs.len() + out_slots])
}

/// Runs `loops` on `inputs` with an independent byte alignment shift per buffer (`inputs` followed
/// by non-aliased `outputs`), verifying all targets emit cleanly.
fn run_shifted(loops: &Loops, inputs: &[Vec<u8>], shifts: &[u64]) -> Vec<Vec<u8>> {
    let kernel = emit(loops, TargetSm::Sm103a).expect("a kernel");
    for target in TARGETS {
        emit(loops, target).expect("a kernel");
    }
    let mut memory: Vec<Vec<u8>> = inputs.to_vec();
    let mut places: HashMap<String, usize> = (0..inputs.len()).map(|nth| (format!("in{nth}"), nth)).collect();
    for (nth, output) in loops.outputs.iter().enumerate() {
        let own = loops.in_place.iter().find(|(output, _)| *output == nth).map(|(_, input)| *input);
        places.insert(format!("out{nth}"), own.unwrap_or(memory.len()));
        if own.is_none() {
            memory.push(vec![0xa5; (output.count * output.ty.bytes()) as usize]);
        }
    }
    assert_eq!(shifts.len(), memory.len(), "one alignment shift per distinct buffer");
    launch_shifted(&kernel, &places, &mut memory, shifts);
    (0..loops.outputs.len()).map(|nth| memory[places[&format!("out{nth}")]].clone()).collect()
}

/// Runs all of `kernel`, whose parameters are the buffers `places` names, on `memory`.
fn launch(kernel: &GeneratedKernel, places: &HashMap<String, usize>, memory: &mut [Vec<u8>], shift: u64) {
    launch_shifted(kernel, places, memory, &vec![shift; memory.len()]);
}

fn launch_shifted(
    kernel: &GeneratedKernel,
    places: &HashMap<String, usize>,
    memory: &mut [Vec<u8>],
    shifts: &[u64],
) {
    let arguments: Vec<(&str, Argument)> = places
        .iter()
        .map(|(name, &buffer)| (name.as_str(), Argument::Buffer { buffer, first: shifts[buffer] as usize }))
        .collect();
    let shifted = memory
        .iter()
        .zip(shifts)
        .map(|(bytes, &shift)| [vec![0xa5; shift as usize], bytes.clone()].concat())
        .collect();
    let run = numbers::launch(kernel, &arguments, shifted).unwrap_or_else(|why| panic!("{why}"));
    for ((bytes, after), &shift) in memory.iter_mut().zip(run.buffers).zip(shifts) {
        bytes.copy_from_slice(&after[shift as usize..]);
    }
}

fn floats(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|val| val.to_le_bytes()).collect()
}

fn read(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|val| f32::from_le_bytes(*val)).collect()
}

fn buffer(ty: Ty, count: u64) -> Buffer {
    Buffer { ty, count }
}

fn load(input: usize, at: Index) -> Node {
    Node::Load { input, at }
}

/// One part that stores its last node in the order of its dimensions.
fn each(dims: &[u64], nodes: Vec<Node>) -> Part {
    let at = (0..dims.len()).fold(Index::default(), |at, dim| at.times(dims[dim] as i64).plus(&Index::dim(dim)));
    let of = nodes.len() - 1;
    Part { dims: dims.to_vec(), nodes, fold: None, stores: vec![Store::new(0, at, of)] }
}

fn one(inputs: Vec<Buffer>, output: Buffer, part: Part) -> Loops {
    Loops { inputs, outputs: vec![output], parts: vec![part], in_place: Vec::new(), scalars: Vec::new() }
}

/// Aligned to a vector, and not.
const SHIFTS: [u64; 2] = [0, 8];

/// A warp fold between two long runs of pointwise work, as in an optimizer
/// update. The focused and exhaustive audits must agree on alignment and
/// hazards. Moving each buffer's address must not cause another grid sweep.
#[test]
fn a_middle_warp_fold_is_audited_without_sweeping_the_grid() {
    let target = TargetSm::Sm90a;
    let facts = NvidiaTargetFacts::for_sm(target).expect("a catalogued target");
    // Enough that each thread moves a vector of four.
    let count = 4 * u64::from(facts.multiprocessors) * u64::from(facts.resident_threads);
    let doubled = |input: usize| Part {
        dims: vec![count],
        nodes: vec![load(input, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)],
        fold: None,
        stores: vec![Store::new(input, Index::dim(0), 1)],
    };
    let (rows, columns) = (64u64, 64u64);
    let summed = Part {
        dims: vec![rows],
        nodes: vec![
            Node::Const(Ty::F32, 0),
            Node::Held(0),
            load(2, Index::dim(0).times(columns as i64).plus(&Index::dim(1))),
            Node::Binary(Binary::Add, 1, 2),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 4),
        ],
        fold: Some(Fold { dims: vec![columns], inits: vec![0], next: vec![3], joined: vec![5], then: Vec::new(), stages: Vec::new() }),
        stores: vec![Store::new(2, Index::dim(0), 1)],
    };
    let loops = Loops {
        inputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count), buffer(Ty::F32, rows * columns)],
        outputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count), buffer(Ty::F32, rows)],
        parts: vec![doubled(0), summed, doubled(1)],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let kernel = emit(&loops, target).expect("a kernel");
    let GridDimRule::Fixed(grid) = kernel.formal_abi.grid_rules[0] else { unreachable!("loops have a grid of their own") };
    let audit = |entry: &PtxKernel| crate::codegen::protocol::audit_protocol(entry, &kernel.formal_abi, facts, kernel.turns)
        .expect("a synchronized kernel");
    let mut entry = kernel.module.kernels[0].clone();
    let audited = audit(&entry);
    entry.body.samples.fold_blocks.clear();
    let swept = audit(&entry);
    assert!(audited.clusters < grid as usize);
    assert!((grid as usize..2 * grid as usize).contains(&swept.clusters));
    assert_eq!(audited.defects, swept.defects);
    assert_eq!(audited.starts, swept.starts);
    assert_eq!((&audited.starts.args[..], &audited.starts.rets[..]), (&[4; 3][..], &[4; 3][..]));

    // A hole in the middle output must still fail, including where the
    // last step repeats an earlier store so the write count looks right.
    let mut short = loops;
    short.outputs[2].count += 1;
    assert!(emit(&short, target).is_err());
    short.outputs[2].count = rows;
    short.parts[1].stores[0].at = Index::dim(0).rem(rows - 1, &[rows]);
    assert!(emit(&short, target).is_err());

    // A tiled SMEM transpose between two long pointwise parts also publishes its CTA edges so
    // `audit_protocol` proves its `bar.sync 0` without a full-grid sweep.
    let transposed = Part {
        dims: vec![rows, columns],
        nodes: vec![load(2, Index::dim(1).times(rows as i64).plus(&Index::dim(0)))],
        fold: None,
        stores: vec![Store::new(2, Index::dim(0).times(columns as i64).plus(&Index::dim(1)), 0)],
    };
    let tr_loops = Loops {
        inputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count), buffer(Ty::F32, rows * columns)],
        outputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count), buffer(Ty::F32, rows * columns)],
        parts: vec![doubled(0), transposed, doubled(1)],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let tr_kernel = emit(&tr_loops, target).expect("middle tiled transpose kernel");
    assert_eq!(tr_kernel.formal_abi.smem_bytes, 4224);
    let GridDimRule::Fixed(tr_grid) = tr_kernel.formal_abi.grid_rules[0] else {
        unreachable!("loops have a grid of their own")
    };
    let tr_audit = |entry: &PtxKernel| {
        crate::codegen::protocol::audit_protocol(entry, &tr_kernel.formal_abi, facts, tr_kernel.turns)
            .expect("synchronized tiled transpose")
    };
    let mut tr_entry = tr_kernel.module.kernels[0].clone();
    let tr_audited = tr_audit(&tr_entry);
    tr_entry.body.samples.fold_blocks.clear();
    let tr_swept = tr_audit(&tr_entry);
    assert!(tr_audited.clusters < tr_grid as usize);
    assert!((tr_grid as usize..2 * tr_grid as usize).contains(&tr_swept.clusters));
    assert_eq!(tr_audited.defects, tr_swept.defects);
    assert_eq!(tr_audited.starts, tr_swept.starts);
}

#[test]
fn elements_are_computed_wherever_they_come_from() {
    // y[i, j] = a[j, i] * b[j] + 1, whose rows do and do not fill vectors.
    for (rows, columns) in [(3u64, 8u64), (5, 7), (1, 1), (300, 4)] {
        let a: Vec<f32> = (0..rows * columns).map(|val| val as f32).collect();
        let b: Vec<f32> = (0..columns).map(|val| val as f32 - 2.0).collect();
        let (i, j) = (Index::dim(0), Index::dim(1));
        let nodes = vec![
            load(0, j.clone().times(rows as i64).plus(&i)),
            load(1, j),
            Node::Const(Ty::F32, 1f32.to_bits().into()),
            Node::Fma(0, 1, 2),
        ];
        let f32s = |count| buffer(Ty::F32, count);
        let loops = one(vec![f32s(rows * columns), f32s(columns)], f32s(rows * columns), each(&[rows, columns], nodes));
        let want: Vec<f32> =
            (0..rows * columns).map(|at| a[(at % columns * rows + at / columns) as usize] * b[(at % columns) as usize] + 1.0).collect();
        for shift in SHIFTS {
            assert_eq!(read(&run(&loops, &[floats(&a), floats(&b)], shift)[0]), want, "{rows}x{columns}");
        }
    }
}

#[test]
fn every_type_is_loaded_and_stored_as_it_is() {
    let types = [
        Ty::Pred, Ty::S8, Ty::S16, Ty::S32, Ty::S64, Ty::U8, Ty::U16, Ty::U32, Ty::U64, Ty::F16, Ty::Bf16, Ty::F32, Ty::F64,
    ];
    for ty in types {
        for count in [1, 15, 37, 64] {
            // Bytes that are numbers of every type.
            let bytes = (0..count * ty.bytes()).map(|at| if ty == Ty::Pred { at % 3 % 2 } else { at * 37 % 120 } as u8).collect();
            let bytes: Vec<u8> = bytes;
            let loops = one(vec![buffer(ty, count)], buffer(ty, count), each(&[count], vec![load(0, Index::dim(0))]));
            for shift in SHIFTS {
                assert_eq!(run(&loops, std::slice::from_ref(&bytes), shift)[0], bytes, "{ty:?} {count}");
            }
        }
    }
}

#[test]
fn halves_that_are_only_moved_keep_every_bit() {
    // What is no number has many forms, of which arithmetic leaves one.
    let count = 1 << 16;
    let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let back: Vec<u8> = (0..=u16::MAX).rev().flat_map(u16::to_le_bytes).collect();
    let turned = Index::constant(count as i64 - 1).plus(&Index::dim(0).times(-1));
    for (ty, to) in [(Ty::F16, Ty::U16), (Ty::Bf16, Ty::S16), (Ty::U16, Ty::F16), (Ty::F16, Ty::Bf16), (Ty::F16, Ty::F16)] {
        let picked = vec![
            load(0, turned.clone()),
            load(1, Index::dim(0)),
            Node::Compare(Compare::Eq, 1, 1),
            Node::Select(2, 0, 0),
            Node::Bitcast(to, 3),
        ];
        let loops = one(vec![buffer(ty, count), buffer(Ty::U16, count)], buffer(to, count), each(&[count], picked));
        for shift in SHIFTS {
            assert!(run(&loops, &[bytes.clone(), bytes.clone()], shift)[0] == back, "{ty:?} as {to:?}");
        }
    }
    let loops = one(Vec::new(), buffer(Ty::F16, 9), each(&[9], vec![Node::Const(Ty::F16, 0x7c01)]));
    assert_eq!(run(&loops, &[], 0)[0], [0x01, 0x7c].repeat(9));
}

/// The bits of the float of type `ty`, of 16 bits, nearest to `val`: the even one of two as near.
fn half(ty: Ty, val: f64) -> u16 {
    let (digits, least) = if ty == Ty::F16 { (10, -24) } else { (7, -133) };
    let size = val.abs();
    let exponent = (size.to_bits() >> 52) as i32 - 1023;
    let unit = 2f64.powi((exponent - digits).max(least));
    let near = ((size / unit).round_ties_even() * unit) as f32;
    let bits = if ty == Ty::F16 { f32_to_f16(near) } else { f32_to_bf16(near) };
    bits | u16::from(val.is_sign_negative()) << 15
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|val| u16::from_le_bytes(*val)).collect()
}

#[test]
fn numbers_of_many_digits_are_rounded_once() {
    // Between two floats of 16 bits, and a little to either side, which a float of 32 does not show.
    let mut points = vec![0.0, -0.0, 65519.99999999, 65520.0, 1e300, -1e300, 3.4e38, 2f64.powi(-25), 1e-310];
    for digits in [7, 10] {
        for exponent in [-140, -133, -126, -25, -24, -20, -14, -3, 0, 1, 15, 16, 40, 100] {
            for part in [0, 1, 5] {
                let between = 1.0 + (f64::from(part) + 0.5) * 2f64.powi(-digits);
                for off in [0.0, 2f64.powi(-26), -(2f64.powi(-26)), 2f64.powi(-50), -(2f64.powi(-50))] {
                    points.extend([(between + off) * 2f64.powi(exponent), -(between + off) * 2f64.powi(exponent)]);
                }
            }
        }
    }
    let integers: Vec<i64> = points.iter().filter(|val| val.abs() < 2f64.powi(62)).map(|val| *val as i64)
        .chain((0..60).flat_map(|by| [(1 << by) + (1 << by >> 11) + 1, (1 << by) + (1 << by >> 8) + 1, -(1 << by) - (1 << by >> 8) - 1]))
        .collect();
    let converted = |from: Ty, to: Ty, bytes: Vec<u8>| {
        let count = bytes.len() as u64 / from.bytes();
        let nodes = vec![load(0, Index::dim(0)), Node::Convert(to, 0)];
        halves(&run(&one(vec![buffer(from, count)], buffer(to, count), each(&[count], nodes)), &[bytes], 0)[0])
    };
    for to in [Ty::F16, Ty::Bf16] {
        let found = converted(Ty::F64, to, points.iter().flat_map(|val| val.to_le_bytes()).collect());
        for (point, found) in points.iter().zip(found) {
            assert_eq!(found, half(to, *point), "{point:e} as {to:?}");
        }
        for from in [Ty::S64, Ty::U64, Ty::S32, Ty::U32] {
            let bytes = from.bytes() as usize;
            let vals: Vec<i64> = integers.iter().copied().map(|val| match from {
                Ty::S64 => val,
                Ty::U64 => val.wrapping_abs(),
                Ty::S32 => i64::from(val as i32),
                _ => i64::from(val as u32),
            }).collect();
            let found = converted(from, to, vals.iter().flat_map(|val| val.to_le_bytes()[..bytes].to_vec()).collect());
            for (val, found) in vals.iter().zip(found) {
                // One with more digits than 64-bit floats have keeps its first, and an odd one for the rest.
                let cut = (64 - val.unsigned_abs().leading_zeros()).saturating_sub(51);
                let first = val.unsigned_abs() >> cut;
                let odd = first | u64::from(first << cut != val.unsigned_abs());
                let want = odd as f64 * 2f64.powi(cut as i32);
                assert_eq!(found, half(to, if *val < 0 { -want } else { want }), "{val} of {from:?} as {to:?}");
            }
        }
    }

    // a * b + c, whose exact value has at most 80 digits.
    let some = |seed: u32| (0..4000u32).map(move |nth| {
        let bits = nth.wrapping_add(seed).wrapping_mul(0x9e37_79b9) >> 13;
        let bits = bits as u16;
        if bits & 0x7c00 == 0x7c00 { bits & 0x83ff } else { bits }
    });
    // 1 + 2^-10 squared is 2^-20 more than the middle of two of 11 digits, once 2^-11 less 2^-9 is added; and so on.
    let near = [(0x3c01u16, 0x3c01u16, 0x1000u16), (0x3c01, 0x3c01, 0x9000), (0x3bff, 0x3bff, 0x0001), (0x4001, 0x3c01, 0x8001)];
    let all: Vec<(u16, u16, u16)> = some(1).zip(some(77)).zip(some(5000)).map(|((a, b), c)| (a, b, c)).chain(near).collect();
    let count = all.len() as u64;
    let nodes = vec![load(0, Index::dim(0)), load(1, Index::dim(0)), load(2, Index::dim(0)), Node::Fma(0, 1, 2)];
    let loops = one(vec![buffer(Ty::F16, count); 3], buffer(Ty::F16, count), each(&[count], nodes));
    let column = |of: fn(&(u16, u16, u16)) -> u16| all.iter().flat_map(|all| of(all).to_le_bytes()).collect::<Vec<u8>>();
    let found = run(&loops, &[column(|all| all.0), column(|all| all.1), column(|all| all.2)], 0);
    for ((a, b, c), found) in all.iter().zip(halves(&found[0])) {
        // In units of 2^-48.
        let whole = |bits: u16, by: i32| (f64::from(f16_to_f32(bits)) * 2f64.powi(by)) as i128;
        let exact = whole(*a, 24) * whole(*b, 24) + whole(*c, 48);
        let size = exact.unsigned_abs();
        let cut = (128 - size.leading_zeros()).saturating_sub(51);
        let odd = size >> cut | u128::from(size >> cut << cut != size);
        let want = odd as f64 * 2f64.powi(cut as i32 - 48);
        let want = half(Ty::F16, if exact < 0 { -want } else { want });
        assert_eq!(found & 0x7fff, want & 0x7fff, "{a:#x} * {b:#x} + {c:#x}");
        assert!(want & 0x7fff == 0 || found == want, "{a:#x} * {b:#x} + {c:#x}");
    }
}

/// Distinct columns expose both an over-wide load at the end of a row
/// and an over-wide store over the adjacent thread's partial sums.
#[test]
fn streaming_words_fold_only_the_columns_the_thread_owns() {
    let target = TargetSm::Sm90a;
    let facts = NvidiaTargetFacts::for_sm(target).unwrap();
    let (rows, columns) = (7, 2048);
    let at = Index::dim(1).times(columns as i64).plus(&Index::dim(0));
    let part = Part {
        dims: vec![columns],
        nodes: vec![
            Node::Const(Ty::F32, 0), Node::Held(0), load(0, at), Node::Convert(Ty::F32, 2),
            Node::Binary(Binary::Add, 1, 3),
        ],
        fold: Some(Fold::alone(vec![rows], vec![0], vec![4])),
        stores: vec![Store::new(0, Index::dim(0), 1)],
    };
    let loops = one(vec![buffer(Ty::Bf16, rows * columns)], buffer(Ty::F32, columns), part);
    let buffers = Buffers { inputs: &loops.inputs, outputs: &loops.outputs, in_place: &[], initial: &[], scalars: &[] };
    let mut sums = vec![0.0; columns as usize];
    let input: Vec<_> = (0..rows * columns).flat_map(|at| {
        let x = ((at * 19) % 137) as f32;
        sums[(at % columns) as usize] += x;
        f32_to_bf16(x).to_le_bytes()
    }).collect();
    let places = HashMap::from([("in0".to_owned(), 0), ("out0".to_owned(), 1)]);
    let base_device = Parallelism::of(&facts).unwrap();
    for units in [4, 8, 16] {
        let stream = Some(Stream { l2: 0, latency: BLOCK as u32, units, cycles: 1, sms: 1 });
        let device = Parallelism {
            resident: BLOCK,
            multiprocessors: 1,
            stream,
            sums: false,
            ..base_device
        };
        let written = write::write(&loops, &facts, device).unwrap();
        assert_eq!(written.steps * u64::from(units), columns * 2);
        let kernel = certified(Emitter::Loops, written, &buffers, (BLOCK, 0), facts, LoopsLaunch::default()).unwrap();
        for shift in SHIFTS {
            let mut memory = vec![input.clone(), vec![0xa5; columns as usize * 4]];
            launch(&kernel, &places, &mut memory, shift);
            assert_eq!(read(&memory[1]), sums);
        }
    }
}

#[test]
fn folds_go_over_every_element_once() {
    // The sum, and the first largest with its place, over some of three dimensions: by a thread, and by the threads of
    // a warp, which join what they found as the first largest of all.
    let vals: Vec<f32> = (0..270).map(|val| ((val * 61) % 97) as f32).collect();
    for dims in [[6u64, 5, 9], [9, 5, 6]] {
        for (over, joined) in [vec![1, 2], vec![0], vec![2], vec![0, 1, 2], vec![0, 2]].into_iter().flat_map(|over| {
            [(over.clone(), Vec::new()), (over, vec![16, 22, 23])]
        }) {
            let kept: Vec<usize> = (0..3).filter(|dim| !over.contains(dim)).collect();
            let counter = |dim: usize| match kept.iter().position(|kept| *kept == dim) {
                Some(nth) => Index::dim(nth),
                None => Index::dim(kept.len() + over.iter().filter(|other| **other < dim).count()),
            };
            let at = (0..3).fold(Index::default(), |at, dim| at.times(dims[dim] as i64).plus(&counter(dim)));
            let nodes = vec![
                Node::Const(Ty::F32, 0),
                Node::Const(Ty::F32, (-1f32).to_bits().into()),
                Node::Const(Ty::S64, 0),
                Node::Held(0),
                Node::Held(1),
                Node::Held(2),
                load(0, at.clone()),
                Node::Binary(Binary::Add, 3, 6),
                Node::Compare(Compare::Gt, 6, 4),
                Node::Select(8, 6, 4),
                Node::Count(at),
                Node::Select(8, 10, 5),
                Node::Convert(Ty::F32, 5),
                Node::Beside(0),
                Node::Beside(1),
                Node::Beside(2),
                Node::Binary(Binary::Add, 3, 13),
                Node::Compare(Compare::Gt, 14, 4),
                Node::Compare(Compare::Eq, 14, 4),
                Node::Compare(Compare::Lt, 15, 5),
                Node::Binary(Binary::And, 18, 19),
                Node::Binary(Binary::Or, 17, 20),
                Node::Select(21, 14, 4),
                Node::Select(21, 15, 5),
            ];
            let extents: Vec<u64> = kept.iter().map(|dim| dims[*dim]).collect();
            let count: u64 = extents.iter().product();
            let to = (0..kept.len()).fold(Index::default(), |at, dim| at.times(extents[dim] as i64).plus(&Index::dim(dim)));
            let store = |output, of| Store::new(output, to.clone(), of);
            let over_dims = over.iter().map(|dim| dims[*dim]).collect();
            let fold = Fold { dims: over_dims, inits: vec![0, 1, 2], next: vec![7, 9, 11], joined, then: Vec::new(), stages: Vec::new() };
            let part = Part { dims: extents, nodes, fold: Some(fold), stores: vec![store(0, 3), store(1, 4), store(2, 12)] };
            let outputs = vec![buffer(Ty::F32, count); 3];
            let loops = Loops { inputs: vec![buffer(Ty::F32, 270)], outputs, parts: vec![part], in_place: Vec::new(), scalars: Vec::new() };
            let mut want = vec![vec![0f32; count as usize], vec![-1.0; count as usize], vec![0.0; count as usize]];
            for (nth, val) in vals.iter().enumerate() {
                let index = [nth as u64 / (dims[1] * dims[2]), nth as u64 / dims[2] % dims[1], nth as u64 % dims[2]];
                let to = kept.iter().fold(0, |at, dim| at * dims[*dim] + index[*dim]) as usize;
                want[0][to] += val;
                if *val > want[1][to] {
                    (want[1][to], want[2][to]) = (*val, nth as f32);
                }
            }
            for shift in SHIFTS {
                let found: Vec<Vec<f32>> = run(&loops, &[floats(&vals)], shift).iter().map(|bytes| read(bytes)).collect();
                assert_eq!(found, want, "{dims:?} {over:?} {}", loops.parts[0].fold.as_ref().map_or(0, |fold| fold.joined.len()));
            }
        }
    }
}

/// Each step goes over its row again once its fold is over, storing each element of it times the row's sum, and the sum
/// once: by a thread, and by the threads of a warp, a column each; over one dimension after the fold, and over two.
#[test]
fn what_comes_after_a_fold_goes_over_its_row_again() {
    let (rows, columns) = (5u64, 70u64);
    let vals: Vec<f32> = (0..rows * columns).map(|val| ((val * 61) % 97) as f32 - 40.0).collect();
    let sums: Vec<f32> = vals.chunks(columns as usize).map(|row| row.iter().sum()).collect();
    let want: Vec<f32> = vals.iter().enumerate().map(|(nth, val)| val * sums[nth / columns as usize]).collect();
    for then in [vec![columns], vec![7, 10]] {
        // The column after the fold, of its counters: one, or the tens and the ones.
        let column = then.iter().enumerate().fold(Index::default(), |at, (nth, extent)| {
            at.times(*extent as i64).plus(&Index::dim(2 + nth))
        });
        let place = |column: &Index| Index::dim(0).times(columns as i64).plus(column);
        for joined in [Vec::new(), vec![5]] {
            let nodes = vec![
                Node::Const(Ty::F32, 0),
                Node::Held(0),
                load(0, place(&Index::dim(1))),
                Node::Binary(Binary::Add, 1, 2),
                Node::Beside(0),
                Node::Binary(Binary::Add, 1, 4),
                load(0, place(&column)),
                Node::Binary(Binary::Multiply, 6, 1),
            ];
            let fold = Fold { dims: vec![columns], inits: vec![0], next: vec![3], joined, then: then.clone(), stages: Vec::new() };
            let stores = vec![Store::new(0, place(&column), 7), Store::new(1, Index::dim(0), 1)];
            let part = Part { dims: vec![rows], nodes, fold: Some(fold), stores };
            let outputs = vec![buffer(Ty::F32, rows * columns), buffer(Ty::F32, rows)];
            let loops = Loops { inputs: vec![buffer(Ty::F32, rows * columns)], outputs, parts: vec![part], in_place: Vec::new(), scalars: Vec::new() };
            for shift in SHIFTS {
                let found = run(&loops, &[floats(&vals)], shift);
                assert_eq!((read(&found[0]), read(&found[1])), (want.clone(), sums.clone()), "{then:?} {shift}");
            }
        }
    }
}

/// Phases run one after another in one block: the second reads, in another order, what the first stored, and the third
/// what both did, and none of them finds memory that one before it has yet to store.
#[test]
fn a_phase_reads_what_the_phases_before_it_stored() {
    let count = 200u64;
    let vals: Vec<f32> = (0..count).map(|val| ((val * 37) % 101) as f32).collect();
    let doubled = Loops {
        inputs: vec![buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let last = Index::constant(count as i64 - 1).plus(&Index::dim(0).times(-1));
    let turned = Loops {
        inputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, last), load(1, Index::dim(0)), Node::Binary(Binary::Add, 0, 1)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let both = Loops {
        inputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Multiply, 0, 1)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let phases = Phases {
        phases: vec![doubled, turned, both],
        bound: vec![vec![None], vec![Some((0, 0)), None], vec![Some((0, 0)), Some((1, 0))]],
    };
    let kernel = emit_phases(&phases, TargetSm::Sm103a).expect("a kernel");
    for target in TARGETS {
        emit_phases(&phases, target).expect("a kernel");
    }
    let mut memory = vec![floats(&vals), floats(&vals), vec![0xa5; count as usize * 4], vec![0xa5; count as usize * 4], vec![0xa5; count as usize * 4]];
    let places: HashMap<String, usize> =
        [("in0", 0), ("in1", 1), ("out0", 2), ("out1", 3), ("out2", 4)].map(|(name, at)| (name.to_owned(), at)).into();
    launch(&kernel, &places, &mut memory, 0);
    let doubled: Vec<f32> = vals.iter().map(|val| val + val).collect();
    let turned: Vec<f32> = (0..count as usize).map(|nth| doubled[count as usize - 1 - nth] + vals[nth]).collect();
    let both: Vec<f32> = doubled.iter().zip(&turned).map(|(a, b)| a * b).collect();
    assert_eq!((read(&memory[2]), read(&memory[3]), read(&memory[4])), (doubled, turned, both));
    // More steps than a block has threads are no phases (1024 f32s pack into 256 16-byte vectors
    // and fit one block; 1028 f32s need 257 vectors and exceed one block).
    let doubling = |count: u64| Loops {
        inputs: vec![buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let wide = Phases { phases: vec![doubling(1028), doubling(1028)], bound: vec![vec![None], vec![Some((0, 0))]] };
    assert!(emit_phases(&Phases { phases: vec![doubling(1024), doubling(1024)], ..wide.clone() }, TargetSm::Sm90a).is_ok());
    assert!(emit_phases(&wide, TargetSm::Sm90a).is_err());

    // Multipart phase whose scalar parts exceed one block (200 + 200 = 400 > 256) retains vector
    // packing (50 + 50 = 100 <= 256) so it still fits a single block phase.
    let multipart = Loops {
        inputs: vec![buffer(Ty::F32, 200), buffer(Ty::F32, 200)],
        outputs: vec![buffer(Ty::F32, 200), buffer(Ty::F32, 200)],
        parts: vec![
            each(&[200], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)]),
            Part {
                dims: vec![200],
                nodes: vec![load(1, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)],
                fold: None,
                stores: vec![Store::new(1, Index::dim(0), 1)],
            },
        ],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let device = Parallelism::of(&NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm90 facts")).expect("parallelism");
    assert_eq!(multipart.steps(device).expect("multipart packed steps"), 100);
    assert!(
        emit_phases(
            &Phases { phases: vec![multipart, doubling(200)], bound: vec![vec![None, None], vec![Some((0, 0))]] },
            TargetSm::Sm90a,
        )
        .is_ok()
    );

    // Single-block non-folding loops that already fit scalar (64 u8s <= 256) stay scalar across all
    // 64 parallel threads instead of unrolling 16x onto 4 threads, while multi-block non-folding
    // loops below `device.resident` (4096 bf16s = 512 16-byte vectors) still vectorize.
    let small_u8 = Loops {
        inputs: vec![buffer(Ty::U8, 64)],
        outputs: vec![buffer(Ty::U8, 64)],
        parts: vec![each(&[64], vec![load(0, Index::dim(0)), Node::Unary(Unary::Not, 0)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    assert_eq!(small_u8.steps(device).expect("small u8 steps"), 64);
    let multi_block_bf16 = Loops {
        inputs: vec![buffer(Ty::Bf16, 4096)],
        outputs: vec![buffer(Ty::Bf16, 4096)],
        parts: vec![each(&[4096], vec![load(0, Index::dim(0)), Node::Unary(Unary::Abs, 0)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    assert_eq!(multi_block_bf16.steps(device).expect("multi-block bf16 steps"), 512);
}

/// A phase updates in place what the kernel is given, after the phases before it stored what it adds.
#[test]
fn a_phase_updates_what_the_kernel_is_given_in_place() {
    let count = 200u64;
    let (vals, kept): (Vec<f32>, Vec<f32>) = (0..count).map(|val| (((val * 37) % 101) as f32, (val % 7) as f32)).unzip();
    let doubled = Loops {
        inputs: vec![buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let added = Loops {
        inputs: vec![buffer(Ty::F32, count), buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Add, 0, 1)])],
        in_place: vec![(0, 1)],
        scalars: Vec::new(),
    };
    let phases = Phases { phases: vec![doubled, added], bound: vec![vec![None], vec![Some((0, 0)), None]] };
    assert_eq!(phases.in_place(), vec![(1, 1)]);
    assert_eq!((phases.given(1), phases.stored(1)), (Some((1, 1)), Some((1, 0))));
    let kernel = emit_phases(&phases, TargetSm::Sm90a).expect("a kernel");
    let mut memory = vec![floats(&vals), floats(&kept), vec![0xa5; count as usize * 4]];
    let places: HashMap<String, usize> =
        [("in0", 0), ("in1", 1), ("out0", 2), ("out1", 1)].map(|(name, at)| (name.to_owned(), at)).into();
    launch(&kernel, &places, &mut memory, 0);
    let doubled: Vec<f32> = vals.iter().map(|val| val + val).collect();
    let added: Vec<f32> = doubled.iter().zip(&kept).map(|(a, b)| a + b).collect();
    assert_eq!((read(&memory[2]), read(&memory[1])), (doubled, added));
}

/// A phase updates in place what a phase before it stored, in that memory, and one after it reads what it made there.
#[test]
fn a_phase_updates_in_place_what_one_before_it_stored() {
    let count = 200u64;
    let (vals, more): (Vec<f32>, Vec<f32>) = (0..count).map(|val| (((val * 37) % 101) as f32, (val % 7) as f32)).unzip();
    let adding = |inputs: Vec<Buffer>, in_place| Loops {
        inputs,
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Add, 0, 1)])],
        in_place,
        scalars: Vec::new(),
    };
    let copied = Loops {
        inputs: vec![buffer(Ty::F32, count)],
        outputs: vec![buffer(Ty::F32, count)],
        parts: vec![each(&[count], vec![load(0, Index::dim(0))])],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let both = vec![buffer(Ty::F32, count); 2];
    let phases = Phases {
        phases: vec![copied, adding(both.clone(), vec![(0, 0)]), adding(both, Vec::new())],
        bound: vec![vec![None], vec![Some((0, 0)), None], vec![Some((1, 0)), Some((1, 0))]],
    };
    assert_eq!(phases.slots(), vec![vec![0], vec![0], vec![1]]);
    assert_eq!(phases.buffers()[1].len(), 2);
    let kernel = emit_phases(&phases, TargetSm::Sm90a).expect("a kernel");
    let mut memory = vec![floats(&vals), floats(&more), vec![0xa5; count as usize * 4], vec![0xa5; count as usize * 4]];
    let places: HashMap<String, usize> =
        [("in0", 0), ("in1", 1), ("out0", 2), ("out1", 3)].map(|(name, at)| (name.to_owned(), at)).into();
    launch(&kernel, &places, &mut memory, 0);
    let added: Vec<f32> = vals.iter().zip(&more).map(|(a, b)| a + b).collect();
    let doubled: Vec<f32> = added.iter().map(|val| val + val).collect();
    assert_eq!((read(&memory[2]), read(&memory[3])), (added, doubled));
    // What it updated, no phase after it reads as it was.
    let stale = Phases { bound: vec![vec![None], vec![Some((0, 0)), None], vec![Some((0, 0)), Some((1, 0))]], ..phases };
    assert!(emit_phases(&stale, TargetSm::Sm90a).is_err());
}

/// A fold may not turn with a counter that only goes round after it.
#[test]
fn a_fold_turns_with_none_of_what_comes_after_it() {
    let nodes = vec![Node::Const(Ty::F32, 0), Node::Held(0), load(0, Index::dim(2)), Node::Binary(Binary::Add, 1, 2)];
    let fold = Fold { then: vec![8], ..Fold::alone(vec![8], vec![0], vec![3]) };
    let part = Part { dims: vec![1], nodes, fold: Some(fold), stores: vec![Store::new(0, Index::dim(0), 1)] };
    let loops = Loops { inputs: vec![buffer(Ty::F32, 8)], outputs: vec![buffer(Ty::F32, 1)], parts: vec![part], in_place: Vec::new(), scalars: Vec::new() };
    assert!(emit(&loops, TargetSm::Sm90a).is_err());
}

/// A buffer of more elements than 32 bits count (row 20067): its kernel is audited and launched for exactly that many,
/// and a launch of as many as their low 32 bits is not one of it.
#[test]
fn buffers_hold_more_elements_than_32_bits_count() {
    let count = (1u64 << 32) + 3;
    let filled = each(&[count], vec![Node::Const(Ty::F32, 1f32.to_bits().into())]);
    let loops = one(Vec::new(), buffer(Ty::F32, count), filled);
    for target in TARGETS {
        let kernel = emit(&loops, target).unwrap_or_else(|why| panic!("{target:?}: {why:?}"));
        let launch = |count: u64| kernel.formal_abi.eval_launch(target, &[], &[buffer(Ty::F32, count).contract()], &[], None);
        assert!(launch(count).is_ok(), "{target:?}");
        assert!(launch(count as u32 as u64).is_err(), "{target:?}");
    }
}

/// A fold of 2^16 turns into one word that reads no memory (each turn its own count), and 32 steps that multiply one
/// word by 3, each trying again for as many steps as changed it before: loops whose turns walk no memory, which the
/// kernel states (`certify_kernel_turning`), past those of the memory its launch holds (row 20066).
#[test]
fn loops_that_walk_no_memory_run_whole() {
    let turns = 1u64 << 16;
    let nodes = vec![
        Node::Const(Ty::U32, 0),
        Node::Held(0),
        Node::Count(Index::dim(0)),
        Node::Convert(Ty::U32, 2),
        Node::Binary(Binary::Add, 1, 3),
    ];
    let fold = Fold::alone(vec![turns], vec![0], vec![4]);
    let part = Part { dims: Vec::new(), nodes, fold: Some(fold), stores: vec![Store::new(0, Index::default(), 1)] };
    let counted = one(Vec::new(), buffer(Ty::U32, 1), part);
    let found = run(&counted, &[], 0);
    assert_eq!(found[0], ((turns * (turns - 1) / 2) as u32).to_le_bytes());
    let product = Store { by: Some(Binary::Multiply), ..Store::new(0, Index::default(), 0) };
    let part = Part { dims: vec![32], nodes: vec![Node::Const(Ty::U32, 3)], fold: None, stores: vec![product] };
    let tripled = Loops { inputs: vec![buffer(Ty::U32, 1)], outputs: vec![buffer(Ty::U32, 1)], parts: vec![part], in_place: vec![(0, 0)], scalars: Vec::new() };
    let found = run(&tripled, &[1u32.to_le_bytes().to_vec()], 0);
    assert_eq!(found[0], 3u32.wrapping_pow(32).to_le_bytes());
}

/// One sum over a row of 2^21 elements: its one thread walks every element, well past the 2^24 steps a warp once had
/// before the audit took it for one that never exits (row 20066), which the launch's memory now bounds.
#[test]
fn a_fold_walks_a_long_row_whole() {
    let len = 1u64 << 21;
    let nodes = vec![Node::Const(Ty::F32, 0), Node::Held(0), load(0, Index::dim(0)), Node::Binary(Binary::Add, 1, 2)];
    let fold = Fold::alone(vec![len], vec![0], vec![3]);
    let part = Part { dims: Vec::new(), nodes, fold: Some(fold), stores: vec![Store::new(0, Index::default(), 1)] };
    let loops = one(vec![buffer(Ty::F32, len)], buffer(Ty::F32, 1), part);
    let kernel = emit(&loops, TargetSm::Sm103a).expect("a kernel");
    let places: HashMap<String, usize> = [("in0".to_string(), 0), ("out0".to_string(), 1)].into();
    let mut memory = vec![floats(&vec![1.0; len as usize]), vec![0xa5; 4]];
    launch(&kernel, &places, &mut memory, 0);
    assert_eq!(read(&memory[1]), [len as f32]);
}

#[test]
fn parts_fill_one_output_and_update_another_in_place() {
    // Six elements of one buffer from an odd place on, then ten of another.
    let slice = |input, from, count: u64, to: i64| Part {
        dims: vec![count],
        nodes: vec![load(input, Index::constant(from).plus(&Index::dim(0)))],
        fold: None,
        stores: vec![Store::new(0, Index::constant(to).plus(&Index::dim(0)), 0)],
    };
    let [a, b]: [Vec<f32>; 2] = [0, 100].map(|from| (from..from + 12).map(|val| val as f32).collect());
    let loops = Loops {
        inputs: vec![buffer(Ty::F32, 12); 2],
        outputs: vec![buffer(Ty::F32, 16)],
        parts: vec![slice(0, 3, 6, 0), slice(1, 1, 10, 6)],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let want: Vec<f32> = a[3..9].iter().chain(&b[1..11]).copied().collect();
    for shift in SHIFTS {
        assert_eq!(read(&run(&loops, &[floats(&a), floats(&b)], shift)[0]), want);
    }

    // Three elements over those of a buffer from where an integer says, as far as they fit.
    for ty in [Ty::S32, Ty::S64, Ty::U8] {
        let nodes = vec![load(2, Index::default()), Node::Start { of: 0, most: 9 }, load(1, Index::dim(0))];
        let at = Index::start(1, 9).plus(&Index::dim(0));
        let part = Part { dims: vec![3], nodes, fold: None, stores: vec![Store::new(0, at, 2)] };
        let loops = Loops {
            inputs: vec![buffer(Ty::F32, 12), buffer(Ty::F32, 3), buffer(ty, 1)],
            outputs: vec![buffer(Ty::F32, 12)],
            parts: vec![part],
            in_place: vec![(0, 0)],
            scalars: Vec::new(),
        };
        for (start, first) in [(0i64, 0usize), (5, 5), (9, 9), (200, 9), (-1, if ty == Ty::U8 { 9 } else { 0 })] {
            let mut want = a.clone();
            want[first..first + 3].copy_from_slice(&b[..3]);
            let start = start.to_le_bytes()[..ty.bytes() as usize].to_vec();
            let found = run(&loops, &[floats(&a), floats(&b[..3]), start], 0);
            assert_eq!(read(&found[0]), want, "{ty:?} {first}");
        }
    }
}

/// What the last of `nodes` is for each element of `inputs`.
fn mapped(nodes: Vec<Node>, inputs: &[&[f32]]) -> Vec<f32> {
    let count = inputs[0].len() as u64;
    let loops = one(vec![buffer(Ty::F32, count); inputs.len()], buffer(Ty::F32, count), each(&[count], nodes));
    let inputs: Vec<Vec<u8>> = inputs.iter().map(|vals| floats(vals)).collect();
    read(&run(&loops, &inputs, 0)[0])
}

/// How many 32-bit floats `found` is from the nearest to `want`. The zeros are two numbers, which one can divide by.
fn off(found: f32, want: f64) -> u32 {
    let want = want as f32;
    if found.to_bits() == want.to_bits() || found.is_nan() && want.is_nan() {
        return 0;
    }
    if found == want {
        return u32::MAX;
    }
    let place = |val: f32| if val < 0.0 { -((val.to_bits() & 0x7fff_ffff) as i64) } else { i64::from(val.to_bits()) };
    if found.is_nan() || want.is_nan() { u32::MAX } else { place(found).abs_diff(place(want)).min(u32::MAX.into()) as u32 }
}

#[test]
fn functions_are_as_near_as_their_numbers_allow() {
    let mut points = vec![0.0f32, -0.0, 1.0, -1.0, 0.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-20, -1e-20, 1e-40];
    for nth in 0..400 {
        // From 1e-8 to about 80, both ways.
        let size = 10f32.powf(nth as f32 / 40.0 - 8.0) * 0.8;
        points.extend([size, -size, 1.0 + size.min(0.3), 1.0 - size.min(0.3)]);
    }
    let near_at = |points: &[f32], op: Unary, by: u32, want: fn(f64) -> f64| {
        let found = mapped(vec![load(0, Index::dim(0)), Node::Unary(op, 0)], &[points]);
        for (point, found) in points.iter().zip(found) {
            let want = want(f64::from(*point));
            assert!(off(found, want) <= by, "{op:?} of {point} is {want}, not {found}");
        }
    };
    // Up to the largest, whose neighbours are very many turns away.
    let mut turns = points.clone();
    turns.extend((0..240).map(|nth| 1.37 * 2f32.powi(nth % 120 + 6) * if nth < 120 { 1.0 } else { -1.3 }));
    turns.extend([1e20, f32::MAX, f32::MIN]);
    // Either side of where 32 bits stop finding the quarters, and near whole numbers of them, where little is left.
    turns.extend([105_615.0, -105_615.0, 105_616.0, 105_614.99, 8_388_607.5, 47_123.89]);
    turns.extend([std::f32::consts::FRAC_PI_2, std::f32::consts::PI, 3.0 * std::f32::consts::FRAC_PI_2]);
    turns.extend((1..300).map(|nth| (f64::from(nth * 223) * std::f64::consts::FRAC_PI_2) as f32));
    // As near as CUDA's own sinf, cosf and tanf are.
    near_at(&turns, Unary::Sine, 2, f64::sin);
    near_at(&turns, Unary::Cosine, 2, f64::cos);
    near_at(&turns, Unary::Tan, 4, f64::tan);
    let near = |op, by, want| near_at(&points, op, by, want);
    near(Unary::Exp, 3, f64::exp);
    near(Unary::Exp2, 3, f64::exp2);
    near(Unary::Log, 3, f64::ln);
    near(Unary::Log2, 4, f64::log2);
    near(Unary::Tanh, 4, f64::tanh);
    near(Unary::Logistic, 4, |x| 1.0 / (1.0 + (-x).exp()));
    near(Unary::Cbrt, 1, f64::cbrt);
    near(Unary::ExpMinusOne, 1, f64::exp_m1);
    near(Unary::LogPlusOne, 1, f64::ln_1p);
    near(Unary::Sqrt, 0, f64::sqrt);
    near(Unary::Floor, 0, f64::floor);
    near(Unary::RoundEven, 0, f64::round_ties_even);
    near(Unary::RoundAwayFromZero, 0, f64::round);
    near(Unary::Sign, 0, |x| if x == 0.0 || x.is_nan() { x } else { x.signum() });

    let others = [0.0f32, -0.0, 1.0, -1.0, 2.0, -3.0, 0.5, 2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 30.0];
    let pairs: Vec<(f32, f32)> = points.iter().flat_map(|a| others.map(|b| (*a, b))).step_by(3).collect();
    let (a, b): (Vec<f32>, Vec<f32>) = pairs.iter().copied().unzip();
    let near = |op: Binary, by: u32, want: fn(f64, f64) -> f64| {
        let nodes = vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(op, 0, 1)];
        for ((a, b), found) in pairs.iter().zip(mapped(nodes, &[&a, &b])) {
            let want = want((*a).into(), (*b).into());
            assert!(off(found, want) <= by, "{op:?} of {a} and {b} is {want}, not {found}");
        }
    };
    near(Binary::Power, 1, f64::powf);
    near(Binary::Atan2, 1, f64::atan2);
    near(Binary::Remainder, 0, |a, b| a % b);
    // Either zero is the larger one.
    let larger = mapped(vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Maximum, 0, 1)], &[&a, &b]);
    for ((a, b), found) in pairs.iter().zip(larger) {
        let same = if a.is_nan() || b.is_nan() { found.is_nan() } else { found == a.max(*b) };
        assert!(same, "the larger of {a} and {b} is not {found}");
    }
}

#[test]
fn functions_of_64_bits_are_as_near_as_theirs() {
    let mapped = |nodes: Vec<Node>, inputs: &[&[f64]]| -> Vec<f64> {
        let count = inputs[0].len() as u64;
        let loops = one(vec![buffer(Ty::F64, count); inputs.len()], buffer(Ty::F64, count), each(&[count], nodes));
        let inputs: Vec<Vec<u8>> = inputs.iter().map(|vals| vals.iter().flat_map(|val| val.to_le_bytes()).collect()).collect();
        run(&loops, &inputs, 0)[0].as_chunks::<8>().0.iter().map(|val| f64::from_le_bytes(*val)).collect()
    };
    let off = |found: f64, want: f64| {
        let place = |val: f64| if val < 0.0 { -((val.to_bits() & (u64::MAX >> 1)) as i128) } else { i128::from(val.to_bits()) };
        match (found.is_nan(), want.is_nan()) {
            (true, true) => 0,
            (false, false) if found == want => if found.to_bits() == want.to_bits() { 0 } else { u128::MAX },
            (false, false) => place(found).abs_diff(place(want)),
            _ => u128::MAX,
        }
    };
    let mut points = vec![0.0f64, -0.0, 1.0, -1.0, 0.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 5e-324, -1e-310, 1e-300, 1e300];
    for nth in 0..500 {
        // From 1e-17 to about 700, both ways, and near 1.
        let size = 10f64.powf(f64::from(nth) / 25.0 - 17.0) * 0.8;
        points.extend([size, -size, 1.0 + size.min(0.3), 1.0 - size.min(0.3)]);
    }
    let near = |op: Unary, by: u128, points: &[f64], want: fn(f64) -> f64| {
        let found = mapped(vec![load(0, Index::dim(0)), Node::Unary(op, 0)], &[points]);
        let worst = points.iter().zip(found).map(|(point, found)| (off(found, want(*point)), *point, found));
        let (worst, point, found) = worst.max_by_key(|(off, ..)| *off).expect("points");
        assert!(worst <= by, "{op:?} of {point:e} is {:e}, not {found:e}: {worst}", want(point));
    };
    near(Unary::Exp, 2, &points, f64::exp);
    near(Unary::Exp2, 3, &points, f64::exp2);
    near(Unary::ExpMinusOne, 4, &points, f64::exp_m1);
    near(Unary::Log, 2, &points, f64::ln);
    near(Unary::Log2, 3, &points, f64::log2);
    near(Unary::LogPlusOne, 4, &points, f64::ln_1p);
    near(Unary::Logistic, 4, &points, |x| {
        if x < 0.0 {
            let e = x.exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + (-x).exp())
        }
    });
    near(Unary::Tanh, 6, &points, f64::tanh);
    near(Unary::Cbrt, 1, &points, f64::cbrt);
    // Of so many turns, too, that a float next to one of these is several further on; and as near to a whole number of
    // quarters as one of this size is.
    let mut turns = points.clone();
    turns.extend((0..600).map(|nth| 1.37 * 2f64.powi(nth % 300 * 3 + 10) * if nth < 300 { 1.0 } else { -1.1 }));
    turns.extend((1..200).map(|nth| f64::from(nth * nth * 7) * std::f64::consts::FRAC_PI_2));
    turns.extend([1_048_576.0, f64::MAX, 2f64.powi(1023)]);
    near(Unary::Sine, 2, &turns, f64::sin);
    near(Unary::Cosine, 2, &turns, f64::cos);
    near(Unary::Tan, 4, &turns, f64::tan);
    // No float is nearer to an odd number of quarters. This is by exact arithmetic: the library is off by 8 units there.
    near(Unary::Cosine, 1, &[6381956970095103.0 * 2f64.powi(797)], |_| -4.687_165_924_254_628e-19);

    let others = [0.0f64, -0.0, 1.0, -1.0, 2.0, -3.0, 0.5, 2.5, 1e-3, 130.0, -45.7, 1e10, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    let pairs: Vec<(f64, f64)> = points.iter().flat_map(|a| others.map(|b| (*a, b))).step_by(4).collect();
    let (a, b): (Vec<f64>, Vec<f64>) = pairs.iter().copied().unzip();
    let near = |op: Binary, by: u128, want: fn(f64, f64) -> f64| {
        let nodes = vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(op, 0, 1)];
        let found = mapped(nodes, &[&a, &b]);
        let worst = pairs.iter().zip(found).map(|((a, b), found)| (off(found, want(*a, *b)), (*a, *b), found));
        let (worst, (a, b), found) = worst.max_by_key(|(off, ..)| *off).expect("pairs");
        assert!(worst <= by, "{op:?} of {a:e} and {b:e} is {:e}, not {found:e}: {worst}", want(a, b));
    };
    near(Binary::Power, 3, f64::powf);
    near(Binary::Atan2, 3, f64::atan2);
    near(Binary::Remainder, 0, |a, b| a % b);
}

#[test]
fn integers_have_the_powers_that_wrap() {
    for ty in [Ty::S8, Ty::U8, Ty::S32, Ty::U32, Ty::S64, Ty::U64] {
        let size = ty.bytes() as usize;
        let pairs: Vec<(i64, i64)> = [0i64, 1, -1, 2, -2, 3, 7, -10, 100].iter()
            .flat_map(|a| [0i64, 1, 2, 3, 5, 13, 64, 101, -1, -2, -3].map(|b| (*a, b))).collect();
        let column = |of: fn(&(i64, i64)) -> i64| -> Vec<u8> {
            pairs.iter().flat_map(|pair| of(pair).to_le_bytes()[..size].to_vec()).collect()
        };
        let count = pairs.len() as u64;
        let nodes = vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Power, 0, 1)];
        let loops = one(vec![buffer(ty, count); 2], buffer(ty, count), each(&[count], nodes));
        let found = run(&loops, &[column(|pair| pair.0), column(|pair| pair.1)], 0).remove(0);
        for ((a, b), found) in pairs.iter().zip(found.chunks_exact(size)) {
            // Without a sign, what is below zero is as many as all there are less that.
            let times = if ty.is_signed() || *b >= 0 { *b as u64 } else { *b as u64 & (u64::MAX >> (64 - 8 * size)) };
            let own = (0..64).rev().fold(1i64, |val, bit| {
                let val = val.wrapping_mul(val);
                if times >> bit & 1 == 1 { val.wrapping_mul(*a) } else { val }
            });
            let want = if ty.is_signed() && *b < 0 && a.abs() != 1 { 0 } else { own };
            assert_eq!(found, &want.to_le_bytes()[..size], "{a} to the power {b} as {ty:?}");
        }
    }
}

#[test]
fn narrow_integers_wrap_and_divide_as_their_type() {
    // Every pair of bytes, by the type that has them.
    let a: Vec<u8> = (0..=255).flat_map(|a| [a; 256]).collect();
    let b: Vec<u8> = (0..256).flat_map(|_| 0..=255).collect();
    for ty in [Ty::S8, Ty::U8] {
        let run = |op: Binary| {
            let nodes = vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(op, 0, 1)];
            let loops = one(vec![buffer(ty, 65536); 2], buffer(ty, 65536), each(&[65536], nodes));
            run(&loops, &[a.clone(), b.clone()], 0).remove(0)
        };
        let check = |op: Binary, signed: fn(i8, i8) -> i8, unsigned: fn(u8, u8) -> u8| {
            for ((a, b), found) in a.iter().zip(&b).zip(run(op)) {
                let want = if ty == Ty::S8 { signed(*a as i8, *b as i8) as u8 } else { unsigned(*a, *b) };
                assert_eq!(found, want, "{op:?} of {a} and {b} as {ty:?}");
            }
        };
        check(Binary::Add, i8::wrapping_add, u8::wrapping_add);
        check(Binary::Multiply, i8::wrapping_mul, u8::wrapping_mul);
        check(Binary::Divide, |a, b| if b == 0 { -1 } else { a.wrapping_div(b) }, |a, b| a.checked_div(b).unwrap_or(255));
        check(Binary::Remainder, |a, b| if b == 0 { a } else { a.wrapping_rem(b) }, |a, b| a.checked_rem(b).unwrap_or(a));
        check(Binary::Maximum, i8::max, u8::max);
        check(
            Binary::ShiftLeft,
            |a, b| if (0..8).contains(&b) { a << b } else { 0 },
            |a, b| if b < 8 { a << b } else { 0 },
        );
        check(
            Binary::ShiftRightLogical,
            |a, b| if (0..8).contains(&b) { (a as u8 >> b) as i8 } else { 0 },
            |a, b| if b < 8 { a >> b } else { 0 },
        );
        check(
            Binary::ShiftRightArithmetic,
            |a, b| a >> if (0..8).contains(&b) { b } else { 7 },
            |a, b| (a as i8 >> b.min(7)) as u8,
        );
    }
}

/// Rows of `width` elements that go into one of `rows`, each where an integer of input 1 says, if there is such a row.
fn scattered(ty: Ty, (rows, width): (u64, u64), count: u64, by: Option<Binary>) -> Loops {
    let nodes = vec![
        load(1, Index::dim(0)),
        Node::Start { of: 0, most: rows - 1 },
        Node::Convert(Ty::S64, 0),
        Node::Bitcast(Ty::U64, 2),
        Node::Const(Ty::U64, rows - 1),
        Node::Compare(Compare::Le, 3, 4),
        load(2, Index::dim(0).times(width as i64).plus(&Index::dim(1))),
    ];
    let at = Index::start(1, rows - 1).times(width as i64).plus(&Index::dim(1));
    let store = Store { when: Some(5), by, ..Store::new(0, at, 6) };
    Loops {
        inputs: vec![buffer(ty, rows * width), buffer(Ty::S32, count), buffer(ty, count * width)],
        outputs: vec![buffer(ty, rows * width)],
        parts: vec![Part { dims: vec![count, width], nodes, fold: None, stores: vec![store] }],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    }
}

#[test]
fn elements_that_go_to_one_place_are_combined_there() {
    let places = [2i32, 0, 2, -1, 4, 5, 2, i32::MIN];
    let starts: Vec<u8> = places.iter().flat_map(|place| place.to_le_bytes()).collect();
    let all = [Ty::S32, Ty::S64, Ty::U32, Ty::U64, Ty::F32, Ty::F64, Ty::U8, Ty::Bf16];
    let ways = [Binary::Add, Binary::Multiply, Binary::And, Binary::Maximum, Binary::Minimum, Binary::Or, Binary::Xor];
    let product = |ty: Ty, a: u64, b: u64| match ty {
        Ty::F32 => u64::from((f32::from_bits(a as u32) * f32::from_bits(b as u32)).to_bits()),
        Ty::F64 => (f64::from_bits(a) * f64::from_bits(b)).to_bits(),
        _ => a.wrapping_mul(b),
    };
    let mut combined = 0;
    for (ty, by) in all.into_iter().flat_map(|ty| ways.map(Some).into_iter().chain([None]).map(move |by| (ty, by))) {
        if by.is_some_and(|by| !has_reduction(by, ty)) {
            continue;
        }
        combined += u32::from(by.is_some());
        // Rows that fill vectors, and those that do not.
        for width in [8, 3] {
            let size = ty.bytes() as usize;
            let of = |nth: u64| match ty {
                Ty::F32 => u64::from((nth as f32 - 20.0).to_bits()),
                Ty::F64 => (nth as f64 - 20.0).to_bits(),
                _ => (nth as i64 * 37 - 400) as u64,
            };
            let vals = |first: u64, count: u64| -> Vec<u8> {
                (first..first + count).flat_map(|nth| of(nth).to_le_bytes()[..size].to_vec()).collect()
            };
            let (into, updates) = (vals(0, 5 * width), vals(7, 8 * width));
            let mut want = into.clone();
            let bits = |bytes: &[u8]| bytes.iter().rev().fold(0u64, |bits, byte| bits << 8 | u64::from(*byte));
            for (nth, place) in places.iter().enumerate().filter(|(_, place)| (0..5).contains(*place)) {
                for at in 0..width as usize {
                    let to = (*place as usize * width as usize + at) * size;
                    let new = bits(&updates[(nth * width as usize + at) * size..][..size]);
                    let old = bits(&want[to..to + size]);
                    let val = match by {
                        None => new,
                        Some(Binary::Multiply) => product(ty, old, new),
                        Some(by) => reduced(reduction(by, ty).expect("an instruction"), old, new),
                    };
                    want[to..to + size].copy_from_slice(&val.to_le_bytes()[..size]);
                }
            }
            let loops = scattered(ty, (5, width), 8, by);
            for shift in SHIFTS {
                assert_eq!(run(&loops, &[into.clone(), starts.clone(), updates.clone()], shift)[0], want, "{ty:?} {by:?} {width}");
            }
        }
    }
    assert_eq!(combined, 2 * 2 + 4 * 7);
}

/// Steps that may go to one place cannot load what is there: another may have been there before.
#[test]
fn steps_that_may_meet_do_not_load_what_they_update() {
    let mut loops = scattered(Ty::F32, (5, 8), 8, None);
    let part = &mut loops.parts[0];
    let at = part.stores[0].at.clone();
    part.nodes.push(load(0, at));
    part.nodes.push(Node::Binary(Binary::Add, 6, 7));
    part.stores[0].of = 8;
    assert!(!loops.can_update(0, 0));
    assert!(matches!(emit(&loops, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_)))));
    // Nor where a step has a place of its own and puts something into another's too.
    let own = |nth| Store { by: Some(Binary::Add), ..Store::new(0, Index::dim(0), nth) };
    let others = Store { at: Index::constant(1).plus(&Index::dim(0).times(-1)), ..own(1) };
    let both = |stores: Vec<Store>| Loops {
        inputs: vec![buffer(Ty::F32, 2); 2],
        outputs: vec![buffer(Ty::F32, 2)],
        parts: vec![Part { dims: vec![2], nodes: vec![load(0, Index::dim(0)), load(1, Index::dim(0))], fold: None, stores }],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    assert!(both(vec![own(0), own(1)]).can_update(0, 0));
    for stores in [vec![own(0), others.clone()], vec![others, own(0)]] {
        let racing = both(stores);
        assert!(!racing.can_update(0, 0));
        assert!(matches!(emit(&racing, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_)))));
    }
    // Where one row goes to one place, they may.
    let part = &mut loops.parts[0];
    part.nodes[0] = load(1, Index::default());
    part.dims[0] = 1;
    assert!(loops.can_update(0, 0));
    emit(&loops, TargetSm::Sm103a).expect("a kernel");
}

#[test]
fn a_step_can_load_what_it_updates() {
    let own = |at: Index| Loops {
        in_place: vec![(0, 0)],
        ..one(
            vec![buffer(Ty::F32, 37); 2],
            buffer(Ty::F32, 37),
            each(&[37], vec![load(0, at), load(1, Index::dim(0)), Node::Binary(Binary::Add, 0, 1)]),
        )
    };
    let vals: Vec<f32> = (0..37).map(|val| val as f32).collect();
    let want: Vec<f32> = vals.iter().map(|val| val * 2.0).collect();
    for shift in SHIFTS {
        assert_eq!(read(&run(&own(Index::dim(0)), &[floats(&vals), floats(&vals)], shift)[0]), want);
    }
    // Zeros go where the old numbers were, and those elsewhere, in either order; and two change places.
    let of = |output, of| Store::new(output, Index::dim(0), of);
    let (old, new) = (load(0, Index::dim(0)), load(1, Index::dim(0)));
    let zeros = vec![0f32; 37];
    let others: Vec<f32> = vals.iter().map(|val| -val).collect();
    let both = vec![(0, 0), (1, 1)];
    for (nodes, stores, in_place, want) in [
        (vec![Node::Const(Ty::F32, 0), old.clone()], vec![of(0, 0), of(1, 1)], vec![(0, 0)], [&zeros, &vals]),
        (vec![Node::Const(Ty::F32, 0), old.clone()], vec![of(1, 1), of(0, 0)], vec![(0, 0)], [&zeros, &vals]),
        (vec![old, new], vec![of(0, 1), of(1, 0)], both, [&others, &vals]),
    ] {
        let part = Part { dims: vec![37], nodes, fold: None, stores };
        let f32s = vec![buffer(Ty::F32, 37); 2];
        let loops = Loops { inputs: f32s.clone(), outputs: f32s, parts: vec![part], in_place, scalars: Vec::new() };
        for shift in SHIFTS {
            let found = run(&loops, &[floats(&vals), floats(&others)], shift);
            assert_eq!([&read(&found[0]), &read(&found[1])], want);
        }
    }
    // As many bytes, but the elements of one lie elsewhere than the other's.
    let bytes = Loops {
        inputs: vec![buffer(Ty::F32, 16)],
        outputs: vec![buffer(Ty::U8, 64)],
        parts: vec![each(&[16], vec![load(0, Index::dim(0)), Node::Convert(Ty::U8, 0)])],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    // One input is the memory of two outputs.
    let f32s = |count| vec![buffer(Ty::F32, 37); count];
    let part = Part { dims: vec![37], nodes: vec![Node::Const(Ty::F32, 0)], fold: None, stores: vec![of(0, 0), of(1, 0)] };
    let twice = Loops { inputs: f32s(1), outputs: f32s(2), parts: vec![part], in_place: vec![(0, 0), (1, 0)], scalars: Vec::new() };
    for refused in [bytes, twice] {
        assert!(matches!(emit(&refused, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_)))));
    }
    let backwards = own(Index::constant(36).plus(&Index::dim(0).times(-1)));
    assert!(matches!(emit(&backwards, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_)))));
}

#[test]
fn loops_that_make_no_sense_are_refused() {
    let f32s = |count| vec![buffer(Ty::F32, count)];
    let refused = |inputs: Vec<Buffer>, nodes: Vec<Node>, count: u64| {
        let loops = one(inputs, buffer(Ty::F32, count), each(&[4], nodes));
        matches!(emit(&loops, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_))))
    };
    let own = || load(0, Index::dim(0));
    assert!(!refused(f32s(4), vec![own()], 4));
    assert!(refused(f32s(3), vec![own()], 4));
    assert!(refused(f32s(4), vec![own()], 3));
    assert!(refused(f32s(4), vec![load(1, Index::dim(0))], 4));
    assert!(refused(f32s(4), vec![load(0, Index::dim(1))], 4));
    assert!(refused(vec![buffer(Ty::S32, 4)], vec![own()], 4));
    assert!(refused(f32s(4), vec![own(), Node::Binary(Binary::And, 0, 0)], 4));
    assert!(refused(f32s(4), vec![Node::Unary(Unary::Exp, 1), own()], 4));
    assert!(refused(f32s(4), vec![own(), Node::Held(0)], 4));
    // Made for three steps, of which none divides less than nothing, and used for as many or more.
    let divided = |steps: u64| {
        let at = Index::constant(4).plus(&Index::dim(0).times(-1)).div(3, &[3]);
        let loops = one(f32s(2), buffer(Ty::F32, steps), each(&[steps], vec![load(0, at)]));
        matches!(emit(&loops, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_))))
    };
    assert_eq!([3, 5, 6, 8].map(divided), [false, false, true, true]);

    // An additive scatter either consumes its input or starts at zero.
    // A partial overwrite still needs its original destination.
    let sums = || scattered(Ty::F32, (5, 8), 8, Some(Binary::Add));
    let is_refused = |change: &dyn Fn(&mut Loops)| {
        let mut loops = sums();
        change(&mut loops);
        matches!(emit(&loops, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_))))
    };
    assert!(!is_refused(&|_| {}));
    let mut fresh = sums();
    fresh.in_place.clear();
    let kernel = emit(&fresh, TargetSm::Sm103a).unwrap();
    assert_eq!(kernel.formal_abi.zeroed_ret_indices, [0]);
    assert!(kernel.formal_abi.allowed_aliases.is_empty());
    assert!(is_refused(&|loops| {
        loops.in_place.clear();
        loops.parts[0].stores[0].by = None;
    }));
    assert!(is_refused(&|loops| loops.parts[0].stores[0].by = Some(Binary::Subtract)));
    assert!(is_refused(&|loops| loops.parts[0].stores[0].when = Some(0)));

    // A start is known before the step that names it, and is a number to nothing.
    let s32s = || vec![buffer(Ty::S32, 4)];
    let start = |of| Node::Start { of, most: 3 };
    let part = |nodes: Vec<Node>, fold: Option<Fold>, of: usize| {
        let loops = Loops {
            inputs: s32s(),
            outputs: vec![buffer(if of >= 9 { Ty::U64 } else { Ty::S32 }, 1)],
            parts: vec![Part { dims: vec![1], nodes, fold, stores: vec![Store::new(0, Index::dim(0), of % 9)] }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        matches!(emit(&loops, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_))))
    };
    let at = |node| load(0, Index::start(node, 3));
    assert!(!part(vec![load(0, Index::dim(0)), start(0), at(1)], None, 2));
    assert!(part(vec![at(1), start(0)], None, 0));
    assert!(part(vec![start(1), load(0, Index::dim(0))], None, 1));
    assert!(part(vec![Node::Const(Ty::S32, 0), start(0)], None, 9 + 1));

    // A fold starts from what is known before it, and is over when its results are stored.
    let zero = Node::Const(Ty::S32, 0);
    let fold = |inits: Vec<usize>, next: Vec<usize>| Some(Fold::alone(vec![4], inits, next));
    let sum = Node::Binary(Binary::Add, 1, 2);
    let each = load(0, Index::dim(1));
    assert!(!part(vec![zero.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0], vec![3]), 1));
    assert!(part(vec![each.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0], vec![3]), 1));
    assert!(part(vec![zero.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0, 1], vec![3, 3]), 1));
    assert!(part(vec![zero.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0], vec![4]), 1));
    assert!(part(vec![zero.clone(), Node::Held(0), each.clone()], fold(vec![0], vec![1]), 2));

    // Only the joining of two threads' shares takes another's, and it takes nothing that only one of them finds.
    let joined = |joined: usize| Some(Fold { joined: vec![joined], ..Fold::alone(vec![4], vec![0], vec![3]) });
    let shares = |join: Node| vec![zero.clone(), Node::Held(0), each.clone(), sum.clone(), Node::Beside(0), join];
    assert!(!part(shares(Node::Binary(Binary::Add, 1, 4)), joined(5), 1));
    assert!(part(shares(Node::Binary(Binary::Add, 2, 4)), joined(5), 1));
    let beside_in_next = vec![zero.clone(), Node::Held(0), Node::Beside(0), Node::Binary(Binary::Add, 1, 2)];
    assert!(part(beside_in_next, fold(vec![0], vec![3]), 1));
    assert!(part(shares(Node::Convert(Ty::S64, 4)), joined(5), 1));
}

// --- sorting ------------------------------------------------------------------------------------

/// What says that the first of two elements of `of` comes first where its first tensor has the lesser number.
fn lesser(of: &[Ty]) -> Loops {
    let inputs = of.iter().flat_map(|ty| [buffer(*ty, 1); 2]).collect();
    let nodes = vec![load(0, Index::default()), load(1, Index::default()), Node::Compare(Compare::Lt, 0, 1)];
    one(inputs, buffer(Ty::Pred, 1), each(&[], nodes))
}

/// A device of so many bytes of shared memory, so that a tile has as few elements as it may.
fn small(target: TargetSm, max_smem_bytes: u32) -> NvidiaTargetFacts {
    NvidiaTargetFacts { max_smem_bytes, ..NvidiaTargetFacts::for_sm(target).expect("facts") }
}

/// Sorts `lines` lines of `tensors` as far as the first `wanted` of each using `before`, returning what is left.
fn sorted_by(
    of: &[Ty],
    (lines, length, wanted): (u64, u64, u64),
    before: Loops,
    mut tensors: Vec<Vec<u8>>,
    facts: &NvidiaTargetFacts,
) -> Vec<Vec<u8>> {
    let mut left = length;
    for pass in passes_for(length, wanted, of, &before, facts).expect("passes") {
        let sort = Sort { of: of.to_vec(), lines, length: left, pass, before: before.clone() };
        let kernel = emit_sort(&sort, facts).expect("a kernel");
        let names = ["in", "out"].iter().flat_map(|kind| (0..of.len()).map(move |nth| format!("{kind}{nth}")));
        let places = names.enumerate().map(|(nth, name)| (name, nth)).collect();
        let [_, after] = sort.buffers().expect("buffers");
        tensors.extend(after.iter().map(|buffer| vec![0xa5; (buffer.count * buffer.ty.bytes()) as usize]));
        launch(&kernel, &places, &mut tensors, 0);
        tensors.drain(..of.len());
        left = pass.left(left);
    }
    assert!(left >= wanted.min(length) && left <= length);
    tensors
}

/// Sorts `lines` lines of `tensors` as far as the first `wanted` of each, by kernels, and gives what is left of them.
fn sorted(of: &[Ty], shape: (u64, u64, u64), tensors: Vec<Vec<u8>>, facts: &NvidiaTargetFacts) -> Vec<Vec<u8>> {
    sorted_by(of, shape, lesser(of), tensors, facts)
}

/// Numbers in no order, of which many are the same.
fn mixed(count: u64) -> impl Iterator<Item = u64> {
    (0..count).map(|nth| (nth.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) % 1000)
}

#[test]
fn lines_are_sorted_and_what_is_alike_keeps_its_order() {
    let (few, more) = (small(TargetSm::Sm103a, 16 << 10), small(TargetSm::Sm103a, 64 << 10));
    let shapes = [
        // Several lines to a tile, of which none, some and all of a thread's elements are in one.
        (300, 2), (90, 7), (70, 16), (33, 17), (3, 200), (1, 512),
        // Several tiles to a line, the last run whole, short and alone.
        (2, 513), (1, 1024), (3, 1500), (1, 4096), (1, 4700),
    ];
    for (lines, length) in shapes {
        for wanted in [length, 1, 3, 100] {
            let keys: Vec<u32> = mixed(lines * length).map(|val| val as u32).collect();
            let places: Vec<u32> = (0..length as u32).cycle().take(keys.len()).collect();
            let mut want: [Vec<u32>; 2] = Default::default();
            for (line, from) in keys.chunks_exact(length as usize).enumerate() {
                let mut order: Vec<u32> = (0..length as u32).collect();
                order.sort_by_key(|at| from[*at as usize]);
                order.truncate(wanted as usize);
                want[0].extend(order.iter().map(|at| keys[line * length as usize + *at as usize]));
                want[1].extend(order);
            }
            let bytes = |vals: &[u32]| vals.iter().flat_map(|val| val.to_le_bytes()).collect::<Vec<u8>>();
            for facts in [&few, &more] {
                let found = sorted(&[Ty::U32; 2], (lines, length, wanted), vec![bytes(&keys), bytes(&places)], facts);
                for (found, want) in found.iter().zip(&want) {
                    // Of each line there may be more than was wanted.
                    let line = found.len() / lines as usize;
                    let wanted = 4 * wanted.min(length) as usize;
                    let found: Vec<u8> = found.chunks_exact(line).flat_map(|line| line[..wanted].to_vec()).collect();
                    assert!(found == bytes(want), "{wanted} bytes of {lines}x{length}");
                }
            }
        }
    }
}

#[test]
fn every_type_is_sorted_with_what_belongs_to_it() {
    let count = 1100;
    for ty in [Ty::Pred, Ty::S8, Ty::U8, Ty::S16, Ty::U16, Ty::F16, Ty::Bf16, Ty::S32, Ty::F32, Ty::S64, Ty::U64, Ty::F64] {
        // Bytes that are numbers of every type, and in the order of what they are.
        let keys: Vec<u64> = mixed(count).map(|val| val % if ty == Ty::Pred { 2 } else { 100 }).collect();
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by_key(|at| keys[*at]);
        let of = [ty, Ty::U8, Ty::F64, Ty::Bf16];
        let bytes = |at: usize| of.map(|own| {
            let val = if own == ty { keys[at] } else { at as u64 * 7 };
            val.to_le_bytes()[..own.bytes() as usize].to_vec()
        });
        let tensors = |order: &mut dyn Iterator<Item = usize>| {
            let mut tensors = vec![Vec::new(); of.len()];
            order.for_each(|at| tensors.iter_mut().zip(bytes(at)).for_each(|(all, own)| all.extend(own)));
            tensors
        };
        let found = sorted(&of, (1, count, count), tensors(&mut (0..keys.len())), &small(TargetSm::Sm103a, 32 << 10));
        assert!(found == tensors(&mut order.into_iter()), "{ty:?}");
    }
}

#[test]
fn sorts_that_make_no_sense_are_refused() {
    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("facts");
    let of = [Ty::U32];
    let good = Sort { of: of.to_vec(), lines: 2, length: 300, pass: Pass { from: 1, to: 512, keep: 512 }, before: lesser(&of) };
    assert!(emit_sort(&good, &facts).is_ok());
    let pass = |from, to, keep| Sort { pass: Pass { from, to, keep }, ..good.clone() };
    let others = [
        pass(1, 0, 1),
        pass(0, 512, 512),
        pass(3, 512, 512),
        pass(512, 512, 512),
        pass(1, 512, 1024),
        Sort { lines: 0, ..good.clone() },
        Sort { length: 0, ..good.clone() },
        Sort { before: lesser(&[Ty::F32]), ..good.clone() },
    ];
    for sort in others {
        assert!(matches!(sort.buffers(), Err(LoopsError::Malformed(_))), "{sort:?}");
        assert!(matches!(emit_sort(&sort, &facts), Err(EmitError::Plan(LoopsError::Malformed(_)))), "{sort:?}");
    }
}

#[test]
fn every_target_has_the_kernels_of_a_long_sort() {
    let of = [Ty::F32, Ty::S32];
    for target in TARGETS {
        let facts = NvidiaTargetFacts::for_sm(target).expect("facts");
        let (mut left, mut count) = (1 << 20, 0);
        for pass in passes(left, left, 8, &facts).expect("passes") {
            let sort = Sort { of: of.to_vec(), lines: 1, length: left, pass, before: lesser(&of) };
            emit_sort(&sort, &facts).expect("a kernel");
            left = pass.left(left);
            count += 1;
        }
        // A tile has some thousand elements, and each pass after the first sorts twice as many.
        assert!((left, count <= 10) == (1 << 20, true), "{count} passes on {target:?}");
        // The first few of many are found by as few passes as leave them.
        assert_eq!(passes(1 << 20, 50, 8, &facts).expect("passes").len(), 3, "{target:?}");
    }
}

#[test]
fn parameterized_loops_share_one_kernel_across_layer_offsets_and_scalars() {
    // Four layers reading slice `[layer, 0..16]` of a `[4, 16]` weight bank plus writing
    // `layer` as an S32 index must collapse to one kernel with a single shared S32 scalar.
    let width = 16u64;
    let layers = 4u64;
    let per_layer: Vec<Loops> = (0..layers)
        .map(|layer| {
            let offset = (layer * width) as i64;
            let part = Part {
                dims: vec![width],
                nodes: vec![
                    load(0, Index::dim(0)),
                    load(1, Index::constant(offset).plus(&Index::dim(0))),
                    Node::Binary(Binary::Multiply, 0, 1),
                    Node::Const(Ty::S32, layer),
                ],
                fold: None,
                stores: vec![Store::new(0, Index::dim(0), 2), Store::new(1, Index::dim(0), 3)],
            };
            Loops {
                inputs: vec![buffer(Ty::F32, width), buffer(Ty::F32, layers * width)],
                outputs: vec![buffer(Ty::F32, width), buffer(Ty::S32, width)],
                parts: vec![part],
                in_place: Vec::new(),
                scalars: Vec::new(),
            }
        })
        .collect();
    let refs: Vec<&Loops> = per_layer.iter().collect();
    let bound = parameterize_loops(&refs);
    let (template, _) = bound[0].as_ref().expect("layers must parameterize");
    // Both the S32 layer constant and the `layer * 16` load offset reuse one scalar parameter.
    assert_eq!(template.scalars, vec![Ty::S32]);
    for (layer, item) in bound.iter().enumerate() {
        let (tpl, scalars) = item.as_ref().expect("each layer parameterized");
        assert_eq!(tpl, template);
        assert_eq!(scalars, &[layer as u64]);
    }
    let kernel = emit(template, TargetSm::Sm103a).expect("parameterized kernel emits");
    for target in TARGETS {
        emit(template, target).expect("parameterized kernel emits on every target");
    }
    let x: Vec<f32> = (0..width).map(|i| (i as f32) + 1.0).collect();
    let weights: Vec<f32> = (0..layers * width).map(|i| ((i % 13) as f32) * 0.25 + 0.5).collect();
    for (layer, item) in bound.iter().enumerate() {
        let (_, scalars) = item.as_ref().unwrap();
        let mut memory = vec![
            floats(&x),
            floats(&weights),
            vec![0xa5; (width * 4) as usize],
            vec![0xa5; (width * 4) as usize],
        ];
        let args = vec![
            ("in0", Argument::Buffer { buffer: 0, first: 0 }),
            ("in1", Argument::Buffer { buffer: 1, first: 0 }),
            ("out0", Argument::Buffer { buffer: 2, first: 0 }),
            ("out1", Argument::Buffer { buffer: 3, first: 0 }),
            ("s0", Argument::Word(scalars[0])),
        ];
        let out = numbers::launch(&kernel, &args, memory.clone()).expect("run parameterized kernel");
        memory.iter_mut().zip(out.buffers).for_each(|(dst, src)| dst.copy_from_slice(&src));
        let got_y = read(&memory[2]);
        let want_y: Vec<f32> = (0..width as usize).map(|i| x[i] * weights[layer * width as usize + i]).collect();
        assert_eq!(got_y, want_y, "layer {layer} product");
        let got_idx: Vec<i32> = memory[3].as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        assert_eq!(got_idx, vec![layer as i32; width as usize], "layer {layer} index");
    }
}

#[test]
fn pure_f32_log1p_expm1_zero_f64_and_aligned_div_mod_vectorization() {
    // 1. Verify `LogPlusOne` and `ExpMinusOne` on F32 and Bf16 emit ZERO `.f64` instructions while
    //    staying within <= 1 ULP across critical cancellation, overflow, underflow, and edge points.
    for op in [Unary::LogPlusOne, Unary::ExpMinusOne] {
        for ty in [Ty::F32, Ty::Bf16] {
            let loops = one(
                vec![buffer(ty, 512)],
                buffer(ty, 512),
                each(&[512], vec![load(0, Index::dim(0)), Node::Unary(op, 0)]),
            );
            let kernel = emit(&loops, TargetSm::Sm90a).expect("emit pure-f32 unary");
            assert!(
                !kernel.ptx_text.contains(".f64"),
                "{op:?} on {ty:?} must emit zero .f64 instructions"
            );
        }
    }
    let edges: Vec<f32> = vec![
        0.0, -0.0, 1e-40, -1e-40, 1e-20, -1e-20, 5e-8, -5e-8, 1e-4, -1e-4,
        -0.292_893_23, -0.292_893_2, -0.292_893_3, 0.414_213_54, 0.414_213_57, 0.414_213_6,
        -0.5, -0.999_999_9, -1.0, -2.0, -17.0, -18.0, -100.0,
        0.346_573_6, std::f32::consts::LN_2, 16.9, 17.33, 17.5, 88.722_83, 88.722_84,
        f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
    ];
    for (op, want_fn) in [
        (Unary::LogPlusOne, f64::ln_1p as fn(f64) -> f64),
        (Unary::ExpMinusOne, f64::exp_m1 as fn(f64) -> f64),
    ] {
        let loops = one(
            vec![buffer(Ty::F32, edges.len() as u64)],
            buffer(Ty::F32, edges.len() as u64),
            each(&[edges.len() as u64], vec![load(0, Index::dim(0)), Node::Unary(op, 0)]),
        );
        let out = read(&run(&loops, &[floats(&edges)], 0)[0]);
        for (&x, &y) in edges.iter().zip(&out) {
            let want = want_fn(f64::from(x));
            assert!(off(y, want) <= 1, "{op:?}({x:e} / {:#x}) = {y:e} ({:#x}), want {want:e}", x.to_bits(), y.to_bits());
        }
    }

    // 2. Aligned `Div`/`Mod` vectorization and vector-invariant head-broadcast hoisting:
    //    `dims = [8, 64]` (pure 8-lane vector), `[1, 267]` (8-lane vector + 3-element scalar tail,
    //    `267 > BLOCK` so `distribution` actually emits mixed vector+tail codegen), and `[8, 67]`
    //    (unaligned row stride -> scalar fallback):
    //    - in0: F32 `[rows, heads]` head-broadcast at `d0 * heads + d1 / 16` (vector-invariant!)
    //    - in1: BF16 `[16]` per-head weight at `d1 % 16` (16B vector load)
    //    - in2: BF16 `[heads, rows, 16]` reshaped transpose at `(d1 / 16) * (rows * 16) + d0 * 16 + (d1 % 16)`
    //    - in3: F32 `[4]` cyclic wrap load at `d1 % 4` (`per = 4 < lanes = 8`: tests `step=0` vs `step=4` wrap!)
    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm90a facts");
    let parallel = Parallelism::of(&facts).expect("sm90a parallelism");
    for (rows, cols) in [(8u64, 64u64), (1u64, 267u64), (8u64, 67u64)] {
        let extents = [rows, cols];
        let d0 = Index::dim(0);
        let d1 = Index::dim(1);
        let head = d1.clone().div(16, &extents);
        let lane = d1.clone().rem(16, &extents);
        let at_scale = d0.clone().times(cols.div_ceil(16) as i64).plus(&head);
        let at_weight = lane.clone();
        let at_trans = head.times((rows * 16) as i64).plus(&d0.clone().times(16)).plus(&lane);
        let at_wrap = d1.clone().rem(4, &extents);
        let at_out = Index::ravel(&[d0, d1], &extents);

        let heads = cols.div_ceil(16);
        let part = Part {
            dims: vec![rows, cols],
            nodes: vec![
                load(0, at_scale),               // 0: F32 head scale (vector-invariant)
                Node::Unary(Unary::Rsqrt, 0),    // 1: F32 rsqrt (hoisted once per 8 lanes)
                load(1, at_weight),              // 2: BF16 weight (v4 load)
                Node::Convert(Ty::F32, 2),       // 3
                load(2, at_trans),               // 4: BF16 reshaped transpose (v4 load)
                Node::Convert(Ty::F32, 4),       // 5
                Node::Binary(Binary::Multiply, 3, 5), // 6
                Node::Binary(Binary::Multiply, 6, 1), // 7
                load(3, at_wrap),                // 8: F32 cyclic `d1 % 4` (per=4 < lanes=8)
                Node::Binary(Binary::Add, 7, 8), // 9
                Node::Convert(Ty::Bf16, 9),      // 10
            ],
            fold: None,
            stores: vec![Store::new(0, at_out, 10)],
        };
        let loops = Loops {
            inputs: vec![
                buffer(Ty::F32, rows * heads),
                buffer(Ty::Bf16, 16),
                buffer(Ty::Bf16, heads * rows * 16),
                buffer(Ty::F32, 4),
            ],
            outputs: vec![buffer(Ty::Bf16, rows * cols)],
            parts: vec![part],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        // Verify 8-lane vectorization via the planned lane selector and step count, including
        // mixed 8-lane vector + 3-element scalar tail on `[1, 267]` (`33 + 3 = 36` steps).
        if (rows, cols) == (8, 64) {
            assert_eq!(write::part_vector_profile(&loops.parts[0], &loops.inputs, &loops.outputs).0, 8);
            assert_eq!(write::steps_in(&loops, parallel, true).expect("steps"), rows * (cols / 8));
            let kernel = emit(&loops, TargetSm::Sm90a).expect("emit aligned div/mod kernel");
            let rsqrt_ops = kernel.ptx_text.lines().filter(|l| l.trim_start().starts_with("rsqrt.")).count();
            assert!(rsqrt_ops <= 2, "head-broadcast rsqrt must hoist to 1 vector + 1 scalar eval, got {rsqrt_ops}");
        } else if (rows, cols) == (1, 267) {
            assert_eq!(write::part_vector_profile(&loops.parts[0], &loops.inputs, &loops.outputs).0, 8);
            assert_eq!(write::steps_in(&loops, parallel, true).expect("steps"), 267 / 8 + 267 % 8);
        } else {
            assert_eq!(write::part_vector_profile(&loops.parts[0], &loops.inputs, &loops.outputs).0, 1);
            assert_eq!(write::steps_in(&loops, parallel, true).expect("steps"), rows * cols);
        }
        let scales: Vec<f32> = (0..(rows * heads) as usize).map(|i| 1.0 + (i as f32) * 0.25).collect();
        let from_bf16 = |b: u16| f32::from_bits(u32::from(b) << 16);
        let weights_u16: Vec<u16> = (0..16).map(|i| f32_to_bf16(0.5 + (i as f32) * 0.125)).collect();
        let trans_u16: Vec<u16> = (0..(heads * rows * 16) as usize)
            .map(|i| f32_to_bf16(((i % 19) as f32 - 9.0) * 0.25))
            .collect();
        let wrap: Vec<f32> = vec![1.0, -2.5, 3.25, -0.75];
        let u16_bytes = |xs: &[u16]| xs.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>();
        let out_bytes = run(
            &loops,
            &[floats(&scales), u16_bytes(&weights_u16), u16_bytes(&trans_u16), floats(&wrap)],
            0,
        )[0]
        .clone();
        let got_u16: Vec<u16> = out_bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                let h = c / 16;
                let l = c % 16;
                let sc = scales[r * heads as usize + h];
                let w = from_bf16(weights_u16[l]);
                let t = from_bf16(trans_u16[h * (rows as usize) * 16 + r * 16 + l]);
                let want = w * t / sc.sqrt() + wrap[c % 4];
                let got = from_bf16(got_u16[r * cols as usize + c]);
                assert!(
                    (got - want).abs() <= 0.05 * want.abs().max(1.0),
                    "cols={cols} ({r},{c}): got {got}, want {want}"
                );
            }
        }
    }
}

/// Builds the IEEE 754 `totalOrder` comparator matching `rime-pjrt/src/composed.rs::key()`.
/// When `swapped` is true, places operand `b` on the LHS and `a` on the RHS (`op(b, a)`).
fn total_order_before(of: &[Ty], op: Compare, swapped: bool) -> Loops {
    let ty = of[0];
    let int_ty = match ty {
        Ty::F16 | Ty::Bf16 => Ty::S16,
        Ty::F32 => Ty::S32,
        Ty::F64 => Ty::S64,
        _ => panic!("expected float key type, got {ty:?}"),
    };
    let last = ty.bytes() * 8 - 1;
    let most = (1u64 << last) - 1;
    let inputs = of.iter().flat_map(|t| [buffer(*t, 1); 2]).collect();
    let (lhs, rhs) = if swapped { (11, 6) } else { (6, 11) };
    let nodes = vec![
        load(0, Index::default()),                         // 0: a
        Node::Bitcast(int_ty, 0),                          // 1: a_bits
        Node::Const(int_ty, last),                         // 2: last
        Node::Binary(Binary::ShiftRightArithmetic, 1, 2),  // 3: a_sign
        Node::Const(int_ty, most),                         // 4: most
        Node::Binary(Binary::And, 3, 4),                   // 5: a_turned
        Node::Binary(Binary::Xor, 1, 5),                   // 6: a_key
        load(1, Index::default()),                         // 7: b
        Node::Bitcast(int_ty, 7),                          // 8: b_bits
        Node::Binary(Binary::ShiftRightArithmetic, 8, 2),  // 9: b_sign
        Node::Binary(Binary::And, 9, 4),                   // 10: b_turned
        Node::Binary(Binary::Xor, 8, 10),                  // 11: b_key
        Node::Compare(op, lhs, rhs),                       // 12: compare
    ];
    one(inputs, buffer(Ty::Pred, 1), each(&[], nodes))
}

#[test]
fn radix_sort_keys_descending_and_stability() {
    let sm90a = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm90a facts");
    let check_pair = |of: [Ty; 2], wanted: u64, before: Loops, k_elems: &[Vec<u8>], order: &[usize], tag: &str| {
        let n = k_elems.len() as u64;
        let vals: Vec<u32> = (0..n as u32).collect();
        let k_bytes: Vec<u8> = k_elems.iter().flatten().copied().collect();
        let v_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = sorted_by(&of, (1, n, wanted), before, vec![k_bytes, v_bytes], &sm90a);
        let want_k: Vec<u8> = order[..wanted as usize].iter().flat_map(|&i| k_elems[i].iter().copied()).collect();
        let want_v: Vec<u8> = order[..wanted as usize].iter().flat_map(|&i| vals[i].to_le_bytes()).collect();
        assert_eq!(&out[0][..want_k.len()], &want_k[..], "{tag} keys");
        assert_eq!(&out[1][..want_v.len()], &want_v[..], "{tag} stability");
    };

    // 1. Single-tile `(U16, U32)` sort for ascending and descending order, full and partial
    //    `wanted`, plus stability on ties.
    for (length, wanted) in [(128u64, 128u64), (1024, 1024), (2048, 2048), (2048, 64), (4096, 4096)] {
        for desc in [false, true] {
            let keys: Vec<u16> = mixed(length).map(|v| (v % 128) as u16).collect();
            let mut order: Vec<usize> = (0..length as usize).collect();
            if desc {
                order.sort_by(|&i, &j| keys[j].cmp(&keys[i]));
            } else {
                order.sort_by_key(|&i| keys[i]);
            }
            let op = if desc { Compare::Gt } else { Compare::Lt };
            let of = [Ty::U16, Ty::U32];
            let before = one(
                of.iter().flat_map(|t| [buffer(*t, 1); 2]).collect(),
                buffer(Ty::Pred, 1),
                each(&[], vec![load(0, Index::default()), load(1, Index::default()), Node::Compare(op, 0, 1)]),
            );
            let k_elems: Vec<Vec<u8>> = keys.iter().map(|v| v.to_le_bytes().to_vec()).collect();
            check_pair(of, wanted, before, &k_elems, &order, &format!("u16 len={length} wanted={wanted} desc={desc}"));
        }
    }

    // 2. Signed `S32` (including `i32::MIN`, `-1`, `0`, `i32::MAX`) descending stability.
    {
        let n = 600u64;
        let keys: Vec<i32> = (0..n)
            .map(|i| match i % 7 {
                0 => i32::MIN,
                1 => -1000,
                2 => -1,
                3 => 0,
                4 => 1,
                5 => 1000,
                _ => i32::MAX,
            })
            .collect();
        let mut order: Vec<usize> = (0..n as usize).collect();
        order.sort_by(|&i, &j| keys[j].cmp(&keys[i]));
        let of = [Ty::S32, Ty::U32];
        let before = one(
            of.iter().flat_map(|t| [buffer(*t, 1); 2]).collect(),
            buffer(Ty::Pred, 1),
            each(&[], vec![load(0, Index::default()), load(1, Index::default()), Node::Compare(Compare::Gt, 0, 1)]),
        );
        let k_elems: Vec<Vec<u8>> = keys.iter().map(|v| v.to_le_bytes().to_vec()).collect();
        check_pair(of, n, before, &k_elems, &order, "s32 descending");
    }

    // 3. IEEE 754 `totalOrder` float sorts (`F32`, `Bf16`, `F16`) with `-NaN`, `-inf`, `-0.0`,
    //    `+0.0`, `+inf`, `+NaN`, and duplicate ties in both ascending and descending order.
    {
        let n = 520u64;
        let special_f32: [u32; 10] = [
            0xffff_ffff, // -NaN
            0xffc0_0001, // -qNaN
            0xff80_0000, // -inf
            (-2.5f32).to_bits(),
            0x8000_0000, // -0.0
            0x0000_0000, // +0.0
            (2.5f32).to_bits(),
            0x7f80_0000, // +inf
            0x7fc0_0001, // +qNaN
            0x7fff_ffff, // +NaN
        ];
        let keys: Vec<u32> = (0..n).map(|i| special_f32[(i.wrapping_mul(7) % 10) as usize]).collect();
        let k_elems: Vec<Vec<u8>> = keys.iter().map(|v| v.to_le_bytes().to_vec()).collect();
        let key_ord = |bits: u32| {
            let s = bits as i32;
            s ^ ((s >> 31) & i32::MAX)
        };
        for (op, desc) in [(Compare::Lt, false), (Compare::Gt, true)] {
            let mut order: Vec<usize> = (0..n as usize).collect();
            if desc {
                order.sort_by(|&i, &j| key_ord(keys[j]).cmp(&key_ord(keys[i])));
            } else {
                order.sort_by_key(|&i| key_ord(keys[i]));
            }
            let of = [Ty::F32, Ty::U32];
            check_pair(of, n, total_order_before(&of, op, false), &k_elems, &order, &format!("f32 totalOrder desc={desc}"));
        }
    }

    // 3b. Swapped-operand (`Lt(b, a)` = descending, `Gt(b, a)` = ascending) 16-bit float (`Bf16`
    //     and `F16`) IEEE `totalOrder` with `-NaN`, `-inf`, `-0.0`, `+0.0`, `+inf`, `+NaN`, and
    //     original-index payload stability, plus ABI SMEM reduction proof against a generic
    //     equivalent comparator (`Or(Lt(a, b), Const(false))`) so the test fails if bitonic skips.
    {
        let of_u16 = [Ty::U16, Ty::U32];
        let pass_2048 = Pass { from: 1, to: 2048, keep: 2048 };
        let bitonic_k = emit_sort(
            &Sort { of: of_u16.to_vec(), lines: 1, length: 2048, pass: pass_2048, before: lesser(&of_u16) },
            &sm90a,
        )
        .expect("emit bitonic u16");
        let generic_before = one(
            of_u16.iter().flat_map(|t| [buffer(*t, 1); 2]).collect(),
            buffer(Ty::Pred, 1),
            each(
                &[],
                vec![
                    load(0, Index::default()),
                    load(1, Index::default()),
                    Node::Compare(Compare::Lt, 0, 1),
                    Node::Const(Ty::Pred, 0),
                    Node::Binary(Binary::Or, 2, 3),
                ],
            ),
        );
        let generic_k = emit_sort(
            &Sort { of: of_u16.to_vec(), lines: 1, length: 2048, pass: pass_2048, before: generic_before },
            &sm90a,
        )
        .expect("emit generic u16");
        assert!(
            bitonic_k.formal_abi.smem_bytes < generic_k.formal_abi.smem_bytes,
            "bitonic path must reduce SMEM vs generic merge sort ({} vs {})",
            bitonic_k.formal_abi.smem_bytes,
            generic_k.formal_abi.smem_bytes
        );

        let n = 520u64;
        for (ty, specials) in [
            (
                Ty::Bf16,
                [
                    0xffffu16, // -NaN
                    0xffc1,    // -qNaN
                    0xff80,    // -inf
                    0xc020,    // -2.5
                    0x8000,    // -0.0
                    0x0000,    // +0.0
                    0x4020,    // +2.5
                    0x7f80,    // +inf
                    0x7fc1,    // +qNaN
                    0x7fff,    // +NaN
                ],
            ),
            (
                Ty::F16,
                [
                    0xffffu16, // -NaN
                    0xfe01,    // -qNaN
                    0xfc00,    // -inf
                    0xc100,    // -2.5
                    0x8000,    // -0.0
                    0x0000,    // +0.0
                    0x4100,    // +2.5
                    0x7c00,    // +inf
                    0x7e01,    // +qNaN
                    0x7fff,    // +NaN
                ],
            ),
        ] {
            let keys: Vec<u16> = (0..n).map(|i| specials[(i.wrapping_mul(7) % 10) as usize]).collect();
            let k_elems: Vec<Vec<u8>> = keys.iter().map(|v| v.to_le_bytes().to_vec()).collect();
            let key_ord = |bits: u16| {
                let s = bits as i16;
                s ^ ((s >> 15) & i16::MAX)
            };
            // Swapped operands: `Lt(b, a)` is descending, `Gt(b, a)` is ascending.
            for (op, desc) in [(Compare::Lt, true), (Compare::Gt, false)] {
                let mut order: Vec<usize> = (0..n as usize).collect();
                if desc {
                    order.sort_by(|&i, &j| key_ord(keys[j]).cmp(&key_ord(keys[i])));
                } else {
                    order.sort_by_key(|&i| key_ord(keys[i]));
                }
                let of = [ty, Ty::U32];
                let before = total_order_before(&of, op, true);
                let sort_check = Sort {
                    of: of.to_vec(),
                    lines: 1,
                    length: n,
                    pass: Pass { from: 1, to: 1024, keep: 1024 },
                    before: before.clone(),
                };
                let k_bitonic = emit_sort(&sort_check, &sm90a).expect("emit swapped 16-bit float bitonic");
                assert_eq!(
                    k_bitonic.formal_abi.smem_bytes,
                    ((1024 * 6 + 1024 * 4) as u32).next_multiple_of(128),
                    "{ty:?} swapped {op:?} must hit bitonic SMEM layout"
                );
                check_pair(of, n, before, &k_elems, &order, &format!("{ty:?} swapped {op:?} totalOrder"));
            }
        }
    }

    // 4. `keep == 1` (`top_k(k=1)` / `argmax` / `argmin`) uses the O(N) register + warp-shuffle
    //    fast path (`smem_bytes <= 128` for multi-warp tiles, `0` for single-warp tiles) and
    //    preserves exact tie-breaking across `F32` `totalOrder` multi-line + `U16` runs.
    {
        let of_f32 = [Ty::F32, Ty::U32];
        let before_desc = total_order_before(&of_f32, Compare::Gt, false);
        let k_large = emit_sort(
            &Sort {
                of: of_f32.to_vec(),
                lines: 16,
                length: 32768,
                pass: Pass { from: 1, to: 4096, keep: 1 },
                before: before_desc.clone(),
            },
            &sm90a,
        )
        .expect("emit keep=1 large f32");
        assert_eq!(k_large.formal_abi.smem_bytes, 128, "keep=1 to=4096 must use 128 B warp SMEM");
        let k_small = emit_sort(
            &Sort {
                of: of_f32.to_vec(),
                lines: 16,
                length: 8,
                pass: Pass { from: 1, to: 8, keep: 1 },
                before: before_desc.clone(),
            },
            &sm90a,
        )
        .expect("emit keep=1 small f32");
        assert_eq!(k_small.formal_abi.smem_bytes, 0, "keep=1 single-warp tile must use 0 B SMEM");

        // Oversized line count (`U8 [2^31, 2]`, `keep = 1`) must pack short runs into warp
        // subgroups so `grid.x` stays well below `CUDA_MAX_GRID_X` with 0 B SMEM.
        let of_u8 = [Ty::U8];
        let k_huge_lines = emit_sort(
            &Sort {
                of: of_u8.to_vec(),
                lines: 1u64 << 31,
                length: 2,
                pass: Pass { from: 1, to: 2, keep: 1 },
                before: lesser(&of_u8),
            },
            &sm90a,
        )
        .expect("U8 [2^31, 2] keep=1 must pack into warp subgroups below CUDA_MAX_GRID_X");
        assert_eq!(k_huge_lines.formal_abi.smem_bytes, 0);

        // Multi-line `4 x 5000` `F32` `totalOrder` descending (`wanted = 1`) places winners in the
        // short final tail run (`4096..5000`, including the last slot and tail ties) as well as
        // cross-run ties so dropping the tail run or mis-ordering ties fails immediately.
        let (lines, length) = (4u64, 5000u64);
        let peaks: [(usize, usize); 4] = [
            (4500, 4800), // both in tail run -> winner 4500
            (4999, 4999), // very last slot in tail run -> winner 4999
            (3000, 4300), // tied across run 0 and tail run -> stability picks 3000
            (17, 1251),   // both in run 0 -> winner 17
        ];
        let mut keys = Vec::with_capacity((lines * length) as usize);
        let mut vals = Vec::with_capacity((lines * length) as usize);
        let mut want_k = Vec::new();
        let mut want_v = Vec::new();
        for (line, &(peak_a, peak_b)) in peaks.iter().enumerate() {
            let first_peak = peak_a.min(peak_b);
            let mut row = Vec::with_capacity(length as usize);
            for i in 0..length as usize {
                let bits = if i == peak_a || i == peak_b {
                    (142.5f32 + line as f32).to_bits()
                } else if i % 11 == 0 {
                    0x8000_0000 // -0.0
                } else {
                    (((i * 37 + line * 13) % 100) as f32 - 50.0).to_bits()
                };
                row.push(bits);
                keys.extend_from_slice(&bits.to_le_bytes());
                vals.extend_from_slice(&(i as u32).to_le_bytes());
            }
            want_k.extend_from_slice(&row[first_peak].to_le_bytes());
            want_v.extend_from_slice(&(first_peak as u32).to_le_bytes());
        }
        let out = sorted_by(&of_f32, (lines, length, 1), before_desc, vec![keys, vals], &sm90a);
        assert_eq!(out[0], want_k, "keep=1 multi-line f32 totalOrder winner key");
        assert_eq!(out[1], want_v, "keep=1 multi-line f32 totalOrder tie-breaking index");

        // Narrow `U16` payload winner on subgroup-packed short runs (`37 x 8`, non-multiple of
        // warp packing, ascending with ties in tail slots), including under a tighter
        // `max_threads_per_block = 128` CTA budget.
        let of_narrow = [Ty::U8, Ty::U16];
        let (n_lines, n_len) = (37u64, 8u64);
        let mut nk = Vec::new();
        let mut nv = Vec::new();
        let mut want_nk = Vec::new();
        let mut want_nv = Vec::new();
        for line in 0..n_lines as usize {
            let win_a = (line * 3 + 5) % n_len as usize;
            let win_b = (win_a + 2) % n_len as usize;
            let first = win_a.min(win_b);
            for i in 0..n_len as usize {
                let k = if i == win_a || i == win_b { (line % 5) as u8 } else { (10 + (i * 7 + line) % 200) as u8 };
                let v = (line * 100 + i) as u16;
                nk.push(k);
                nv.extend_from_slice(&v.to_le_bytes());
            }
            want_nk.push((line % 5) as u8);
            want_nv.extend_from_slice(&((line * 100 + first) as u16).to_le_bytes());
        }
        let tight_facts = NvidiaTargetFacts { max_threads_per_block: 128, ..sm90a };
        for facts in [&sm90a, &tight_facts] {
            let narrow_out = sorted_by(&of_narrow, (n_lines, n_len, 1), lesser(&of_narrow), vec![nk.clone(), nv.clone()], facts);
            assert_eq!(narrow_out[0], want_nk, "keep=1 packed short-run u8 key");
            assert_eq!(narrow_out[1], want_nv, "keep=1 packed short-run narrow u16 payload");
        }
    }

    // 5. Multi-run subgroup/warp register bitonic sort (`2 <= to <= 256`, `keep >= 2`):
    //    0 B SMEM, 0 `bar.sync`, packed up to 8 warps/CTA in coalesced striped layout for
    //    256-expert MoE `top_k(k=8)`, multi-iteration `keep` (`64`, `256`), partial last runs
    //    (both `< to` and `< keep`), and subgroup-packed short runs (`to = 2, 8, 16`).
    {
        let verify_warp_bitonic = |label: &str,
                                   sort: Sort,
                                   facts: &NvidiaTargetFacts,
                                   inputs: (Vec<u8>, Vec<u8>),
                                   expected: (&[u8], &[u8]),
                                   expect_block: Option<u32>| {
            let kernel = emit_sort(&sort, facts).unwrap_or_else(|e| panic!("emit {label}: {e:?}"));
            assert_eq!(kernel.formal_abi.smem_bytes, 0, "{label} must use 0 B SMEM");
            if let Some(block) = expect_block {
                assert_eq!(kernel.formal_abi.required_block[0], block, "{label} block width");
            }
            let out_elems = sort.lines * sort.pass.left(sort.length);
            let mut memory = vec![
                inputs.0,
                inputs.1,
                vec![0xa5; (out_elems * sort.of[0].bytes()) as usize],
                vec![0xa5; (out_elems * sort.of[1].bytes()) as usize],
            ];
            let places: HashMap<String, usize> =
                [("in0", 0), ("in1", 1), ("out0", 2), ("out1", 3)].map(|(k, v)| (k.to_owned(), v)).into();
            launch(&kernel, &places, &mut memory, 0);
            assert_eq!(memory[2], expected.0, "{label} keys");
            assert_eq!(memory[3], expected.1, "{label} stable indices");
        };

        let of_f32 = [Ty::F32, Ty::U32];
        let before_desc = total_order_before(&of_f32, Compare::Gt, false);
        let f32_ord = |bits: u32| -> i32 {
            let s = bits as i32;
            s ^ ((s >> 31) & i32::MAX)
        };
        let tight_facts = NvidiaTargetFacts { max_threads_per_block: 128, ..sm90a };
        let specials = [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            3.5f32.to_bits(),
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            (-2.0f32).to_bits(),
            f32::NEG_INFINITY.to_bits(),
            (-f32::NAN).to_bits(),
        ];
        for &(lines, length, to, keep, use_tight, expect_block) in &[
            (13u64, 256u64, 256u64, 8u64, false, Some(256u32)),
            (13, 256, 256, 8, true, Some(128)),
            (5, 256, 256, 64, false, None),
            (3, 256, 256, 256, false, None),
            (5, 200, 256, 8, false, None),
            (5, 260, 256, 8, false, None),
            (7, 64, 64, 8, false, None),
            (1, 128, 128, 128, false, Some(32)),
        ] {
            let mut k_in = Vec::with_capacity((lines * length * 4) as usize);
            let mut v_in = Vec::with_capacity((lines * length * 4) as usize);
            let mut want_k = Vec::new();
            let mut want_v = Vec::new();
            for line in 0..lines as usize {
                let mut row_keys = Vec::with_capacity(length as usize);
                for i in 0..length as usize {
                    let bits = if i % 29 == 0 {
                        specials[(line + i / 29) % specials.len()]
                    } else if i % 17 == 3 {
                        (1.25f32 + (line % 4) as f32).to_bits()
                    } else {
                        ((((i * 37 + line * 13) % 97) as f32) * 0.25 - 12.0).to_bits()
                    };
                    let idx = (line * 1000 + i) as u32;
                    row_keys.push((bits, idx));
                    k_in.extend_from_slice(&bits.to_le_bytes());
                    v_in.extend_from_slice(&idx.to_le_bytes());
                }
                for chunk in row_keys.chunks(to as usize) {
                    let mut sorted = chunk.to_vec();
                    sorted.sort_by_key(|a| std::cmp::Reverse(f32_ord(a.0)));
                    for &(bits, idx) in sorted.iter().take(keep as usize) {
                        want_k.extend_from_slice(&bits.to_le_bytes());
                        want_v.extend_from_slice(&idx.to_le_bytes());
                    }
                }
            }
            let sort = Sort {
                of: of_f32.to_vec(),
                lines,
                length,
                pass: Pass { from: 1, to, keep },
                before: before_desc.clone(),
            };
            let facts = if use_tight { &tight_facts } else { &sm90a };
            let label = format!("warp bitonic f32 ({lines},{length},to={to},keep={keep})");
            verify_warp_bitonic(&label, sort, facts, (k_in, v_in), (&want_k, &want_v), expect_block);
        }

        // Subgroup-packed short runs (`to = 2, 8, 16`) with Bf16 `totalOrder` descending + `U16` payload.
        let of_bf16 = [Ty::Bf16, Ty::U16];
        let before_bf16 = total_order_before(&of_bf16, Compare::Gt, false);
        let bf16_ord = |bits: u16| {
            let s = bits as i16;
            s ^ ((s >> 15) & i16::MAX)
        };
        for &(len, to, keep) in &[(2u64, 2u64, 2u64), (8, 8, 4), (16, 16, 16), (6, 8, 4)] {
            let lines = 19u64;
            let mut k_in = Vec::new();
            let mut v_in = Vec::new();
            let mut want_k = Vec::new();
            let mut want_v = Vec::new();
            for line in 0..lines as usize {
                let mut row = Vec::new();
                for i in 0..len as usize {
                    let bits = if i % 3 == 0 {
                        f32_to_bf16(0.5)
                    } else {
                        f32_to_bf16(((i * 11 + line * 5) % 23) as f32 - 11.0)
                    };
                    let idx = (line * 32 + i) as u16;
                    row.push((bits, idx));
                    k_in.extend_from_slice(&bits.to_le_bytes());
                    v_in.extend_from_slice(&idx.to_le_bytes());
                }
                row.sort_by_key(|a| std::cmp::Reverse(bf16_ord(a.0)));
                for &(bits, idx) in row.iter().take(keep as usize) {
                    want_k.extend_from_slice(&bits.to_le_bytes());
                    want_v.extend_from_slice(&idx.to_le_bytes());
                }
            }
            for facts in [&sm90a, &tight_facts] {
                let sort = Sort {
                    of: of_bf16.to_vec(),
                    lines,
                    length: len,
                    pass: Pass { from: 1, to, keep },
                    before: before_bf16.clone(),
                };
                let label = format!("subgroup bitonic bf16 ({len},to={to},keep={keep})");
                verify_warp_bitonic(&label, sort, facts, (k_in.clone(), v_in.clone()), (&want_k, &want_v), None);
            }
        }

        // Oversized multi-run grid exceeding `BLOCK/32 * CUDA_MAX_GRID_X` grows warps up to the
        // hardware `max_threads_per_block` ceiling (e.g. `10` warps = `320` threads on 1024-thread SM),
        // keeping each buffer under the PTX auditor's `1 << 40` slot (`10 * 2^31 * 33 B = 660 GiB`)
        // while still exercising 64-bit addressing (`> i32::MAX`) and multi-step (`to = 64`) warp sort.
        let huge_runs = 10 * u64::from(crate::codegen::abi::CUDA_MAX_GRID_X);
        let of_wide_u8 = [Ty::U8, Ty::U8];
        let k_wide_grid = emit_sort(
            &Sort {
                of: of_wide_u8.to_vec(),
                lines: huge_runs,
                length: 33,
                pass: Pass { from: 1, to: 64, keep: 8 },
                before: lesser(&of_wide_u8),
            },
            &sm90a,
        )
        .expect("oversized warp-bitonic grid should grow past BLOCK up to max_threads_per_block");
        assert_eq!(k_wide_grid.formal_abi.smem_bytes, 0);
        assert_eq!(k_wide_grid.formal_abi.required_block[0], 320);

        // Heavy-payload SM86 sort (`1 U32 key + 12 U64 payloads = 100 B/elem`, 26 ABI buffers):
        // legacy 512-element double buffer exceeds SM86's 99 KiB SMEM (`passes` rejects), while
        // `passes_for` + `emit_sort` plan and execute both single-pass (`256 -> 8`) and multi-pass
        // (`1024 -> 8`, with Stage 2 `from = 8 > 1`) zero-SMEM warp bitonic cleanly; non-radix
        // `U64` key of the same width still rejects cleanly.
        let sm86 = NvidiaTargetFacts::for_sm(TargetSm::Sm86).expect("sm86 facts");
        let mut of_heavy = vec![Ty::U32];
        of_heavy.extend([Ty::U64; 12]);
        let before_heavy = lesser(&of_heavy);
        assert!(matches!(passes(256, 8, 100, &sm86), Err(LoopsError::TooLarge)));
        let non_radix_heavy = [Ty::U64; 13];
        assert!(matches!(
            passes_for(256, 8, &non_radix_heavy, &lesser(&non_radix_heavy), &sm86),
            Err(LoopsError::TooLarge)
        ));
        let single_heavy = passes_for(256, 8, &of_heavy, &before_heavy, &sm86).expect("sm86 100B 256->8");
        assert_eq!(single_heavy, vec![Pass { from: 1, to: 256, keep: 8 }]);
        let streaming_heavy = passes_for(1024, 8, &of_heavy, &before_heavy, &sm86).expect("sm86 100B 1024->8");
        assert_eq!(streaming_heavy, vec![Pass { from: 1, to: 1024, keep: 8 }]);
        let k_stream_heavy = emit_sort(
            &Sort { of: of_heavy.clone(), lines: 3, length: 1024, pass: streaming_heavy[0], before: before_heavy.clone() },
            &sm86,
        )
        .expect("emit sm86 100B single-pass streaming top-k");
        assert_eq!(k_stream_heavy.formal_abi.smem_bytes, 128);
        let multi_heavy = passes_for(1024, 64, &of_heavy, &before_heavy, &sm86).expect("sm86 100B 1024->64");
        assert_eq!(multi_heavy, vec![Pass { from: 1, to: 256, keep: 64 }, Pass { from: 64, to: 256, keep: 64 }]);
        let mut cur_len = 1024u64;
        for &pass in &multi_heavy {
            let k = emit_sort(
                &Sort { of: of_heavy.clone(), lines: 3, length: cur_len, pass, before: before_heavy.clone() },
                &sm86,
            )
            .expect("emit sm86 100B zero-smem warp bitonic");
            assert_eq!(k.formal_abi.smem_bytes, 0);
            cur_len = pass.left(cur_len);
        }
        let (h_lines, h_len, h_keep) = (3u64, 1024u64, 64u64);
        let mut h_tensors = vec![Vec::new(); of_heavy.len()];
        let mut want_k = Vec::new();
        let mut want_p11 = Vec::new();
        for line in 0..h_lines as usize {
            let mut row = Vec::with_capacity(h_len as usize);
            for i in 0..h_len as usize {
                let key = ((i * 73 + line * 19) % 131) as u32;
                let tag = (line as u64) * 10_000 + i as u64;
                row.push((key, tag));
                h_tensors[0].extend_from_slice(&key.to_le_bytes());
                for (p, buf) in h_tensors.iter_mut().enumerate().skip(1) {
                    buf.extend_from_slice(&(tag + p as u64).to_le_bytes());
                }
            }
            row.sort_by_key(|&(k, _)| k);
            for &(key, tag) in row.iter().take(h_keep as usize) {
                want_k.extend_from_slice(&key.to_le_bytes());
                want_p11.extend_from_slice(&(tag + 12).to_le_bytes());
            }
        }
        let h_out = sorted_by(&of_heavy, (h_lines, h_len, h_keep), before_heavy.clone(), h_tensors, &sm86);
        assert_eq!(h_out[0], want_k, "sm86 100B multi-pass warp bitonic keys");
        assert_eq!(h_out[12], want_p11, "sm86 100B multi-pass warp bitonic last payload");

        // 5b. Stage 2+ multi-pass `top_k` (`from > 1`, e.g. `from = 64, to = 2048, keep = 64`) and
        //     1-warp `to = 512, keep = 64` use key-only SMEM (`stage_payloads = false`, 2.5× less
        //     SMEM and zero dead payload reads), and heavy SM86 `100 B/elem` `wanted = 512 > 256`
        //     plans via `block_max_to` and executes bit-exact across both single- and multi-pass.
        {
            let of_3 = [Ty::F32, Ty::U32, Ty::F32]; // 12 B/elem
            let before_3 = total_order_before(&of_3, Compare::Gt, false);
            let sort_stage2 = Sort {
                of: of_3.to_vec(),
                lines: 2,
                length: 1300,
                pass: Pass { from: 64, to: 2048, keep: 64 },
                before: before_3.clone(),
            };
            let k_stage2 = emit_sort(&sort_stage2, &sm90a)
                .expect("Stage 2 from=64 to=2048 keep=64 key-only SMEM bitonic");
            let k_stage2_from1 = emit_sort(
                &Sort { pass: Pass { from: 1, to: 2048, keep: 64 }, ..sort_stage2.clone() },
                &sm90a,
            )
            .expect("Stage 2 from=1 reference");
            // Key-only SMEM (`2048 * 8 = 16,384 B`) and starting at `k = 2 * from = 128` reduces
            // emitted work relative to `from = 1`.
            assert_eq!(k_stage2.formal_abi.smem_bytes, 16_384);
            assert!(count_ptx_ops(&k_stage2) < count_ptx_ops(&k_stage2_from1));
            // Emulator stability + partial-tail (`1300 = 20 * 64 + 20`) check on pre-sorted 64-runs.
            let (mut s2_k, mut s2_v, mut s2_p, mut w2_k, mut w2_v) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for line in 0..2usize {
                let mut row = Vec::with_capacity(1300);
                for i in 0..1300usize {
                    let v_f = if i % 23 == 0 { 15.0f32 } else { ((i * 31 + line * 11) % 67) as f32 - 33.0 };
                    let bits = v_f.to_bits();
                    row.push((f32_ord(bits), bits, (line * 10_000 + i) as u32));
                }
                for run64 in row.chunks_mut(64) {
                    run64.sort_by_key(|a| std::cmp::Reverse(a.0));
                }
                for &(_, bits, tag) in &row {
                    s2_k.extend_from_slice(&bits.to_le_bytes());
                    s2_v.extend_from_slice(&tag.to_le_bytes());
                    s2_p.extend_from_slice(&bits.to_le_bytes());
                }
                let mut sorted = row;
                sorted.sort_by_key(|a| std::cmp::Reverse(a.0));
                for &(_, bits, tag) in sorted.iter().take(64) {
                    w2_k.extend_from_slice(&bits.to_le_bytes());
                    w2_v.extend_from_slice(&tag.to_le_bytes());
                }
            }
            let s2_out_elems = (sort_stage2.lines * sort_stage2.pass.left(sort_stage2.length)) as usize;
            let mut s2_mem = vec![s2_k, s2_v, s2_p, vec![0xa5; s2_out_elems * 4], vec![0xa5; s2_out_elems * 4], vec![0xa5; s2_out_elems * 4]];
            let s2_places: HashMap<String, usize> =
                [("in0", 0), ("in1", 1), ("in2", 2), ("out0", 3), ("out1", 4), ("out2", 5)].map(|(k, v)| (k.to_owned(), v)).into();
            launch(&k_stage2, &s2_places, &mut s2_mem, 0);
            assert_eq!(s2_mem[3], w2_k, "Stage-2 from=64 to=2048 partial-tail keys");
            assert_eq!(s2_mem[4], w2_v, "Stage-2 from=64 to=2048 tie stability");
            assert_eq!(s2_mem[5], w2_k, "Stage-2 from=64 to=2048 second payload");

            // 1-warp (`to = 512, threads = 32, n == 32 * steps`) key-only SMEM for both F32 (4096 B)
            // and Bf16 (2048 B) keys with pre-sorted `from = 32 > 1` runs, partial last run, and ties.
            for (kty, want_smem) in [(Ty::F32, 4096u32), (Ty::Bf16, 2048u32)] {
                let of_k = [kty, Ty::U32];
                let bef_k = total_order_before(&of_k, Compare::Gt, false);
                let sort_512 = Sort {
                    of: of_k.to_vec(),
                    lines: 2,
                    length: 600,
                    pass: Pass { from: 32, to: 512, keep: 64 },
                    before: bef_k,
                };
                let k512 = emit_sort(&sort_512, &sm90a).expect("1-warp key-only bitonic 512->64");
                assert_eq!(k512.formal_abi.smem_bytes, want_smem);
                let mut k_in = Vec::new();
                let mut v_in = Vec::new();
                let mut want_k = Vec::new();
                let mut want_v = Vec::new();
                for line in 0..2usize {
                    let mut row = Vec::with_capacity(600);
                    for i in 0..600usize {
                        let v_f = ((i * 29 + line * 7) % 41) as f32 - 20.0;
                        let tag = (line * 1000 + i) as u32;
                        if kty == Ty::F32 {
                            let bits = v_f.to_bits();
                            row.push((f32_ord(bits) as i64, bits, tag));
                        } else {
                            let bits = f32_to_bf16(v_f);
                            row.push((bf16_ord(bits) as i64, u32::from(bits), tag));
                        }
                    }
                    // Honor `Pass::from = 32`: each incoming 32-element run is pre-sorted descending.
                    for run32 in row.chunks_mut(32) {
                        run32.sort_by_key(|a| std::cmp::Reverse(a.0));
                    }
                    for &(_, bits, tag) in &row {
                        if kty == Ty::F32 {
                            k_in.extend_from_slice(&bits.to_le_bytes());
                        } else {
                            k_in.extend_from_slice(&(bits as u16).to_le_bytes());
                        }
                        v_in.extend_from_slice(&tag.to_le_bytes());
                    }
                    for chunk in row.chunks(512) {
                        let mut sorted = chunk.to_vec();
                        sorted.sort_by_key(|a| std::cmp::Reverse(a.0));
                        for &(_, bits, tag) in sorted.iter().take(64) {
                            if kty == Ty::F32 {
                                want_k.extend_from_slice(&bits.to_le_bytes());
                            } else {
                                want_k.extend_from_slice(&(bits as u16).to_le_bytes());
                            }
                            want_v.extend_from_slice(&tag.to_le_bytes());
                        }
                    }
                }
                let out_elems = sort_512.lines * sort_512.pass.left(sort_512.length);
                let mut mem = vec![
                    k_in,
                    v_in,
                    vec![0xa5; (out_elems * kty.bytes()) as usize],
                    vec![0xa5; (out_elems * 4) as usize],
                ];
                let places: HashMap<String, usize> =
                    [("in0", 0), ("in1", 1), ("out0", 2), ("out1", 3)].map(|(k, v)| (k.to_owned(), v)).into();
                launch(&k512, &places, &mut mem, 0);
                assert_eq!(mem[2], want_k, "1-warp {kty:?} 512->64 keys");
                assert_eq!(mem[3], want_v, "1-warp {kty:?} 512->64 stable indices");
            }

            // Heavy SM86 100 B/elem sort with `wanted = 512 > WARP_MAX_TO (256)`: legacy `passes`
            // rejects, while `passes_for` plans and emits key-only SMEM cleanly with exact parity.
            assert!(matches!(passes(1024, 512, 100, &sm86), Err(LoopsError::TooLarge)));
            let heavy_512 = passes_for(1024, 512, &of_heavy, &before_heavy, &sm86).expect("sm86 100B 1024->512");
            let k_heavy_512 = emit_sort(
                &Sort { of: of_heavy.clone(), lines: 2, length: 1024, pass: heavy_512[0], before: before_heavy.clone() },
                &sm86,
            )
            .expect("emit sm86 100B key-only 1024->512");
            assert!(k_heavy_512.formal_abi.smem_bytes <= sm86.max_smem_bytes);
            let mut h2_tensors = vec![Vec::new(); of_heavy.len()];
            let mut want_h2_k = Vec::new();
            let mut want_h2_last = Vec::new();
            for line in 0..2usize {
                let mut row = Vec::with_capacity(1024);
                for i in 0..1024usize {
                    let key = ((i * 53 + line * 17) % 199) as u32;
                    let tag = (line as u64) * 5000 + i as u64;
                    row.push((key, tag));
                    h2_tensors[0].extend_from_slice(&key.to_le_bytes());
                    for (p, buf) in h2_tensors.iter_mut().enumerate().skip(1) {
                        buf.extend_from_slice(&(tag + p as u64).to_le_bytes());
                    }
                }
                row.sort_by_key(|&(k, _)| k);
                for &(key, tag) in row.iter().take(512) {
                    want_h2_k.extend_from_slice(&key.to_le_bytes());
                    want_h2_last.extend_from_slice(&(tag + 12).to_le_bytes());
                }
            }
            let h2_out = sorted_by(&of_heavy, (2, 1024, 512), before_heavy.clone(), h2_tensors, &sm86);
            assert_eq!(h2_out[0], want_h2_k, "sm86 100B 1024->512 keys");
            assert_eq!(h2_out[12], want_h2_last, "sm86 100B 1024->512 last payload");

            // Heavy SM86 100 B/elem at `length = 8192, wanted = 4096` and `16384 -> 4096` grow to
            // the 1-CTA SMEM ceiling (`<= 99 KiB`), while over-ceiling `16384 -> 8192` refuses.
            for length in [8192u64, 16384] {
                let mut left = length;
                for pass in passes_for(length, 4096, &of_heavy, &before_heavy, &sm86).expect("sm86 100B 4096 passes") {
                    let k = emit_sort(
                        &Sort { of: of_heavy.clone(), lines: 1, length: left, pass, before: before_heavy.clone() },
                        &sm86,
                    )
                    .expect("emit sm86 100B 4096 stage");
                    assert!(k.formal_abi.smem_bytes <= sm86.max_smem_bytes);
                    left = pass.left(left);
                }
                assert_eq!(left, 4096);
            }
            assert!(matches!(
                passes_for(16384, 8192, &of_heavy, &before_heavy, &sm86),
                Err(LoopsError::TooLarge)
            ));
        }
    }

    // 6. Verify bitonic, warp-bitonic, and `keep == 1` kernels compile cleanly across every target SM (`Sm80..Sm120a`).
    for target in TARGETS {
        let facts = NvidiaTargetFacts::for_sm(target).expect("facts");
        let of = [Ty::U16, Ty::U32];
        for (length, to, keep) in [
            (2048u64, 2048u64, 2048u64),
            (2048, 2048, 1),
            (256, 256, 8),
            (128, 128, 128),
            (16, 16, 4),
            (2, 2, 2),
            (8, 8, 1),
        ] {
            let sort = Sort { of: of.to_vec(), lines: 1, length, pass: Pass { from: 1, to, keep }, before: lesser(&of) };
            emit_sort(&sort, &facts).unwrap_or_else(|why| panic!("{target:?} to={to} keep={keep}: {why:?}"));
        }
    }
}

/// Per-`Index` 32/64-bit addressing keeps counters and narrow parts in 32-bit math even when
/// another part or store addresses a >4B-element buffer (such as a 256-slot paged KV cache),
/// and disjoint multi-part stores allow zero-copy in-place updates.
#[test]
fn per_index_wide_addressing_and_disjoint_multipart_inplace_update() {
    // 1. Two-part kernel combining a narrow transposed non-pow2 `[16, 33, 16]` BF16 part
    //    (preventing `Part::simplify` from coalescing dims 0 and 1, forcing a real divisor 33)
    //    with a >u32::MAX `6_040_977_408`-element KV-cache scatter store (`[36, 8, 5121, 64, 64]`):
    //    parsed PTX ops prove counters/divisors stay 32-bit (`DivU32`/`RemU32`, zero `DivU64`/`RemU64`)
    //    while only the >4B store uses 64-bit address arithmetic (`MulLoU64`/`MadLoU64`).
    let kv_count: u64 = 36 * 8 * 5121 * 64 * 64;
    assert!(kv_count > u64::from(u32::MAX));
    let narrow_load_at = Index::ravel(&[Index::dim(1), Index::dim(0), Index::dim(2)], &[33, 16, 16]);
    let narrow_store_at = Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[16, 33, 16]);
    let narrow_part = Part {
        dims: vec![16, 33, 16],
        nodes: vec![
            load(0, narrow_load_at),
            Node::Binary(Binary::Add, 0, 0),
        ],
        fold: None,
        stores: vec![Store::new(0, narrow_store_at, 1)],
    };
    let kv_at = Index::start(1, 5120)
        .times(64 * 64)
        .plus(&Index::dim(0).times(8 * 5121 * 64 * 64))
        .plus(&Index::dim(1).times(5121 * 64 * 64))
        .plus(&Index::dim(2));
    assert!(
        kv_at.largest(&[36, 8, 64]) > i128::from(u32::MAX),
        "KV scatter store must exceed u32::MAX to exercise wide per-Index addressing"
    );
    let kv_part = Part {
        dims: vec![36, 8, 64],
        nodes: vec![
            load(1, Index::dim(0)),
            Node::Start { of: 0, most: 5120 },
            load(2, Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[36, 8, 64])),
        ],
        fold: None,
        stores: vec![Store::new(1, kv_at, 2)],
    };
    let mixed = Loops {
        inputs: vec![
            buffer(Ty::Bf16, 16 * 33 * 16),
            buffer(Ty::S32, 36),
            buffer(Ty::U32, 36 * 8 * 64),
        ],
        outputs: vec![buffer(Ty::Bf16, 16 * 33 * 16), buffer(Ty::U32, kv_count)],
        parts: vec![narrow_part, kv_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let k = emit(&mixed, target).unwrap_or_else(|why| panic!("{target:?}: {why:?}"));
        assert!(k.formal_abi.arg_specs.len() == 3 && k.formal_abi.ret_specs.len() == 2);
        let stmts = k.module.kernels[0].body.stmts().expect("parsed PTX statements");
        let (mut div_rem_u32, mut div_rem_u64, mut mul_wide_u32, mut mul_u64) = (0usize, 0usize, 0usize, 0usize);
        for stmt in stmts {
            if let crate::codegen::inst::PtxStmt::Op {
                inst: crate::codegen::inst::PtxInst::Scalar { op, .. },
                ..
            } = stmt
            {
                use crate::codegen::inst::ScalarOp;
                match op {
                    ScalarOp::DivU32 | ScalarOp::RemU32 => div_rem_u32 += 1,
                    ScalarOp::DivU64 | ScalarOp::RemU64 => div_rem_u64 += 1,
                    ScalarOp::MulWideU32 | ScalarOp::MadWideU32 => mul_wide_u32 += 1,
                    ScalarOp::MulLoU64 | ScalarOp::MadLoU64 => mul_u64 += 1,
                    _ => {}
                }
            }
        }
        assert!(div_rem_u32 >= 2, "{target:?}: non-pow2 dim 33 must use 32-bit div/rem, got {div_rem_u32}");
        assert_eq!(div_rem_u64, 0, "{target:?}: >4B KV store must not force 64-bit div/rem on counters");
        assert!(mul_wide_u32 >= 1, "{target:?}: narrow addresses must use mul.wide.u32");
        assert!(mul_u64 >= 1, "{target:?}: >4B KV store address must use 64-bit mul/mad");
    }

    // 2. Executable narrow-counter kernel computing a wide `Node::Count` (`> u32::MAX`) combining
    //    a wide `Node::Start` (`most > u32::MAX`), a narrow `Div` atom (`u32 -> cvt.u64.u32`),
    //    and a 64-bit scaled `Dim` term end-to-end through PTX evaluation.
    let wide_start_most = u64::from(u32::MAX) + 7;
    let wide_idx = Index::start(1, wide_start_most)
        .plus(&Index::dim(0).times(1_000_000_000))
        .plus(&Index::dim(0).div(2, &[16]));
    let wide_count_part = Part {
        dims: vec![16],
        nodes: vec![
            load(0, Index::default()),
            Node::Start { of: 0, most: wide_start_most },
            Node::Count(wide_idx),
        ],
        fold: None,
        stores: vec![Store::new(0, Index::dim(0), 2)],
    };
    let wide_loops = Loops {
        inputs: vec![buffer(Ty::S64, 1)],
        outputs: vec![buffer(Ty::S64, 16)],
        parts: vec![wide_count_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let start_in: i64 = i64::from(u32::MAX) + 5;
    let start_bytes = start_in.to_le_bytes().to_vec();
    let want_wide: Vec<i64> = (0..16i64).map(|i| start_in + i * 1_000_000_000 + i / 2).collect();
    for shift in SHIFTS {
        let out = run(&wide_loops, std::slice::from_ref(&start_bytes), shift);
        let got: Vec<i64> = out[0].as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect();
        assert_eq!(got, want_wide, "wide Start + Div + scaled Dim execution at shift={shift}");
    }

    // 3. Multi-part disjoint in-place update (`[4, 8, 16]` BF16 split into `[4, 8, 8]` + `[4, 8, 8]`
    //    along the inner dim) is admitted by `can_update` and executes bit-identically in place,
    //    whereas overlapping multi-part writes are rejected by `can_update`.
    let make_half = |shift_col: i64, scale_idx: usize| -> Part {
        let at = Index::dim(0)
            .times(8 * 16)
            .plus(&Index::dim(1).times(16))
            .plus(&Index::dim(2))
            .plus(&Index::constant(shift_col));
        let side_at = Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[4, 8, 8]);
        Part {
            dims: vec![4, 8, 8],
            nodes: vec![
                load(0, at.clone()),
                load(scale_idx, side_at),
                Node::Binary(Binary::Add, 0, 1),
            ],
            fold: None,
            stores: vec![Store::new(0, at, 2)],
        }
    };
    let total = 4 * 8 * 16;
    let half = 4 * 8 * 8;
    let disjoint_loops = Loops {
        inputs: vec![buffer(Ty::Bf16, total), buffer(Ty::Bf16, half), buffer(Ty::Bf16, half)],
        outputs: vec![buffer(Ty::Bf16, total)],
        parts: vec![make_half(0, 1), make_half(8, 2)],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    assert!(disjoint_loops.can_update(0, 0), "disjoint inner halves must allow in-place update");
    let overlap_loops = Loops {
        parts: vec![make_half(0, 1), make_half(4, 2)],
        in_place: Vec::new(),
        ..disjoint_loops.clone()
    };
    assert!(!overlap_loops.can_update(0, 0), "overlapping multi-part stores must not allow in-place update");

    let to_bf16 = |xs: &[f32]| -> Vec<u8> {
        xs.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect()
    };
    let base_f: Vec<f32> = (0..total as usize).map(|i| ((i % 29) as f32) * 0.25 - 2.0).collect();
    let lo_f: Vec<f32> = (0..half as usize).map(|i| ((i % 13) as f32) * 0.5 + 1.0).collect();
    let hi_f: Vec<f32> = (0..half as usize).map(|i| -((i % 11) as f32) * 0.5 - 0.5).collect();
    let mut want_bytes = Vec::with_capacity((total * 2) as usize);
    for b in 0..4usize {
        for h in 0..8usize {
            for d in 0..16usize {
                let idx = (b * 8 + h) * 16 + d;
                let side_idx = (b * 8 + h) * 8 + (d % 8);
                let base_v = f32::from_bits(u32::from(f32_to_bf16(base_f[idx])) << 16);
                let add_raw = if d < 8 { lo_f[side_idx] } else { hi_f[side_idx] };
                let add_v = f32::from_bits(u32::from(f32_to_bf16(add_raw)) << 16);
                want_bytes.extend_from_slice(&f32_to_bf16(base_v + add_v).to_le_bytes());
            }
        }
    }
    for shift in SHIFTS {
        let got = run(&disjoint_loops, &[to_bf16(&base_f), to_bf16(&lo_f), to_bf16(&hi_f)], shift);
        assert_eq!(got[0], want_bytes, "disjoint 2-part in-place bf16 update at shift={shift}");
    }
}

/// Warp-balanced vector widths (`D = 64/128/256` BF16 and `D = 64/128` F32 -> 4B/8B/16B x 32
/// active lanes), single-turn register reuse across `fold -> then` (reading `x` once instead of
/// twice, with and without lane-0 `stores_once`), and sub-16B (`8`-byte) vectorization of
/// non-coalescable `[16, 17, 4]` / `[16, 17, 12]` BF16 loops.
#[test]
fn warp_balanced_fold_reuses_registers_and_emits_sub16b_vectors_with_exact_parity() {
    use crate::codegen::inst::{PtxInst, PtxStmt, ScalarOp, Space};
    use crate::codegen::ir::PtxType;

    let count_global_mem = |loops: &Loops, target: TargetSm| -> (Vec<usize>, Vec<usize>) {
        let k = emit(loops, target).unwrap_or_else(|why| panic!("{target:?}: {why:?}"));
        let stmts = k.module.kernels[0].body.stmts().expect("parsed PTX statements");
        let mut load_b32_widths = Vec::new();
        let mut store_b32_widths = Vec::new();
        for stmt in stmts {
            if let PtxStmt::Op { inst, .. } = stmt {
                match inst {
                    PtxInst::Load { space: Space::Global, ty: PtxType::B32, dst, .. } => {
                        load_b32_widths.push(dst.len());
                    }
                    PtxInst::Store { space: Space::Global, ty: PtxType::B32, src, .. } => {
                        store_b32_widths.push(src.len());
                    }
                    _ => {}
                }
            }
        }
        (load_b32_widths, store_b32_widths)
    };

    let build_rmsnorm = |rows: u64, cols: u64, io_ty: Ty, save_msq: bool| -> Loops {
        let x_fold_at = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
        let x_then_at = Index::ravel(&[Index::dim(0), Index::dim(2)], &[rows, cols]);
        let w_then_at = Index::dim(2);
        let mut nodes = vec![
            Node::Const(Ty::F32, 0.0f32.to_bits().into()),               // 0: init 0.0
            Node::Held(0),                                                // 1: held sum_sq
            load(0, x_fold_at),                                           // 2: x_fold (io_ty)
        ];
        let x_fold_f32 = if io_ty == Ty::F32 {
            2
        } else {
            nodes.push(Node::Convert(Ty::F32, 2));
            nodes.len() - 1
        };
        let sq = nodes.len();
        nodes.push(Node::Binary(Binary::Multiply, x_fold_f32, x_fold_f32));
        let next = nodes.len();
        nodes.push(Node::Binary(Binary::Add, 1, sq));
        let beside = nodes.len();
        nodes.push(Node::Beside(0));
        let joined = nodes.len();
        nodes.push(Node::Binary(Binary::Add, 1, beside));
        let inv_cols = nodes.len();
        nodes.push(Node::Const(Ty::F32, (1.0f32 / cols as f32).to_bits().into()));
        let mean_sq = nodes.len();
        nodes.push(Node::Binary(Binary::Multiply, 1, inv_cols));
        let eps = nodes.len();
        nodes.push(Node::Const(Ty::F32, 1e-6f32.to_bits().into()));
        let msq_eps = nodes.len();
        nodes.push(Node::Binary(Binary::Add, mean_sq, eps));
        let inv = nodes.len();
        nodes.push(Node::Unary(Unary::Rsqrt, msq_eps));
        let x_then = nodes.len();
        nodes.push(load(0, x_then_at.clone()));
        let x_then_f32 = if io_ty == Ty::F32 {
            x_then
        } else {
            nodes.push(Node::Convert(Ty::F32, x_then));
            nodes.len() - 1
        };
        let w_then = nodes.len();
        nodes.push(load(1, w_then_at));
        let w_then_f32 = if io_ty == Ty::F32 {
            w_then
        } else {
            nodes.push(Node::Convert(Ty::F32, w_then));
            nodes.len() - 1
        };
        let scaled = nodes.len();
        nodes.push(Node::Binary(Binary::Multiply, x_then_f32, inv));
        let weighted = nodes.len();
        nodes.push(Node::Binary(Binary::Multiply, scaled, w_then_f32));
        let y_out = if io_ty == Ty::F32 {
            weighted
        } else {
            nodes.push(Node::Convert(io_ty, weighted));
            nodes.len() - 1
        };
        let mut stores = vec![Store::new(0, x_then_at, y_out)];
        let mut outputs = vec![buffer(io_ty, rows * cols)];
        if save_msq {
            stores.push(Store::new(1, Index::dim(0), mean_sq));
            outputs.push(buffer(Ty::F32, rows));
        }
        let part = Part {
            dims: vec![rows],
            nodes,
            fold: Some(Fold {
                dims: vec![cols],
                inits: vec![0],
                next: vec![next],
                joined: vec![joined],
                then: vec![cols],
                stages: Vec::new(),
            }),
            stores,
        };
        Loops {
            inputs: vec![buffer(io_ty, rows * cols), buffer(io_ty, cols)],
            outputs,
            parts: vec![part],
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };

    let to_bf16 = |xs: &[f32]| -> Vec<u8> {
        xs.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect()
    };
    let from_bf16 = |b: u16| -> f32 { f32::from_bits(u32::from(b) << 16) };

    // 1. BF16 D = 64 (b32 x 32 lanes), D = 128 (v2.b32 x 32 lanes, with & without lane-0 msq
    //    store), D = 256 (v4.b32 x 32 lanes), and F32 D = 64/128 (v2.b32 / v4.b32 x 32 lanes):
    //    verify aligned path reads `x` ONCE (`FoldCache` hit in `then`) and matches exact oracle
    //    across all `SHIFTS` (both aligned vector fast path and misaligned scalar fallback).
    for (cols, io_ty, expected_words, expected_turns, save_msq) in [
        (64u64, Ty::Bf16, 1usize, 1usize, false),
        (128, Ty::Bf16, 2, 1, false),
        (128, Ty::Bf16, 2, 1, true),
        (256, Ty::Bf16, 4, 1, false),
        (512, Ty::Bf16, 4, 2, false),
        (1024, Ty::Bf16, 4, 4, false),
        (64, Ty::F32, 2, 1, false),
        (128, Ty::F32, 4, 1, false),
        (256, Ty::F32, 4, 2, false),
        (512, Ty::F32, 4, 4, false),
    ] {
        let rows = if cols >= 512 { 4u64 } else { 16u64 };
        let rms = build_rmsnorm(rows, cols, io_ty, save_msq);
        for target in TARGETS {
            let (loads, stores) = count_global_mem(&rms, target);
            let want_loads = 2 * expected_turns; // `x` once per turn in fold + `w` once per turn in then
            if io_ty == Ty::Bf16 {
                assert_eq!(
                    loads,
                    vec![expected_words; want_loads],
                    "{target:?} BF16 D={cols} msq={save_msq}: aligned path must load x once + w once across {expected_turns} unrolled turns at {expected_words}x b32, got {loads:?}"
                );
                assert_eq!(
                    stores.iter().filter(|&&w| w == expected_words).count(),
                    expected_turns,
                    "{target:?} BF16 D={cols} msq={save_msq}: aligned path must emit {expected_turns} store(s) of {expected_words}x b32, got {stores:?}"
                );
            } else {
                // F32 scalar fallback also emits width-1 `b32` loads/stores; the vector fast path
                // emits strictly `2 * expected_turns` vector loads (`x` once + `w` once per turn)
                // and `expected_turns` vector stores.
                assert_eq!(
                    loads.iter().filter(|&&w| w == expected_words).count(),
                    want_loads,
                    "{target:?} F32 D={cols}: aligned path must emit {want_loads} vector loads (x once + w once per turn), got {loads:?}"
                );
                assert_eq!(
                    stores.iter().filter(|&&w| w == expected_words).count(),
                    expected_turns,
                    "{target:?} F32 D={cols}: aligned path must emit {expected_turns} vector store(s), got {stores:?}"
                );
            }
        }

        // Prime-period dyadic fixture (`11` for `x`, `13` for `w`, coprime to `32..1024`) whose
        // squared terms (`0.25, 1.0, 2.25, 4.0`) vary across every unrolled turn (so freezing
        // `cache.turn = 0` fails) while still summing identically in FP32 regardless of reduction
        // order, proving exact raw-byte parity across aligned and independently misaligned runs.
        let dyadic = [-2.0f32, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, -1.5, 0.5, -0.5];
        let w_dyadic = [0.5f32, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.375, 1.5, 0.625, 1.125, 0.75, 1.25];
        let x_f: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| dyadic[(i * 7 + (i / 32) * 3 + i / cols as usize) % dyadic.len()])
            .collect();
        let w_f: Vec<f32> = (0..cols as usize)
            .map(|i| w_dyadic[(i * 5 + i / 32) % w_dyadic.len()])
            .collect();
        let (x_bytes, w_bytes) = if io_ty == Ty::Bf16 {
            (to_bf16(&x_f), to_bf16(&w_f))
        } else {
            (
                x_f.iter().flat_map(|v| v.to_le_bytes()).collect(),
                w_f.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
        };
        let quant = |v: f32| if io_ty == Ty::Bf16 { from_bf16(f32_to_bf16(v)) } else { v };
        let mut want = vec![0.0f32; (rows * cols) as usize];
        let mut want_msq = vec![0.0f32; rows as usize];
        for r in 0..rows as usize {
            let mut sum_sq = 0.0f32;
            for c in 0..cols as usize {
                let xv = quant(x_f[r * cols as usize + c]);
                sum_sq += xv * xv;
            }
            let msq = sum_sq / cols as f32;
            want_msq[r] = msq;
            let inv = 1.0f32 / (msq + 1e-6f32).sqrt();
            for c in 0..cols as usize {
                let xv = quant(x_f[r * cols as usize + c]);
                let wv = quant(w_f[c]);
                want[r * cols as usize + c] = quant(xv * inv * wv);
            }
        }
        // Shift by natural element alignment (`2` for BF16, `4` for F32) so 4-, 8-, and 16-byte
        // vector paths are genuinely misaligned and exercise the scalar fallback when any one of
        // `x`, `w`, or `y` is offset independently.
        let mis = io_ty.bytes();
        let mut shift_cases: Vec<Vec<u64>> = vec![
            vec![0, 0, 0],
            vec![mis, 0, 0],
            vec![0, mis, 0],
            vec![0, 0, mis],
            vec![mis, mis, mis],
        ];
        if save_msq {
            for case in &mut shift_cases {
                case.push(0);
            }
            shift_cases.push(vec![mis, mis, mis, 4]);
        }
        let baseline = run_shifted(&rms, &[x_bytes.clone(), w_bytes.clone()], &shift_cases[0]);
        for shifts in &shift_cases[1..] {
            let out = run_shifted(&rms, &[x_bytes.clone(), w_bytes.clone()], shifts);
            assert_eq!(
                out, baseline,
                "{io_ty:?} D={cols} msq={save_msq} shifts={shifts:?}: aligned and misaligned runs must match bit-for-bit"
            );
        }
        let got: Vec<f32> = if io_ty == Ty::Bf16 {
            baseline[0]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| from_bf16(u16::from_le_bytes(c)))
                .collect()
        } else {
            baseline[0].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
        };
        let rel = if io_ty == Ty::Bf16 { 1e-2 } else { 1e-4 };
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = rel * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{io_ty:?} D={cols} msq={save_msq} idx={idx}: got {g}, want {w}"
            );
        }
        if save_msq {
            let got_msq: Vec<f32> =
                baseline[1].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            for (r, (&g, &w)) in got_msq.iter().zip(&want_msq).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "exact dyadic msq row={r}: got {g}, want {w}");
            }
        }
    }

    // 2. Non-coalescable transposed `[16, 17, 4]` and `[16, 17, 12]` BF16 loops vectorize to
    //    8-byte `ld.global.v2.b32` / `st.global.v2.b32` and match bit-for-bit across aligned and
    //    2-byte misaligned input/output offsets (genuinely exercising the scalar fallback).
    for inner in [4u64, 12u64] {
        let count = (16 * 17 * inner) as usize;
        let part = Part {
            dims: vec![16, 17, inner],
            nodes: vec![
                load(0, Index::ravel(&[Index::dim(1), Index::dim(0), Index::dim(2)], &[17, 16, inner])),
                Node::Binary(Binary::Add, 0, 0),
            ],
            fold: None,
            stores: vec![Store::new(
                0,
                Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[16, 17, inner]),
                1,
            )],
        };
        let loops = Loops {
            inputs: vec![buffer(Ty::Bf16, count as u64)],
            outputs: vec![buffer(Ty::Bf16, count as u64)],
            parts: vec![part],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        for target in TARGETS {
            let (loads, stores) = count_global_mem(&loops, target);
            assert_eq!(loads, vec![2], "{target:?}: [16, 17, {inner}] BF16 must emit 8-byte v2.b32 load");
            assert_eq!(stores, vec![2], "{target:?}: [16, 17, {inner}] BF16 must emit 8-byte v2.b32 store");
        }
        let src_f: Vec<f32> = (0..count).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();
        let src_bytes = to_bf16(&src_f);
        let mut want_bytes = Vec::with_capacity(count * 2);
        for d0 in 0..16usize {
            for d1 in 0..17usize {
                for d2 in 0..inner as usize {
                    let v = from_bf16(f32_to_bf16(src_f[(d1 * 16 + d0) * inner as usize + d2]));
                    want_bytes.extend_from_slice(&f32_to_bf16(v + v).to_le_bytes());
                }
            }
        }
        for shifts in [[0u64, 0], [2, 0], [0, 2], [2, 2]] {
            let out = run_shifted(&loops, std::slice::from_ref(&src_bytes), &shifts);
            assert_eq!(out[0], want_bytes, "[16, 17, {inner}] BF16 vector/scalar parity at shifts={shifts:?}");
        }
    }

    // 3. Non-coalesced 2-D `[4, 64]` BF16 fold (`x[r, i, j] * w[i]`) shares only the last axis
    //    (length 64), so `warp_balanced_lanes` balances on 64 (`lanes = 2`, 4B `b32` x 32 lanes)
    //    rather than product 256 (`lanes = 8`, 24 idle lanes); `[16, 260]` BF16 RMSNorm steps
    //    `then_lanes` down from 8 to aligned 4 (`v2.b32`) instead of dropping to scalar.
    let fold2d_part = Part {
        dims: vec![8],
        nodes: vec![
            Node::Const(Ty::F32, 0.0f32.to_bits().into()),
            Node::Held(0),
            load(0, Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[8, 4, 64])),
            Node::Convert(Ty::F32, 2),
            load(1, Index::dim(1)),
            Node::Convert(Ty::F32, 4),
            Node::Binary(Binary::Multiply, 3, 5),
            Node::Binary(Binary::Add, 1, 6),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 8),
        ],
        fold: Some(Fold {
            dims: vec![4, 64],
            inits: vec![0],
            next: vec![7],
            joined: vec![9],
            then: Vec::new(),
            stages: Vec::new(),
        }),
        stores: vec![Store::new(0, Index::dim(0), 1)],
    };
    let fold2d = Loops {
        inputs: vec![buffer(Ty::Bf16, 8 * 4 * 64), buffer(Ty::Bf16, 4)],
        outputs: vec![buffer(Ty::F32, 8)],
        parts: vec![fold2d_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let (loads, _) = count_global_mem(&fold2d, target);
        assert_eq!(loads, vec![1], "{target:?}: non-coalesced [4, 64] BF16 fold must balance on shared dim 64 (1x b32)");
    }
    let dyadic2 = [-1.0f32, -0.5, 0.5, 1.0, 1.5, -1.5];
    let x2_f: Vec<f32> = (0..(8 * 4 * 64)).map(|i| dyadic2[(i * 5) % dyadic2.len()]).collect();
    let w2_f: Vec<f32> = vec![0.5, 1.0, -0.5, 2.0];
    let (x2_b, w2_b) = (to_bf16(&x2_f), to_bf16(&w2_f));
    let mut want2 = vec![0.0f32; 8];
    for r in 0..8usize {
        for i in 0..4usize {
            for j in 0..64usize {
                want2[r] += x2_f[(r * 4 + i) * 64 + j] * w2_f[i];
            }
        }
    }
    let base2 = run_shifted(&fold2d, &[x2_b.clone(), w2_b.clone()], &[0, 0, 0]);
    for shifts in [[2u64, 0, 0], [0, 2, 0], [2, 2, 4]] {
        let out = run_shifted(&fold2d, &[x2_b.clone(), w2_b.clone()], &shifts);
        assert_eq!(out, base2, "[4, 64] BF16 2D fold must match bit-for-bit at shifts={shifts:?}");
    }
    assert_eq!(read(&base2[0]), want2);

    let rms260 = build_rmsnorm(16, 260, Ty::Bf16, false);
    for target in TARGETS {
        let (loads, stores) = count_global_mem(&rms260, target);
        assert!(
            !loads.is_empty() && loads.iter().all(|&w| w == 2),
            "{target:?}: [16, 260] BF16 RMSNorm must step down every global load to 8B v2.b32, got {loads:?}"
        );
        assert!(
            !stores.is_empty() && stores.iter().all(|&w| w == 2),
            "{target:?}: [16, 260] BF16 RMSNorm `then_lanes` must step down every global store to 8B v2.b32, got {stores:?}"
        );
    }
    let x260_f: Vec<f32> = (0..(16 * 260)).map(|i| dyadic2[(i * 7) % dyadic2.len()]).collect();
    let w260_f: Vec<f32> = (0..260).map(|i| 0.5 + (i % 8) as f32 * 0.125).collect();
    let (x260_b, w260_b) = (to_bf16(&x260_f), to_bf16(&w260_f));
    let base260 = run_shifted(&rms260, &[x260_b.clone(), w260_b.clone()], &[0, 0, 0]);
    for shifts in [[2u64, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2]] {
        let out = run_shifted(&rms260, &[x260_b.clone(), w260_b.clone()], &shifts);
        assert_eq!(out, base260, "[16, 260] BF16 RMSNorm must match bit-for-bit at shifts={shifts:?}");
    }

    // 4. Mixed-dtype fold with stride 10 (`F32` aligned at 2 -> 8B `v2.b32` alongside unaligned
    //    `Pred` mask `10 % 4 != 0`): must pick aligned width 2 (not inflate to 8 from unaligned
    //    `Pred`), emit a valid `v2.b32` load with zero illegal `setp` on immediates, and match
    //    bit-for-bit across aligned and 4-byte misaligned shifts.
    let mixed_at = Index::ravel(&[Index::dim(0), Index::dim(1), Index::dim(2)], &[2, 10, 10]);
    let mixed_fold_part = Part {
        dims: vec![2, 10],
        nodes: vec![
            Node::Const(Ty::F32, (-1e9f32).to_bits().into()),
            Node::Held(0),
            load(0, mixed_at.clone()),
            load(1, mixed_at.clone()),
            load(2, mixed_at),
            Node::Select(4, 2, 3),
            Node::Binary(Binary::Maximum, 1, 5),
        ],
        fold: Some(Fold {
            dims: vec![10],
            inits: vec![0],
            next: vec![6],
            joined: Vec::new(),
            then: Vec::new(),
            stages: Vec::new(),
        }),
        stores: vec![Store::new(0, Index::ravel(&[Index::dim(0), Index::dim(1)], &[2, 10]), 1)],
    };
    let mixed_fold = Loops {
        inputs: vec![buffer(Ty::F32, 200), buffer(Ty::F32, 200), buffer(Ty::Pred, 200)],
        outputs: vec![buffer(Ty::F32, 20)],
        parts: vec![mixed_fold_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let (loads, _) = count_global_mem(&mixed_fold, target);
        assert!(
            loads.iter().filter(|&&w| w == 2).count() >= 2 && !loads.contains(&4),
            "{target:?}: stride-10 F32+Pred fold must emit 8B v2.b32 loads (and no v4.b32), got {loads:?}"
        );
    }
    let a10: Vec<f32> = (0..200).map(|i| ((i % 19) as f32) - 9.0).collect();
    let b10: Vec<f32> = (0..200).map(|i| ((i % 13) as f32) - 6.0).collect();
    let mask10: Vec<u8> = (0..200).map(|i| u8::from(i % 3 == 0)).collect();
    let (a10_b, b10_b) = (floats(&a10), floats(&b10));
    let mut want10 = vec![-1e9f32; 20];
    for (r, slot) in want10.iter_mut().enumerate() {
        for c in 0..10 {
            let i = r * 10 + c;
            let v = if mask10[i] != 0 { a10[i] } else { b10[i] };
            *slot = slot.max(v);
        }
    }
    let base10 = run_shifted(&mixed_fold, &[a10_b.clone(), b10_b.clone(), mask10.clone()], &[0, 0, 0, 0]);
    for shifts in [[4u64, 0, 0, 0], [0, 4, 0, 0], [4, 4, 1, 4]] {
        let out = run_shifted(&mixed_fold, &[a10_b.clone(), b10_b.clone(), mask10.clone()], &shifts);
        assert_eq!(out, base10, "stride-10 F32+Pred fold parity at shifts={shifts:?}");
    }
    assert_eq!(read(&base10[0]), want10);

    // 5. Contiguous 64-element `Pred` OR warp fold (no `then`): balances to `lanes = 2`, where
    //    `2 * 1 B < 4 B` cannot vectorize, so `along_it` declines cleanly to scalar across all 32
    //    warp lanes with zero vector loads, zero dead alignment guard, and exact execution parity.
    let pred_fold_part = Part {
        dims: vec![8],
        nodes: vec![
            Node::Const(Ty::Pred, 0),
            Node::Held(0),
            load(0, Index::ravel(&[Index::dim(0), Index::dim(1)], &[8, 64])),
            Node::Binary(Binary::Or, 1, 2),
            Node::Beside(0),
            Node::Binary(Binary::Or, 1, 4),
        ],
        fold: Some(Fold {
            dims: vec![64],
            inits: vec![0],
            next: vec![3],
            joined: vec![5],
            then: Vec::new(),
            stages: Vec::new(),
        }),
        stores: vec![Store::new(0, Index::dim(0), 1)],
    };
    let pred_fold = Loops {
        inputs: vec![buffer(Ty::Pred, 8 * 64)],
        outputs: vec![buffer(Ty::Pred, 8)],
        parts: vec![pred_fold_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let k = emit(&pred_fold, target).unwrap_or_else(|why| panic!("{target:?}: {why:?}"));
        let stmts = k.module.kernels[0].body.stmts().expect("parsed PTX statements");
        let b32_global_loads = stmts
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    PtxStmt::Op {
                        inst: PtxInst::Load { space: Space::Global, ty: PtxType::B32, .. },
                        ..
                    }
                )
            })
            .count();
        let u8_global_loads = stmts
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    PtxStmt::Op {
                        inst: PtxInst::Load { space: Space::Global, ty: PtxType::U8, .. },
                        ..
                    }
                )
            })
            .count();
        assert_eq!(b32_global_loads, 0, "{target:?}: 64-elem Pred warp fold must stay scalar");
        assert_eq!(
            u8_global_loads, 1,
            "{target:?}: 64-elem Pred warp fold must emit 1 scalar load (no dead vector/scalar duplicate)"
        );
    }
    let mut pred_in = vec![0u8; 8 * 64];
    for r in [1usize, 3, 6] {
        pred_in[r * 64 + (r * 17) % 64] = 1;
    }
    let want_pred = vec![0u8, 1, 0, 1, 0, 0, 1, 0];
    for shifts in [[0u64, 0], [1, 0], [0, 1], [1, 1]] {
        let out = run_shifted(&pred_fold, std::slice::from_ref(&pred_in), &shifts);
        assert_eq!(out[0], want_pred, "64-elem Pred OR warp fold at shifts={shifts:?}");
    }

    // 6. Held-dependent indirect load inside a fold (`lut[clamp(Held, 0, 1)] | x[k]`) must NOT
    //    be preloaded ahead of `fold_once` in either unrolled `FoldCache` (`D = 256`, 2 turns) or
    //    `turns_ahead` (`D = 1024`, 8 turns): only `x[0] = 1` sets `Held = 1` on turn 0, and every
    //    subsequent turn must observe `lut[1] = 1` rather than a stale preloaded `lut[0] = 0`.
    for cols in [256u64, 1024u64] {
        let rows = 4u64;
        let x_fold_at = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
        let x_then_at = Index::ravel(&[Index::dim(0), Index::dim(2)], &[rows, cols]);
        let held_part = Part {
            dims: vec![rows],
            nodes: vec![
                Node::Const(Ty::U32, 0),                             // 0: init 0
                Node::Held(0),                                       // 1: Held
                Node::Start { of: 1, most: 1 },                      // 2: clamp(Held, 0, 1)
                load(1, Index::start(2, 1)),                         // 3: lut[clamp(Held, 0, 1)]
                load(0, x_fold_at),                                  // 4: x[row, k]
                Node::Binary(Binary::Or, 3, 4),                      // 5: lut[Held] | x[k]
                Node::Beside(0),                                     // 6: Beside(0)
                Node::Binary(Binary::Or, 1, 6),                      // 7: Held | Beside(0)
                load(0, x_then_at.clone()),                          // 8: x[row, k_then]
                Node::Binary(Binary::Or, 1, 8),                      // 9: Held | x[k_then]
            ],
            fold: Some(Fold {
                dims: vec![cols],
                inits: vec![0],
                next: vec![5],
                joined: vec![7],
                then: vec![cols],
                stages: Vec::new(),
            }),
            stores: vec![Store::new(0, x_then_at, 9)],
        };
        let held_loops = Loops {
            inputs: vec![buffer(Ty::U32, rows * cols), buffer(Ty::U32, 2)],
            outputs: vec![buffer(Ty::U32, rows * cols)],
            parts: vec![held_part],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let mut x_u32 = vec![0u32; (rows * cols) as usize];
        // Set x[row, 0] = 1 on rows 0 and 2; rows 1 and 3 stay all-zero.
        x_u32[0] = 1;
        x_u32[2 * cols as usize] = 1;
        let x_b: Vec<u8> = x_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lut_b: Vec<u8> = [0u32, 1u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut want_u32 = vec![0u32; (rows * cols) as usize];
        want_u32[0..cols as usize].fill(1);
        want_u32[2 * cols as usize..3 * cols as usize].fill(1);
        let want_b: Vec<u8> = want_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        for shifts in [[0u64, 0, 0], [4, 0, 0], [0, 0, 4], [4, 4, 4]] {
            let out = run_shifted(&held_loops, &[x_b.clone(), lut_b.clone()], &shifts);
            assert_eq!(out[0], want_b, "Held-dependent lut fold D={cols} at shifts={shifts:?}");
        }
    }

    // 7. Representation-aware register budget declines `U8` `D = 2048` (`4 * 16 = 64` live `B32`
    //    registers > SM full-occupancy budget) instead of caching all 64 registers across `fold -> then`.
    let u8_cols = 2048u64;
    let u8_rows = 2u64;
    let u8_fold_at = Index::ravel(&[Index::dim(0), Index::dim(1)], &[u8_rows, u8_cols]);
    let u8_then_at = Index::ravel(&[Index::dim(0), Index::dim(2)], &[u8_rows, u8_cols]);
    let u8_part = Part {
        dims: vec![u8_rows],
        nodes: vec![
            Node::Const(Ty::U8, 0),
            Node::Held(0),
            load(0, u8_fold_at),
            Node::Binary(Binary::Or, 1, 2),
            Node::Beside(0),
            Node::Binary(Binary::Or, 1, 4),
            load(0, u8_then_at.clone()),
            Node::Binary(Binary::Xor, 6, 1),
        ],
        fold: Some(Fold {
            dims: vec![u8_cols],
            inits: vec![0],
            next: vec![3],
            joined: vec![5],
            then: vec![u8_cols],
            stages: Vec::new(),
        }),
        stores: vec![Store::new(0, u8_then_at, 7)],
    };
    let u8_loops = Loops {
        inputs: vec![buffer(Ty::U8, u8_rows * u8_cols)],
        outputs: vec![buffer(Ty::U8, u8_rows * u8_cols)],
        parts: vec![u8_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let (loads, stores) = count_global_mem(&u8_loops, target);
        // Declining `FoldCache` uses `turns_ahead` (4) + tail (1) + `then_ahead` (4) + tail (1)
        // rather than caching 64 `B32` regs across `fold -> then` (which would have 4 loads, 0 in `then`).
        assert!(
            loads.iter().filter(|&&w| w == 4).count() >= 6 && stores.iter().filter(|&&w| w == 4).count() >= 2,
            "{target:?}: U8 D=2048 must decline 64-reg FoldCache and stay on streaming loops, got loads={loads:?} stores={stores:?}"
        );
    }
    let u8_in: Vec<u8> = (0..(u8_rows * u8_cols) as usize)
        .map(|i| ((i * 13 + i / 2048 * 7) % 251) as u8)
        .collect();
    let base_u8 = run_shifted(&u8_loops, std::slice::from_ref(&u8_in), &[0, 0]);
    assert_eq!(
        run_shifted(&u8_loops, std::slice::from_ref(&u8_in), &[1, 1]),
        base_u8,
        "U8 D=2048 aligned vs misaligned parity"
    );

    // 8. Unrelated fold input pushing `fold_preissue_regs > reg_budget` (`BF16` `x` = 8 regs +
    //    unrelated `F32` `u` = 16 regs = 24 > 16/21 across 2 turns at `lanes = max(8, 4) = 8`)
    //    disables fold pre-issue (first `mul.f32` appears before turn 1's loads) while still
    //    keeping `FoldCache` for `x` (`8 <= 16`) with exact raw-byte parity.
    let mix_rows = 4u64;
    let mix_cols = 512u64;
    let mix_fold_at = Index::ravel(&[Index::dim(0), Index::dim(1)], &[mix_rows, mix_cols]);
    let mix_then_at = Index::ravel(&[Index::dim(0), Index::dim(2)], &[mix_rows, mix_cols]);
    let mix_part = Part {
        dims: vec![mix_rows],
        nodes: vec![
            Node::Const(Ty::F32, 0),                             // 0: init 0.0
            Node::Held(0),                                       // 1: Held
            load(0, mix_fold_at.clone()),                        // 2: x[row, k] (BF16, cached)
            Node::Convert(Ty::F32, 2),                           // 3: F32(x)
            load(1, mix_fold_at),                                // 4: u[row, k] (F32, fold-only)
            Node::Binary(Binary::Multiply, 3, 4),                // 5: x * u (F32)
            Node::Binary(Binary::Add, 1, 5),                     // 6: Held + x * u
            Node::Beside(0),                                     // 7: Beside
            Node::Binary(Binary::Add, 1, 7),                     // 8: Held + Beside
            load(0, mix_then_at.clone()),                        // 9: x[row, k_then] (FoldCache hit)
            Node::Convert(Ty::F32, 9),                           // 10: F32(x)
            Node::Binary(Binary::Add, 10, 1),                    // 11: F32(x) + sum
        ],
        fold: Some(Fold {
            dims: vec![mix_cols],
            inits: vec![0],
            next: vec![6],
            joined: vec![8],
            then: vec![mix_cols],
            stages: Vec::new(),
        }),
        stores: vec![Store::new(0, mix_then_at, 11)],
    };
    let mix_loops = Loops {
        inputs: vec![buffer(Ty::Bf16, mix_rows * mix_cols), buffer(Ty::F32, mix_rows * mix_cols)],
        outputs: vec![buffer(Ty::F32, mix_rows * mix_cols)],
        parts: vec![mix_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let (loads, stores) = count_global_mem(&mix_loops, target);
        // `lanes = 8`, 2 turns: `x` emits 2 `v4.b32` loads in `fold` (0 in `then` via `FoldCache`),
        // `u` emits 4 `v4.b32` loads (2 per turn), zero `v2.b32` loads, and `y` emits 4 `v4.b32` stores.
        assert_eq!(
            loads.iter().filter(|&&w| w == 4).count(),
            6,
            "{target:?}: BF16+F32 D=512 must keep FoldCache for x (6 v4.b32 loads total), got {loads:?}"
        );
        assert!(
            !loads.contains(&2),
            "{target:?}: BF16+F32 D=512 must vectorize at 16B v4.b32 (no v2.b32), got {loads:?}"
        );
        assert_eq!(
            stores.iter().filter(|&&w| w == 4).count(),
            4,
            "{target:?}: BF16+F32 D=512 must emit 4 v4.b32 stores, got {stores:?}"
        );
        // With `preissue_fold == false`, turn 0's arithmetic (`mul.f32`) begins before turn 1's
        // `v4.b32` loads (<= 3 loads before first `mul.f32`, vs all 6 if pre-issued).
        let k = emit(&mix_loops, target).unwrap_or_else(|why| panic!("{target:?}: {why:?}"));
        let stmts = k.module.kernels[0].body.stmts().expect("parsed PTX statements");
        let mut v4_before_mul = 0usize;
        let mut saw_mul = false;
        for stmt in stmts {
            if let PtxStmt::Op { inst, .. } = stmt {
                match inst {
                    PtxInst::Load { space: Space::Global, ty: PtxType::B32, dst, .. } if dst.len() == 4 => {
                        v4_before_mul += 1;
                    }
                    PtxInst::Scalar { op: ScalarOp::MulF32, .. } => {
                        saw_mul = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
        assert!(
            saw_mul && v4_before_mul <= 3,
            "{target:?}: over-budget fold must disable preissue (first mul.f32 after <=3 v4 loads, got {v4_before_mul})"
        );
    }
    let mix_x_f: Vec<f32> = (0..(mix_rows * mix_cols) as usize)
        .map(|i| [-1.5f32, -0.5, 0.5, 1.0, 1.5, -1.0, 2.0][(i * 3 + i / 32) % 7])
        .collect();
    let mix_u_f: Vec<f32> = (0..(mix_rows * mix_cols) as usize)
        .map(|i| [0.25f32, -0.5, 0.5, 1.0, -0.25][(i * 2 + i / 32) % 5])
        .collect();
    let mix_x_b = to_bf16(&mix_x_f);
    let mix_u_b = floats(&mix_u_f);
    let base_mix = run_shifted(&mix_loops, &[mix_x_b.clone(), mix_u_b.clone()], &[0, 0, 0]);
    for shifts in [[2u64, 0, 0], [0, 4, 0], [0, 0, 4], [2, 4, 4]] {
        assert_eq!(
            run_shifted(&mix_loops, &[mix_x_b.clone(), mix_u_b.clone()], &shifts),
            base_mix,
            "BF16+F32 D=512 FoldCache parity at shifts={shifts:?}"
        );
    }
}

/// F32 `Exp`/`Exp2`/`Logistic`/`Tanh` use a single `ex2.approx.f32` SFU instruction with exact
/// IEEE-754 bit-shifted power-of-two scaling (3x fewer SFU ops than 3x `ex2.approx.f32`), and
/// 16-bit floats (`Bf16`, `F16`) use single-SFU hardware `ex2`/`lg2`/`sqrt.approx` fast paths
/// while staying accurate across normals, subnormals, overflow/underflow, and special values.
#[test]
fn single_sfu_exp_and_half_float_transcendentals_are_accurate() {
    use crate::codegen::inst::ScalarOp;

    let count_op = |ty: Ty, op: Unary, target_op: ScalarOp| -> usize {
        // Single scalar block (`count = 8`) emits exactly 1 evaluation per thread in the kernel.
        let loops = one(vec![buffer(ty, 8)], buffer(ty, 8), each(&[8], vec![load(0, Index::dim(0)), Node::Unary(op, 0)]));
        let k = emit(&loops, TargetSm::Sm103a).expect("emit math kernel");
        count_scalar_ops(&k, |got| got == target_op)
    };

    // 1. F32 Exp, Exp2, Logistic each emit exactly 1 `ex2.approx.f32`, while default F32/BF16/F16
    //    `Tanh` emits 1 hardware `tanh.approx.f32` (0 `ex2.approx.f32`).
    for op in [Unary::Exp, Unary::Exp2, Unary::Logistic] {
        assert_eq!(
            count_op(Ty::F32, op, ScalarOp::Ex2F32),
            1,
            "F32 {op:?} must emit exactly 1 ex2.approx.f32 via bit-shifted 2^n scaling"
        );
    }
    for ty in [Ty::F32, Ty::Bf16, Ty::F16] {
        assert_eq!(count_op(ty, Unary::Tanh, ScalarOp::TanhF32), 1, "{ty:?} Tanh -> 1 tanh.approx.f32");
        assert_eq!(count_op(ty, Unary::Tanh, ScalarOp::Ex2F32), 0, "{ty:?} Tanh -> 0 ex2");
    }

    // Gemma 2 `final_logit_softcap = 30.0` forward (`30 * tanh(x / 30)`) and gradient
    // (`dy * (1 - tanh(x / 30)^2)`) parity via hardware `tanh.approx.f32`.
    let cap = 30.0f32;
    let softcap_x: Vec<f32> = [
        -150.0, -30.0, -15.0, -1.0, -1e-5, -0.0, 0.0, 1e-5, 1.0, 15.0, 30.0, 150.0,
        f32::NEG_INFINITY, f32::INFINITY, f32::NAN,
    ]
    .to_vec();
    let softcap_dy: Vec<f32> = (0..softcap_x.len()).map(|i| ((i % 7) as f32 - 3.0) * 0.25 + 0.1).collect();
    let sc_n = softcap_x.len() as u64;
    let softcap_loops = Loops {
        inputs: vec![buffer(Ty::F32, sc_n), buffer(Ty::F32, sc_n)],
        outputs: vec![buffer(Ty::F32, sc_n), buffer(Ty::F32, sc_n)],
        parts: vec![Part {
            dims: vec![sc_n],
            nodes: vec![
                load(0, Index::dim(0)),
                load(1, Index::dim(0)),
                Node::Const(Ty::F32, u64::from(cap.to_bits())),
                Node::Const(Ty::F32, u64::from(1.0f32.to_bits())),
                Node::Binary(Binary::Divide, 0, 2),
                Node::Unary(Unary::Tanh, 4),
                Node::Binary(Binary::Multiply, 5, 2),
                Node::Binary(Binary::Multiply, 5, 5),
                Node::Binary(Binary::Subtract, 3, 7),
                Node::Binary(Binary::Multiply, 1, 8),
            ],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 6), Store::new(1, Index::dim(0), 9)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let sc_out = run(&softcap_loops, &[floats(&softcap_x), floats(&softcap_dy)], 0);
    for ((&x, &dy), (got_y, got_dx)) in softcap_x
        .iter()
        .zip(&softcap_dy)
        .zip(read(&sc_out[0]).into_iter().zip(read(&sc_out[1])))
    {
        let t = (f64::from(x) / 30.0).tanh();
        let want_y = 30.0 * t;
        let want_dx = f64::from(dy) * (1.0 - t * t);
        assert!(off(got_y, want_y) <= 4, "softcap fwd({x}): got {got_y:e} want {want_y:e}");
        if want_dx.is_nan() {
            assert!(got_dx.is_nan(), "softcap bwd({x}) NaN");
        } else {
            assert!(
                (f64::from(got_dx) - want_dx).abs() <= 1e-6 * want_dx.abs().max(1.0),
                "softcap bwd({x}): got {got_dx:e} want {want_dx:e}"
            );
        }
    }

    // F32 subnormal & overflow boundaries for Exp/Exp2/Logistic under bit-shifted scaling.
    let f32_edges = [
        0.0f32, -0.0, 1.0, -1.0, 88.7228, 89.0, 127.5, -87.3365, -90.0, -100.0, -103.5, -110.0,
        -126.5, -140.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
    ];
    for (op, tol, want_fn) in [
        (Unary::Exp, 3u32, f64::exp as fn(f64) -> f64),
        (Unary::Exp2, 3u32, f64::exp2 as fn(f64) -> f64),
        (Unary::Logistic, 4u32, (|x: f64| 1.0 / (1.0 + (-x).exp())) as fn(f64) -> f64),
    ] {
        let got = mapped(vec![load(0, Index::dim(0)), Node::Unary(op, 0)], &[&f32_edges]);
        for (&x, y) in f32_edges.iter().zip(got) {
            let want = want_fn(f64::from(x));
            let err = off(y, want);
            assert!(err <= tol, "F32 {op:?}({x}): got {y:e}, want {want:e} (ulp={err})");
        }
    }

    // 2. 16-bit floats (Bf16 and F16) emit single hardware SFU ops with zero `div.full.f32`.
    for ty in [Ty::Bf16, Ty::F16] {
        assert_eq!(count_op(ty, Unary::Exp, ScalarOp::Ex2F32), 1, "{ty:?} Exp -> 1 ex2");
        assert_eq!(count_op(ty, Unary::Exp2, ScalarOp::Ex2F32), 1, "{ty:?} Exp2 -> 1 ex2");
        assert_eq!(count_op(ty, Unary::Logistic, ScalarOp::Ex2F32), 1, "{ty:?} Logistic -> 1 ex2");
        assert_eq!(count_op(ty, Unary::Log, ScalarOp::Lg2F32), 1, "{ty:?} Log -> 1 lg2");
        assert_eq!(count_op(ty, Unary::Log, ScalarOp::DivFullF32), 0, "{ty:?} Log -> 0 div.full");
        assert_eq!(count_op(ty, Unary::Log2, ScalarOp::Lg2F32), 1, "{ty:?} Log2 -> 1 lg2");
        assert_eq!(count_op(ty, Unary::Log2, ScalarOp::DivFullF32), 0, "{ty:?} Log2 -> 0 div.full");
        assert_eq!(count_op(ty, Unary::Sqrt, ScalarOp::SqrtApproxF32), 1, "{ty:?} Sqrt -> 1 sqrt.approx");

        // Sample normals, subnormals, near-1, overflow/underflow, and IEEE specials.
        let nan_bits = if ty == Ty::F16 { 0x7e00u16 } else { 0x7fc0u16 };
        let mut raw_bits: Vec<u16> = Vec::new();
        let vals = [
            0.0f64, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 1.0 + 2f64.powi(-7), 1.0 - 2f64.powi(-8),
            1.0 + 2f64.powi(-10), 1.0 - 2f64.powi(-11), 10.0, -10.0, 15.0, -15.0, 88.5, -88.0, -90.0,
            2f64.powi(-20), 2f64.powi(-14), 2f64.powi(-130), 65504.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        for v in vals {
            raw_bits.push(if v.is_nan() { nan_bits } else { half(ty, v) });
        }
        let decode = |b: u16| -> f64 {
            if ty == Ty::F16 {
                f64::from(f16_to_f32(b))
            } else {
                f64::from(f32::from_bits(u32::from(b) << 16))
            }
        };
        assert!(decode(nan_bits).is_nan(), "{ty:?} NaN bit pattern must decode as NaN");
        let in_bytes: Vec<u8> = raw_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let count = raw_bits.len() as u64;
        for (op, want_fn) in [
            (Unary::Exp, f64::exp as fn(f64) -> f64),
            (Unary::Exp2, f64::exp2 as fn(f64) -> f64),
            (Unary::Logistic, (|x: f64| 1.0 / (1.0 + (-x).exp())) as fn(f64) -> f64),
            (Unary::Log, f64::ln as fn(f64) -> f64),
            (Unary::Log2, f64::log2 as fn(f64) -> f64),
            (Unary::Sqrt, f64::sqrt as fn(f64) -> f64),
        ] {
            let loops = one(
                vec![buffer(ty, count)],
                buffer(ty, count),
                each(&[count], vec![load(0, Index::dim(0)), Node::Unary(op, 0)]),
            );
            let out_bits = halves(&run(&loops, std::slice::from_ref(&in_bytes), 0)[0]);
            for (&xb, yb) in raw_bits.iter().zip(out_bits) {
                let x = decode(xb);
                let y = decode(yb);
                let want = want_fn(x);
                if want.is_nan() {
                    assert!(y.is_nan(), "{ty:?} {op:?}({x}): expected NaN, got {y}");
                } else {
                    let want_bits = half(ty, want);
                    let ord = |b: u16| if b & 0x8000 != 0 { -(i32::from(b & 0x7fff)) } else { i32::from(b) };
                    let ulp = ord(yb).abs_diff(ord(want_bits));
                    assert!(
                        ulp <= 1,
                        "{ty:?} {op:?}({x}): got {y:e} ({yb:#06x}), want {want:e} ({want_bits:#06x}), ulp={ulp}"
                    );
                }
            }
        }
    }
}

#[test]
fn tiled_smem_transpose_covers_aligned_odd_batched_fused_and_negative_controls() {
    let sm103a = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm103a facts");
    let parallel = Parallelism::of(&sm103a).expect("parallelism");

    // 1. Pure 2D aligned `[64, 96]` and odd `[37, 53]` transposes across BF16 (preserving raw
    //    signaling NaN + `-0.0` bits), F32, F64 (2-plane conflict-free 8,448 B SMEM), S8, and Pred.
    for &(r, c) in &[(64u64, 96u64), (37, 53)] {
        for ty in [Ty::Bf16, Ty::F32, Ty::F64, Ty::S8, Ty::Pred] {
            let n = r * c;
            let b = ty.bytes() as usize;
            let at = Index::dim(1).times(r as i64).plus(&Index::dim(0));
            let loops = one(vec![buffer(ty, n)], buffer(ty, n), each(&[r, c], vec![load(0, at)]));
            let k = emit_planned(&loops, sm103a, parallel).expect("emit tiled transpose");
            let want_smem = if b == 8 { 8448u32 } else { 4224u32 };
            assert_eq!(k.formal_abi.smem_bytes, want_smem, "{ty:?} [{r},{c}] SMEM");
            assert_eq!(
                loops.steps(parallel).expect("steps"),
                r.div_ceil(32) * c.div_ceil(32) * BLOCK,
                "{ty:?} [{r},{c}] steps must match tiled grid"
            );

            let mut src = vec![0u8; n as usize * b];
            let mut want = vec![0u8; n as usize * b];
            for ci in 0..c as usize {
                for ri in 0..r as usize {
                    let s_off = (ci * r as usize + ri) * b;
                    let d_off = (ri * c as usize + ci) * b;
                    let idx = ci * r as usize + ri;
                    match ty {
                        Ty::Bf16 => {
                            let bits: u16 = match idx % 7 {
                                0 => 0x7f81, // signaling NaN must survive bit-exact
                                1 => 0x8000, // -0.0
                                _ => f32_to_bf16(((idx * 17) % 101) as f32 - 50.0),
                            };
                            src[s_off..s_off + 2].copy_from_slice(&bits.to_le_bytes());
                            want[d_off..d_off + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                        Ty::F32 => {
                            let v = ((idx * 13) % 97) as f32 * 0.25 - 12.0;
                            src[s_off..s_off + 4].copy_from_slice(&v.to_le_bytes());
                            want[d_off..d_off + 4].copy_from_slice(&v.to_le_bytes());
                        }
                        Ty::F64 => {
                            let v = ((idx * 29) % 131) as f64 * 0.125 - 8.0;
                            src[s_off..s_off + 8].copy_from_slice(&v.to_le_bytes());
                            want[d_off..d_off + 8].copy_from_slice(&v.to_le_bytes());
                        }
                        Ty::S8 => {
                            let v = ((idx * 7) as i8).wrapping_sub(64) as u8;
                            src[s_off] = v;
                            want[d_off] = v;
                        }
                        Ty::Pred => {
                            let v = ((ci * 3 + ri) & 1) as u8;
                            src[s_off] = v;
                            want[d_off] = v;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let got = run(&loops, &[src], 0);
            assert_eq!(got[0], want, "{ty:?} [{r},{c}] tiled transpose bit-exact parity");
        }
    }

    // 2. Batched `[3, 40, 50]`, non-adjacent `[48, 3, 40]` (`r_dim=0, c_dim=2`), and NCHW->NHWC
    //    `[2, 8, 8, 32]` (where `Part::simplify` collapses `[8, 8] -> 64` to match tiled transpose).
    {
        let (b, r, c) = (3u64, 40u64, 50u64);
        let at = Index::dim(0)
            .times((r * c) as i64)
            .plus(&Index::dim(2).times(r as i64))
            .plus(&Index::dim(1));
        let loops = one(vec![buffer(Ty::F32, b * r * c)], buffer(Ty::F32, b * r * c), each(&[b, r, c], vec![load(0, at)]));
        let k = emit_planned(&loops, sm103a, parallel).expect("batched tiled transpose");
        assert_eq!(k.formal_abi.smem_bytes, 4224);
        let input: Vec<f32> = (0..(b * r * c) as usize).map(|i| (i % 89) as f32 - 44.0).collect();
        let mut want = vec![0.0f32; (b * r * c) as usize];
        for bi in 0..b as usize {
            for ri in 0..r as usize {
                for ci in 0..c as usize {
                    want[(bi * r as usize + ri) * c as usize + ci] =
                        input[(bi * c as usize + ci) * r as usize + ri];
                }
            }
        }
        assert_eq!(read(&run(&loops, &[floats(&input)], 0)[0]), want, "batched [3,40,50]");
    }
    {
        // Non-adjacent `[48, 3, 40]`: input `[40, 3, 48]`, output `[48, 3, 40]`.
        let (r, mid, c) = (48u64, 3u64, 40u64);
        let at = Index::dim(2)
            .times((mid * r) as i64)
            .plus(&Index::dim(1).times(r as i64))
            .plus(&Index::dim(0));
        let loops = one(
            vec![buffer(Ty::F32, r * mid * c)],
            buffer(Ty::F32, r * mid * c),
            each(&[r, mid, c], vec![load(0, at)]),
        );
        let k = emit_planned(&loops, sm103a, parallel).expect("non-adjacent tiled transpose");
        assert_eq!(k.formal_abi.smem_bytes, 4224);
        let input: Vec<f32> = (0..(r * mid * c) as usize).map(|i| (i % 71) as f32 * 0.5).collect();
        let mut want = vec![0.0f32; (r * mid * c) as usize];
        for ri in 0..r as usize {
            for mi in 0..mid as usize {
                for ci in 0..c as usize {
                    want[(ri * mid as usize + mi) * c as usize + ci] =
                        input[(ci * mid as usize + mi) * r as usize + ri];
                }
            }
        }
        assert_eq!(read(&run(&loops, &[floats(&input)], 0)[0]), want, "non-adjacent [48,3,40]");
    }
    {
        // NCHW `[2, 32, 8, 8]` -> NHWC `[2, 8, 8, 32]` (`Part::simplify` collapses `[8, 8] -> 64`).
        let (n, h, w, ch) = (2u64, 8u64, 8u64, 32u64);
        let total = n * h * w * ch;
        let at = Index::dim(0)
            .times((ch * h * w) as i64)
            .plus(&Index::dim(3).times((h * w) as i64))
            .plus(&Index::dim(1).times(w as i64))
            .plus(&Index::dim(2));
        let loops = one(vec![buffer(Ty::Bf16, total)], buffer(Ty::Bf16, total), each(&[n, h, w, ch], vec![load(0, at)]));
        let k = emit_planned(&loops, sm103a, parallel).expect("nchw->nhwc tiled transpose");
        assert_eq!(k.formal_abi.smem_bytes, 4224);
        let src: Vec<u16> = (0..total as usize).map(|i| f32_to_bf16((i % 53) as f32 - 26.0)).collect();
        let mut want = vec![0u16; total as usize];
        for ni in 0..n as usize {
            for hi in 0..h as usize {
                for wi in 0..w as usize {
                    for ci in 0..ch as usize {
                        want[((ni * h as usize + hi) * w as usize + wi) * ch as usize + ci] =
                            src[((ni * ch as usize + ci) * h as usize + hi) * w as usize + wi];
                    }
                }
            }
        }
        let src_bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want_bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(run(&loops, &[src_bytes], 0)[0], want_bytes, "NCHW->NHWC tiled transpose");
    }

    // 3. Fused transpose + pointwise:
    //    (a) BF16->F32 cast + `bias[c]` + `residual[r, c]` + deduplicated second load of `x^T` (`4224 B`),
    //    (b) Symmetrization `X + X^T` (`[35, 35]` F32) + reversed transpose + `in_place` `y += x^T`.
    {
        let (r, c) = (35u64, 41u64);
        let n = r * c;
        let xt_at = Index::dim(1).times(r as i64).plus(&Index::dim(0));
        let lin_at = Index::dim(0).times(c as i64).plus(&Index::dim(1));
        let part = each(
            &[r, c],
            vec![
                load(0, xt_at.clone()),      // 0: x[c, r] (Bf16)
                load(0, xt_at),              // 1: duplicate load of x[c, r] (deduped to 1 tile!)
                Node::Convert(Ty::F32, 0),   // 2
                Node::Convert(Ty::F32, 1),   // 3
                Node::Binary(Binary::Multiply, 2, 3), // 4: x^2
                load(1, Index::dim(1)),      // 5: bias[c] (F32)
                load(2, lin_at),             // 6: residual[r, c] (F32)
                Node::Binary(Binary::Add, 4, 5), // 7
                Node::Binary(Binary::Add, 7, 6), // 8
            ],
        );
        let loops = one(
            vec![buffer(Ty::Bf16, n), buffer(Ty::F32, c), buffer(Ty::F32, n)],
            buffer(Ty::F32, n),
            part,
        );
        let k = emit_planned(&loops, sm103a, parallel).expect("fused cast+bias+residual transpose");
        assert_eq!(k.formal_abi.smem_bytes, 4224, "duplicate transposed load must share one SMEM tile");
        let x_bf16: Vec<u16> = (0..n as usize).map(|i| f32_to_bf16(((i % 19) as f32) * 0.25 - 2.0)).collect();
        let bias: Vec<f32> = (0..c as usize).map(|i| (i as f32) * 0.5).collect();
        let res: Vec<f32> = (0..n as usize).map(|i| ((i % 13) as f32) - 6.0).collect();
        let mut want = vec![0.0f32; n as usize];
        for ri in 0..r as usize {
            for ci in 0..c as usize {
                let xv = f32::from_bits(u32::from(x_bf16[ci * r as usize + ri]) << 16);
                want[ri * c as usize + ci] = xv * xv + bias[ci] + res[ri * c as usize + ci];
            }
        }
        let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = read(&run(&loops, &[x_bytes, floats(&bias), floats(&res)], 0)[0]);
        assert_eq!(got, want, "fused BF16->F32 transpose + bias + residual");
    }
    {
        // Symmetrization `y[r, c] = y[r, c] + x[c, R - 1 - r]` (`in_place` + reversed transpose).
        let (r, c) = (35u64, 35u64);
        let n = r * c;
        let rev_t = Index::dim(1)
            .times(r as i64)
            .plus(&Index::constant((r - 1) as i64))
            .plus(&Index::dim(0).times(-1));
        let lin = Index::dim(0).times(c as i64).plus(&Index::dim(1));
        let part = each(
            &[r, c],
            vec![load(0, rev_t), load(1, lin), Node::Binary(Binary::Add, 0, 1)],
        );
        let loops = Loops {
            inputs: vec![buffer(Ty::F32, n), buffer(Ty::F32, n)],
            outputs: vec![buffer(Ty::F32, n)],
            parts: vec![part],
            in_place: vec![(0, 1)],
            scalars: Vec::new(),
        };
        let k = emit_planned(&loops, sm103a, parallel).expect("in-place reversed transpose add");
        assert_eq!(k.formal_abi.smem_bytes, 4224);
        let x: Vec<f32> = (0..n as usize).map(|i| (i % 31) as f32 - 15.0).collect();
        let y: Vec<f32> = (0..n as usize).map(|i| (i % 23) as f32 * 0.5).collect();
        let mut want = vec![0.0f32; n as usize];
        for ri in 0..r as usize {
            for ci in 0..c as usize {
                want[ri * c as usize + ci] = x[ci * r as usize + (r as usize - 1 - ri)] + y[ri * c as usize + ci];
            }
        }
        let got = read(&run(&loops, &[floats(&x), floats(&y)], 0)[0]);
        assert_eq!(got, want, "in-place reversed transpose add");
    }
    {
        // Two-output `in_place` alias: `outputs = [x.T, old_y + x.T]` where output 0 overwrites
        // input `y` (`in_place = [(0, 1)]`). `stores_once` must preload `old_y` before store 0.
        let (r, c) = (64u64, 64u64);
        let n = r * c;
        let xt_at = Index::dim(1).times(r as i64).plus(&Index::dim(0));
        let lin_at = Index::dim(0).times(c as i64).plus(&Index::dim(1));
        let part = Part {
            dims: vec![r, c],
            nodes: vec![
                load(0, xt_at),
                load(1, lin_at.clone()),
                Node::Binary(Binary::Add, 1, 0),
            ],
            fold: None,
            stores: vec![
                Store::new(0, lin_at.clone(), 0),
                Store::new(1, lin_at, 2),
            ],
        };
        let loops = Loops {
            inputs: vec![buffer(Ty::F32, n), buffer(Ty::F32, n)],
            outputs: vec![buffer(Ty::F32, n), buffer(Ty::F32, n)],
            parts: vec![part],
            in_place: vec![(0, 1)],
            scalars: Vec::new(),
        };
        let k = emit_planned(&loops, sm103a, parallel).expect("two-output aliased tiled transpose");
        assert_eq!(k.formal_abi.smem_bytes, 4224);
        let x: Vec<f32> = (0..n as usize).map(|i| (i % 37) as f32 - 18.0).collect();
        let y: Vec<f32> = (0..n as usize).map(|i| (i % 29) as f32 * 0.5 + 100.0).collect();
        let mut want0 = vec![0.0f32; n as usize];
        let mut want1 = vec![0.0f32; n as usize];
        for ri in 0..r as usize {
            for ci in 0..c as usize {
                let xt = x[ci * r as usize + ri];
                want0[ri * c as usize + ci] = xt;
                want1[ri * c as usize + ci] = y[ri * c as usize + ci] + xt;
            }
        }
        let got = run(&loops, &[floats(&x), floats(&y)], 0);
        assert_eq!(read(&got[0]), want0, "aliased output 0 must hold x.T");
        assert_eq!(read(&got[1]), want1, "output 1 must read pre-overwrite old_y + x.T");
    }

    // 4. Multi-part `Loops::beside`: unaligned 100-elem elementwise part beside a tiled `[35, 40]`
    //    transpose aligns the tiled part to `BLOCK` (256) so all 256 CTA lanes hit `bar.sync 0`.
    {
        let ew = one(
            vec![buffer(Ty::F32, 100)],
            buffer(Ty::F32, 100),
            each(&[100], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)]),
        );
        let (r, c) = (35u64, 40u64);
        let tr = one(
            vec![buffer(Ty::F32, r * c)],
            buffer(Ty::F32, r * c),
            each(&[r, c], vec![load(0, Index::dim(1).times(r as i64).plus(&Index::dim(0)))]),
        );
        let joined = ew.beside(tr, &[1]);
        let k = emit_planned(&joined, sm103a, parallel).expect("beside ew + tiled transpose");
        assert_eq!(k.formal_abi.smem_bytes, 4224);
        assert_eq!(
            joined.steps(parallel).expect("beside steps"),
            BLOCK + r.div_ceil(32) * c.div_ceil(32) * BLOCK
        );
        let a: Vec<f32> = (0..100).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = (0..(r * c) as usize).map(|i| (i % 47) as f32 - 20.0).collect();
        let want_a: Vec<f32> = a.iter().map(|v| v + v).collect();
        let mut want_b = vec![0.0f32; (r * c) as usize];
        for ri in 0..r as usize {
            for ci in 0..c as usize {
                want_b[ri * c as usize + ci] = b[ci * r as usize + ri];
            }
        }
        let got = run(&joined, &[floats(&a), floats(&b)], 0);
        assert_eq!(read(&got[0]), want_a, "beside part 0 elementwise");
        assert_eq!(read(&got[1]), want_b, "beside part 1 tiled transpose");
    }

    // 5. Negative controls: tiny broadcast table + huge vectorized tensor, column broadcast
    //    (`sc == 0`), single-tile `16 × 16`, and insufficient SMEM budget all stay untiled.
    {
        // 5a. Tiny `[16, 16]` transposed broadcast added to `[64, 16, 16]` BF16 stays untiled & vectorized.
        let (b, r, c) = (64u64, 16u64, 16u64);
        let tiny_at = Index::dim(2).times(r as i64).plus(&Index::dim(1));
        let big_at = Index::dim(0)
            .times((r * c) as i64)
            .plus(&Index::dim(1).times(c as i64))
            .plus(&Index::dim(2));
        let loops = one(
            vec![buffer(Ty::Bf16, r * c), buffer(Ty::Bf16, b * r * c)],
            buffer(Ty::Bf16, b * r * c),
            each(&[b, r, c], vec![load(0, tiny_at), load(1, big_at), Node::Binary(Binary::Add, 0, 1)]),
        );
        let k = emit_planned(&loops, sm103a, parallel).expect("tiny broadcast negative control");
        assert_eq!(k.formal_abi.smem_bytes, 0, "tiny broadcast table must not degrade main 16B path");
    }
    {
        // 5b. Column broadcast `x[r]` along `c` (`[64, 64]`, `sc == 0`) stays untiled.
        let loops = one(
            vec![buffer(Ty::F32, 64)],
            buffer(Ty::F32, 64 * 64),
            each(&[64, 64], vec![load(0, Index::dim(0))]),
        );
        let k = emit_planned(&loops, sm103a, parallel).expect("column broadcast");
        assert_eq!(k.formal_abi.smem_bytes, 0);
    }
    {
        // 5c. Single-tile `[16, 16]` transpose stays untiled (`total_tiles == 1`).
        let loops = one(
            vec![buffer(Ty::F32, 256)],
            buffer(Ty::F32, 256),
            each(&[16, 16], vec![load(0, Index::dim(1).times(16).plus(&Index::dim(0)))]),
        );
        let k = emit_planned(&loops, sm103a, parallel).expect("single-tile transpose");
        assert_eq!(k.formal_abi.smem_bytes, 0);
    }
    {
        // 5d. Tight SMEM budget (`2048 B < 4224 B`) falls back cleanly without failing.
        let tight = small(TargetSm::Sm103a, 2048);
        let tight_par = Parallelism::of(&tight).expect("tight parallelism");
        let (r, c) = (35u64, 40u64);
        let loops = one(
            vec![buffer(Ty::F32, r * c)],
            buffer(Ty::F32, r * c),
            each(&[r, c], vec![load(0, Index::dim(1).times(r as i64).plus(&Index::dim(0)))]),
        );
        let k = emit_planned(&loops, tight, tight_par).expect("tight smem fallback");
        assert_eq!(k.formal_abi.smem_bytes, 0);
    }
}

#[test]
fn vectorized_half_stores_pack_with_x2_narrow_and_eliminate_triple_round() {
    use crate::codegen::inst::{PtxInst, PtxStmt, ScalarOp};

    let count_op = |kernel: &GeneratedKernel, want: ScalarOp| -> usize {
        kernel
            .module
            .kernels[0]
            .body
            .stmts()
            .expect("parse PTX")
            .iter()
            .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op, .. }, .. } if *op == want))
            .count()
    };

    // 1. Vectorized `Convert(F32 -> Bf16|F16)` across 512 elements emits 4 packed `cvt.rn.*x2.f32`
    //    instructions per 8-element vector store with 0 redundant widen round-trips and exact parity
    //    across signed zeros, subnormals, overflow, inf, and NaN.
    let n = 512u64;
    let src_f32: Vec<f32> = (0..n as usize)
        .map(|i| match i {
            0 => 0.0,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => f32::NAN,
            5 => 1.0 + 2f32.powi(-8), // BF16 tie-to-even boundary
            6 => 1.0 + 2f32.powi(-11), // F16 tie-to-even boundary
            7 => 70000.0, // F16 overflow -> inf, BF16 finite
            8 => 2f32.powi(-24), // F16 smallest subnormal
            _ => ((i * 37) % 199) as f32 * 0.125 - 12.0,
        })
        .collect();
    let src_bytes = floats(&src_f32);
    for (ty, pair_op, scalar_op, widen_op, oracle) in [
        (
            Ty::Bf16,
            ScalarOp::CvtBf16x2F32,
            ScalarOp::CvtBf16F32,
            ScalarOp::CvtF32Bf16,
            f32_to_bf16 as fn(f32) -> u16,
        ),
        (
            Ty::F16,
            ScalarOp::CvtF16x2F32,
            ScalarOp::CvtF16F32,
            ScalarOp::CvtF32F16,
            f32_to_f16 as fn(f32) -> u16,
        ),
    ] {
        let loops = one(
            vec![buffer(Ty::F32, n)],
            buffer(ty, n),
            each(&[n], vec![load(0, Index::dim(0)), Node::Convert(ty, 0)]),
        );
        let k = emit(&loops, TargetSm::Sm103a).expect("emit vectorized half cast");
        assert_eq!(count_op(&k, pair_op), 4, "{ty:?} 8-wide cast must use 4 packed x2 narrows");
        assert_eq!(count_op(&k, scalar_op), 1, "{ty:?} only unaligned scalar loop uses 1 scalar narrow");
        assert_eq!(count_op(&k, widen_op), 0, "{ty:?} cast must have 0 redundant widen round-trips");

        for shift in [0u64, 2, 4, 8] {
            let out = halves(&run_shifted(&loops, std::slice::from_ref(&src_bytes), &[0, shift])[0]);
            for (&x, y) in src_f32.iter().zip(out) {
                let want = oracle(x);
                if x.is_nan() {
                    assert!(
                        if ty == Ty::Bf16 { (y & 0x7fff) > 0x7f80 } else { (y & 0x7fff) > 0x7c00 },
                        "{ty:?} shift={shift} NaN expected, got {y:#06x}"
                    );
                } else {
                    assert_eq!(y, want, "{ty:?} shift={shift} x={x} ({:#010x})", x.to_bits());
                }
            }
        }

        // 2. Axis-invariant scalar broadcast cast collapses to 1 packed `cvt.rn.*x2.f32`.
        let bcast = one(
            vec![buffer(Ty::F32, 1)],
            buffer(ty, n),
            each(&[n], vec![load(0, Index::default()), Node::Convert(ty, 0)]),
        );
        let kb = emit(&bcast, TargetSm::Sm103a).expect("emit broadcast half cast");
        assert_eq!(count_op(&kb, pair_op), 1, "{ty:?} broadcast fill collapses to 1 x2 narrow");
        let b_out = halves(&run(&bcast, &[floats(&[-3.25])], 0)[0]);
        assert!(b_out.iter().all(|&v| v == oracle(-3.25)));

        // 3. Exclusive vectorized in-place `y += x` on BF16/F16 packs with `cvt.rn.*x2.f32`.
        let mut part = each(&[n], vec![load(0, Index::dim(0))]);
        part.stores[0].by = Some(Binary::Add);
        part.stores[0].unique = true;
        let rmw = Loops {
            inputs: vec![buffer(ty, n), buffer(ty, n)],
            outputs: vec![buffer(ty, n)],
            parts: vec![part],
            in_place: vec![(0, 1)],
            scalars: Vec::new(),
        };
        let kr = emit(&rmw, TargetSm::Sm103a).expect("emit exclusive half add");
        assert_eq!(count_op(&kr, pair_op), 4, "{ty:?} exclusive 8-wide += must pack with 4 x2 narrows");
        let a_h: Vec<u16> = (0..n as usize).map(|i| oracle((i % 17) as f32 * 0.5 - 4.0)).collect();
        let b_h: Vec<u16> = (0..n as usize).map(|i| oracle((i % 13) as f32 * 0.25 + 1.0)).collect();
        let decode = |bits: u16| {
            if ty == Ty::Bf16 { f32::from_bits(u32::from(bits) << 16) } else { f16_to_f32(bits) }
        };
        let want_rmw: Vec<u16> = a_h.iter().zip(&b_h).map(|(&a, &b)| oracle(decode(b) + decode(a))).collect();
        let a_b: Vec<u8> = a_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_b: Vec<u8> = b_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got_rmw = halves(&run(&rmw, &[a_b, b_b], 0)[0]);
        assert_eq!(got_rmw, want_rmw, "{ty:?} exclusive in-place += parity");

        // 4. Raw copy (`Load -> Store`) must still bypass `cvt.rn.*x2.f32` to preserve signaling NaNs.
        let copy = one(vec![buffer(ty, n)], buffer(ty, n), each(&[n], vec![load(0, Index::dim(0))]));
        let kc = emit(&copy, TargetSm::Sm103a).expect("emit raw half copy");
        assert_eq!(count_op(&kc, pair_op), 0, "{ty:?} raw copy must not round through x2 narrow");
        let snan = if ty == Ty::Bf16 { 0x7f81u16 } else { 0x7c01u16 };
        let raw_in: Vec<u8> = (0..n as usize).flat_map(|i| if i % 5 == 0 { snan } else { oracle(i as f32) }.to_le_bytes()).collect();
        assert_eq!(run(&copy, std::slice::from_ref(&raw_in), 0)[0], raw_in, "{ty:?} raw copy preserves sNaN");
    }
}

#[test]
fn stores_once_preissues_unconditional_loads_within_budget_and_tracks_node_uses() {
    use crate::codegen::inst::{PtxInst, PtxStmt, ScalarOp, Space};

    let sm103a = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm103a facts");
    let n = 512u64;

    // 1. Multi-store `[out0 = logistic(a), out1 = b * a]` (`F32` 4-wide): both `ld.global.v4`
    //    instructions must issue before the first `ex2.approx.f32` and before the first `st.global.v4`.
    let two_out = Loops {
        inputs: vec![buffer(Ty::F32, n), buffer(Ty::F32, n)],
        outputs: vec![buffer(Ty::F32, n), buffer(Ty::F32, n)],
        parts: vec![Part {
            dims: vec![n],
            nodes: vec![
                load(0, Index::dim(0)),
                Node::Unary(Unary::Logistic, 0),
                load(1, Index::dim(0)),
                Node::Binary(Binary::Multiply, 2, 0),
            ],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 1), Store::new(1, Index::dim(0), 3)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let k = emit_with_facts(&two_out, sm103a).expect("emit two-store preissue");
    let stmts = k.module.kernels[0].body.stmts().expect("parse PTX");
    let v4_loads: Vec<usize> = stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            matches!(s, PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, dst, .. }, .. } if dst.len() == 4)
                .then_some(i)
        })
        .collect();
    let first_ex2 = stmts
        .iter()
        .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::Ex2F32, .. }, .. }))
        .expect("ex2");
    let first_v4_store = stmts
        .iter()
        .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 4))
        .expect("v4 store");
    assert_eq!(v4_loads.len(), 2);
    assert!(
        v4_loads[1] < first_ex2 && v4_loads[1] < first_v4_store,
        "both v4 loads ({v4_loads:?}) must pre-issue before ex2 ({first_ex2}) and first v4 store ({first_v4_store})"
    );
    let a: Vec<f32> = (0..n as usize).map(|i| ((i % 29) as f32) * 0.25 - 3.5).collect();
    let b: Vec<f32> = (0..n as usize).map(|i| ((i % 19) as f32) * 0.5 - 4.0).collect();
    let got = run(&two_out, &[floats(&a), floats(&b)], 0);
    let got1 = read(&got[1]);
    let want1: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| y * x).collect();
    assert_eq!(got1, want1, "pre-issued multi-store output 1 parity");

    // 2. Tight register budget (`fold_reg_budget = 4` regs -> only 1 `v4` F32 load fits):
    //    second `v4` load stays after the first `v4` store, preserving occupancy and exact output.
    let tight = NvidiaTargetFacts { block_registers: sm103a.resident_threads * 8, ..sm103a };
    let kt = emit_with_facts(&two_out, tight).expect("emit tight-budget two-store");
    let t_stmts = kt.module.kernels[0].body.stmts().expect("parse tight PTX");
    let t_v4_loads: Vec<usize> = t_stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            matches!(s, PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, dst, .. }, .. } if dst.len() == 4)
                .then_some(i)
        })
        .collect();
    let t_first_v4_store = t_stmts
        .iter()
        .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() == 4))
        .expect("tight v4 store");
    assert_eq!(t_v4_loads.len(), 2);
    assert!(
        t_v4_loads[1] > t_first_v4_store,
        "tight budget must not pre-issue second v4 load ({t_v4_loads:?}) past first store ({t_first_v4_store})"
    );

    // 3. Multi-use BF16 `Binary::Add` (`out0 = a + b`, `out1 = (a + b) * c`): O(1) `node_uses`
    //    detects `uses == 2` so `add.f32` is computed once per lane (8 vec + 1 scalar = 9), not
    //    recomputed separately for both stores, while still packing both stores with `cvt.rn.bf16x2.f32`.
    let shared_bf16 = Loops {
        inputs: vec![buffer(Ty::Bf16, n), buffer(Ty::Bf16, n), buffer(Ty::Bf16, n)],
        outputs: vec![buffer(Ty::Bf16, n), buffer(Ty::Bf16, n)],
        parts: vec![Part {
            dims: vec![n],
            nodes: vec![
                load(0, Index::dim(0)),
                load(1, Index::dim(0)),
                Node::Binary(Binary::Add, 0, 1),
                load(2, Index::dim(0)),
                Node::Binary(Binary::Multiply, 2, 3),
            ],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 2), Store::new(1, Index::dim(0), 4)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let ks = emit_with_facts(&shared_bf16, sm103a).expect("emit multi-use bf16");
    let s_stmts = ks.module.kernels[0].body.stmts().expect("parse multi-use PTX");
    let add_f32s = s_stmts
        .iter()
        .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::AddF32, .. }, .. }))
        .count();
    let bf16x2s = s_stmts
        .iter()
        .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::CvtBf16x2F32, .. }, .. }))
        .count();
    assert_eq!(add_f32s, 9, "shared BF16 Add must compute once per lane (8 vec + 1 scalar), not twice");
    assert_eq!(bf16x2s, 8, "both 8-wide BF16 outputs must still pack with 4+4 cvt.rn.bf16x2.f32");
    let pack = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect() };
    let mut a_tie = a.clone();
    let mut b_tie = b.clone();
    let mut c: Vec<f32> = (0..n as usize).map(|i| ((i % 11) as f32) * 0.5 - 2.0).collect();
    // Exact BF16 tie cases distinguishing BF16-rounded reuse (`1.0 + 2^-8 -> 1.0`, `* 1.5 -> 1.5`)
    // from unrounded F32 reuse (`1.00390625 * 1.5 -> 1.5078125`).
    a_tie[0] = 1.0;
    b_tie[0] = 2f32.powi(-8);
    c[0] = 1.5;
    a_tie[1] = f32::from_bits(0x3f81_0000); // 1.0 + 2^-7 (odd LSB -> rounds up on tie)
    b_tie[1] = 2f32.powi(-8);
    c[1] = 1.5;
    let out_s = run(&shared_bf16, &[pack(&a_tie), pack(&b_tie), pack(&c)], 0);
    let want_s0: Vec<u16> = a_tie
        .iter()
        .zip(&b_tie)
        .map(|(&x, &y)| {
            let x = f32::from_bits(u32::from(f32_to_bf16(x)) << 16);
            let y = f32::from_bits(u32::from(f32_to_bf16(y)) << 16);
            f32_to_bf16(x + y)
        })
        .collect();
    let want_s1: Vec<u16> = want_s0
        .iter()
        .zip(&c)
        .map(|(&ab, &z)| {
            let ab = f32::from_bits(u32::from(ab) << 16);
            let z = f32::from_bits(u32::from(f32_to_bf16(z)) << 16);
            f32_to_bf16(ab * z)
        })
        .collect();
    assert_eq!(halves(&out_s[0]), want_s0, "shared BF16 output 0 parity");
    assert_eq!(halves(&out_s[1]), want_s1, "shared BF16 output 1 parity (including tie rounding)");

    // 4. `D = 1024` BF16 warp fold + matching `then` fills the entire 16-reg SM103 `FoldCache`
    //    budget (`4 turns * 8 halves = 32` half-regs). A once-only row store combining `Held` with
    //    two per-row F32 inputs must NOT opportunistically pre-issue both F32 loads before `ex2`.
    let (rows, cols) = (8u64, 1024u64);
    let fold_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
    let then_at = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
    let fold_part = Part {
        dims: vec![rows],
        nodes: vec![
            Node::Const(Ty::F32, 0),
            Node::Held(0),
            load(0, fold_at),
            Node::Convert(Ty::F32, 2),
            Node::Binary(Binary::Add, 1, 3),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 5),
            load(1, Index::dim(0)),
            Node::Unary(Unary::Logistic, 7),
            load(2, Index::dim(0)),
            Node::Binary(Binary::Add, 8, 9),
            Node::Binary(Binary::Add, 1, 10),
            load(0, then_at.clone()),
            Node::Convert(Ty::F32, 12),
            Node::Binary(Binary::Add, 13, 1),
            Node::Convert(Ty::Bf16, 14),
        ],
        fold: Some(Fold { dims: vec![cols], inits: vec![0], next: vec![4], joined: vec![6], then: vec![cols], stages: Vec::new() }),
        stores: vec![Store::new(0, Index::dim(0), 11), Store::new(1, then_at, 15)],
    };
    let fold_loops = Loops {
        inputs: vec![buffer(Ty::Bf16, rows * cols), buffer(Ty::F32, rows), buffer(Ty::F32, rows)],
        outputs: vec![buffer(Ty::F32, rows), buffer(Ty::Bf16, rows * cols)],
        parts: vec![fold_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let kf = emit_with_facts(&fold_loops, sm103a).expect("emit D=1024 FoldCache + once-only store");
    let f_stmts = kf.module.kernels[0].body.stmts().expect("parse FoldCache PTX");
    let once_ex2 = f_stmts
        .iter()
        .position(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::Ex2F32, .. }, .. }))
        .expect("once-only logistic ex2");
    let once_store = f_stmts[once_ex2..]
        .iter()
        .position(|s| {
            matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, ty: PtxType::B32, src, .. }, .. }
                    if src.len() == 1
            )
        })
        .map(|rel| once_ex2 + rel)
        .expect("once-only scalar F32 store");
    let once_f32_loads_after_ex2 = f_stmts[once_ex2..once_store]
        .iter()
        .filter(|s| {
            matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, ty: PtxType::B32, dst, .. }, .. }
                    if dst.len() == 1
            )
        })
        .count();
    assert_eq!(
        once_f32_loads_after_ex2, 1,
        "full 16-reg FoldCache must leave once-only second F32 load deferred between ex2 and out0 store"
    );
}

fn count_ptx_stmts(k: &GeneratedKernel, pred: impl Fn(&crate::codegen::inst::PtxStmt) -> bool) -> usize {
    k.module.kernels[0].body.stmts().expect("parse PTX").iter().filter(|s| pred(s)).count()
}

fn count_ptx_ops(k: &GeneratedKernel) -> usize {
    count_ptx_stmts(k, |s| matches!(s, crate::codegen::inst::PtxStmt::Op { .. }))
}

/// Whether `op` reads or makes a 64-bit float, as nvgpu-lean's checker types it.
fn is_f64(op: crate::codegen::inst::ScalarOp) -> bool {
    use crate::codegen::typing::{Basic, Ty};
    let typing = op.typing();
    typing.inputs.iter().chain([&typing.result]).any(|ty| *ty == Ty { bits: 64, basic: Basic::Float })
}

fn count_scalar_ops(k: &GeneratedKernel, pred: impl Fn(crate::codegen::inst::ScalarOp) -> bool) -> usize {
    use crate::codegen::inst::{PtxInst, PtxStmt};
    count_ptx_stmts(k, |s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op, .. }, .. } if pred(*op)))
}

#[test]
fn paired_sincos_shares_reduction_f16_elides_far_and_v2_red_global_vectorizes() {
    use crate::codegen::inst::{PtxInst, PtxStmt, RedOp};

    // 1. Paired `Sine(x)` + `Cosine(x)` (RoPE pattern across F32, BF16, F16, F64) shares one
    //    range reduction and quarter polynomial with bit-for-bit identical output to separate ops.
    let f32_inputs: Vec<f32> = [
        0.0f32, -0.0, 1e-6, -1e-6, 0.25, 1.5, -2.75, 100.0, 105_615.0, -105_615.0,
        105_616.0, 8_388_607.5, 1e20, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
    ]
    .into_iter()
    .cycle()
    .take(512)
    .collect();
    let single_trig = |ty: Ty, op: Unary, n: u64| Loops {
        inputs: vec![buffer(ty, n)],
        outputs: vec![buffer(ty, n)],
        parts: vec![Part {
            dims: vec![n],
            nodes: vec![load(0, Index::dim(0)), Node::Unary(op, 0)],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 1)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let paired_trig = |ty: Ty, n: u64| Loops {
        inputs: vec![buffer(ty, n)],
        outputs: vec![buffer(ty, n), buffer(ty, n)],
        parts: vec![Part {
            dims: vec![n],
            nodes: vec![
                load(0, Index::dim(0)),
                Node::Unary(Unary::Sine, 0),
                Node::Unary(Unary::Cosine, 0),
            ],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 1), Store::new(1, Index::dim(0), 2)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let count_f64_ops = |k: &GeneratedKernel| -> usize {
        k.module.kernels[0]
            .body
            .stmts()
            .expect("parse PTX")
            .iter()
            .filter(|s| matches!(s, PtxStmt::Op { inst, .. } if inst.opcode().contains("f64")))
            .count()
    };
    let n = f32_inputs.len() as u64;
    let l_sin = single_trig(Ty::F32, Unary::Sine, n);
    let l_cos = single_trig(Ty::F32, Unary::Cosine, n);
    let l_both = paired_trig(Ty::F32, n);
    let in_f32 = floats(&f32_inputs);
    let out_sin = run(&l_sin, std::slice::from_ref(&in_f32), 0);
    let out_cos = run(&l_cos, std::slice::from_ref(&in_f32), 0);
    let out_both = run(&l_both, std::slice::from_ref(&in_f32), 0);
    assert_eq!(out_both[0], out_sin[0], "paired F32 sin must be bit-identical to standalone sin");
    assert_eq!(out_both[1], out_cos[0], "paired F32 cos must be bit-identical to standalone cos");

    // 2. F16 trig elides the unreachable FP64 Payne-Hanek branch (`F16::MAX = 65504 < 105615`)
    //    and preserves bit-exact parity across finite extremes, subnormals, +-0, +-inf, and NaN.
    let f16_vals: Vec<u16> = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x4248, 0x7bff, 0xfbff, 0x7c00,
        0xfc00, 0x7e00, 0x5640, 0xd640, 0x7800, 0xf800,
    ]
    .into_iter()
    .cycle()
    .take(512)
    .collect();
    let l_f16_sin = single_trig(Ty::F16, Unary::Sine, n);
    let l_f16_cos = single_trig(Ty::F16, Unary::Cosine, n);
    let l_f16_both = paired_trig(Ty::F16, n);
    let k_f16_sin = emit(&l_f16_sin, TargetSm::Sm90a).unwrap();
    let k_f16_both = emit(&l_f16_both, TargetSm::Sm90a).unwrap();
    assert_eq!(count_f64_ops(&k_f16_sin), 0, "F16 sin must emit zero unreachable FP64 ops");
    assert_eq!(count_f64_ops(&k_f16_both), 0, "F16 paired sincos must emit zero unreachable FP64 ops");
    let in_f16: Vec<u8> = f16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_f16_sin = run(&l_f16_sin, std::slice::from_ref(&in_f16), 0);
    let out_f16_cos = run(&l_f16_cos, std::slice::from_ref(&in_f16), 0);
    let out_f16_both = run(&l_f16_both, std::slice::from_ref(&in_f16), 0);
    assert_eq!(out_f16_both[0], out_f16_sin[0], "paired F16 sin bit-identical");
    assert_eq!(out_f16_both[1], out_f16_cos[0], "paired F16 cos bit-identical");

    // 3. F64 paired sincos shares range reduction and matches standalone sin/cos bit-for-bit.
    let f64_inputs: Vec<f64> = [
        0.0f64, -0.0, 1e-12, -1e-12, 0.75, -3.5, 1_048_576.0, 1e30, f64::INFINITY, f64::NAN,
    ]
    .into_iter()
    .cycle()
    .take(64)
    .collect();
    let n64 = f64_inputs.len() as u64;
    let l_sin64 = single_trig(Ty::F64, Unary::Sine, n64);
    let l_cos64 = single_trig(Ty::F64, Unary::Cosine, n64);
    let l_both64 = paired_trig(Ty::F64, n64);
    let in_f64: Vec<u8> = f64_inputs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_both64 = run(&l_both64, std::slice::from_ref(&in_f64), 0);
    assert_eq!(out_both64[0], run(&l_sin64, std::slice::from_ref(&in_f64), 0)[0]);
    assert_eq!(out_both64[1], run(&l_cos64, std::slice::from_ref(&in_f64), 0)[0]);

    // 4. 8-byte-aligned F32 atomic Add (`[rows, 6]` scatter-add onto `[buckets, 6]`) emits
    //    `red.global.add.v2.f32` on SM90a/SM103a, stays scalar on SM86, and matches across
    //    aligned (0 B) and misaligned (4 B) output offsets.
    let (rows, cols, buckets) = (64u64, 6u64, 4u64);
    let dst_at = Index::start(1, buckets - 1).times(cols as i64).plus(&Index::dim(1));
    let src_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
    let v2_red_loops = Loops {
        inputs: vec![
            buffer(Ty::F32, buckets * cols),
            buffer(Ty::S32, rows),
            buffer(Ty::F32, rows * cols),
        ],
        outputs: vec![buffer(Ty::F32, buckets * cols)],
        parts: vec![Part {
            dims: vec![rows, cols],
            nodes: vec![
                load(1, Index::dim(0)),
                Node::Start { of: 0, most: buckets - 1 },
                load(2, src_at),
            ],
            fold: None,
            stores: vec![Store {
                output: 0,
                at: dst_at,
                of: 2,
                when: None,
                by: Some(Binary::Add),
                unique: false,
            }],
        }],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    let count_v2_reds = |k: &GeneratedKernel| -> usize {
        k.module.kernels[0]
            .body
            .stmts()
            .expect("parse PTX")
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    PtxStmt::Op { inst: PtxInst::RedGlobal { op: RedOp::AddF32, src, .. }, .. }
                        if src.len() == 2
                )
            })
            .count()
    };
    let k_sm90 = emit(&v2_red_loops, TargetSm::Sm90a).unwrap();
    let k_sm103 = emit(&v2_red_loops, TargetSm::Sm103a).unwrap();
    let k_sm86 = emit(&v2_red_loops, TargetSm::Sm86).unwrap();
    assert!(count_v2_reds(&k_sm90) >= 1, "SM90a stride-6 F32 scatter-add must emit red.global.add.v2.f32");
    assert!(count_v2_reds(&k_sm103) >= 1, "SM103a stride-6 F32 scatter-add must emit red.global.add.v2.f32");
    assert_eq!(count_v2_reds(&k_sm86), 0, "SM86 must not emit vector red.global.add.v2.f32");
    let init = vec![1.0f32; (buckets * cols) as usize];
    let idx: Vec<i32> = (0..rows as i32).map(|r| r % buckets as i32).collect();
    let upd: Vec<f32> = (0..(rows * cols) as usize).map(|i| ((i % 7) as f32) * 0.25).collect();
    let mut want = init.clone();
    for r in 0..rows as usize {
        let b = idx[r] as usize;
        for c in 0..cols as usize {
            want[b * cols as usize + c] += upd[r * cols as usize + c];
        }
    }
    let idx_bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    for shift in [0u64, 4] {
        let out = run(&v2_red_loops, &[floats(&init), idx_bytes.clone(), floats(&upd)], shift);
        assert_eq!(read(&out[0]), want, "SM103a red.global.add.v2.f32 parity at shift={shift}");
    }
}

#[test]
fn descending_column_vector_width_preserves_residency_and_predicated_stores() {
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};

    // 1. Column-vectorized BF16 fold `[rows, cols]` over `K = 4`: on a 1-SM target (`resident =
    //    2048`), `cols = 256` wants `width = 8`, which gives `16 * 32 = 512 < 2048` threads at
    //    `rows = 16` and `32 * 32 = 1024 < 2048` at `rows = 32`. Descending width selects `lanes =
    //    2` (`4 B` `b32`, `2048 >= 2048`) at `rows = 16` and `lanes = 4` (`8 B` `v2.b32`, `2048 >=
    //    2048`) at `rows = 32` instead of dropping straight to 2-byte scalar `lanes = 1`, while
    //    tiny `rows = 4` (`1024 < 2048`) stays scalar to spread across warps.
    let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm103a facts");
    facts.multiprocessors = 1;
    let one_sm_par = Parallelism::of(&facts).expect("1-SM parallelism");
    let fold_part_for = |rows: u64, cols: u64, k: u64| {
        let in_at = Index::dim(0)
            .times((k * cols) as i64)
            .plus(&Index::dim(2).times(cols as i64))
            .plus(&Index::dim(1));
        let out_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        Loops {
            inputs: vec![buffer(Ty::Bf16, rows * k * cols)],
            outputs: vec![buffer(Ty::Bf16, rows * cols)],
            parts: vec![Part {
                dims: vec![rows, cols],
                nodes: vec![
                    Node::Const(Ty::F32, 0),
                    Node::Held(0),
                    load(0, in_at),
                    Node::Convert(Ty::F32, 2),
                    Node::Binary(Binary::Add, 1, 3),
                    Node::Convert(Ty::Bf16, 1),
                ],
                fold: Some(Fold::alone(vec![k], vec![0], vec![4])),
                stores: vec![Store::new(0, out_at, 5)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };
    let max_b32_store_lanes = |k: &GeneratedKernel| -> usize {
        k.module.kernels[0]
            .body
            .stmts()
            .expect("parse PTX")
            .iter()
            .filter_map(|s| match s {
                PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, ty: PtxType::B32, src, .. }, .. } => {
                    Some(src.len())
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    };

    let l_r16 = fold_part_for(16, 256, 4);
    let l_r32 = fold_part_for(32, 256, 4);
    let l_r4 = fold_part_for(4, 256, 4);
    let k_r16 = emit_planned(&l_r16, facts, one_sm_par).expect("emit r16");
    let k_r32 = emit_planned(&l_r32, facts, one_sm_par).expect("emit r32");
    let k_r4 = emit_planned(&l_r4, facts, one_sm_par).expect("emit r4");
    assert_eq!(max_b32_store_lanes(&k_r16), 1, "rows=16 must descend from 8 to 2 BF16 lanes (1 x b32 store)");
    assert_eq!(max_b32_store_lanes(&k_r32), 2, "rows=32 must descend from 8 to 4 BF16 lanes (v2.b32 store)");
    assert_eq!(max_b32_store_lanes(&k_r4), 0, "tiny rows=4 must stay scalar to maximize SM spread");

    // Numerical parity for the descended `lanes = 2` kernel via the exact emulator.
    let raw_in: Vec<u16> = (0..(16 * 4 * 256) as usize)
        .map(|i| f32_to_bf16(((i % 9) as f32 - 4.0) * 0.25))
        .collect();
    let in_bytes: Vec<u8> = raw_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut mem = vec![in_bytes, vec![0xa5; 16 * 256 * 2]];
    let places = HashMap::from([("in0".into(), 0usize), ("out0".into(), 1usize)]);
    launch(&k_r16, &places, &mut mem, 0);
    let want: Vec<u16> = (0..16 * 256)
        .map(|idx| {
            let (r, c) = (idx / 256, idx % 256);
            let mut sum = 0.0f32;
            for kk in 0..4 {
                sum += f32::from_bits(u32::from(raw_in[(r * 4 + kk) * 256 + c]) << 16);
            }
            f32_to_bf16(sum)
        })
        .collect();
    assert_eq!(halves(&mem[1]), want, "descended 4B column-fold parity");

    // 2. Non-folding BF16 store guarded by a 4-element mask (`Div(dim(1), 4)`): `width = 8` fails
    //    `store_vectorizes` because the predicate varies across 8 lanes, so descending width must
    //    select `width = 4` (`v2.b32`) rather than dropping to scalar.
    let (rows, cols) = (16u64, 64u64);
    let linear = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
    let mask_at = Index::dim(0).times((cols / 4) as i64).plus(&Index::dim(1).div(4, &[rows, cols]));
    let pred_loops = Loops {
        inputs: vec![
            buffer(Ty::Bf16, rows * cols),
            buffer(Ty::Bf16, rows * cols),
            buffer(Ty::Pred, rows * (cols / 4)),
        ],
        outputs: vec![buffer(Ty::Bf16, rows * cols)],
        parts: vec![Part {
            dims: vec![rows, cols],
            nodes: vec![load(1, linear.clone()), load(2, mask_at)],
            fold: None,
            stores: vec![Store {
                output: 0,
                at: linear,
                of: 0,
                when: Some(1),
                by: None,
                unique: false,
            }],
        }],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    let k_pred = emit(&pred_loops, TargetSm::Sm103a).expect("emit predicated BF16 store");
    assert_eq!(
        max_b32_store_lanes(&k_pred),
        2,
        "4-element-predicated BF16 store must descend from 8 to 4 lanes (v2.b32)"
    );
    let base_bf16: Vec<u16> = (0..(rows * cols) as usize).map(|i| f32_to_bf16((i % 13) as f32)).collect();
    let upd_bf16: Vec<u16> = (0..(rows * cols) as usize).map(|i| f32_to_bf16(-((i % 7) as f32))).collect();
    let mask_u8: Vec<u8> = (0..(rows * (cols / 4)) as usize).map(|i| u8::from(i % 3 != 0)).collect();
    let to_bytes = |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let out = run(&pred_loops, &[to_bytes(&base_bf16), to_bytes(&upd_bf16), mask_u8.clone()], 0);
    let want_pred: Vec<u16> = (0..(rows * cols) as usize)
        .map(|i| if mask_u8[i / 4] != 0 { upd_bf16[i] } else { base_bf16[i] })
        .collect();
    assert_eq!(halves(&out[0]), want_pred, "4-lane predicated BF16 store parity");
}

#[test]
fn streaming_bitonic_topk_reduces_smem_and_barriers_with_exact_stability() {
    use crate::codegen::inst::{PtxInst, PtxStmt};

    let sm90a = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm90a facts");
    let count_barriers = |k: &GeneratedKernel| -> usize {
        k.module.kernels[0]
            .body
            .stmts()
            .expect("parse PTX")
            .iter()
            .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::BarSync { .. }, .. }))
            .count()
    };
    let run_two_bufs = |k: &GeneratedKernel, k_in: Vec<u8>, v_in: Vec<u8>, out_k_bytes: usize, out_v_bytes: usize| {
        let mut mem = vec![k_in, v_in, vec![0xa5; out_k_bytes], vec![0xa5; out_v_bytes]];
        let places = HashMap::from([
            ("in0".into(), 0usize),
            ("in1".into(), 1usize),
            ("out0".into(), 2usize),
            ("out1".into(), 3usize),
        ]);
        launch(k, &places, &mut mem, 0);
        (mem.swap_remove(2), mem.pop().expect("out1"))
    };
    let of_f32 = [Ty::F32, Ty::U32];
    let before_f32_desc = total_order_before(&of_f32, Compare::Gt, false);
    let of_bf16 = [Ty::Bf16, Ty::U32];
    let before_bf16_desc = total_order_before(&of_bf16, Compare::Gt, false);

    // 1. Structural resource & O(1) PTX-size checks across 1-warp (512 -> 0 B SMEM, 0 barriers),
    //    multi-warp (4096 -> 512 B / 2048 B SMEM, 1 barrier, 256 threads), 32K single-pass, and
    //    tight-SMEM fallback (`max_smem_bytes = 128` shrinking to 1 warp / 0 B SMEM).
    let k512 = emit_sort(
        &Sort {
            of: of_f32.to_vec(),
            lines: 2,
            length: 600,
            pass: Pass { from: 1, to: 512, keep: 8 },
            before: before_f32_desc.clone(),
        },
        &sm90a,
    )
    .expect("emit 512->8 streaming top-k");
    assert_eq!(k512.formal_abi.smem_bytes, 0, "1-warp 512->8 streaming top-k uses 0 B SMEM");
    assert_eq!(count_barriers(&k512), 0, "1-warp 512->8 streaming top-k uses 0 barriers");
    assert_eq!(k512.formal_abi.required_block[0], 32);

    let k4096_8 = emit_sort(
        &Sort {
            of: of_f32.to_vec(),
            lines: 4,
            length: 4150,
            pass: Pass { from: 1, to: 4096, keep: 8 },
            before: before_f32_desc.clone(),
        },
        &sm90a,
    )
    .expect("emit 4096->8 streaming top-k");
    assert_eq!(k4096_8.formal_abi.smem_bytes, 512, "8-warp 4096->8 F32 top-k uses 512 B SMEM (not 32 KiB)");
    assert_eq!(count_barriers(&k4096_8), 1, "8-warp 4096->8 top-k uses exactly 1 barrier");
    assert_eq!(k4096_8.formal_abi.required_block[0], 256);

    let k4096_32 = emit_sort(
        &Sort {
            of: of_f32.to_vec(),
            lines: 2,
            length: 4096,
            pass: Pass { from: 1, to: 4096, keep: 32 },
            before: before_f32_desc.clone(),
        },
        &sm90a,
    )
    .expect("emit 4096->32 streaming top-k");
    assert_eq!(k4096_32.formal_abi.smem_bytes, 2048);
    assert_eq!(count_barriers(&k4096_32), 1);

    let emit_planned_f32 = |length: u64, keep: u64, facts: &NvidiaTargetFacts| -> GeneratedKernel {
        let planned = passes_for(length, keep, &of_f32, &before_f32_desc, facts).expect("planned passes");
        assert_eq!(planned, vec![Pass { from: 1, to: length.next_power_of_two(), keep }]);
        emit_sort(
            &Sort { of: of_f32.to_vec(), lines: 1, length, pass: planned[0], before: before_f32_desc.clone() },
            facts,
        )
        .expect("emit planned streaming top-k")
    };
    let k4096_single = emit_planned_f32(4096, 8, &sm90a);
    let k32k = emit_planned_f32(32_768, 8, &sm90a);
    assert_eq!(k32k.formal_abi.smem_bytes, 512);
    assert_eq!(count_barriers(&k32k), 1);
    assert_eq!(
        count_ptx_ops(&k32k),
        count_ptx_ops(&k4096_single),
        "streaming loop keeps 32K top-k PTX size identical to 4K single-run shape"
    );

    let tight_smem = small(TargetSm::Sm90a, 128);
    let k_tight = emit_planned_f32(4096, 32, &tight_smem);
    assert_eq!(k_tight.formal_abi.smem_bytes, 0);
    assert_eq!(count_barriers(&k_tight), 0);
    assert_eq!(k_tight.formal_abi.required_block[0], 32);

    // 2. Exact emulator parity + tie-breaking stability across:
    //    - 1-warp (`to = 512`, `keep = 2, 8, 32`) on F32 and BF16 with partial last run + ties,
    //    - `total_slots < 32` (`to = 1024, warps = 2, keep = 4 -> 8 slots`),
    //    - `total_slots > 32` (`to = 2048, warps = 4, keep = 16 -> 64 slots = 2 SMEM chunks`).
    let f32_ord = |x: f32| -> u32 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 { !bits } else { bits ^ 0x8000_0000 }
    };
    let check_f32_case = |lines: u64, len: u64, to: u64, keep: u64| {
        let sort = Sort {
            of: of_f32.to_vec(),
            lines,
            length: len,
            pass: Pass { from: 1, to, keep },
            before: before_f32_desc.clone(),
        };
        let k = emit_sort(&sort, &sm90a).expect("emit streaming top-k case");
        let mut k_in = Vec::new();
        let mut v_in = Vec::new();
        let mut want_k = Vec::new();
        let mut want_v = Vec::new();
        let out_len = sort.pass.left(len);
        for line in 0..lines as usize {
            let mut line_vals = Vec::with_capacity(len as usize);
            for i in 0..len as usize {
                let val = if i % 29 == 0 {
                    12.5f32 // repeated ties checking strict index stability
                } else if i == 3 {
                    f32::INFINITY
                } else if i == 7 {
                    f32::NEG_INFINITY
                } else if i == 11 {
                    -0.0f32
                } else if i == 13 {
                    0.0f32
                } else {
                    (((i * 37 + line * 17) % 199) as f32 - 99.0) * 0.25
                };
                let tag = (line as u32) * 100_000 + i as u32;
                line_vals.push((val, tag));
                k_in.extend_from_slice(&val.to_bits().to_le_bytes());
                v_in.extend_from_slice(&tag.to_le_bytes());
            }
            for chunk in line_vals.chunks(to as usize) {
                let mut sorted = chunk.to_vec();
                sorted.sort_by_key(|&(v, _)| std::cmp::Reverse(f32_ord(v)));
                for &(v, tag) in sorted.iter().take(keep as usize) {
                    want_k.extend_from_slice(&v.to_bits().to_le_bytes());
                    want_v.extend_from_slice(&tag.to_le_bytes());
                }
            }
        }
        let out_bytes = (lines * out_len * 4) as usize;
        let (got_k, got_v) = run_two_bufs(&k, k_in, v_in, out_bytes, out_bytes);
        assert_eq!(got_k, want_k, "streaming top-k F32 keys mismatch (len={len}, to={to}, keep={keep})");
        assert_eq!(got_v, want_v, "streaming top-k F32 payload stability mismatch (len={len}, to={to}, keep={keep})");
    };

    check_f32_case(2, 530, 512, 2);
    check_f32_case(2, 600, 512, 8);
    check_f32_case(1, 512, 512, 32);
    check_f32_case(2, 1050, 1024, 4);
    check_f32_case(1, 2060, 2048, 16);

    // 3. Narrow 16-bit (`wide = false`, 4-byte packed) BF16 multi-warp streaming top-k (`1024 -> 8`,
    //    `smem_bytes = 128`, `1` barrier) with ties and partial run.
    let bf16_sort = Sort {
        of: of_bf16.to_vec(),
        lines: 2,
        length: 1030,
        pass: Pass { from: 1, to: 1024, keep: 8 },
        before: before_bf16_desc,
    };
    let k_bf16 = emit_sort(&bf16_sort, &sm90a).expect("emit 1024->8 BF16 streaming top-k");
    assert_eq!(k_bf16.formal_abi.smem_bytes, 128);
    assert_eq!(count_barriers(&k_bf16), 1);
    let bf16_ord = |bits: u16| -> u16 {
        if (bits & 0x8000) != 0 { !bits } else { bits ^ 0x8000 }
    };
    let mut bk_in = Vec::new();
    let mut bv_in = Vec::new();
    let mut bwant_k = Vec::new();
    let mut bwant_v = Vec::new();
    for line in 0..2usize {
        let mut row = Vec::with_capacity(1030);
        for i in 0..1030usize {
            let bits = if i % 17 == 0 {
                f32_to_bf16(3.5)
            } else {
                f32_to_bf16(((i * 19 + line * 7) % 97) as f32 - 48.0)
            };
            let tag = (line as u32) * 10_000 + i as u32;
            row.push((bits, tag));
            bk_in.extend_from_slice(&bits.to_le_bytes());
            bv_in.extend_from_slice(&tag.to_le_bytes());
        }
        for chunk in row.chunks(1024) {
            let mut sorted = chunk.to_vec();
            sorted.sort_by_key(|&(b, _)| std::cmp::Reverse(bf16_ord(b)));
            for &(b, tag) in sorted.iter().take(8) {
                bwant_k.extend_from_slice(&b.to_le_bytes());
                bwant_v.extend_from_slice(&tag.to_le_bytes());
            }
        }
    }
    let b_out = bf16_sort.pass.left(1030);
    let (bgot_k, bgot_v) = run_two_bufs(&k_bf16, bk_in, bv_in, (2 * b_out * 2) as usize, (2 * b_out * 4) as usize);
    assert_eq!(bgot_k, bwant_k, "streaming top-k BF16 keys mismatch");
    assert_eq!(bgot_v, bwant_v, "streaming top-k BF16 payload stability mismatch");
}

#[test]
fn constant_rhs_binary_strength_reduces_div_rem_pow_and_f64_logistic_preserves_subnormals() {
    use crate::codegen::inst::ScalarOp;

    let is_div_or_rem = |op: ScalarOp| {
        matches!(
            op,
            ScalarOp::DivApproxF32
                | ScalarOp::DivFullF32
                | ScalarOp::DivF32
                | ScalarOp::DivF64
                | ScalarOp::DivS32
                | ScalarOp::DivS64
                | ScalarOp::DivU32
                | ScalarOp::DivU64
                | ScalarOp::RemS32
                | ScalarOp::RemS64
                | ScalarOp::RemU32
                | ScalarOp::RemU64
        )
    };

    // 1. Float exact power-of-two `Divide` (`x / 128.0`, `x / -0.5`) lowers to 1-cycle `mul` with
    //    0 `div` instructions and bit-exact IEEE parity (including subnormals, ±0.0, ±Inf, NaN).
    let f32_pts = [0.0f32, -0.0, 1e-40, -1e-40, 1.5, -128.25, f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let n32 = f32_pts.len() as u64;
    for divisor in [128.0f32, -0.5f32] {
        let l = one(
            vec![buffer(Ty::F32, n32)],
            buffer(Ty::F32, n32),
            each(&[n32], vec![load(0, Index::dim(0)), Node::Const(Ty::F32, u64::from(divisor.to_bits())), Node::Binary(Binary::Divide, 0, 1)]),
        );
        let k = emit(&l, TargetSm::Sm103a).expect("emit pow2 div f32");
        assert_eq!(count_scalar_ops(&k, is_div_or_rem), 0, "F32 / {divisor} must emit 0 div ops");
        let got = read(&run(&l, &[floats(&f32_pts)], 0)[0]);
        for (&x, y) in f32_pts.iter().zip(got) {
            let want = x / divisor;
            if want.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(y.to_bits(), want.to_bits(), "F32 {x} / {divisor}");
            }
        }
    }

    // 2. Float constant-exponent `Power` (`0.0, 1.0, 2.0, -1.0, 0.5, -0.5` on F32; `3.0` on BF16)
    //    emits 0 FP64 ops and matches IEEE `f64::powf` within 1 ULP across edge values.
    let pow_pts = [0.0f32, -0.0, 1e-40, 0.25, 2.0, 3.5, -4.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let np = pow_pts.len() as u64;
    for exp in [0.0f32, -0.0, 1.0, 2.0, -1.0, 0.5, -0.5] {
        let l = one(
            vec![buffer(Ty::F32, np)],
            buffer(Ty::F32, np),
            each(&[np], vec![load(0, Index::dim(0)), Node::Const(Ty::F32, u64::from(exp.to_bits())), Node::Binary(Binary::Power, 0, 1)]),
        );
        let k = emit(&l, TargetSm::Sm103a).expect("emit const pow f32");
        assert_eq!(count_scalar_ops(&k, is_f64), 0, "F32 pow(_, {exp}) must emit 0 FP64 ops");
        let got = read(&run(&l, &[floats(&pow_pts)], 0)[0]);
        for (&x, y) in pow_pts.iter().zip(got) {
            let want = f64::from(x).powf(f64::from(exp));
            assert!(off(y, want) <= 1, "F32 pow({x}, {exp}): got {y:e} want {want:e}");
        }
    }
    let bf16_vals: Vec<u16> = [-2.5f32, -0.0, 0.0, 1.5, 4.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN]
        .into_iter()
        .map(f32_to_bf16)
        .collect();
    let nb = bf16_vals.len() as u64;
    let l_cube = one(
        vec![buffer(Ty::Bf16, nb)],
        buffer(Ty::Bf16, nb),
        each(&[nb], vec![load(0, Index::dim(0)), Node::Const(Ty::Bf16, u64::from(f32_to_bf16(3.0))), Node::Binary(Binary::Power, 0, 1)]),
    );
    let k_cube = emit(&l_cube, TargetSm::Sm103a).expect("emit bf16 cube");
    assert_eq!(count_scalar_ops(&k_cube, is_f64), 0, "BF16 pow(_, 3.0) must emit 0 FP64 ops");
    let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let got_cube = halves(&run(&l_cube, &[bf16_bytes], 0)[0]);
    for (&raw, got) in bf16_vals.iter().zip(got_cube) {
        let x = f32::from_bits(u32::from(raw) << 16);
        let want = f32_to_bf16(x * x * x);
        if x.is_nan() {
            assert!(f32::from_bits(u32::from(got) << 16).is_nan());
        } else {
            assert_eq!(got, want, "BF16 cube({x})");
        }
    }

    // 3. Integer constant `Divide` / `Remainder`: pow2 (signed & unsigned), `0`, `1`, `-1` emit
    //    0 `div`/`rem` instructions, non-pow2 omits dead `setp.eq 0` guard, all bit-exact.
    let s32_pts = [i32::MIN, -129, -128, -5, -1, 0, 1, 5, 127, 128, i32::MAX];
    let ns32 = s32_pts.len() as u64;
    let s32_bytes: Vec<u8> = s32_pts.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (op, c, expect_zero_div) in [
        (Binary::Divide, 0i32, true),
        (Binary::Remainder, 0, true),
        (Binary::Divide, 1, true),
        (Binary::Remainder, 1, true),
        (Binary::Divide, -1, true),
        (Binary::Remainder, -1, true),
        (Binary::Divide, 8, true),
        (Binary::Remainder, 8, true),
        (Binary::Divide, 1 << 30, true),
        (Binary::Divide, -3, false),
        (Binary::Remainder, -3, false),
    ] {
        let l = one(
            vec![buffer(Ty::S32, ns32)],
            buffer(Ty::S32, ns32),
            each(&[ns32], vec![load(0, Index::dim(0)), Node::Const(Ty::S32, u64::from(c as u32)), Node::Binary(op, 0, 1)]),
        );
        let k = emit(&l, TargetSm::Sm103a).expect("emit const s32 div/rem");
        if expect_zero_div {
            assert_eq!(count_scalar_ops(&k, is_div_or_rem), 0, "S32 {op:?} {c} must emit 0 div/rem ops");
        }
        let out_bytes = run(&l, std::slice::from_ref(&s32_bytes), 0).remove(0);
        let got: Vec<i32> = out_bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        for (&a, g) in s32_pts.iter().zip(got) {
            let want = match (op, c) {
                (Binary::Divide, 0) => -1,
                (Binary::Remainder, 0) => a,
                (Binary::Divide, d) => a.wrapping_div(d),
                (Binary::Remainder, d) => a.wrapping_rem(d),
                _ => unreachable!(),
            };
            assert_eq!(g, want, "S32 {a} {op:?} {c}");
        }
    }
    let u64_pts = [0u64, 1, 7, 63, 64, 65, u64::MAX - 1, u64::MAX];
    let nu64 = u64_pts.len() as u64;
    let u64_bytes: Vec<u8> = u64_pts.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (op, c) in [(Binary::Divide, 64u64), (Binary::Remainder, 64u64), (Binary::Divide, 7u64)] {
        let l = one(
            vec![buffer(Ty::U64, nu64)],
            buffer(Ty::U64, nu64),
            each(&[nu64], vec![load(0, Index::dim(0)), Node::Const(Ty::U64, c), Node::Binary(op, 0, 1)]),
        );
        let k = emit(&l, TargetSm::Sm103a).expect("emit const u64 div/rem");
        if c.is_power_of_two() {
            assert_eq!(count_scalar_ops(&k, is_div_or_rem), 0, "U64 {op:?} {c} must emit 0 div/rem ops");
        }
        let out_bytes = run(&l, std::slice::from_ref(&u64_bytes), 0).remove(0);
        let got: Vec<u64> = out_bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
        for (&a, g) in u64_pts.iter().zip(got) {
            let want = if op == Binary::Divide { a / c } else { a % c };
            assert_eq!(g, want, "U64 {a} {op:?} {c}");
        }
    }

    // 4. F64 `Unary::Logistic` preserves subnormal outputs (`x = -715.0`, `-730.0`) without `exp(-x)` overflow.
    let f64_pts = [-730.0f64, -715.0, -709.5, -1.0, 0.0, 1.0, 715.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN];
    let n64 = f64_pts.len() as u64;
    let l64 = one(
        vec![buffer(Ty::F64, n64)],
        buffer(Ty::F64, n64),
        each(&[n64], vec![load(0, Index::dim(0)), Node::Unary(Unary::Logistic, 0)]),
    );
    let f64_in: Vec<u8> = f64_pts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f64_out = run(&l64, &[f64_in], 0).remove(0);
    let got64: Vec<f64> = f64_out.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    for (&x, y) in f64_pts.iter().zip(got64) {
        let want = if x < 0.0 {
            let e = x.exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + (-x).exp())
        };
        if want.is_nan() {
            assert!(y.is_nan());
        } else if want == 0.0 {
            assert_eq!(y, 0.0);
        } else {
            let ulp = (y.to_bits() as i64 - want.to_bits() as i64).unsigned_abs();
            assert!(ulp <= 4, "F64 Logistic({x}): got {y:e} want {want:e} (ulp={ulp})");
        }
    }
}

#[test]
fn same_grid_folding_parts_share_loads_and_halve_warps() {
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};

    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm103a facts");
    let par = Parallelism::of(&facts).expect("sm103a parallelism");
    let count_global_loads = |k: &GeneratedKernel| -> usize {
        let stmts = k.module.kernels[0].body.stmts().expect("parse PTX");
        stmts.iter().filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, .. }, .. })).count()
    };

    let (rows, cols) = (8u64, 256u64);
    let make_single_fold = |inputs: Vec<Buffer>, out_count: u64, dims: Vec<u64>, fold: Fold, nodes: Vec<Node>, store_at: Index| Loops {
        inputs,
        outputs: vec![buffer(Ty::F32, out_count)],
        parts: vec![Part { dims, nodes, fold: Some(fold), stores: vec![Store::new(0, store_at, 1)] }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let make_bf16_warp_fold = |fold_dims: Vec<u64>, at: Index, square: bool| {
        let mut nodes = vec![Node::Const(Ty::F32, 0), Node::Held(0), load(0, at), Node::Convert(Ty::F32, 2)];
        let term = if square {
            nodes.push(Node::Binary(Binary::Multiply, 3, 3));
            4
        } else {
            3
        };
        let next = nodes.len();
        nodes.push(Node::Binary(Binary::Add, 1, term));
        let beside = nodes.len();
        nodes.push(Node::Beside(0));
        let joined = nodes.len();
        nodes.push(Node::Binary(Binary::Add, 1, beside));
        let fold = Fold { dims: fold_dims, inits: vec![0], next: vec![next], joined: vec![joined], then: Vec::new(), stages: Vec::new() };
        make_single_fold(vec![buffer(Ty::Bf16, rows * cols)], rows, vec![rows], fold, nodes, Index::dim(0))
    };

    // 1. Warp-shared LayerNorm stats: `sum(x)` + `sum(x^2)` on BF16 `[8, 256]` via `beside`.
    //    Must merge into 1 part with 1 shared `Load` + 1 shared `Convert(F32)`, half as many
    //    threads (`256` vs `512`), half as many global loads, and exact emulator parity at both
    //    aligned (`0`) and misaligned BF16 input (`2`, keeping F32 outputs 4-byte aligned).
    let x_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
    let sum_part = make_bf16_warp_fold(vec![cols], x_at.clone(), false);
    let sq_part = make_bf16_warp_fold(vec![cols], x_at.clone(), true);
    let merged = sum_part.clone().beside(sq_part.clone(), &[0]);
    assert_eq!(merged.parts.len(), 1, "same-grid warp folds sharing x must merge into 1 part");
    assert_eq!(
        merged.parts[0].nodes.iter().filter(|n| matches!(n, Node::Load { .. })).count(),
        1,
        "Part::together must CSE shared x load to 1 node"
    );
    assert_eq!(
        merged.parts[0].nodes.iter().filter(|n| matches!(n, Node::Convert(Ty::F32, _))).count(),
        1,
        "Part::together must CSE shared BF16->F32 convert to 1 node"
    );
    assert_eq!(merged.steps(par).unwrap(), rows * 32, "merged warp fold uses 1 warp/row (half of 2)");
    let k_sum = emit_planned(&sum_part, facts, par).expect("emit sum");
    let k_merged = emit_planned(&merged, facts, par).expect("emit merged warp fold");
    assert_eq!(
        count_global_loads(&k_merged),
        count_global_loads(&k_sum),
        "merged sum(x)+sum(x^2) must emit the same global load count as sum(x) alone"
    );
    let raw_bf16: Vec<u16> = (0..(rows * cols) as usize)
        .map(|i| f32_to_bf16(((i % 13) as f32 - 6.0) * 0.25))
        .collect();
    let x_bytes: Vec<u8> = raw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut want_sum = vec![0.0f32; rows as usize];
    let mut want_sq = vec![0.0f32; rows as usize];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            let v = f32::from_bits(u32::from(raw_bf16[r * cols as usize + c]) << 16);
            want_sum[r] += v;
            want_sq[r] += v * v;
        }
    }
    for shift in [0u64, 2] {
        let out = run_shifted(&merged, std::slice::from_ref(&x_bytes), &[shift, 0, 0]);
        assert_eq!(read(&out[0]), want_sum, "merged warp fold sum(x) parity at shift={shift}");
        assert_eq!(read(&out[1]), want_sq, "merged warp fold sum(x^2) parity at shift={shift}");
    }

    // 2. Non-warp column fold (`sum(dy)` + `sum(dy * x)` over `K = 4`, F32): merges into 1 part,
    //    keeps 16B `v4.f32` column vectorization and halves threads on a 1-SM resident grid
    //    (`n = 8192 -> 2048 threads`), and matches exact reference via the emulator (`n = 64`).
    let make_col_pair = |k_len: u64, n_len: u64| {
        let col_at = Index::dim(1).times(n_len as i64).plus(&Index::dim(0));
        let d_beta = make_single_fold(
            vec![buffer(Ty::F32, k_len * n_len)],
            n_len,
            vec![n_len],
            Fold::alone(vec![k_len], vec![0], vec![3]),
            vec![Node::Const(Ty::F32, 0), Node::Held(0), load(0, col_at.clone()), Node::Binary(Binary::Add, 1, 2)],
            Index::dim(0),
        );
        let d_gamma = make_single_fold(
            vec![buffer(Ty::F32, k_len * n_len), buffer(Ty::F32, k_len * n_len)],
            n_len,
            vec![n_len],
            Fold::alone(vec![k_len], vec![0], vec![5]),
            vec![
                Node::Const(Ty::F32, 0),
                Node::Held(0),
                load(0, col_at.clone()),
                load(1, col_at),
                Node::Binary(Binary::Multiply, 2, 3),
                Node::Binary(Binary::Add, 1, 4),
            ],
            Index::dim(0),
        );
        d_beta.beside(d_gamma, &[0, 1])
    };
    let mut one_sm = facts;
    one_sm.multiprocessors = 1;
    let one_sm_par = Parallelism::of(&one_sm).expect("1-SM parallelism");
    let col_wide = make_col_pair(4, 8192);
    assert_eq!(col_wide.parts.len(), 1, "column folds sharing dy must merge into 1 part");
    assert_eq!(
        col_wide.parts[0].nodes.iter().filter(|n| matches!(n, Node::Load { .. })).count(),
        2,
        "dy load must be shared (2 total loads: dy and x)"
    );
    assert_eq!(col_wide.steps(one_sm_par).unwrap(), 2048, "16B v4.f32 column fold uses 2048 threads (half of 4096)");
    let k_col_wide = emit_planned(&col_wide, one_sm, one_sm_par).expect("emit wide column fold");
    assert!(
        k_col_wide.module.kernels[0].body.stmts().expect("parse PTX").iter().any(|s| matches!(
            s,
            PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, ty: PtxType::B32, src, .. }, .. } if src.len() == 4
        )),
        "merged column fold must preserve 16B v4.b32 vector stores"
    );

    let (k_len, n_len) = (4u64, 64u64);
    let col_merged = make_col_pair(k_len, n_len);
    assert_eq!(col_merged.parts.len(), 1);
    let dy_vals: Vec<f32> = (0..(k_len * n_len) as usize).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
    let xv_vals: Vec<f32> = (0..(k_len * n_len) as usize).map(|i| ((i % 5) as f32 + 1.0) * 0.25).collect();
    let col_out = run(&col_merged, &[floats(&dy_vals), floats(&xv_vals)], 0);
    let mut want_db = vec![0.0f32; n_len as usize];
    let mut want_dg = vec![0.0f32; n_len as usize];
    for kk in 0..k_len as usize {
        for c in 0..n_len as usize {
            let idx = kk * n_len as usize + c;
            want_db[c] += dy_vals[idx];
            want_dg[c] += dy_vals[idx] * xv_vals[idx];
        }
    }
    assert_eq!(read(&col_out[0]), want_db, "merged column fold d_beta parity");
    assert_eq!(read(&col_out[1]), want_dg, "merged column fold d_gamma parity");

    // 3. Full-tensor scalar reduction (`dims = []`, `fold = [128]`, `sum(x)` + `max(x)`): merges
    //    into 1 part and matches exact reference.
    let n128 = 128u64;
    let make_scalar_fold = |init_bits: u64, op: Binary| {
        let nodes = vec![
            Node::Const(Ty::F32, init_bits),
            Node::Held(0),
            load(0, Index::dim(0)),
            Node::Binary(op, 1, 2),
            Node::Beside(0),
            Node::Binary(op, 1, 4),
        ];
        let fold = Fold { dims: vec![n128], inits: vec![0], next: vec![3], joined: vec![5], then: Vec::new(), stages: Vec::new() };
        make_single_fold(vec![buffer(Ty::F32, n128)], 1, Vec::new(), fold, nodes, Index::default())
    };
    let sc_merged = make_scalar_fold(0, Binary::Add).beside(
        make_scalar_fold(u64::from(f32::NEG_INFINITY.to_bits()), Binary::Maximum),
        &[0],
    );
    assert_eq!(sc_merged.parts.len(), 1, "0-D full-tensor reductions sharing x must merge");
    let v128: Vec<f32> = (0..n128 as usize).map(|i| ((i % 19) as f32 - 9.0) * 0.5).collect();
    let sc_out = run(&sc_merged, &[floats(&v128)], 0);
    assert_eq!(read(&sc_out[0]), vec![v128.iter().sum::<f32>()]);
    assert_eq!(read(&sc_out[1]), vec![v128.iter().copied().fold(f32::NEG_INFINITY, f32::max)]);

    // 4. Negative controls:
    //    (a) Warp vs non-warp stay separate.
    let mut non_warp_sq = sq_part.clone();
    non_warp_sq.parts[0].fold.as_mut().unwrap().joined.clear();
    assert_eq!(sum_part.clone().beside(non_warp_sq, &[0]).parts.len(), 2, "warp vs non-warp must stay separate");
    //    (b) Outer-only shared load (`bias[row]`) with disjoint fold loads stays separate.
    let make_outer_shared = || {
        let nodes = vec![
            load(1, Index::dim(0)),
            Node::Held(0),
            load(0, x_at.clone()),
            Node::Binary(Binary::Add, 1, 2),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 4),
        ];
        let fold = Fold { dims: vec![cols], inits: vec![0], next: vec![3], joined: vec![5], then: Vec::new(), stages: Vec::new() };
        make_single_fold(
            vec![buffer(Ty::F32, rows * cols), buffer(Ty::F32, rows)],
            rows,
            vec![rows],
            fold,
            nodes,
            Index::dim(0),
        )
    };
    let outer_only = make_outer_shared().beside(make_outer_shared(), &[2, 1]);
    assert_eq!(outer_only.parts.len(), 2, "sharing only an outer non-fold load must stay separate");
    //    (c) Merging a coalesced `[8, 32] -> [256]` warp fold with a non-coalesced `[8, 32]` fold
    //        would drop `along_lanes` from 8 to 1, so it must stay separate.
    let flat_at = Index::dim(0).times(256).plus(&Index::dim(1).times(32)).plus(&Index::dim(2));
    let transposed_at = Index::dim(0).times(256).plus(&Index::dim(2).times(8)).plus(&Index::dim(1));
    let coalesced_2d = make_bf16_warp_fold(vec![8, 32], flat_at.clone(), false);
    let uncoalesced_nodes = vec![
        Node::Const(Ty::F32, 0),
        Node::Held(0),
        load(0, flat_at),
        load(1, transposed_at),
        Node::Convert(Ty::F32, 2),
        Node::Convert(Ty::F32, 3),
        Node::Binary(Binary::Multiply, 4, 5),
        Node::Binary(Binary::Add, 1, 6),
        Node::Beside(0),
        Node::Binary(Binary::Add, 1, 8),
    ];
    let uncoalesced_2d = make_single_fold(
        vec![buffer(Ty::Bf16, rows * 256), buffer(Ty::Bf16, rows * 256)],
        rows,
        vec![rows],
        Fold { dims: vec![8, 32], inits: vec![0], next: vec![7], joined: vec![9], then: Vec::new(), stages: Vec::new() },
        uncoalesced_nodes,
        Index::dim(0),
    );
    assert_eq!(
        coalesced_2d.beside(uncoalesced_2d, &[0, 1]).parts.len(),
        2,
        "merge that breaks fold coalescing and vectorization must stay separate"
    );
}

#[test]
fn loop_invariant_bases_and_unrolled_immediate_offsets_shrink_fold_addresses() {
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};

    // 1. 2D `[4, 8192]` BF16 CTA-wide block fold + `then` epilogue (`4` vector turns = 2048 elems/turn,
    //    4096 B stride between turns): `y[r, d] = x[r, d] * (sum_k x[r, k]) + w[d]` with fold-invariant
    //    BF16 scale `s[r]`, proving vectorized `AHEAD = 4` immediate-offset sharing (`>= 4096 B`).
    let (rows, cols) = (4u64, 8192u64);
    let at_fold = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
    let at_then = Index::ravel(&[Index::dim(0), Index::dim(2)], &[rows, cols]);
    let part = Part {
        dims: vec![rows],
        nodes: vec![
            Node::Const(Ty::F32, 0),
            Node::Held(0),
            load(0, at_fold),
            Node::Convert(Ty::F32, 2),
            load(2, Index::dim(0)), // fold-invariant BF16 scale `s[r]`
            Node::Convert(Ty::F32, 4),
            Node::Binary(Binary::Multiply, 3, 5),
            Node::Binary(Binary::Add, 1, 6),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 8),
            // `then` epilogue (dim 2)
            load(0, at_then.clone()),
            Node::Convert(Ty::F32, 10),
            Node::Binary(Binary::Multiply, 11, 1),
            load(1, Index::dim(2)),
            Node::Convert(Ty::F32, 13),
            Node::Binary(Binary::Add, 12, 14),
            Node::Convert(Ty::Bf16, 15),
        ],
        fold: Some(Fold {
            dims: vec![cols],
            inits: vec![0],
            next: vec![7],
            joined: vec![9],
            then: vec![cols],
            stages: Vec::new(),
        }),
        stores: vec![Store {
            output: 0,
            of: 16,
            at: at_then,
            when: None,
            by: None,
            unique: false,
        }],
    };
    let loops = Loops {
        inputs: vec![
            buffer(Ty::Bf16, rows * cols),
            buffer(Ty::Bf16, cols),
            buffer(Ty::Bf16, rows),
        ],
        outputs: vec![buffer(Ty::Bf16, rows * cols)],
        parts: vec![part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let kernel = emit(&loops, TargetSm::Sm103a).expect("emit 2D BF16 fold+then");
    let stmts = kernel.module.kernels[0].body.stmts().expect("parse PTX");
    let immediate_loads = stmts
        .iter()
        .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Load { space: Space::Global, addr, .. }, .. } if addr.offset >= 4096))
        .count();
    let immediate_stores = stmts
        .iter()
        .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, addr, .. }, .. } if addr.offset >= 4096))
        .count();
    assert!(
        immediate_loads >= 3,
        "AHEAD-unrolled vectorized fold/then loads must reuse turn-0 base via immediate offsets (>=4096 B), got {immediate_loads}"
    );
    assert!(
        immediate_stores >= 3,
        "AHEAD-unrolled vectorized then stores must reuse turn-0 base via immediate offsets (>=4096 B), got {immediate_stores}"
    );

    let to_bf16 = |v: f32| {
        let bits = v.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    };
    let from_bf16 = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    // Exact dyadic BF16 inputs whose row sums (~256, -128, 512, 384) and `x * sum + w`
    // stay exact in F32 (order-independent) while `x * sum` dominates `w`.
    let x_vals: Vec<u16> = (0..(rows * cols) as usize)
        .map(|i| to_bf16((((i * 13) % 19) as f32 - 5.0) * 0.0625))
        .collect();
    let w_vals: Vec<u16> = (0..cols as usize)
        .map(|i| to_bf16((((i * 7) % 11) as f32 - 5.0) * 0.25))
        .collect();
    let s_vals: Vec<u16> = [0.5f32, -0.25, 1.0, 0.75].into_iter().map(to_bf16).collect();
    let to_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|b| b.to_le_bytes()).collect() };
    let inputs = vec![to_bytes(&x_vals), to_bytes(&w_vals), to_bytes(&s_vals)];
    for shift in [0u64, 2] {
        let got_bytes = run_shifted(&loops, &inputs, &[shift, shift, 0, shift])[0].clone();
        let got: Vec<u16> = got_bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
        for r in 0..rows as usize {
            let sr = from_bf16(s_vals[r]);
            let mut sum = 0.0f32;
            for c in 0..cols as usize {
                sum += from_bf16(x_vals[r * cols as usize + c]) * sr;
            }
            assert!(sum.abs() > 64.0, "row {r} sum={sum} must dominate w[c]");
            for c in 0..cols as usize {
                let want = from_bf16(x_vals[r * cols as usize + c]) * sum + from_bf16(w_vals[c]);
                let actual = from_bf16(got[r * cols as usize + c]);
                let expected = from_bf16(to_bf16(want));
                assert_eq!(
                    actual, expected,
                    "shift={shift} r={r} c={c}: got {actual} want {expected}"
                );
            }
        }
    }

    // 2. Dynamic `Atom::Start` index varying along the fold axis inside an AHEAD-unrolled fold
    //    must NOT mis-share turn-0 addresses across turns (bit-exact S32 parity).
    let g_cols = 512u64;
    let gather_part = Part {
        dims: vec![rows],
        nodes: vec![
            Node::Const(Ty::S32, 0),
            Node::Held(0),
            load(1, Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, g_cols])),
            Node::Start { of: 2, most: g_cols - 1 },
            load(0, Index::dim(0).times(g_cols as i64).plus(&Index::start(3, g_cols - 1))),
            Node::Binary(Binary::Add, 1, 4),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 6),
        ],
        fold: Some(Fold {
            dims: vec![g_cols],
            inits: vec![0],
            next: vec![5],
            joined: vec![7],
            then: Vec::new(),
            stages: Vec::new(),
        }),
        stores: vec![Store {
            output: 0,
            of: 1,
            at: Index::dim(0),
            when: None,
            by: None,
            unique: false,
        }],
    };
    let gather_loops = Loops {
        inputs: vec![buffer(Ty::S32, rows * g_cols), buffer(Ty::S32, rows * g_cols)],
        outputs: vec![buffer(Ty::S32, rows)],
        parts: vec![gather_part],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let data: Vec<i32> = (0..(rows * g_cols) as i32).map(|i| (i * 17) % 113 - 50).collect();
    let idxs: Vec<i32> = (0..(rows * g_cols) as i32).map(|i| (i * 37 + 13) % (g_cols as i32)).collect();
    let i32_bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let out_bytes = run(&gather_loops, &[i32_bytes(&data), i32_bytes(&idxs)], 0)[0].clone();
    let got_sums: Vec<i32> = out_bytes.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
    for r in 0..rows as usize {
        let want: i32 = (0..g_cols as usize)
            .map(|c| data[r * g_cols as usize + idxs[r * g_cols as usize + c] as usize])
            .sum();
        assert_eq!(got_sums[r], want, "dynamic Start inside AHEAD-unrolled fold row {r}");
    }
}

#[test]
fn wide_shuffle_uses_mov_b64_pack_and_addresses_use_mad_wide_u32() {
    use crate::codegen::inst::{PtxInst, PtxStmt, ScalarOp};

    // 1. 64-bit warp reduction (F64 sum + U64 xor) uses `mov.b64 {lo, hi}` / `mov.b64 dst, {lo, hi}`
    //    pair pack/unpack (0 `shr.u64`/`shl.b64`/`or.b64` shuffle scaffolding) and matches exact math.
    let (rows, cols) = (4u64, 64u64);
    let idx = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
    let fold64 = |slot: usize, ty: Ty, op: Binary| Part {
        dims: vec![rows],
        nodes: vec![
            Node::Const(ty, 0),
            Node::Held(0),
            load(slot, idx.clone()),
            Node::Binary(op, 1, 2),
            Node::Beside(0),
            Node::Binary(op, 1, 4),
        ],
        fold: Some(Fold {
            dims: vec![cols],
            inits: vec![0],
            next: vec![3],
            joined: vec![5],
            then: Vec::new(),
            stages: Vec::new(),
        }),
        stores: vec![Store { output: slot, of: 1, at: Index::dim(0), when: None, by: None, unique: false }],
    };
    let loops = Loops {
        inputs: vec![buffer(Ty::F64, rows * cols), buffer(Ty::U64, rows * cols)],
        outputs: vec![buffer(Ty::F64, rows), buffer(Ty::U64, rows)],
        parts: vec![fold64(0, Ty::F64, Binary::Add), fold64(1, Ty::U64, Binary::Xor)],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    for target in TARGETS {
        let k = emit(&loops, target).unwrap_or_else(|why| panic!("{target:?}: {why:?}"));
        let stmts = k.module.kernels[0].body.stmts().expect("parsed PTX");
        let (mut unpack64, mut pack64, mut mad_wide, mut shift_or_64) = (0usize, 0usize, 0usize, 0usize);
        for stmt in stmts {
            if let PtxStmt::Op { inst, .. } = stmt {
                match inst {
                    PtxInst::Unpack { wide: true, .. } => unpack64 += 1,
                    PtxInst::Pack { wide: true, .. } => pack64 += 1,
                    PtxInst::Scalar { op: ScalarOp::MadWideU32, .. } => mad_wide += 1,
                    PtxInst::Scalar { op: ScalarOp::ShrU64 | ScalarOp::ShlB64 | ScalarOp::OrB64, .. } => {
                        shift_or_64 += 1;
                    }
                    _ => {}
                }
            }
        }
        assert!(unpack64 >= 10 && pack64 >= 10, "{target:?}: expected mov.b64 pair shuffle, got ({unpack64}, {pack64})");
        assert_eq!(shift_or_64, 0, "{target:?}: B64 shuffle must not emit shr.u64/shl.b64/or.b64");
        assert!(mad_wide >= 2, "{target:?}: narrow element addresses must use mad.wide.u32, got {mad_wide}");
    }

    let f64_in: Vec<f64> = (0..(rows * cols) as usize)
        .map(|i| (((i * 19) % 23) as f64 - 11.0) * 0.125)
        .collect();
    let u64_in: Vec<u64> = (0..rows * cols)
        .map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ (i << 33) ^ 0x1234_5678_9abc_def0)
        .collect();
    let f64_bytes: Vec<u8> = f64_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u64_bytes: Vec<u8> = u64_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let got = run(&loops, &[f64_bytes, u64_bytes], 0);
    let got_f64: Vec<f64> = got[0].as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect();
    let got_u64: Vec<u64> = got[1].as_chunks::<8>().0.iter().map(|&c| u64::from_le_bytes(c)).collect();
    for r in 0..rows as usize {
        let want_f64: f64 = f64_in[r * cols as usize..(r + 1) * cols as usize].iter().sum();
        let want_u64: u64 = u64_in[r * cols as usize..(r + 1) * cols as usize].iter().fold(0, |a, &b| a ^ b);
        assert_eq!(got_f64[r].to_bits(), want_f64.to_bits(), "row {r} f64 sum mismatch");
        assert_eq!(got_u64[r], want_u64, "row {r} u64 xor mismatch");
    }
}

#[test]
fn pure_f32_math_and_bf16_f16_fma_emit_zero_f64_with_full_accuracy() {
    use crate::codegen::inst::{PtxInst, PtxStmt, RedOp, ScalarOp};

    let has_f64 = |loops: &Loops| -> bool {
        let k = emit(loops, TargetSm::Sm90a).expect("emit sm_90a");
        k.module.kernels[0].body.stmts().expect("parsed").iter().any(|s| {
            matches!(
                s,
                PtxStmt::Op { inst: PtxInst::Scalar { op, .. }, .. } if is_f64(*op)
            ) || matches!(s, PtxStmt::Op { inst: PtxInst::RedGlobal { op: RedOp::AddF64, .. }, .. })
        })
    };
    let pow2_f32 = |e: i32| -> f32 {
        if e >= -126 {
            f32::from_bits(((e + 127) as u32) << 23)
        } else {
            f32::from_bits(1u32 << (e + 149))
        }
    };
    // Exact single-rounded BF16 FMA oracle: BF16 products fit in 16 <= 53 F64 bits without
    // underflow/overflow, so F64 Knuth TwoSum + round-to-odd avoids double-rounding ties.
    let exact_bf16_fma = |a: u16, b: u16, c: u16| -> Option<u16> {
        let to_f64 = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
        let (af, bf, cf) = (to_f64(a), to_f64(b), to_f64(c));
        let prod = af * bf;
        let sum = prod + cf;
        if sum.is_nan() {
            return None;
        }
        if sum == 0.0 || sum.is_infinite() {
            return Some(half(Ty::Bf16, af.mul_add(bf, cf)));
        }
        let of_c = sum - prod;
        let of_p = sum - of_c;
        let lost = (prod - of_p) + (cf - of_c);
        let odd_sum = if lost != 0.0 && (sum.to_bits() & 1) == 0 {
            let bits = sum.to_bits();
            let adj = if (lost < 0.0) != (sum < 0.0) { bits - 1 } else { bits + 1 };
            f64::from_bits(adj)
        } else {
            sum
        };
        Some(half(Ty::Bf16, odd_sum))
    };

    // 1. BF16 FMA emits hardware `fma.rn.bf16x2` (0 F64 instructions) and matches exact IEEE
    //    single-rounded BF16 FMA across random triples, tie-breaking cases, subnormals, signed zeros,
    //    and inf/NaN.
    let bf16_some = |seed: u32| {
        (0..1024u32).map(move |nth| {
            let bits = (nth.wrapping_add(seed).wrapping_mul(0x9e37_79b9) >> 16) as u16;
            if bits & 0x7f80 == 0x7f80 { bits & 0x807f } else { bits }
        })
    };
    let bf16_edges = [
        (0x3fc0u16, 0x3f83u16, 0x2180u16), // just above tie (0x3fc4.8 + 2^-60) -> 0x3fc5 (f64 double-rounds to 0x3fc4)
        (0x3fc0, 0x3f83, 0xa180),          // just below tie -> 0x3fc4
        (0x3f81, 0x3f81, 0x3b80),
        (0x3f81, 0x3f81, 0xbb80),
        (0x0001, 0x3f80, 0x0001),          // BF16 subnormal
        (0x8000, 0x0000, 0x8000),          // -0 * +0 + (-0) = -0
        (0x0000, 0x0000, 0x0000),          // +0 * +0 + (+0) = +0
        (0x7f80, 0x3f80, 0x3f80),          // +inf * 1 + 1 = +inf
        (0x7f80, 0x0000, 0x3f80),          // +inf * 0 + 1 = NaN
    ];
    let bf16_triples: Vec<(u16, u16, u16)> = bf16_some(3)
        .zip(bf16_some(91))
        .zip(bf16_some(4099))
        .map(|((a, b), c)| (a, b, c))
        .chain(bf16_edges)
        .collect();
    let bf16_n = bf16_triples.len() as u64;
    let bf16_fma_loops = one(
        vec![buffer(Ty::Bf16, bf16_n); 3],
        buffer(Ty::Bf16, bf16_n),
        each(&[bf16_n], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), load(2, Index::dim(0)), Node::Fma(0, 1, 2)]),
    );
    assert!(!has_f64(&bf16_fma_loops), "BF16 FMA must emit zero F64 ops");
    let bf16_k = emit(&bf16_fma_loops, TargetSm::Sm90a).expect("bf16 fma");
    assert!(
        bf16_k.module.kernels[0].body.stmts().expect("parsed").iter().any(|s| matches!(
            s,
            PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::FmaBf16x2, .. }, .. }
        )),
        "BF16 FMA must emit hardware fma.rn.bf16x2"
    );
    let bf16_col = |pick: fn(&(u16, u16, u16)) -> u16| -> Vec<u8> {
        bf16_triples.iter().flat_map(|t| pick(t).to_le_bytes()).collect()
    };
    let bf16_got = run(&bf16_fma_loops, &[bf16_col(|t| t.0), bf16_col(|t| t.1), bf16_col(|t| t.2)], 0);
    for ((a, b, c), got) in bf16_triples.iter().zip(halves(&bf16_got[0])) {
        match exact_bf16_fma(*a, *b, *c) {
            None => assert!(got & 0x7fff > 0x7f80, "expected NaN for {a:#x} * {b:#x} + {c:#x}, got {got:#x}"),
            Some(want) => assert_eq!(got, want, "bf16 fma {a:#x} * {b:#x} + {c:#x}"),
        }
    }

    // 2. BF16 Divide and Power(-1.0) keep `div.full.f32` (never `div.approx.f32`, which flushes
    //    when `|b| > 2^126`), while F16 Divide uses `div.approx.f32` (`|b| <= 65504`).
    let bf16_div = one(
        vec![buffer(Ty::Bf16, 64); 2],
        buffer(Ty::Bf16, 64),
        each(&[64], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Divide, 0, 1)]),
    );
    let bf16_rcp = one(
        vec![buffer(Ty::Bf16, 64)],
        buffer(Ty::Bf16, 64),
        each(
            &[64],
            vec![
                load(0, Index::dim(0)),
                Node::Const(Ty::Bf16, u64::from(f32_to_bf16(-1.0))),
                Node::Binary(Binary::Power, 0, 1),
            ],
        ),
    );
    for loops in [&bf16_div, &bf16_rcp] {
        let k = emit(loops, TargetSm::Sm90a).expect("bf16 div/rcp");
        let stmts = k.module.kernels[0].body.stmts().expect("parsed");
        assert!(
            stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::DivFullF32, .. }, .. }))
                && !stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::DivApproxF32, .. }, .. })),
            "BF16 divide/reciprocal must emit div.full.f32 and never div.approx.f32"
        );
    }
    let f16_div = one(
        vec![buffer(Ty::F16, 64); 2],
        buffer(Ty::F16, 64),
        each(&[64], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Divide, 0, 1)]),
    );
    let f16_rcp = one(
        vec![buffer(Ty::F16, 64)],
        buffer(Ty::F16, 64),
        each(
            &[64],
            vec![
                load(0, Index::dim(0)),
                Node::Const(Ty::F16, u64::from(f32_to_f16(-1.0))),
                Node::Binary(Binary::Power, 0, 1),
            ],
        ),
    );
    for loops in [&f16_div, &f16_rcp] {
        let k = emit(loops, TargetSm::Sm90a).expect("f16 div/rcp");
        let stmts = k.module.kernels[0].body.stmts().expect("parsed");
        assert!(
            stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::DivApproxF32, .. }, .. }))
                && !stmts.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op: ScalarOp::DivFullF32, .. }, .. })),
            "F16 divide/reciprocal must emit div.approx.f32"
        );
    }
    // Single-use 16-bit reciprocal stores must narrow directly without an intermediate narrow+widen round-trip.
    for (loops, narrow_op, div_op) in [
        (&bf16_rcp, ScalarOp::CvtBf16F32, ScalarOp::DivFullF32),
        (&f16_rcp, ScalarOp::CvtF16F32, ScalarOp::DivApproxF32),
    ] {
        let k = emit(loops, TargetSm::Sm90a).expect("half rcp");
        let stmts = k.module.kernels[0].body.stmts().expect("parsed");
        let div_count = stmts
            .iter()
            .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op, .. }, .. } if *op == div_op))
            .count();
        let narrow_count = stmts
            .iter()
            .filter(|s| matches!(s, PtxStmt::Op { inst: PtxInst::Scalar { op, .. }, .. } if *op == narrow_op))
            .count();
        assert_eq!(
            narrow_count, div_count,
            "single-use reciprocal store must emit one narrow per divide (no double-narrow round-trip), got narrow={narrow_count} div={div_count}"
        );
    }

    // 3. F16 FMA emits zero F64 ops (bit-exact parity already checked in `halves_and_single_roundings`).
    let f16_fma_loops = one(
        vec![buffer(Ty::F16, 64); 3],
        buffer(Ty::F16, 64),
        each(&[64], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), load(2, Index::dim(0)), Node::Fma(0, 1, 2)]),
    );
    assert!(!has_f64(&f16_fma_loops), "F16 FMA must emit zero F64 ops");

    // 4. Pure-F32 Cbrt, Atan2, Power, Remainder, Log2 emit zero F64 ops and hold tight ULP bounds
    //    including bit-constructed subnormals (`2^-149..2^-127`), extreme remainder quotients, and
    //    exact powers of two.
    for op in [Unary::Cbrt, Unary::Log2] {
        let loops = one(
            vec![buffer(Ty::F32, 64)],
            buffer(Ty::F32, 64),
            each(&[64], vec![load(0, Index::dim(0)), Node::Unary(op, 0)]),
        );
        assert!(!has_f64(&loops), "{op:?} on F32 must emit zero F64 ops");
    }
    for op in [Binary::Power, Binary::Atan2, Binary::Remainder] {
        let loops = one(
            vec![buffer(Ty::F32, 64); 2],
            buffer(Ty::F32, 64),
            each(&[64], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(op, 0, 1)]),
        );
        assert!(!has_f64(&loops), "{op:?} on F32 must emit zero F64 ops");
    }

    let pow2_vals: Vec<f32> = (-149i32..=127).map(pow2_f32).collect();
    let log2_loops = one(
        vec![buffer(Ty::F32, pow2_vals.len() as u64)],
        buffer(Ty::F32, pow2_vals.len() as u64),
        each(&[pow2_vals.len() as u64], vec![load(0, Index::dim(0)), Node::Unary(Unary::Log2, 0)]),
    );
    let log2_got = run(&log2_loops, &[floats(&pow2_vals)], 0);
    for (e, got) in (-149i32..=127).zip(read(&log2_got[0])) {
        assert_eq!(got, e as f32, "log2(2^{e}) must be exact 0 ULP");
    }
    let cbrt_sub = [
        pow2_f32(-149),
        -pow2_f32(-149),
        pow2_f32(-135),
        -pow2_f32(-128),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let cbrt_loops = one(
        vec![buffer(Ty::F32, cbrt_sub.len() as u64)],
        buffer(Ty::F32, cbrt_sub.len() as u64),
        each(&[cbrt_sub.len() as u64], vec![load(0, Index::dim(0)), Node::Unary(Unary::Cbrt, 0)]),
    );
    let cbrt_got = run(&cbrt_loops, &[floats(&cbrt_sub)], 0);
    for (x, got) in cbrt_sub.iter().zip(read(&cbrt_got[0])) {
        let want = f64::from(*x).cbrt();
        assert!(off(got, want) <= 1, "cbrt({x:e}) got {got:e} want {want:e}");
    }

    let rem_pairs: Vec<(f32, f32)> = vec![
        (f32::MAX, f32::MIN_POSITIVE),
        (f32::MAX, pow2_f32(-149)),
        (-f32::MAX, 3.0),
        (1.0 + f32::EPSILON, pow2_f32(-16) * (1.0 + f32::EPSILON)),
        (1.0, f32::INFINITY),
        (f32::INFINITY, 1.0),
        (1.0, 0.0),
        (-0.0, 1.0),
    ];
    let rem_a: Vec<f32> = rem_pairs.iter().map(|p| p.0).collect();
    let rem_b: Vec<f32> = rem_pairs.iter().map(|p| p.1).collect();
    let rem_loops = one(
        vec![buffer(Ty::F32, rem_pairs.len() as u64); 2],
        buffer(Ty::F32, rem_pairs.len() as u64),
        each(&[rem_pairs.len() as u64], vec![load(0, Index::dim(0)), load(1, Index::dim(0)), Node::Binary(Binary::Remainder, 0, 1)]),
    );
    let rem_got = run(&rem_loops, &[floats(&rem_a), floats(&rem_b)], 0);
    for ((a, b), got) in rem_pairs.iter().zip(read(&rem_got[0])) {
        let want = f64::from(*a) % f64::from(*b);
        assert_eq!(off(got, want), 0, "rem({a:e}, {b:e}) got {got:e} want {want:e}");
    }
}

fn run_emulated_outcome(loops: &Loops, inputs: &[Vec<u8>]) -> numbers::Outcome {
    let kernel = emit(loops, TargetSm::Sm90a).expect("emit sm_90a");
    let mut memory: Vec<Vec<u8>> = inputs.to_vec();
    let mut places: Vec<(&str, Argument)> = Vec::new();
    let names: Vec<String> = (0..inputs.len()).map(|i| format!("in{i}")).collect();
    for (i, _) in inputs.iter().enumerate() {
        places.push((names[i].as_str(), Argument::Buffer { buffer: i, first: 0 }));
    }
    let mut out_names = Vec::new();
    for (nth, output) in loops.outputs.iter().enumerate() {
        let own = loops.in_place.iter().find(|(o, _)| *o == nth).map(|(_, i)| *i);
        let buf = own.unwrap_or_else(|| {
            memory.push(vec![0xa5; (output.count * output.ty.bytes()) as usize]);
            memory.len() - 1
        });
        out_names.push((format!("out{nth}"), buf));
    }
    for (name, buf) in &out_names {
        places.push((name.as_str(), Argument::Buffer { buffer: *buf, first: 0 }));
    }
    numbers::launch(&kernel, &places, memory).expect("emulated run")
}

#[test]
fn partial_warp_fold_cache_and_odd_then_epilogue_vectorize_cleanly() {
    let make_row_norm_like = |ty: Ty, rows: u64, cols: u64, unique_then: bool| -> Loops {
        let fold_idx = Index::ravel(&[Index::dim(0), Index::dim(1)], &[rows, cols]);
        let then_idx = Index::ravel(&[Index::dim(0), Index::dim(2)], &[rows, cols]);
        let nodes = vec![
            Node::Const(Ty::F32, 0),
            Node::Held(0),
            load(0, fold_idx),
            Node::Convert(Ty::F32, 2),
            Node::Binary(Binary::Add, 1, 3),
            Node::Beside(0),
            Node::Binary(Binary::Add, 1, 5),
            load(0, then_idx.clone()),
            Node::Convert(Ty::F32, 7),
            Node::Binary(Binary::Add, 8, 1),
            Node::Convert(ty, 9),
        ];
        let part = Part {
            dims: vec![rows],
            nodes,
            fold: Some(Fold {
                dims: vec![cols],
                inits: vec![0],
                next: vec![4],
                joined: vec![6],
                then: vec![cols],
                stages: Vec::new(),
            }),
            stores: vec![Store {
                output: 0,
                of: 10,
                at: then_idx,
                when: None,
                by: unique_then.then_some(Binary::Add),
                unique: unique_then,
            }],
        };
        let inputs = if unique_then {
            vec![buffer(ty, rows * cols), buffer(ty, rows * cols)]
        } else {
            vec![buffer(ty, rows * cols)]
        };
        Loops {
            inputs,
            outputs: vec![buffer(ty, rows * cols)],
            parts: vec![part],
            in_place: if unique_then { vec![(0, 1)] } else { Vec::new() },
            scalars: Vec::new(),
        }
    };
    // 1. D=384 BF16 (`full_turns=1, tail_lanes=16`): verify EXECUTED global read bytes from `x`
    //    equal `1 * 4 * 384 * 2` (proving `FoldCache` reuse across both full and partial-warp tail
    //    turns; an uncached two-loop implementation reads `2x`), plus aligned & misaligned parity.
    let bf16_384 = make_row_norm_like(Ty::Bf16, 4, 384, false);
    let bf16_in: Vec<u16> = (0..4 * 384).map(|i| half(Ty::Bf16, ((i % 13) as f64 - 6.0) * 0.25)).collect();
    let bf16_bytes: Vec<u8> = bf16_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_384 = run_emulated_outcome(&bf16_384, std::slice::from_ref(&bf16_bytes));
    assert_eq!(
        out_384.buffer_read_bytes.get(&0).copied().unwrap_or(0),
        4 * 384 * 2,
        "D=384 BF16 FoldCache must execute exactly one pass of global reads from x"
    );
    for shift in [0u64, 2] {
        let got = run_shifted(&bf16_384, std::slice::from_ref(&bf16_bytes), &[shift, shift]);
        for r in 0..4 {
            let row = &bf16_in[r * 384..(r + 1) * 384];
            let sum: f32 = row.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).sum();
            let got_row = &halves(&got[0])[r * 384..(r + 1) * 384];
            for (c, (&x, &g)) in row.iter().zip(got_row).enumerate() {
                let want = half(Ty::Bf16, f64::from(f32::from_bits(u32::from(x) << 16) + sum));
                assert_eq!(g, want, "D=384 BF16 shift={shift} ({r},{c})");
            }
        }
    }

    // 2. D=192 F32 (`full_turns=1, tail_lanes=16`, single-pass FoldCache), D=16 F32 (`full_turns=0,
    //    tail_lanes=4`), 1-D odd D=131 F32 (`rest=3`, executed 16B stores), and unique-combine `then`
    //    epilogue (executed 16B stores + aliased read-modify-write parity).
    for (rows, cols, unique_then) in [(3u64, 192u64, false), (2, 16, false), (1, 131, false), (2, 128, true)] {
        let loops = make_row_norm_like(Ty::F32, rows, cols, unique_then);
        let n = (rows * cols) as usize;
        let x: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let seed = if unique_then { 1.5f32 } else { 0.0f32 };
        let inputs = if unique_then {
            vec![floats(&x), floats(&vec![seed; n])]
        } else {
            vec![floats(&x)]
        };
        let outcome = run_emulated_outcome(&loops, &inputs);
        if cols == 192 || cols == 16 {
            assert_eq!(
                outcome.buffer_read_bytes.get(&0).copied().unwrap_or(0),
                rows * cols * 4,
                "D={cols} F32 FoldCache must execute exactly one pass of global reads from x"
            );
        }
        if cols == 131 || unique_then {
            assert!(
                outcome.buffer_store_bytes.get(&1).is_some_and(|w| w.contains(&16)),
                "({rows},{cols},unique={unique_then}) must execute 16B vectorized then stores"
            );
        }
        let got = run(&loops, &inputs, 0);
        let got_f = read(&got[0]);
        for r in 0..rows as usize {
            let row = &x[r * cols as usize..(r + 1) * cols as usize];
            let sum: f32 = row.iter().sum();
            for (c, &xv) in row.iter().enumerate() {
                let want = seed + xv + sum;
                assert!((got_f[r * cols as usize + c] - want).abs() <= 1e-4, "({rows},{cols},unique={unique_then}) ({r},{c})");
            }
        }
    }

    // 3. Multi-dimensional flattened `FoldCache` (preventing `Part::simplify` from collapsing axes
    //    to 1-D by referencing a live head-indexed side buffer `bias[outer_dim]` with distinct
    //    per-head values in every multi-dim fold/then zone):
    //    - 2-D `[4, 64]` fold (with `bias[h]`) -> 1-D `[256]` `then` (F32, upgrading multi-dim fold 8B -> 16B)
    //    - 2-D `[6, 64]` fold (with `bias[h]`) -> 2-D `[6, 64]` `then` (with `bias[h]`, BF16, tail=16)
    //    - 1-D `[256]` fold -> 2-D `[8, 32]` `then` (with `bias[h]`, F32)
    //    All three execute exactly 1 pass of global reads on `x` (`buffer 0`) + 16B stores +
    //    aligned/misaligned parity; a transposed `[4, 64]` fold (`c * 4 + h`) vs linear `[256]`
    //    `then` stays uncached (2x reads on `x`) while preserving exact math.
    let make_nd_fold = |ty: Ty, rows: u64, fold_dims: &[u64], then_dims: &[u64], transpose_fold: bool| -> Loops {
        let total: u64 = fold_dims.iter().product();
        assert_eq!(total, then_dims.iter().product::<u64>());
        let fold_counters: Vec<Index> = (1..1 + fold_dims.len()).map(Index::dim).collect();
        let fold_local = if transpose_fold {
            assert_eq!(fold_dims.len(), 2);
            Index::ravel(&[fold_counters[1].clone(), fold_counters[0].clone()], &[fold_dims[1], fold_dims[0]])
        } else {
            Index::ravel(&fold_counters, fold_dims)
        };
        let fold_idx = Index::dim(0).times(total as i64).plus(&fold_local);
        let then_start = 1 + fold_dims.len();
        let then_counters: Vec<Index> = (then_start..then_start + then_dims.len()).map(Index::dim).collect();
        let then_idx = Index::dim(0).times(total as i64).plus(&Index::ravel(&then_counters, then_dims));
        let fold_heads = (fold_dims.len() > 1).then_some(fold_dims[0]);
        let then_heads = (then_dims.len() > 1).then_some(then_dims[0]);
        let bias_len = fold_heads.or(then_heads).unwrap_or(1);
        let mut nodes = vec![
            Node::Const(Ty::F32, 0), // 0: init
            Node::Held(0),           // 1: acc
            Node::Load { input: 0, at: fold_idx }, // 2: x_fold
            Node::Convert(Ty::F32, 2),             // 3: x_fold_f32
        ];
        let fold_term = if fold_heads.is_some() {
            let b = nodes.len();
            nodes.push(Node::Load { input: 1, at: Index::dim(1) });
            let sum_b = nodes.len();
            nodes.push(Node::Binary(Binary::Add, 3, b));
            sum_b
        } else {
            3
        };
        let next_node = nodes.len();
        nodes.push(Node::Binary(Binary::Add, 1, fold_term));
        let beside = nodes.len();
        nodes.push(Node::Beside(0));
        let joined_node = nodes.len();
        nodes.push(Node::Binary(Binary::Add, 1, beside));
        let then_x = nodes.len();
        nodes.push(Node::Load { input: 0, at: then_idx.clone() });
        let then_xf = nodes.len();
        nodes.push(Node::Convert(Ty::F32, then_x));
        let mut then_val = nodes.len();
        nodes.push(Node::Binary(Binary::Add, then_xf, 1));
        if then_heads.is_some() {
            let tb = nodes.len();
            nodes.push(Node::Load { input: 1, at: Index::dim(then_start) });
            let added = nodes.len();
            nodes.push(Node::Binary(Binary::Add, then_val, tb));
            then_val = added;
        }
        let out_val = nodes.len();
        nodes.push(Node::Convert(ty, then_val));
        Loops {
            inputs: vec![buffer(ty, rows * total), buffer(Ty::F32, bias_len)],
            outputs: vec![buffer(ty, rows * total)],
            parts: vec![Part {
                dims: vec![rows],
                nodes,
                fold: Some(Fold {
                    dims: fold_dims.to_vec(),
                    inits: vec![0],
                    next: vec![next_node],
                    joined: vec![joined_node],
                    then: then_dims.to_vec(),
                    stages: Vec::new(),
                }),
                stores: vec![Store::new(0, then_idx, out_val)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };
    for (ty, rows, fold_dims, then_dims, transpose_fold) in [
        (Ty::F32, 3u64, &[4u64, 64][..], &[256u64][..], false),
        (Ty::F32, 3, &[8, 32], &[256], false),
        (Ty::Bf16, 2, &[6, 64], &[6, 64], false),
        (Ty::F32, 3, &[256], &[8, 32], false),
        (Ty::F32, 2, &[4, 64], &[256], true),
    ] {
        let total: u64 = fold_dims.iter().product();
        let fold_heads = (fold_dims.len() > 1).then_some(fold_dims[0] as usize);
        let then_heads = (then_dims.len() > 1).then_some(then_dims[0] as usize);
        let bias_len = fold_heads.or(then_heads).unwrap_or(1);
        let bias_vals: Vec<f32> = (0..bias_len).map(|h| (h as f32 + 1.0) * 0.125).collect();
        let loops = make_nd_fold(ty, rows, fold_dims, then_dims, transpose_fold);
        // Confirm `Part::simplify` retains the multi-dim extents before PTX emission.
        let mut simplified = loops.parts[0].clone();
        simplified.simplify();
        let sf = simplified.fold.as_ref().expect("simplified fold");
        assert_eq!(sf.dims, fold_dims, "fold dims must stay uncollapsed");
        assert_eq!(sf.then, then_dims, "then dims must stay uncollapsed");
        let n = (rows * total) as usize;
        let (in_bytes, vals_f32): (Vec<u8>, Vec<f32>) = if ty == Ty::Bf16 {
            let h: Vec<u16> = (0..n).map(|i| half(Ty::Bf16, ((i % 13) as f64 - 6.0) * 0.25)).collect();
            let b: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            let f: Vec<f32> = h.iter().map(|&v| f32::from_bits(u32::from(v) << 16)).collect();
            (b, f)
        } else {
            let f: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            (floats(&f), f)
        };
        let inputs = vec![in_bytes, floats(&bias_vals)];
        let outcome = run_emulated_outcome(&loops, &inputs);
        let read_bytes = outcome.buffer_read_bytes.get(&0).copied().unwrap_or(0);
        let one_pass = rows * total * ty.bytes();
        if transpose_fold {
            assert_eq!(
                read_bytes,
                2 * one_pass,
                "transposed multi-dim fold vs linear then must stay uncached (2 passes)"
            );
        } else {
            assert_eq!(
                read_bytes,
                one_pass,
                "multi-dim FoldCache ({ty:?} {fold_dims:?} -> {then_dims:?}) must execute 1 pass of global reads on x"
            );
            assert!(
                outcome.buffer_store_bytes.get(&2).is_some_and(|w| w.contains(&16)),
                "multi-dim FoldCache ({ty:?} {fold_dims:?} -> {then_dims:?}) must execute 16B stores"
            );
        }
        let shift_odd = ty.bytes();
        for shift in [0u64, shift_odd] {
            let got = run_shifted(&loops, &inputs, &[shift, 0, shift]);
            for r in 0..rows as usize {
                let row = &vals_f32[r * total as usize..(r + 1) * total as usize];
                let fold_bias_sum: f32 = if let Some(fh) = fold_heads {
                    let inner = total as usize / fh;
                    bias_vals.iter().map(|&b| b * inner as f32).sum()
                } else {
                    0.0
                };
                let sum: f32 = row.iter().sum::<f32>() + fold_bias_sum;
                let then_inner = then_heads.map_or(total as usize, |th| total as usize / th);
                if ty == Ty::Bf16 {
                    let got_row = &halves(&got[0])[r * total as usize..(r + 1) * total as usize];
                    for (c, (&xv, &g)) in row.iter().zip(got_row).enumerate() {
                        let tb = if then_heads.is_some() { bias_vals[c / then_inner] } else { 0.0 };
                        let want = half(Ty::Bf16, f64::from(xv + sum + tb));
                        assert_eq!(g, want, "nd {fold_dims:?}->{then_dims:?} shift={shift} ({r},{c})");
                    }
                } else {
                    let got_row = &read(&got[0])[r * total as usize..(r + 1) * total as usize];
                    for (c, (&xv, &g)) in row.iter().zip(got_row).enumerate() {
                        let tb = if then_heads.is_some() { bias_vals[c / then_inner] } else { 0.0 };
                        assert!((g - (xv + sum + tb)).abs() <= 1e-4, "nd {fold_dims:?}->{then_dims:?} shift={shift} ({r},{c})");
                    }
                }
            }
        }
    }

    // 4. Genuine 3-axis `[2, 2, 64]` fold (both outer axes referenced by distinct live bias loads
    //    so `Part::simplify` keeps all 3 axes separate) -> 1-D `[256]` `then` (F32): verifies
    //    `chained_unravel` rejoins `128*(f/64/2) + 64*((f/64)%2) + (f%64)` -> `f` for 1-pass reads.
    {
        let (rows, total) = (2u64, 256u64);
        let fold_dims = [2u64, 2, 64];
        let fold_idx = Index::dim(0)
            .times(total as i64)
            .plus(&Index::ravel(&[Index::dim(1), Index::dim(2), Index::dim(3)], &fold_dims));
        let then_idx = Index::dim(0).times(total as i64).plus(&Index::dim(4));
        let nodes = vec![
            Node::Const(Ty::F32, 0),                 // 0: init
            Node::Held(0),                           // 1: acc
            Node::Load { input: 0, at: fold_idx },   // 2: x
            Node::Load { input: 1, at: Index::dim(1) }, // 3: b0[d1]
            Node::Load { input: 2, at: Index::dim(2) }, // 4: b1[d2]
            Node::Binary(Binary::Add, 2, 3),         // 5
            Node::Binary(Binary::Add, 5, 4),         // 6
            Node::Binary(Binary::Add, 1, 6),         // 7: next
            Node::Beside(0),                         // 8
            Node::Binary(Binary::Add, 1, 8),         // 9: joined
            Node::Load { input: 0, at: then_idx.clone() }, // 10: then x
            Node::Binary(Binary::Add, 10, 1),        // 11: out
        ];
        let loops3 = Loops {
            inputs: vec![buffer(Ty::F32, rows * total), buffer(Ty::F32, 2), buffer(Ty::F32, 2)],
            outputs: vec![buffer(Ty::F32, rows * total)],
            parts: vec![Part {
                dims: vec![rows],
                nodes,
                fold: Some(Fold {
                    dims: fold_dims.to_vec(),
                    inits: vec![0],
                    next: vec![7],
                    joined: vec![9],
                    then: vec![total],
                    stages: Vec::new(),
                }),
                stores: vec![Store::new(0, then_idx, 11)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let mut simp3 = loops3.parts[0].clone();
        simp3.simplify();
        assert_eq!(simp3.fold.as_ref().expect("3d fold").dims, fold_dims, "all 3 fold axes must stay separate");
        let x: Vec<f32> = (0..(rows * total) as usize).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let b0 = [0.25f32, 0.75];
        let b1 = [0.125f32, 0.375];
        let inputs = vec![floats(&x), floats(&b0), floats(&b1)];
        let out3 = run_emulated_outcome(&loops3, &inputs);
        assert_eq!(
            out3.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * total * 4,
            "3-axis [2,2,64] -> [256] FoldCache must execute exactly 1 pass of global reads on x"
        );
        let bias_sum = (b0[0] + b0[1] + b1[0] + b1[1]) * 128.0;
        for shift in [0u64, 4] {
            let got = run_shifted(&loops3, &inputs, &[shift, 0, 0, shift]);
            let got_f = read(&got[0]);
            for r in 0..rows as usize {
                let row = &x[r * 256..(r + 1) * 256];
                let sum: f32 = row.iter().sum::<f32>() + bias_sum;
                for c in 0..256 {
                    assert!((got_f[r * 256 + c] - (row[c] + sum)).abs() <= 1e-4, "3d shift={shift} ({r},{c})");
                }
            }
        }
    }
}

#[test]
fn chained_multi_stage_fold_caches_one_pass_for_softmax_layernorm_and_variance() {
    let make_max_sumexp_loops = |rows: u64, cols: u64, with_then: bool| -> Loops {
        let fold_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let then_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
        let mut nodes = vec![
            Node::Const(Ty::F32, u64::from(f32::NEG_INFINITY.to_bits())), // 0: max init
            Node::Const(Ty::F32, 0),                                       // 1: sum init
            Node::Held(0),                                                 // 2: max acc / result
            Node::Held(1),                                                 // 3: sum acc / result
            Node::Load { input: 0, at: fold_idx },                         // 4: x_fold
            Node::Binary(Binary::Maximum, 2, 4),                           // 5: max next
            Node::Binary(Binary::Subtract, 4, 2),                          // 6: x - max (stage 1)
            Node::Unary(Unary::Exp, 6),                                    // 7: exp(x - max)
            Node::Binary(Binary::Add, 3, 7),                               // 8: sum next
            Node::Beside(0),                                               // 9
            Node::Binary(Binary::Maximum, 2, 9),                           // 10: max join
            Node::Beside(1),                                               // 11
            Node::Binary(Binary::Add, 3, 11),                              // 12: sum join
        ];
        let (out_elems, then, store) = if with_then {
            nodes.extend([
                Node::Load { input: 0, at: then_idx.clone() }, // 13: x_then
                Node::Binary(Binary::Subtract, 13, 2),         // 14: x - max
                Node::Unary(Unary::Exp, 14),                   // 15: exp(x - max)
                Node::Binary(Binary::Divide, 15, 3),           // 16: prob
            ]);
            (rows * cols, vec![cols], Store::new(0, then_idx, 16))
        } else {
            nodes.extend([
                Node::Unary(Unary::Log, 3),       // 13: log(sum_exp)
                Node::Binary(Binary::Add, 13, 2), // 14: log(sum_exp) + max
            ]);
            (rows, Vec::new(), Store::new(0, Index::dim(0), 14))
        };
        Loops {
            inputs: vec![buffer(Ty::F32, rows * cols)],
            outputs: vec![buffer(Ty::F32, out_elems)],
            parts: vec![Part {
                dims: vec![rows],
                nodes,
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 1],
                    next: vec![5, 8],
                    joined: vec![10, 12],
                    then,
                    stages: vec![1, 2],
                }),
                stores: vec![store],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };

    // 1. 1-launch F32 Softmax (`max -> sum_exp -> div`) across both full-warp (`256`, 2 full turns)
    //    and partial-warp tail (`320` = 80 vectors of 4 = 2 full turns + `tail_lanes = 16`): proves
    //    `FoldCache` executes exactly 1 pass of global HBM reads across all 3 passes (Stage 0 max +
    //    Stage 1 sum_exp + then div) with 16B stores and aligned/misaligned float64 parity.
    for (rows, cols) in [(4u64, 256u64), (3, 320)] {
        let sm = make_max_sumexp_loops(rows, cols, true);
        let x: Vec<f32> = (0..(rows * cols) as usize).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
        let bytes = floats(&x);
        let out = run_emulated_outcome(&sm, std::slice::from_ref(&bytes));
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 4,
            "1-launch F32 Softmax ({rows}x{cols}) must execute exactly 1 pass of global reads on x"
        );
        assert!(out.buffer_store_bytes.get(&1).is_some_and(|w| w.contains(&16)));
        for shift in [0u64, 4] {
            let got = run_shifted(&sm, std::slice::from_ref(&bytes), &[shift, shift]);
            let got_f = read(&got[0]);
            for r in 0..rows as usize {
                let row = &x[r * cols as usize..(r + 1) * cols as usize];
                let max = row.iter().copied().fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
                let exps: Vec<f64> = row.iter().map(|&v| (f64::from(v) - max).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for (c, &e) in exps.iter().enumerate() {
                    let want = (e / sum) as f32;
                    let g = got_f[r * cols as usize + c];
                    assert!((g - want).abs() <= 1e-4, "softmax ({rows}x{cols}) shift={shift} ({r},{c}): {g} vs {want}");
                }
            }
        }
    }

    // 2. 1-launch BF16 LayerNorm (`mean -> var -> norm` with lane-0 saved `mean` + `var` stores):
    //    proves 1x HBM read of BF16 `x`, hoisted `mean = Held(0) / C` before Stage 1, and exact
    //    saved `(mean, var)` + BF16 output across aligned and misaligned buffers.
    {
        let (rows, cols) = (4u64, 256u64);
        let inv_c = 1.0f32 / cols as f32;
        let eps = 1e-5f32;
        let fold_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let then_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
        let nodes = vec![
            Node::Const(Ty::F32, 0),                             // 0: sum init
            Node::Const(Ty::F32, u64::from(inv_c.to_bits())),    // 1: 1/C
            Node::Const(Ty::F32, u64::from(eps.to_bits())),      // 2: eps
            Node::Held(0),                                       // 3: sum_x
            Node::Held(1),                                       // 4: sum_sq
            Node::Load { input: 0, at: fold_idx },               // 5: x_bf16
            Node::Convert(Ty::F32, 5),                           // 6: x_f32
            Node::Binary(Binary::Add, 3, 6),                     // 7: stage 0 next (sum_x)
            Node::Binary(Binary::Multiply, 3, 1),                // 8: mean = Held(0) * inv_c (hoisted!)
            Node::Binary(Binary::Subtract, 6, 8),                // 9: centered = x_f32 - mean
            Node::Binary(Binary::Multiply, 9, 9),                // 10: centered^2
            Node::Binary(Binary::Add, 4, 10),                    // 11: stage 1 next (sum_sq)
            Node::Beside(0),                                     // 12
            Node::Binary(Binary::Add, 3, 12),                    // 13: stage 0 join
            Node::Beside(1),                                     // 14
            Node::Binary(Binary::Add, 4, 14),                    // 15: stage 1 join
            Node::Binary(Binary::Multiply, 4, 1),                // 16: var = Held(1) * inv_c
            Node::Binary(Binary::Add, 16, 2),                    // 17: var + eps
            Node::Unary(Unary::Rsqrt, 17),                       // 18: rstd
            Node::Load { input: 0, at: then_idx.clone() },       // 19: x_then_bf16
            Node::Convert(Ty::F32, 19),                          // 20: x_then_f32
            Node::Binary(Binary::Subtract, 20, 8),               // 21: x - mean
            Node::Binary(Binary::Multiply, 21, 18),              // 22: (x - mean) * rstd
            Node::Convert(Ty::Bf16, 22),                         // 23: y_bf16
        ];
        let ln = Loops {
            inputs: vec![buffer(Ty::Bf16, rows * cols)],
            outputs: vec![buffer(Ty::Bf16, rows * cols), buffer(Ty::F32, rows), buffer(Ty::F32, rows)],
            parts: vec![Part {
                dims: vec![rows],
                nodes,
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 0],
                    next: vec![7, 11],
                    joined: vec![13, 15],
                    then: vec![cols],
                    stages: vec![1, 2],
                }),
                stores: vec![
                    Store::new(0, then_idx, 23),
                    Store::new(1, Index::dim(0), 8),
                    Store::new(2, Index::dim(0), 16),
                ],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let x_h: Vec<u16> = (0..(rows * cols) as usize).map(|i| half(Ty::Bf16, ((i % 17) as f64 - 8.0) * 0.25)).collect();
        let x_b: Vec<u8> = x_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_emulated_outcome(&ln, std::slice::from_ref(&x_b));
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 2,
            "1-launch BF16 LayerNorm must execute exactly 1 pass of global reads on x"
        );
        for shift in [0u64, 2] {
            let got = run_shifted(&ln, std::slice::from_ref(&x_b), &[shift, shift, 0, 0]);
            let got_y = halves(&got[0]);
            let got_mean = read(&got[1]);
            let got_var = read(&got[2]);
            for r in 0..rows as usize {
                let row: Vec<f64> = x_h[r * 256..(r + 1) * 256]
                    .iter()
                    .map(|&b| f64::from(f32::from_bits(u32::from(b) << 16)))
                    .collect();
                let mean: f64 = row.iter().sum::<f64>() / 256.0;
                let var: f64 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 256.0;
                let rstd = (var + f64::from(eps)).recip().sqrt();
                assert!((f64::from(got_mean[r]) - mean).abs() <= 1e-4, "ln mean shift={shift} r={r}");
                assert!((f64::from(got_var[r]) - var).abs() <= 1e-4, "ln var shift={shift} r={r}");
                for c in 0..256 {
                    let g_bits = got_y[r * 256 + c];
                    let w_bits = half(Ty::Bf16, (row[c] - mean) * rstd);
                    let ord = |b: u16| if b & 0x7fff == 0 { 0 } else if b & 0x8000 != 0 { -((b & 0x7fff) as i32) } else { b as i32 };
                    assert!(
                        ord(g_bits).abs_diff(ord(w_bits)) <= 1,
                        "ln y shift={shift} ({r},{c}): 0x{g_bits:04x} vs 0x{w_bits:04x}"
                    );
                }
            }
        }
    }

    let make_variance_loops = |dims: Vec<u64>, k_len: u64, fold_idx: Index, out_idx: Index, warp: bool| -> Loops {
        let mut nodes = vec![
            Node::Const(Ty::F32, 0),
            Node::Const(Ty::F32, u64::from((1.0f32 / k_len as f32).to_bits())),
            Node::Held(0),
            Node::Held(1),
            Node::Load { input: 0, at: fold_idx },
            Node::Binary(Binary::Add, 2, 4),
            Node::Binary(Binary::Multiply, 2, 1),
            Node::Binary(Binary::Subtract, 4, 6),
            Node::Binary(Binary::Multiply, 7, 7),
            Node::Binary(Binary::Add, 3, 8),
        ];
        let joined = if warp {
            nodes.extend([
                Node::Beside(0),
                Node::Binary(Binary::Add, 2, 10),
                Node::Beside(1),
                Node::Binary(Binary::Add, 3, 12),
            ]);
            vec![11, 13]
        } else {
            Vec::new()
        };
        let var_node = nodes.len();
        nodes.push(Node::Binary(Binary::Multiply, 3, 1));
        let out_elems: u64 = dims.iter().product();
        Loops {
            inputs: vec![buffer(Ty::F32, out_elems * k_len)],
            outputs: vec![buffer(Ty::F32, out_elems)],
            parts: vec![Part {
                dims,
                nodes,
                fold: Some(Fold {
                    dims: vec![k_len],
                    inits: vec![0, 0],
                    next: vec![5, 9],
                    joined,
                    then: Vec::new(),
                    stages: vec![1, 2],
                }),
                stores: vec![Store::new(0, out_idx, var_node)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };

    // 3. Standalone 2-pass variance (`mean -> var`, EMPTY `then = []`): proves `FoldCache` fires
    //    from Stage 0 -> Stage 1 even without a `then` epilogue (1 pass of global reads on x).
    {
        let (rows, cols) = (4u64, 256u64);
        let fold_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let var_only = make_variance_loops(vec![rows], cols, fold_idx, Index::dim(0), true);
        let x: Vec<f32> = (0..(rows * cols) as usize).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
        let bytes = floats(&x);
        let out = run_emulated_outcome(&var_only, std::slice::from_ref(&bytes));
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 4,
            "standalone 2-pass variance (empty then) must execute 1 pass of global reads on x"
        );
        let got = read(&run(&var_only, &[bytes], 0)[0]);
        for r in 0..rows as usize {
            let row = &x[r * 256..(r + 1) * 256];
            let mean: f32 = row.iter().sum::<f32>() / 256.0;
            let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 256.0;
            assert!((got[r] - var).abs() <= 1e-4, "var r={r}: {} vs {var}", got[r]);
        }
    }

    // 4. Genuine 3-stage warp-shared chain (`stages: [1, 2, 3]`) with a Stage-1 hoisted indirect
    //    load (`table[r, Start(Held(0))]`) shared across all 4 vector lanes of Stage 1 and Stage 2:
    //    proves `FoldCache` reads `x` exactly once across all 4 logical passes, and stage-aware
    //    `needs_of` reads `table` exactly once per warp thread per row (`rows * 32 * 4` bytes)
    //    rather than reloading on lanes 1..3 of every turn.
    {
        let (rows, cols, tab_cols) = (4u64, 256u64, 16u64);
        let inv_c = 1.0f32 / cols as f32;
        let eps = 1e-5f32;
        let fold_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let then_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
        let tab_idx = Index::dim(0).times(tab_cols as i64).plus(&Index::start(7, tab_cols - 1));
        let nodes = vec![
            Node::Const(Ty::F32, 0),                             // 0: sum init
            Node::Const(Ty::F32, u64::from(inv_c.to_bits())),    // 1: 1/C
            Node::Const(Ty::F32, u64::from(eps.to_bits())),      // 2: eps
            Node::Held(0),                                       // 3: sum_x (Stage 0)
            Node::Held(1),                                       // 4: sum_sq (Stage 1)
            Node::Held(2),                                       // 5: sum_norm (Stage 2)
            Node::Convert(Ty::S32, 3),                           // 6: floor/trunc(sum_x) in [0..15]
            Node::Start { of: 6, most: tab_cols - 1 },           // 7: table offset from Stage 0
            Node::Load { input: 1, at: tab_idx },                // 8: hoisted indirect load table[r, idx]
            Node::Load { input: 0, at: fold_idx },               // 9: x_fold
            Node::Binary(Binary::Add, 3, 9),                     // 10: Stage 0 next
            Node::Binary(Binary::Multiply, 3, 1),                // 11: mean = Held(0) * inv_c
            Node::Binary(Binary::Add, 11, 8),                    // 12: shift = mean + bias (hoisted!)
            Node::Binary(Binary::Subtract, 9, 12),               // 13: x - shift
            Node::Binary(Binary::Multiply, 13, 13),              // 14: (x - shift)^2
            Node::Binary(Binary::Add, 4, 14),                    // 15: Stage 1 next
            Node::Binary(Binary::Multiply, 4, 1),                // 16: var = Held(1) * inv_c
            Node::Binary(Binary::Add, 16, 2),                    // 17: var + eps
            Node::Unary(Unary::Rsqrt, 17),                       // 18: rstd (hoisted before Stage 2!)
            Node::Binary(Binary::Multiply, 13, 18),              // 19: (x - shift) * rstd (reuses hoisted shift!)
            Node::Binary(Binary::Add, 5, 19),                    // 20: Stage 2 next
            Node::Beside(0),                                     // 21
            Node::Binary(Binary::Add, 3, 21),                    // 22: Stage 0 join
            Node::Beside(1),                                     // 23
            Node::Binary(Binary::Add, 4, 23),                    // 24: Stage 1 join
            Node::Beside(2),                                     // 25
            Node::Binary(Binary::Add, 5, 25),                    // 26: Stage 2 join
            Node::Load { input: 0, at: then_idx.clone() },       // 27: x_then (cached!)
            Node::Binary(Binary::Multiply, 27, 18),              // 28: x * rstd
            Node::Binary(Binary::Multiply, 5, 1),                // 29: avg_norm = Held(2) * inv_c
            Node::Binary(Binary::Add, 28, 29),                   // 30: y = x * rstd + avg_norm
        ];
        let chain3 = Loops {
            inputs: vec![buffer(Ty::F32, rows * cols), buffer(Ty::F32, rows * tab_cols)],
            outputs: vec![buffer(Ty::F32, rows * cols)],
            parts: vec![Part {
                dims: vec![rows],
                nodes,
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 0, 0],
                    next: vec![10, 15, 20],
                    joined: vec![22, 24, 26],
                    then: vec![cols],
                    stages: vec![1, 2, 3],
                }),
                stores: vec![Store::new(0, then_idx, 30)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let x: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| {
                let r = i / cols as usize;
                let c = i % cols as usize;
                ((r * 3 + (c % 7)) as f32 + 0.5) * 0.004
            })
            .collect();
        let table: Vec<f32> = (0..(rows * tab_cols) as usize).map(|i| ((i % 11) as f32 - 5.0) * 0.125).collect();
        let x_bytes = floats(&x);
        let tab_bytes = floats(&table);
        let out = run_emulated_outcome(&chain3, &[x_bytes.clone(), tab_bytes.clone()]);
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 4,
            "3-stage chain must read x exactly once across Stage 0, Stage 1, Stage 2, and then"
        );
        assert_eq!(
            out.buffer_read_bytes.get(&1).copied().unwrap_or(0),
            rows * 32 * 4,
            "hoisted Stage-1 indirect load must execute once per warp thread (not per lane/turn)"
        );
        for shift in [0u64, 4] {
            let got = run_shifted(&chain3, &[x_bytes.clone(), tab_bytes.clone()], &[shift, 0, shift]);
            let got_f = read(&got[0]);
            for r in 0..rows as usize {
                let row = &x[r * cols as usize..(r + 1) * cols as usize];
                let sum_x: f64 = row.iter().map(|&v| f64::from(v)).sum();
                let idx = (sum_x as i32).clamp(0, (tab_cols - 1) as i32) as usize;
                let bias = f64::from(table[r * tab_cols as usize + idx]);
                let shift_val = sum_x / cols as f64 + bias;
                let var: f64 = row.iter().map(|&v| (f64::from(v) - shift_val).powi(2)).sum::<f64>() / cols as f64;
                let rstd = (var + f64::from(eps)).recip().sqrt();
                let avg_norm: f64 = row.iter().map(|&v| (f64::from(v) - shift_val) * rstd).sum::<f64>() / cols as f64;
                for (c, &rv) in row.iter().enumerate() {
                    let want = (f64::from(rv) * rstd + avg_norm) as f32;
                    assert!(
                        (got_f[r * cols as usize + c] - want).abs() <= 1e-4,
                        "3-stage shift={shift} ({r},{c}): {} vs {want}",
                        got_f[r * cols as usize + c]
                    );
                }
            }
        }
    }

    // 5. Outer-column vectorized 2-stage fold (`self.folds == false`, `lanes = 4` along outer
    //    columns): proves completed Stage-0 `Held(0)` retains per-column variation across vector
    //    lanes `0..4`, and `write_phases` accounts for multi-stage fold turns identically to `write`.
    {
        let (rows, k_len, cols) = (4u64, 8u64, 16u64);
        let fold_idx = Index::dim(0)
            .times((k_len * cols) as i64)
            .plus(&Index::dim(2).times(cols as i64))
            .plus(&Index::dim(1));
        let out_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let col_var = make_variance_loops(vec![rows, cols], k_len, fold_idx, out_idx, false);
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm90 facts");
        let device = Parallelism {
            resident: 16,
            multiprocessors: 1,
            stream: None,
            sums: false,
            ..Parallelism::of(&facts).expect("sm90 parallelism")
        };
        let written = write::write(&col_var, &facts, device).expect("write col_var");
        assert_eq!(written.steps, rows * (cols / 4), "must vectorize 4 wide along outer columns");
        assert_eq!(written.turns, 4 * k_len * 2, "write must count both fold stages across 4 lanes");
        let phases = Phases {
            phases: vec![col_var.clone()],
            bound: vec![vec![None]],
        };
        let phase_written = write::write_phases(&phases, &facts, device).expect("write_phases col_var");
        assert_eq!(phase_written.turns, written.turns, "write_phases must share multi-stage turn bound");
        let buffers = Buffers { inputs: &col_var.inputs, outputs: &col_var.outputs, in_place: &[], initial: &[], scalars: &[] };
        let kernel =
            certified(Emitter::Loops, written, &buffers, (BLOCK, 0), facts, LoopsLaunch::default()).expect("certify col_var");
        let x: Vec<f32> = (0..(rows * k_len * cols) as usize).map(|i| ((i * 13) % 29) as f32 - 14.0).collect();
        let x_bytes = floats(&x);
        for shift in [0usize, 4] {
            let arguments = vec![
                ("in0", Argument::Buffer { buffer: 0, first: shift }),
                ("out0", Argument::Buffer { buffer: 1, first: shift }),
            ];
            let shifted = vec![
                [vec![0xa5; shift], x_bytes.clone()].concat(),
                vec![0xa5; shift + (rows * cols * 4) as usize],
            ];
            let outcome = numbers::launch(&kernel, &arguments, shifted).unwrap_or_else(|why| panic!("{why}"));
            if shift == 0 {
                assert!(outcome.buffer_store_bytes.get(&1).is_some_and(|w| w.contains(&16)));
            }
            let got = read(&outcome.buffers[1][shift..]);
            for r in 0..rows as usize {
                for c in 0..cols as usize {
                    let mean: f64 = (0..k_len as usize)
                        .map(|k| f64::from(x[(r * k_len as usize + k) * cols as usize + c]))
                        .sum::<f64>()
                        / k_len as f64;
                    let var: f64 = (0..k_len as usize)
                        .map(|k| (f64::from(x[(r * k_len as usize + k) * cols as usize + c]) - mean).powi(2))
                        .sum::<f64>()
                        / k_len as f64;
                    assert!(
                        (f64::from(got[r * cols as usize + c]) - var).abs() <= 1e-4,
                        "outer-col shift={shift} ({r},{c}): {} vs {var}",
                        got[r * cols as usize + c]
                    );
                }
            }
        }
    }

    // 6. Malformed multi-stage `Fold::stages` rejections:
    let fold_idx = Index::dim(0).times(64).plus(&Index::dim(1));
    let check_bad = |nodes: Vec<Node>, fold: Fold, msg: &str| {
        let loops = Loops {
            inputs: vec![buffer(Ty::F32, 64)],
            outputs: vec![buffer(Ty::F32, 1)],
            parts: vec![Part {
                dims: vec![1],
                nodes,
                fold: Some(fold),
                stores: vec![Store::new(0, Index::dim(0), 2)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        assert!(emit(&loops, TargetSm::Sm90a).is_err(), "{msg}");
    };
    let base_nodes = vec![
        Node::Const(Ty::F32, 0),              // 0
        Node::Load { input: 0, at: fold_idx }, // 1
        Node::Held(0),                        // 2
        Node::Held(1),                        // 3
        Node::Binary(Binary::Add, 2, 1),      // 4: s0 ok
        Node::Binary(Binary::Add, 3, 1),      // 5: s1 ok
        Node::Beside(0),                      // 6
        Node::Beside(1),                      // 7
        Node::Binary(Binary::Add, 2, 6),      // 8: j0 ok
        Node::Binary(Binary::Add, 3, 7),      // 9: j1 ok
        Node::Binary(Binary::Add, 2, 3),      // 10: reads Held(1)!
        Node::Binary(Binary::Add, 3, 6),      // 11: reads Beside(0)!
    ];
    // (a) Non-covering stages `[1]` for 2 accumulators.
    check_bad(
        base_nodes.clone(),
        Fold { dims: vec![64], inits: vec![0, 0], next: vec![4, 5], joined: vec![8, 9], then: Vec::new(), stages: vec![1] },
        "non-covering stage boundaries must fail",
    );
    // (b) Stage 0 `next` reads Stage 1 `Held(1)`.
    check_bad(
        base_nodes.clone(),
        Fold { dims: vec![64], inits: vec![0, 0], next: vec![10, 5], joined: vec![8, 9], then: Vec::new(), stages: vec![1, 2] },
        "stage 0 reading stage 1 Held must fail",
    );
    // (c) Same-stage sibling init: node 4 (`Held(1) + 0`) precedes `Held(2)` (node 5), so
    //     `Part::types()` passes (proven by valid 3-stage `[1, 2, 3]`), while grouping `{1, 2}`
    //     into one stage `[1, 3]` must be rejected by the stage-isolation init check.
    let sib_nodes = vec![
        Node::Const(Ty::F32, 0),                              // 0
        Node::Load { input: 0, at: Index::dim(0).times(64).plus(&Index::dim(1)) }, // 1
        Node::Held(0),                                        // 2
        Node::Held(1),                                        // 3
        Node::Binary(Binary::Add, 3, 0),                      // 4: init for Held(2), reads Held(1)
        Node::Held(2),                                        // 5: inits[2] == 4 < 5 (types() OK!)
        Node::Binary(Binary::Add, 2, 1),                      // 6: next 0
        Node::Binary(Binary::Add, 3, 1),                      // 7: next 1
        Node::Binary(Binary::Add, 5, 1),                      // 8: next 2
        Node::Beside(0),                                      // 9
        Node::Beside(1),                                      // 10
        Node::Beside(2),                                      // 11
        Node::Binary(Binary::Add, 2, 9),                      // 12: join 0
        Node::Binary(Binary::Add, 3, 10),                     // 13: join 1
        Node::Binary(Binary::Add, 5, 11),                     // 14: join 2
    ];
    let valid_3stage = Loops {
        inputs: vec![buffer(Ty::F32, 64)],
        outputs: vec![buffer(Ty::F32, 1)],
        parts: vec![Part {
            dims: vec![1],
            nodes: sib_nodes.clone(),
            fold: Some(Fold {
                dims: vec![64],
                inits: vec![0, 0, 4],
                next: vec![6, 7, 8],
                joined: vec![12, 13, 14],
                then: Vec::new(),
                stages: vec![1, 2, 3],
            }),
            stores: vec![Store::new(0, Index::dim(0), 5)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    assert!(emit(&valid_3stage, TargetSm::Sm90a).is_ok(), "3-stage init reading earlier stage Held(1) must pass");
    check_bad(
        sib_nodes,
        Fold {
            dims: vec![64],
            inits: vec![0, 0, 4],
            next: vec![6, 7, 8],
            joined: vec![12, 13, 14],
            then: Vec::new(),
            stages: vec![1, 3],
        },
        "stage 1 init reading same-stage sibling Held(1) must fail",
    );
    // (d) Stage 1 `joined` reads Stage 0 `Beside(0)`.
    check_bad(
        base_nodes,
        Fold { dims: vec![64], inits: vec![0, 0], next: vec![4, 5], joined: vec![8, 11], then: Vec::new(), stages: vec![1, 2] },
        "stage 1 joined reading stage 0 Beside(0) must fail",
    );

    // 7. Masked Softmax (`max(x)` -> `sum(exp(x - max) * mask)` -> `exp(x - max) * mask / sum`):
    //    Stage-1 `FoldCache` load promotion caches BOTH `x` (recorded in Stage 0) and `mask`
    //    (recorded in Stage 1, replayed in `then`) within the 16-reg `Sm90a` cache budget for both
    //    full-warp (`256`, 8+8=16 regs) and partial-warp tail (`192`, `tail_lanes = 16`, 8+8=16
    //    regs), and gracefully keeps Stage-0 `x` cached (12 regs) while spilling `mask` (24 > 16)
    //    at `320` (2 full turns + `tail_lanes = 16`).
    for (rows, cols, mask_fits) in [(4u64, 256u64, true), (3, 192, true), (3, 320, false)] {
        let fold_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let then_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
        let nodes = vec![
            Node::Const(Ty::F32, u64::from(f32::NEG_INFINITY.to_bits())), // 0: max init
            Node::Const(Ty::F32, 0),                                       // 1: sum init
            Node::Held(0),                                                 // 2: max
            Node::Held(1),                                                 // 3: sum
            Node::Load { input: 0, at: fold_idx.clone() },                 // 4: x_fold (stage 0)
            Node::Binary(Binary::Maximum, 2, 4),                           // 5: max next
            Node::Load { input: 1, at: fold_idx },                         // 6: mask_fold (stage 1!)
            Node::Binary(Binary::Subtract, 4, 2),                          // 7: x - max
            Node::Unary(Unary::Exp, 7),                                    // 8: exp(x - max)
            Node::Binary(Binary::Multiply, 8, 6),                          // 9: w = exp * mask
            Node::Binary(Binary::Add, 3, 9),                               // 10: sum next
            Node::Beside(0),                                               // 11
            Node::Binary(Binary::Maximum, 2, 11),                          // 12: max join
            Node::Beside(1),                                               // 13
            Node::Binary(Binary::Add, 3, 13),                              // 14: sum join
            Node::Load { input: 0, at: then_idx.clone() },                 // 15: x_then (cached s0)
            Node::Load { input: 1, at: then_idx.clone() },                 // 16: mask_then (cached s1)
            Node::Binary(Binary::Subtract, 15, 2),                         // 17: x - max
            Node::Unary(Unary::Exp, 17),                                   // 18: exp(x - max)
            Node::Binary(Binary::Multiply, 18, 16),                        // 19: w_then
            Node::Binary(Binary::Divide, 19, 3),                           // 20: prob
        ];
        let msm = Loops {
            inputs: vec![buffer(Ty::F32, rows * cols), buffer(Ty::F32, rows * cols)],
            outputs: vec![buffer(Ty::F32, rows * cols)],
            parts: vec![Part {
                dims: vec![rows],
                nodes,
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 1],
                    next: vec![5, 10],
                    joined: vec![12, 14],
                    then: vec![cols],
                    stages: vec![1, 2],
                }),
                stores: vec![Store::new(0, then_idx, 20)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let x: Vec<f32> = (0..(rows * cols) as usize).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
        let mask: Vec<f32> = (0..(rows * cols) as usize).map(|i| if i % 5 == 0 { 0.25 } else { 1.0 }).collect();
        let xb = floats(&x);
        let mb = floats(&mask);
        let out = run_emulated_outcome(&msm, &[xb.clone(), mb.clone()]);
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 4,
            "masked softmax ({rows}x{cols}) must read x exactly once"
        );
        assert_eq!(
            out.buffer_read_bytes.get(&1).copied().unwrap_or(0),
            rows * cols * 4 * if mask_fits { 1 } else { 2 },
            "masked softmax ({rows}x{cols}, mask_fits={mask_fits}) mask global read pass count mismatch"
        );
        for shift in [0u64, 4] {
            let got = run_shifted(&msm, &[xb.clone(), mb.clone()], &[shift, shift, shift]);
            let got_f = read(&got[0]);
            for r in 0..rows as usize {
                let start = r * cols as usize;
                let end = start + cols as usize;
                let row_max = x[start..end].iter().copied().fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
                let numer: Vec<f64> = x[start..end]
                    .iter()
                    .zip(&mask[start..end])
                    .map(|(&xv, &mv)| (f64::from(xv) - row_max).exp() * f64::from(mv))
                    .collect();
                let denom: f64 = numer.iter().sum();
                for (c, &num) in numer.iter().enumerate() {
                    let want = (num / denom) as f32;
                    assert!(
                        (got_f[start + c] - want).abs() <= 1e-4,
                        "masked softmax ({rows}x{cols}) shift={shift} ({r},{c}): {} vs {want}",
                        got_f[start + c]
                    );
                }
            }
        }
    }

    // 8. Multi-stage `Part::together` via `Loops::beside`: two independent 2-stage folds sharing `x`
    //    (`mean -> var` and `max -> log_sum_exp`) interleave into 1 `Part` (`stages == [2, 4]`) and
    //    read `x` from HBM once across all 4 reduction passes.
    {
        let (rows, cols) = (4u64, 256u64);
        let fold_idx = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let var_loops = make_variance_loops(vec![rows], cols, fold_idx, Index::dim(0), true);
        let lse_loops = make_max_sumexp_loops(rows, cols, false);
        let merged = var_loops.clone().beside(lse_loops.clone(), &[0]);
        assert_eq!(merged.parts.len(), 1, "two 2-stage folds sharing x must merge into 1 Part");
        assert_eq!(
            merged.parts[0].fold.as_ref().map(|f| f.stages.as_slice()),
            Some([2usize, 4].as_slice()),
            "merged 2-stage parts must interleave into stages [2, 4]"
        );
        let x: Vec<f32> = (0..(rows * cols) as usize).map(|i| ((i % 15) as f32 - 7.0) * 0.25).collect();
        let xb = floats(&x);
        let out = run_emulated_outcome(&merged, std::slice::from_ref(&xb));
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 4,
            "merged multi-stage folds must read shared x from HBM once"
        );
        let got = run(&merged, &[xb], 0);
        let (got_var, got_lse) = (read(&got[0]), read(&got[1]));
        for r in 0..rows as usize {
            let row = &x[r * cols as usize..(r + 1) * cols as usize];
            let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
            let var: f64 = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / cols as f64;
            let mx: f64 = row.iter().copied().fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
            let lse: f64 = mx + row.iter().map(|&v| (f64::from(v) - mx).exp()).sum::<f64>().ln();
            assert!((f64::from(got_var[r]) - var).abs() <= 1e-4, "merged var r={r}");
            assert!((f64::from(got_lse[r]) - lse).abs() <= 1e-4, "merged lse r={r}");
        }
        // Malformed 2-stage inputs to `beside` (missing `next` entry or out-of-range `Held`) must
        // neither panic nor silently repair into `Const(0)` — they remain malformed until `emit`.
        let mut missing_next = var_loops.clone();
        missing_next.parts[0].fold.as_mut().unwrap().next.pop();
        let bad_missing = missing_next.beside(lse_loops.clone(), &[0]);
        assert!(emit(&bad_missing, TargetSm::Sm90a).is_err(), "missing next in beside must remain malformed");
        let mut bad_held = var_loops;
        bad_held.parts[0].nodes.push(Node::Held(9));
        let bad_oob = bad_held.beside(lse_loops, &[0]);
        assert!(emit(&bad_oob, TargetSm::Sm90a).is_err(), "out-of-range Held in beside must remain malformed");

        // 9. Multi-stage warp-shared fold inside single-block `Phases` (`dims: []`, 256-wide
        //    vectorized fold feeding a dependent second phase): proves unified `shared_steps`
        //    emits one `fold_end` (`shfl.sync`) per stage after the vector/scalar merge so
        //    `audit_protocol` passes on aligned `Phases`, executes 1x global read via `FoldCache`,
        //    and preserves nonzero-mean Stage-0 `Held(0)` into Stage 1 and Phase 2.
        let p_cols = 256u64;
        let phase_var = make_variance_loops(Vec::new(), p_cols, Index::dim(0), Index::default(), true);
        let phase_double = Loops {
            inputs: vec![buffer(Ty::F32, 1)],
            outputs: vec![buffer(Ty::F32, 1)],
            parts: vec![each(&[1], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)])],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let phase_kernel = emit_phases(
            &Phases { phases: vec![phase_var, phase_double], bound: vec![vec![None], vec![Some((0, 0))]] },
            TargetSm::Sm100a,
        )
        .expect("2-stage warp-shared fold in Phases must pass audit_protocol");
        let p_in: Vec<f32> = (0..p_cols as usize).map(|i| (i % 13) as f32 + 1.5).collect();
        let p_args = vec![
            ("in0", Argument::Buffer { buffer: 0, first: 0 }),
            ("out0", Argument::Buffer { buffer: 1, first: 0 }),
            ("out1", Argument::Buffer { buffer: 2, first: 0 }),
        ];
        let p_out = numbers::launch(&phase_kernel, &p_args, vec![floats(&p_in), vec![0u8; 4], vec![0u8; 4]])
            .expect("emulate 2-stage warp fold in Phases");
        assert_eq!(
            p_out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            p_cols * 4,
            "2-stage warp fold in Phases must run vectorized shared_steps + FoldCache (1x read)"
        );
        let p_mean: f64 = p_in.iter().map(|&v| f64::from(v)).sum::<f64>() / p_cols as f64;
        let p_want: f64 = p_in.iter().map(|&v| (f64::from(v) - p_mean).powi(2)).sum::<f64>() / p_cols as f64;
        assert!((f64::from(read(&p_out.buffers[1])[0]) - p_want).abs() <= 1e-4);
        assert!((f64::from(read(&p_out.buffers[2])[0]) - 2.0 * p_want).abs() <= 1e-4);
    }
}

#[test]
fn cta_wide_block_cooperative_fold_unlocks_fold_cache_and_passes_protocol_audit() {
    let make_sum_part = |rows: u64, cols: u64, input: usize, output: usize| -> Part {
        let fold_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        Part {
            dims: vec![rows],
            nodes: vec![
                Node::Const(Ty::F32, 0),
                Node::Held(0),
                Node::Load { input, at: fold_at },
                Node::Binary(Binary::Add, 1, 2),
                Node::Beside(0),
                Node::Binary(Binary::Add, 1, 4),
            ],
            fold: Some(Fold {
                dims: vec![cols],
                inits: vec![0],
                next: vec![3],
                joined: vec![5],
                then: Vec::new(),
                stages: Vec::new(),
            }),
            stores: vec![Store::new(output, Index::dim(0), 1)],
        }
    };

    // 1. 2-stage F32 LayerNorm (`mean -> var -> norm`) at D=2048 (`8 KiB/row`):
    //    Exceeds 1-warp FoldCache budget by 4x, but CTA-wide block fold (`256` threads = 8 warps)
    //    cuts turns to `2` (`8` regs <= `16`), reading `x` exactly 1x from HBM across all 3 passes
    //    with exact parity at both aligned (`shift=0`) and misaligned (`shift=4`) addresses.
    {
        let (rows, cols) = (2u64, 2048u64);
        let fold_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let then_at = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
        let ln = Loops {
            inputs: vec![buffer(Ty::F32, rows * cols)],
            outputs: vec![buffer(Ty::F32, rows * cols)],
            parts: vec![Part {
                dims: vec![rows],
                nodes: vec![
                    Node::Const(Ty::F32, 0.0f32.to_bits() as u64),
                    Node::Const(Ty::F32, (1.0 / cols as f32).to_bits() as u64),
                    Node::Const(Ty::F32, 1e-5f32.to_bits() as u64),
                    Node::Held(0),
                    Node::Held(1),
                    Node::Load { input: 0, at: fold_at },
                    Node::Binary(Binary::Add, 3, 5),
                    Node::Binary(Binary::Multiply, 3, 1),
                    Node::Binary(Binary::Subtract, 5, 7),
                    Node::Binary(Binary::Multiply, 8, 8),
                    Node::Binary(Binary::Add, 4, 9),
                    Node::Beside(0),
                    Node::Binary(Binary::Add, 3, 11),
                    Node::Beside(1),
                    Node::Binary(Binary::Add, 4, 13),
                    Node::Binary(Binary::Multiply, 4, 1),
                    Node::Binary(Binary::Add, 15, 2),
                    Node::Unary(Unary::Rsqrt, 16),
                    Node::Load { input: 0, at: then_at.clone() },
                    Node::Binary(Binary::Subtract, 18, 7),
                    Node::Binary(Binary::Multiply, 19, 17),
                ],
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 0],
                    next: vec![6, 10],
                    joined: vec![12, 14],
                    then: vec![cols],
                    stages: vec![1, 2],
                }),
                stores: vec![Store::new(0, then_at, 20)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let kernel = emit(&ln, TargetSm::Sm100a).expect("emit D=2048 F32 block-fold LayerNorm");
        assert_eq!(kernel.formal_abi.required_block, [256, 1, 1]);
        assert_eq!(kernel.formal_abi.grid_rules[0], GridDimRule::Fixed(rows as u32));
        assert_eq!(kernel.formal_abi.smem_bytes, 80, "1-acc/stage CTA join needs 80 B SMEM");
        let x: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (((i * 7) % 29) as f32 - 14.0) * 0.25 + (i / cols as usize) as f32)
            .collect();
        let xb = floats(&x);
        let out = run_emulated_outcome(&ln, std::slice::from_ref(&xb));
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 4,
            "CTA-wide block fold must fit D=2048 F32 LayerNorm in FoldCache (1x HBM read)"
        );
        for shift in [0u64, 4] {
            let got = read(&run_shifted(&ln, std::slice::from_ref(&xb), &[shift, shift])[0]);
            for r in 0..rows as usize {
                let row = &x[r * cols as usize..(r + 1) * cols as usize];
                let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
                let var: f64 = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / cols as f64;
                let rstd = (var + 1e-5).sqrt().recip();
                for (c, &v) in row.iter().enumerate() {
                    let want = ((f64::from(v) - mean) * rstd) as f32;
                    assert!(
                        (got[r * cols as usize + c] - want).abs() <= 1e-4,
                        "D=2048 block LayerNorm shift={shift} ({r},{c}): {} vs {want}",
                        got[r * cols as usize + c]
                    );
                }
            }
        }
    }

    // 2. Partial-CTA tail `FoldCache` (`D=3072` BF16 Softmax: `full_turns=1, tail_lanes=128`):
    //    Verifies `else_tail` zero-init + 2-stage CTA join + 1x HBM read + aligned/misaligned parity.
    {
        let (rows, cols) = (2u64, 3072u64);
        let fold_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let then_at = Index::dim(0).times(cols as i64).plus(&Index::dim(2));
        let sm = Loops {
            inputs: vec![buffer(Ty::Bf16, rows * cols)],
            outputs: vec![buffer(Ty::Bf16, rows * cols)],
            parts: vec![Part {
                dims: vec![rows],
                nodes: vec![
                    Node::Const(Ty::F32, f32::NEG_INFINITY.to_bits() as u64),
                    Node::Const(Ty::F32, 0.0f32.to_bits() as u64),
                    Node::Held(0),
                    Node::Held(1),
                    Node::Load { input: 0, at: fold_at },
                    Node::Convert(Ty::F32, 4),
                    Node::Binary(Binary::Maximum, 2, 5),
                    Node::Binary(Binary::Subtract, 5, 2),
                    Node::Unary(Unary::Exp, 7),
                    Node::Binary(Binary::Add, 3, 8),
                    Node::Beside(0),
                    Node::Binary(Binary::Maximum, 2, 10),
                    Node::Beside(1),
                    Node::Binary(Binary::Add, 3, 12),
                    Node::Load { input: 0, at: then_at.clone() },
                    Node::Convert(Ty::F32, 14),
                    Node::Binary(Binary::Subtract, 15, 2),
                    Node::Unary(Unary::Exp, 16),
                    Node::Binary(Binary::Divide, 17, 3),
                    Node::Convert(Ty::Bf16, 18),
                ],
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 1],
                    next: vec![6, 9],
                    joined: vec![11, 13],
                    then: vec![cols],
                    stages: vec![1, 2],
                }),
                stores: vec![Store::new(0, then_at, 19)],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let kernel = emit(&sm, TargetSm::Sm103a).expect("emit D=3072 BF16 block-fold Softmax");
        assert_eq!(kernel.formal_abi.required_block, [256, 1, 1]);
        assert_eq!(kernel.formal_abi.grid_rules[0], GridDimRule::Fixed(rows as u32));
        assert_eq!(kernel.formal_abi.smem_bytes, 80);
        let raw_bf16: Vec<u16> = (0..(rows * cols) as usize)
            .map(|i| f32_to_bf16((((i * 11) % 31) as f32 - 15.0) * 0.25))
            .collect();
        let xb: Vec<u8> = raw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = run_emulated_outcome(&sm, std::slice::from_ref(&xb));
        assert_eq!(
            out.buffer_read_bytes.get(&0).copied().unwrap_or(0),
            rows * cols * 2,
            "partial-CTA tail D=3072 BF16 Softmax must fit in FoldCache (1x HBM read)"
        );
        for shift in [0u64, 2] {
            let got_bytes = &run_shifted(&sm, std::slice::from_ref(&xb), &[shift, shift])[0];
            let got_u16: Vec<u16> = got_bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
            for r in 0..rows as usize {
                let row: Vec<f64> = raw_bf16[r * cols as usize..(r + 1) * cols as usize]
                    .iter()
                    .map(|&b| f64::from(f32::from_bits(u32::from(b) << 16)))
                    .collect();
                let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = row.iter().map(|&v| (v - mx).exp()).collect();
                let denom: f64 = exps.iter().sum();
                let bf16_order = |b: u16| -> i32 {
                    if b & 0x7fff == 0 {
                        0
                    } else if b & 0x8000 != 0 {
                        -(i32::from(b & 0x7fff))
                    } else {
                        i32::from(b)
                    }
                };
                for (c, &e) in exps.iter().enumerate() {
                    let got_b = got_u16[r * cols as usize + c];
                    let want_b = f32_to_bf16((e / denom) as f32);
                    let ulps = (bf16_order(got_b) - bf16_order(want_b)).abs();
                    assert!(
                        ulps <= 1,
                        "D=3072 BF16 block Softmax shift={shift} ({r},{c}): got {got_b:#06x} vs want {want_b:#06x} ({ulps} ULPs)"
                    );
                }
            }
        }
    }

    // 3. Mixed-bank `(F32, S64, Pred)` tuple block fold at D=1024 F32 (`argmax` with lowest-index
    //    tie-breaking + `any_gt_half: Pred`): exercises `b32`, `b64`, and `Pred` SMEM slots
    //    simultaneously inside one 8-warp CTA join (`smem_bytes == 224`).
    {
        let (rows, cols) = (2u64, 1024u64);
        let fold_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        let tuple_fold = Loops {
            inputs: vec![buffer(Ty::F32, rows * cols)],
            outputs: vec![buffer(Ty::F32, rows), buffer(Ty::S64, rows), buffer(Ty::Pred, rows)],
            parts: vec![Part {
                dims: vec![rows],
                nodes: vec![
                    Node::Const(Ty::F32, f32::NEG_INFINITY.to_bits() as u64),
                    Node::Const(Ty::S64, i64::MAX as u64),
                    Node::Const(Ty::Pred, 0),
                    Node::Const(Ty::F32, 0.5f32.to_bits() as u64),
                    Node::Held(0),
                    Node::Held(1),
                    Node::Held(2),
                    Node::Load { input: 0, at: fold_at },
                    Node::Count(Index::dim(1)),
                    Node::Compare(Compare::Gt, 7, 4),
                    Node::Compare(Compare::Eq, 7, 4),
                    Node::Compare(Compare::Lt, 8, 5),
                    Node::Binary(Binary::And, 10, 11),
                    Node::Binary(Binary::Or, 9, 12),
                    Node::Select(13, 7, 4),
                    Node::Select(13, 8, 5),
                    Node::Compare(Compare::Gt, 7, 3),
                    Node::Binary(Binary::Or, 6, 16),
                    Node::Beside(0),
                    Node::Beside(1),
                    Node::Beside(2),
                    Node::Compare(Compare::Gt, 18, 4),
                    Node::Compare(Compare::Eq, 18, 4),
                    Node::Compare(Compare::Lt, 19, 5),
                    Node::Binary(Binary::And, 22, 23),
                    Node::Binary(Binary::Or, 21, 24),
                    Node::Select(25, 18, 4),
                    Node::Select(25, 19, 5),
                    Node::Binary(Binary::Or, 6, 20),
                ],
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0, 1, 2],
                    next: vec![14, 15, 17],
                    joined: vec![26, 27, 28],
                    then: Vec::new(),
                    stages: Vec::new(),
                }),
                stores: vec![
                    Store::new(0, Index::dim(0), 4),
                    Store::new(1, Index::dim(0), 5),
                    Store::new(2, Index::dim(0), 6),
                ],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let kernel = emit(&tuple_fold, TargetSm::Sm90a).expect("emit mixed-bank CTA block fold");
        assert_eq!(kernel.formal_abi.required_block, [256, 1, 1]);
        assert_eq!(kernel.formal_abi.smem_bytes, 224, "3-acc CTA join needs 224 B SMEM");
        let mut x = vec![-2.0f32; (rows * cols) as usize];
        // Row 0: tied max `3.25` in warp 3 (idx 391) and warp 7 (idx 903) -> must pick 391, any=true.
        x[391] = 3.25;
        x[903] = 3.25;
        // Row 1: all <= 0.25 with unique max in warp 5 (idx 647) -> must pick 647, any=false.
        x[cols as usize + 647] = 0.25;
        let got = run(&tuple_fold, &[floats(&x)], 0);
        assert_eq!(read(&got[0]), vec![3.25, 0.25]);
        let got_idx: Vec<i64> = got[1].as_chunks::<8>().0.iter().map(|&c| i64::from_le_bytes(c)).collect();
        assert_eq!(got_idx, vec![391, 647]);
        assert_eq!(got[2], vec![1, 0]);
    }

    // 4. Genuine vectorized `rest > 0` CTA-wide block fold + `then` (`lanes = 4`, `whole = 256`,
    //    `rest = 1 / 2`) over a single aligned row of exact length `cols` (0 unwritten padding
    //    bytes) with a distinct sentinel at `cols - 1`, verified at both `shift = 0` and `shift = 4`.
    for cols in [1025u64, 1026u64] {
        let lp = Loops {
            inputs: vec![buffer(Ty::F32, cols)],
            outputs: vec![buffer(Ty::F32, 1), buffer(Ty::F32, cols)],
            parts: vec![Part {
                dims: Vec::new(),
                nodes: vec![
                    Node::Const(Ty::F32, 0),
                    Node::Held(0),
                    Node::Load { input: 0, at: Index::dim(0) },
                    Node::Binary(Binary::Add, 1, 2),
                    Node::Beside(0),
                    Node::Binary(Binary::Add, 1, 4),
                    Node::Load { input: 0, at: Index::dim(1) },
                    Node::Binary(Binary::Add, 6, 1),
                ],
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0],
                    next: vec![3],
                    joined: vec![5],
                    then: vec![cols],
                    stages: Vec::new(),
                }),
                stores: vec![
                    Store::new(0, Index::default(), 1),
                    Store::new(1, Index::dim(1), 7),
                ],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let kernel = emit(&lp, TargetSm::Sm100a).expect("emit rest>0 CTA block fold+then");
        assert_eq!(kernel.formal_abi.required_block, [256, 1, 1]);
        assert_eq!(kernel.formal_abi.smem_bytes, 80);
        let mut x: Vec<f32> = (0..cols as usize).map(|c| ((c % 7) as f32) * 0.25).collect();
        x[cols as usize - 1] = 17.5;
        let want_sum: f32 = x.iter().sum();
        let xb = floats(&x);
        for shift in [0u64, 4] {
            let got = run_shifted(&lp, std::slice::from_ref(&xb), &[shift, 0, shift]);
            assert!((read(&got[0])[0] - want_sum).abs() <= 1e-3, "cols={cols} shift={shift} sum");
            let got_out = read(&got[1]);
            for (c, &v) in x.iter().enumerate() {
                let actual = got_out[c];
                let expected = v + want_sum;
                assert!(
                    (actual - expected).abs() <= 1e-3,
                    "cols={cols} shift={shift} c={c}: {actual} vs {expected}"
                );
            }
        }
    }

    // 5. Multi-part `Loops` mixing a 1-warp fold (`[1, 64]`) and a CTA-wide block fold (`[2, 1024]`)
    //    in BOTH part orders: `laid_out` aligns the block-fold part onto whole `BLOCK` CTA
    //    boundaries so non-block CTAs never enter `bar.sync 0`, passing `audit_protocol` and parity.
    for block_first in [false, true] {
        let small = make_sum_part(1, 64, 0, 0);
        let wide = make_sum_part(2, 1024, 1, 1);
        let mixed = Loops {
            inputs: vec![buffer(Ty::F32, 64), buffer(Ty::F32, 2 * 1024)],
            outputs: vec![buffer(Ty::F32, 1), buffer(Ty::F32, 2)],
            parts: if block_first { vec![wide, small] } else { vec![small, wide] },
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let kernel = emit(&mixed, TargetSm::Sm90a).expect("emit mixed warp+block multipart Loops");
        assert_eq!(kernel.formal_abi.required_block, [256, 1, 1]);
        assert_eq!(kernel.formal_abi.grid_rules[0], GridDimRule::Fixed(3));
        assert_eq!(kernel.formal_abi.smem_bytes, 80);
        let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5).collect();
        let b: Vec<f32> = (0..2048).map(|i| ((i % 11) as f32) * 0.25).collect();
        let got = run(&mixed, &[floats(&a), floats(&b)], 0);
        assert!((read(&got[0])[0] - a.iter().sum::<f32>()).abs() <= 1e-3);
        let got_b = read(&got[1]);
        assert!((got_b[0] - b[..1024].iter().sum::<f32>()).abs() <= 1e-3);
        assert!((got_b[1] - b[1024..].iter().sum::<f32>()).abs() <= 1e-3);
    }

    // 6. Single-block `Phases` with a D=1024 F32 fold keeps `allow_cta = false` (`smem_bytes == 0`)
    //    while the exact same standalone `Loops` uses CTA-wide block fold (`smem_bytes == 80`).
    {
        let wide_1row = Loops {
            inputs: vec![buffer(Ty::F32, 1024)],
            outputs: vec![buffer(Ty::F32, 1)],
            parts: vec![make_sum_part(1, 1024, 0, 0)],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let standalone = emit(&wide_1row, TargetSm::Sm100a).expect("emit standalone 1x1024 block fold");
        assert_eq!(standalone.formal_abi.smem_bytes, 80);
        assert_eq!(standalone.formal_abi.required_block, [256, 1, 1]);
        let phase2 = Loops {
            inputs: vec![buffer(Ty::F32, 1)],
            outputs: vec![buffer(Ty::F32, 1)],
            parts: vec![each(&[1], vec![load(0, Index::dim(0)), Node::Binary(Binary::Add, 0, 0)])],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        let ph_kernel = emit_phases(
            &Phases { phases: vec![wide_1row, phase2], bound: vec![vec![None], vec![Some((0, 0))]] },
            TargetSm::Sm100a,
        )
        .expect("emit Phases with D=1024 fold");
        assert_eq!(ph_kernel.formal_abi.smem_bytes, 0, "Phases must disable CTA block-fold SMEM");
        let x: Vec<f32> = (0..1024).map(|i| ((i % 9) as f32) * 0.25).collect();
        let want: f32 = x.iter().sum();
        let p_args = vec![
            ("in0", Argument::Buffer { buffer: 0, first: 0 }),
            ("out0", Argument::Buffer { buffer: 1, first: 0 }),
            ("out1", Argument::Buffer { buffer: 2, first: 0 }),
        ];
        let p_out = numbers::launch(&ph_kernel, &p_args, vec![floats(&x), vec![0u8; 4], vec![0u8; 4]])
            .expect("emulate Phases with D=1024 fold");
        assert!((read(&p_out.buffers[1])[0] - want).abs() <= 1e-3);
        assert!((read(&p_out.buffers[2])[0] - 2.0 * want).abs() <= 1e-3);
    }
}

fn build_moe_combine_loops(rows: u64, tokens: u64, cols: u64, k: u64, mask_sentinels: bool) -> Loops {
    let at_tk = Index::ravel(&[Index::dim(0), Index::dim(2)], &[tokens, k]);
    let at_out = Index::ravel(&[Index::dim(0), Index::dim(1)], &[tokens, cols]);
    let at_exp = Index::start(3, rows - 1).times(cols as i64).plus(&Index::dim(1));
    let mut nodes = vec![
        Node::Const(Ty::F32, 0.0f32.to_bits() as u64), // 0: 0.0f32
        Node::Held(0),                                 // 1: acc
        Node::Load { input: 1, at: at_tk.clone() },    // 2: idx (s32)
        Node::Start { of: 2, most: rows - 1 },         // 3: clamped idx
        Node::Load { input: 0, at: at_exp },           // 4: expert bf16
        Node::Convert(Ty::F32, 4),                     // 5: widen bf16->f32
    ];
    let term_src = if mask_sentinels {
        nodes.push(Node::Const(Ty::S32, rows));        // 6: limit
        nodes.push(Node::Compare(Compare::Lt, 2, 6));  // 7: idx < rows
        nodes.push(Node::Select(7, 5, 0));             // 8: select(in_bounds, expert_f32, 0.0)
        8
    } else {
        5
    };
    let w_id = nodes.len();
    nodes.push(Node::Load { input: 2, at: at_tk });
    let prod_id = nodes.len();
    nodes.push(Node::Binary(Binary::Multiply, term_src, w_id));
    let acc_next = nodes.len();
    nodes.push(Node::Binary(Binary::Add, 1, prod_id));
    let out_id = nodes.len();
    nodes.push(Node::Convert(Ty::Bf16, 1));
    Loops {
        inputs: vec![
            buffer(Ty::Bf16, rows * cols),
            buffer(Ty::S32, tokens * k),
            buffer(Ty::F32, tokens * k),
        ],
        outputs: vec![buffer(Ty::Bf16, tokens * cols)],
        parts: vec![Part {
            dims: vec![tokens, cols],
            nodes,
            fold: Some(Fold {
                dims: vec![k],
                inits: vec![0],
                next: vec![acc_next],
                joined: Vec::new(),
                then: Vec::new(),
                stages: Vec::new(),
            }),
            stores: vec![Store::new(0, at_out, out_id)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    }
}

fn run_moe_combine_check(
    kernel: &GeneratedKernel,
    (rows, tokens, cols, k): (u64, u64, u64, u64),
    experts_u16: &[u16],
    idx_vals: &[i32],
    w_vals: &[f32],
    mask_sentinels: bool,
) -> numbers::Outcome {
    let from_bf16 = |b: u16| f32::from_bits(u32::from(b) << 16);
    let experts_bytes: Vec<u8> = experts_u16.iter().flat_map(|b| b.to_le_bytes()).collect();
    let idx_bytes: Vec<u8> = idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let args = vec![
        ("in0", Argument::Buffer { buffer: 0, first: 0 }),
        ("in1", Argument::Buffer { buffer: 1, first: 0 }),
        ("in2", Argument::Buffer { buffer: 2, first: 0 }),
        ("out0", Argument::Buffer { buffer: 3, first: 0 }),
    ];
    let out = numbers::launch(
        kernel,
        &args,
        vec![experts_bytes, idx_bytes, w_bytes, vec![0u8; (tokens * cols * 2) as usize]],
    )
    .expect("emulate MoE top-k combine");
    let got_u16: Vec<u16> = out.buffers[3].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    for t in 0..tokens as usize {
        for d in 0..cols as usize {
            let mut acc = 0.0f32;
            for e in 0..k as usize {
                let raw_i = idx_vals[t * k as usize + e];
                if !mask_sentinels || raw_i < rows as i32 {
                    let row = raw_i.clamp(0, rows as i32 - 1) as usize;
                    acc += from_bf16(experts_u16[row * cols as usize + d]) * w_vals[t * k as usize + e];
                }
            }
            let want_bits = f32_to_bf16(acc);
            let got_bits = got_u16[t * cols as usize + d];
            assert_eq!(got_bits, want_bits, "k={k} token={t} col={d}");
        }
    }
    out
}

fn count_v4_global_loads(kernel: &GeneratedKernel) -> (usize, usize, usize) {
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};
    use crate::codegen::ir::PtxType;

    let mut predicated_v4 = 0usize;
    let mut unpredicated_v4 = 0usize;
    let mut level0_before_first_v4 = 0usize;
    for stmt in kernel.module.kernels[0].body.stmts().expect("parsed PTX statements") {
        if let PtxStmt::Op {
            guard,
            inst: PtxInst::Load { space: Space::Global, ty: PtxType::B32, dst, .. },
        } = stmt
        {
            if dst.len() == 4 {
                if guard.is_some() {
                    predicated_v4 += 1;
                } else {
                    unpredicated_v4 += 1;
                }
            } else if dst.len() == 1 && predicated_v4 + unpredicated_v4 == 0 {
                level0_before_first_v4 += 1;
            }
        }
    }
    (predicated_v4, unpredicated_v4, level0_before_first_v4)
}

/// MoE top-k weighted combine (`k = 8`, BF16 `[R, D]` gathered by S32 `[T, 8]` * F32 `[T, 8]`
/// -> BF16 `[T, D]`):
/// 1. `unrolled_turns` pre-issues all 4 level-0 index/weight loads across the `AHEAD = 4`
///    batch BEFORE any level-1 16-byte `ld.global.v4.b32` gathered expert row load (avoiding
///    4x serialized pointer-chase stalls).
/// 2. `whole = 8` (`8 % 4 == 0`) elides the unreachable scalar tail loop cleanly.
/// 3. Bit-exact BF16 emulated parity vs exact dyadic reference on both exact-multiple (`k = 8`)
///    and odd-tail (`k = 5`) gathered folds.
#[test]
fn gathered_topk_weighted_combine_bursts_index_loads_and_elides_dead_tail_loop() {
    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).expect("sm100a facts");
    let mut small_parallel = Parallelism::of(&facts).expect("sm100a parallelism");
    small_parallel.resident = 1;

    let (rows, tokens, cols) = (12u64, 4u64, 64u64);
    let experts_u16: Vec<u16> = (0..(rows * cols) as usize)
        .map(|i| f32_to_bf16((((i * 13) % 33) as f32 - 16.0) * 0.125))
        .collect();
    let dyadic_weights = [0.125f32, 0.25, 0.375, 0.5, -0.25, 0.625, -0.5, 0.75];

    for k in [8u64, 5u64] {
        let wide_loops = build_moe_combine_loops(4096, 2048, 2048, k, false);
        let wide_kernel = emit(&wide_loops, TargetSm::Sm100a).expect("emit wide MoE top-k combine");
        let loops = build_moe_combine_loops(rows, tokens, cols, k, false);
        let kernel = emit_planned(&loops, facts, small_parallel).expect("emit emulated MoE top-k combine");

        for (label, k_gen) in [("wide", &wide_kernel), ("emulated", &kernel)] {
            let (pred_v4, unpred_v4, level0_before_first_expert) = count_v4_global_loads(k_gen);
            let vec_expert_loads = pred_v4 + unpred_v4;
            assert!(
                level0_before_first_expert >= 8,
                "{label} k={k} must burst all 8 level-0 (4 idx + 4 weight) b32 loads before first gathered v4.b32 expert load; saw {level0_before_first_expert}"
            );
            let want_vec_loads = if k == 8 { 4 } else { 5 };
            assert_eq!(
                vec_expert_loads, want_vec_loads,
                "{label} k={k}: expected {want_vec_loads} v4.b32 loads (dead tail elided iff k % 4 == 0), got {vec_expert_loads}"
            );
        }

        let idx_vals: Vec<i32> = (0..(tokens * k) as usize).map(|i| ((i * 5 + 3) % rows as usize) as i32).collect();
        let w_vals: Vec<f32> = (0..(tokens * k) as usize)
            .map(|i| dyadic_weights[(i * 3 + 1) % dyadic_weights.len()])
            .collect();
        run_moe_combine_check(&kernel, (rows, tokens, cols, k), &experts_u16, &idx_vals, &w_vals, false);
    }
}

/// MoE sentinel-masked weighted combine (`loop_reduce_fusion.35` pattern: `Select(idx < rows,
/// Convert(Load(bf16[clamped_idx, col]), f32), 0.0) * weight` folded over `k = 8`):
/// 1. `masked_load_guards` emits predicated 16-byte `@%p ld.global.v4.b32` (with zero-init before
///    predicated load and `load_levels` keeping level-0 index/weight loads ahead of guarded expert loads).
/// 2. With 7/8 entries equal to the sentinel (`idx == rows`), executed `buffer_read_bytes` on the
///    expert table (`in0`) drops to exactly 1/8 of full traffic while BF16 output stays bit-exact.
/// 3. Shared unmasked consumer safety: a load consumed by BOTH a `Select` and an unmasked store
///    stays unpredicated and produces exact outputs for both consumers.
#[test]
fn predicated_gathered_fold_suppresses_sentinel_loads_and_preserves_shared_unmasked_uses() {
    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).expect("sm100a facts");
    let mut small_parallel = Parallelism::of(&facts).expect("sm100a parallelism");
    small_parallel.resident = 1;

    let (rows, tokens, cols, k) = (12u64, 4u64, 64u64, 8u64);
    let loops = build_moe_combine_loops(rows, tokens, cols, k, true);
    let kernel = emit_planned(&loops, facts, small_parallel).expect("emit predicated gathered combine");
    let (predicated_v4, unpredicated_v4, _) = count_v4_global_loads(&kernel);
    assert!(predicated_v4 >= 4, "sentinel-masked gather must emit predicated @%p ld.global.v4.b32, got {predicated_v4}");
    assert_eq!(unpredicated_v4, 0, "sentinel-masked gather must not emit unpredicated v4 expert loads");

    let experts_u16: Vec<u16> = (0..(rows * cols) as usize)
        .map(|i| f32_to_bf16((((i * 7 + 3) % 19) as f32 - 9.0) * 0.25))
        .collect();
    let mut idx_vals = vec![rows as i32; (tokens * k) as usize];
    idx_vals[0] = 3;      // token 0: 1 real slot
    idx_vals[8 + 2] = -2; // token 1: negative clamps to row 0 (< rows -> real)
    idx_vals[16 + 5] = 11;// token 2: last valid row
    idx_vals[24 + 7] = 99;// token 3: all-sentinel token (0 real loads!)
    let w_vals: Vec<f32> = (0..(tokens * k) as usize).map(|i| ((i % 4) as f32 + 1.0) * 0.25).collect();
    let out = run_moe_combine_check(&kernel, (rows, tokens, cols, k), &experts_u16, &idx_vals, &w_vals, true);
    let read_exp = out.buffer_read_bytes.get(&0).copied().unwrap_or(0);
    assert_eq!(
        read_exp,
        3 * cols * 2,
        "predicated gather must read exactly 3 real rows ({} B), not sentinel rows (got {read_exp} B)",
        3 * cols * 2
    );

    // Shared unmasked consumer check: load 0 feeds both `Select` (out0) and direct store (out1).
    let shared_loops = Loops {
        inputs: vec![buffer(Ty::F32, 32), buffer(Ty::Pred, 32)],
        outputs: vec![buffer(Ty::F32, 32), buffer(Ty::F32, 32)],
        parts: vec![Part {
            dims: vec![32],
            nodes: vec![
                Node::Load { input: 0, at: Index::dim(0) },
                Node::Load { input: 1, at: Index::dim(0) },
                Node::Const(Ty::F32, 0.0f32.to_bits() as u64),
                Node::Select(1, 0, 2),
            ],
            fold: None,
            stores: vec![
                Store::new(0, Index::dim(0), 3),
                Store::new(1, Index::dim(0), 0),
            ],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let shared_k = emit_planned(&shared_loops, facts, small_parallel).expect("emit shared unmasked load");
    let x_vals: Vec<f32> = (0..32).map(|i| i as f32 + 1.5).collect();
    let p_vals: Vec<u8> = (0..32).map(|i| u8::from(i % 2 == 0)).collect();
    let s_args = vec![
        ("in0", Argument::Buffer { buffer: 0, first: 0 }),
        ("in1", Argument::Buffer { buffer: 1, first: 0 }),
        ("out0", Argument::Buffer { buffer: 2, first: 0 }),
        ("out1", Argument::Buffer { buffer: 3, first: 0 }),
    ];
    let s_out = numbers::launch(
        &shared_k,
        &s_args,
        vec![floats(&x_vals), p_vals.clone(), vec![0u8; 32 * 4], vec![0u8; 32 * 4]],
    )
    .expect("emulate shared unmasked load");
    let want_masked: Vec<f32> = x_vals.iter().zip(&p_vals).map(|(&v, &p)| if p != 0 { v } else { 0.0 }).collect();
    assert_eq!(read(&s_out.buffers[2]), want_masked);
    assert_eq!(read(&s_out.buffers[3]), x_vals, "unmasked consumer must receive full unpredicated load");
}

/// Hardware-derived persistent CTA-aggregated integer `Scatter(Add)` (`S32`/`U32` histogram):
/// 1. Odd item count (`1,357`) strictly exceeding the multi-CTA grid stride (`512` across 2 CTAs)
///    with arbitrary positive/negative/zero updates and out-of-bounds indices matches the exact
///    sequential reference, executes multi-turn grid-stride loops while committing `<= blocks`
///    times per bin (verified dynamically via `Outcome.label_hits`, and `0` commits for an
///    untouched bin).
/// 2. Formerly excluded bin count (`bins = 12`, admitted from register/SMEM occupancy physics)
///    over an odd count (`4,117`) matches the exact reference with 384 B SMEM.
/// 3. Uncontended tiny input (`n = 16`, `bins = 12`) stays direct (`smem_bytes == 0`).
#[test]
fn small_bin_integer_scatter_add_aggregates_per_cta_with_arbitrary_values() {
    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).expect("sm100a facts");
    let parallel = Parallelism::of(&facts).expect("sm100a parallelism");
    let build_hist = |bins: u64, n: u64| Loops {
        inputs: vec![buffer(Ty::S32, bins), buffer(Ty::S32, n), buffer(Ty::S32, n)],
        outputs: vec![buffer(Ty::S32, bins)],
        parts: vec![Part {
            dims: vec![n],
            nodes: vec![
                Node::Load { input: 1, at: Index::dim(0) }, // 0: raw bin index (s32)
                Node::Load { input: 2, at: Index::dim(0) }, // 1: arbitrary update value (s32)
                Node::Const(Ty::S32, 0),                    // 2: 0
                Node::Const(Ty::S32, bins),                 // 3: bins
                Node::Compare(Compare::Ge, 0, 2),           // 4: idx >= 0
                Node::Compare(Compare::Lt, 0, 3),           // 5: idx < bins
                Node::Binary(Binary::And, 4, 5),            // 6: in_bounds
                Node::Start { of: 0, most: bins - 1 },      // 7: clamped bin
            ],
            fold: None,
            stores: vec![Store {
                output: 0,
                at: Index::start(7, bins - 1),
                of: 1,
                when: Some(6),
                by: Some(Binary::Add),
                unique: false,
            }],
        }],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    let to_bytes = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let from_bytes = |buf: &[u8]| -> Vec<i32> {
        buf.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
    };
    let hist_args = [
        ("in0", Argument::Buffer { buffer: 0, first: 0 }),
        ("in1", Argument::Buffer { buffer: 1, first: 0 }),
        ("in2", Argument::Buffer { buffer: 2, first: 0 }),
        ("out0", Argument::Buffer { buffer: 0, first: 0 }),
    ];

    // 1. Odd count (1,357) > 2-CTA grid stride (512) on a 1-SM (2 resident CTA) target.
    let mut small_facts = facts;
    small_facts.multiprocessors = 1;
    small_facts.resident_threads = 512;
    let small_parallel = Parallelism::of(&small_facts).expect("1-SM parallelism");
    let (bins3, n_odd) = (3u64, 1_357u64);
    let k3 = emit_planned(&build_hist(bins3, n_odd), small_facts, small_parallel)
        .expect("emit multi-turn 3-bin CTA histogram");
    assert_eq!(k3.formal_abi.smem_bytes, 96, "3-bin CTA histogram allocates 8*3*4 = 96 B SMEM");
    let idx3: Vec<i32> = (0..n_odd as usize)
        .map(|i| if i % 7 == 0 { 3 } else if i % 11 == 0 { -1 } else { (i % 3) as i32 })
        .collect();
    let upd3: Vec<i32> = (0..n_odd as usize).map(|i| ((i as i32 * 13) % 29) - 14).collect();
    let init3 = [10i32, -5, 100];
    let mut want3 = init3;
    for (&bin, &val) in idx3.iter().zip(&upd3) {
        if (0..bins3 as i32).contains(&bin) {
            want3[bin as usize] = want3[bin as usize].wrapping_add(val);
        }
    }
    let out3 = numbers::launch(&k3, &hist_args, vec![to_bytes(&init3), to_bytes(&idx3), to_bytes(&upd3)])
        .expect("emulate multi-turn 3-bin histogram");
    assert_eq!(from_bytes(&out3.buffers[0]), want3);
    // Verify multi-turn execution AND exact per-CTA commit reduction by inspecting the typed
    // `PtxStmt::Label` immediately preceding `PtxInst::RedGlobal` (zero label-name guessing):
    // `again` runs 8 CTA-iterations (3 active turns + 1 exit per CTA across 2 CTAs), while the
    // actual `RedGlobal` commit block runs exactly 2 times (1 per CTA for bin 0) instead of
    // hundreds of direct global atomics.
    let commit_label = {
        let mut cur_label: Option<String> = None;
        let mut found: Option<String> = None;
        for stmt in k3.module.kernels[0].body.stmts().expect("parse histogram PTX") {
            match stmt {
                crate::codegen::inst::PtxStmt::Label(lbl) => cur_label = Some(lbl.clone()),
                crate::codegen::inst::PtxStmt::Op {
                    inst: crate::codegen::inst::PtxInst::RedGlobal { .. },
                    ..
                } => {
                    found = cur_label.clone();
                    break;
                }
                _ => {}
            }
        }
        found.expect("histogram must emit a labeled RedGlobal commit block")
    };
    assert!(
        out3.label_hits.values().any(|&h| h >= 8),
        "odd count 1,357 > stride 512 must execute multi-turn grid-stride loop: {:?}",
        out3.label_hits
    );
    assert_eq!(
        out3.label_hits.get(&commit_label).copied(),
        Some(2),
        "CTA histogram must commit bin 0 exactly once per CTA (2 commits for 2 CTAs), got {:?}",
        out3.label_hits
    );
    // When bin 0 receives zero updates, `total != 0` skips the `RedGlobal` commit block completely.
    let idx_no_b0: Vec<i32> = (0..n_odd as usize)
        .map(|i| if i % 5 == 0 { -2 } else { 1 + (i % 2) as i32 })
        .collect();
    let mut want_no_b0 = init3;
    for (&bin, &val) in idx_no_b0.iter().zip(&upd3) {
        if (0..bins3 as i32).contains(&bin) {
            want_no_b0[bin as usize] = want_no_b0[bin as usize].wrapping_add(val);
        }
    }
    let out_no_b0 = numbers::launch(&k3, &hist_args, vec![to_bytes(&init3), to_bytes(&idx_no_b0), to_bytes(&upd3)])
        .expect("emulate untouched-bin-0 histogram");
    assert_eq!(from_bytes(&out_no_b0.buffers[0]), want_no_b0);
    assert_eq!(
        out_no_b0.label_hits.get(&commit_label).copied(),
        Some(0),
        "untouched bin 0 must execute 0 RedGlobal commits at {commit_label}: {:?}",
        out_no_b0.label_hits
    );

    // 2. Formerly excluded 12-bin histogram (`bins = 12`, odd `n = 4,117`) admitted by occupancy physics.
    let (bins12, n12) = (12u64, 4_117u64);
    let k12 = emit_planned(&build_hist(bins12, n12), facts, parallel)
        .expect("emit 12-bin occupancy-derived CTA histogram");
    assert_eq!(k12.formal_abi.smem_bytes, 384, "12-bin CTA histogram allocates 8*12*4 = 384 B SMEM");
    let idx12: Vec<i32> = (0..n12 as usize)
        .map(|i| if i % 17 == 0 { 12 } else if i % 19 == 0 { -3 } else { (i % 12) as i32 })
        .collect();
    let upd12: Vec<i32> = (0..n12 as usize).map(|i| ((i as i32 * 7) % 19) - 9).collect();
    let init12: Vec<i32> = (0..12).map(|b| b * 10 - 50).collect();
    let mut want12 = init12.clone();
    for (&bin, &val) in idx12.iter().zip(&upd12) {
        if (0..bins12 as i32).contains(&bin) {
            want12[bin as usize] = want12[bin as usize].wrapping_add(val);
        }
    }
    let out12 = numbers::launch(&k12, &hist_args, vec![to_bytes(&init12), to_bytes(&idx12), to_bytes(&upd12)])
        .expect("emulate 12-bin CTA histogram");
    assert_eq!(from_bytes(&out12.buffers[0]), want12);

    // 3. Tiny uncontended scatter (`n = 16`, `bins = 12`) stays direct with zero SMEM overhead.
    let k_tiny = emit_planned(&build_hist(bins12, 16), facts, parallel)
        .expect("emit uncontended direct scatter");
    assert_eq!(k_tiny.formal_abi.smem_bytes, 0, "uncontended scatter must stay direct without SMEM");
}

/// On Hopper/Blackwell (`sm_90+`), BF16 and F16 atomic `Binary::Add` scatters emit native
/// vectorized `red.global.add.noftz.{v4.,v2.,}{bf16x2,f16x2}` and scalar `.{bf16,f16}`
/// instructions with exact `noftz` semantics, while Ampere (`sm_86`) cleanly rejects un-widened
/// half atomic adds.
#[test]
fn sm90_plus_half_atomic_add_emits_vectorized_noftz_and_matches_exact_semantics() {
    use crate::codegen::inst::{PtxInst, PtxStmt, RedOp};
    for (ty, want_x2, want_s) in [
        (Ty::Bf16, RedOp::AddBf16x2, RedOp::AddBf16),
        (Ty::F16, RedOp::AddF16x2, RedOp::AddF16),
    ] {
        // Test 16B (`v4.{bf16,f16}x2`), 8B (`v2`), 4B (`x2`), and odd scalar tail (`.bf16`/`.f16`),
        // with `count * width > BLOCK (256)` so non-folding vectorization engages cleanly.
        for (width, count, expect_vec_len) in [
            (16u64, 32u64, Some(4usize)),
            (4, 128, Some(2)),
            (2, 256, Some(1)),
            (3, 128, None),
        ] {
            let loops = scattered(ty, (5, width), count, Some(Binary::Add));
            // Ampere lacks native BF16/F16 `red.global.add.noftz` and must reject before emission.
            assert!(emit(&loops, TargetSm::Sm86).is_err(), "{ty:?} w={width} must decline on sm_86");
            for sm in [TargetSm::Sm90a, TargetSm::Sm103a] {
                let kernel = emit(&loops, sm).unwrap_or_else(|e| panic!("{ty:?} w={width} {sm:?}: {e:?}"));
                let stmts = kernel.module.kernels[0].body.stmts().expect("parse PTX");
                let has_expected = match expect_vec_len {
                    Some(vlen) => stmts.iter().any(|s| {
                        matches!(s, PtxStmt::Op { inst: PtxInst::RedGlobal { op, src, .. }, .. } if *op == want_x2 && src.len() == vlen)
                    }),
                    None => stmts.iter().any(|s| {
                        matches!(s, PtxStmt::Op { inst: PtxInst::RedGlobal { op, src, .. }, .. } if *op == want_s && src.len() == 1)
                    }),
                };
                assert!(has_expected, "{ty:?} w={width} {sm:?}: missing expected half RedGlobal in PTX");
                if sm == TargetSm::Sm103a {
                    let places: Vec<i32> = (0..count as usize)
                        .map(|i| match i % 8 {
                            0 | 2 | 6 => 2,
                            1 => 0,
                            3 => -1,
                            4 => 4,
                            5 => 5,
                            _ => i32::MIN,
                        })
                        .collect();
                    let starts: Vec<u8> = places.iter().flat_map(|p| p.to_le_bytes()).collect();
                    let encode = |v: f32| -> u16 {
                        if ty == Ty::Bf16 {
                            (v.to_bits() >> 16) as u16
                        } else {
                            // Exact dyadic values (`0.25 * k`).
                            let bits = v.to_bits();
                            let sign = ((bits >> 16) & 0x8000) as u16;
                            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                            let mant = ((bits >> 13) & 0x03ff) as u16;
                            if bits & 0x7fff_ffff == 0 { sign } else { sign | ((exp as u16) << 10) | mant }
                        }
                    };
                    let mk = |n: u64, off: i32| -> Vec<u8> {
                        (0..n).flat_map(|i| encode((((i as i32 + off) % 7) - 3) as f32 * 0.25).to_le_bytes()).collect()
                    };
                    let into = mk(5 * width, 0);
                    let updates = mk(count * width, 3);
                    let mut want = into.clone();
                    for (nth, &place) in places.iter().enumerate() {
                        if !(0..5).contains(&place) {
                            continue;
                        }
                        for c in 0..width as usize {
                            let dst_off = (place as usize * width as usize + c) * 2;
                            let src_off = (nth * width as usize + c) * 2;
                            let old = u64::from(u16::from_le_bytes([want[dst_off], want[dst_off + 1]]));
                            let upd = u64::from(u16::from_le_bytes([updates[src_off], updates[src_off + 1]]));
                            let res = reduced(want_s, old, upd) as u16;
                            want[dst_off..dst_off + 2].copy_from_slice(&res.to_le_bytes());
                        }
                    }
                    let args = [
                        ("in0", Argument::Buffer { buffer: 0, first: 0 }),
                        ("in1", Argument::Buffer { buffer: 1, first: 0 }),
                        ("in2", Argument::Buffer { buffer: 2, first: 0 }),
                        ("out0", Argument::Buffer { buffer: 0, first: 0 }),
                    ];
                    let out = numbers::launch(&kernel, &args, vec![into, starts, updates])
                        .expect("emulate half RedGlobal");
                    assert_eq!(out.buffers[0], want, "{ty:?} w={width} numerical mismatch");
                }
            }
        }
    }
}

#[test]
fn lifted_param_abi_emits_and_executes_320_buffer_loops_kernel() {
    use crate::codegen::abi::{decode_formal_abi, encode_formal_abi};
    let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm100a).expect("sm100a facts");
    let parallel = Parallelism::of(&facts).expect("sm100a parallelism");
    let n_pairs = 160usize; // 160 inputs + 160 outputs = 320 buffers (> old 255 u8 cap)
    let len = 8u64;
    let inputs = vec![buffer(Ty::F32, len); n_pairs];
    let outputs = vec![buffer(Ty::F32, len); n_pairs];
    let mut parts = Vec::with_capacity(n_pairs);
    for i in 0..n_pairs {
        parts.push(Part {
            dims: vec![len],
            nodes: vec![
                Node::Load { input: i, at: Index::dim(0) },
                Node::Const(Ty::F32, ((i + 1) as f32).to_bits() as u64),
                Node::Binary(Binary::Add, 0, 1),
            ],
            fold: None,
            stores: vec![Store::new(i, Index::dim(0), 2)],
        });
    }
    let loops = Loops { inputs, outputs, parts, in_place: Vec::new(), scalars: Vec::new() };
    let kernel = emit_planned(&loops, facts, parallel).expect("emit 320-buffer loops kernel");
    assert_eq!(kernel.formal_abi.param_roles.len(), 320);
    let wire = encode_formal_abi(&kernel.formal_abi).expect("encode ABI v6");
    let decoded = decode_formal_abi(&wire).expect("decode ABI v6");
    assert_eq!(decoded, kernel.formal_abi);

    let mut arg_names = Vec::with_capacity(320);
    let mut buffers = Vec::with_capacity(320);
    for i in 0..n_pairs {
        arg_names.push(format!("in{i}"));
        let vals: Vec<f32> = (0..len).map(|j| (i as f32) * 0.25 + j as f32).collect();
        buffers.push(floats(&vals));
    }
    for i in 0..n_pairs {
        arg_names.push(format!("out{i}"));
        buffers.push(vec![0u8; (len as usize) * 4]);
    }
    let args: Vec<(&str, Argument)> = arg_names
        .iter()
        .enumerate()
        .map(|(idx, name)| (name.as_str(), Argument::Buffer { buffer: idx, first: 0 }))
        .collect();
    let out = numbers::launch(&kernel, &args, buffers).expect("emulate 320-buffer kernel");
    for i in [0, 79, 159] {
        let got = read(&out.buffers[n_pairs + i]);
        let want: Vec<f32> = (0..len).map(|j| (i as f32) * 0.25 + j as f32 + (i + 1) as f32).collect();
        assert_eq!(got, want, "320-buffer output pair {i} mismatch");
    }

    // Verify `AbiError` reports full `u16` parameter ordinal (>= 256, e.g. slot 300, NOT truncated 44).
    use crate::codegen::abi::{AbiError, validate_stage4_launch_against_abi};
    use crate::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};
    let contract = BufferContract { dtype: BufferDType::F32, rank: 1, dims: [len, 0, 0, 0, 0] };
    let arg_contracts = vec![contract; n_pairs];
    let ret_contracts = vec![contract; n_pairs];
    let launch = kernel
        .formal_abi
        .eval_launch(TargetSm::Sm100a, &arg_contracts, &ret_contracts, &[], None)
        .expect("eval_launch on 320-buffer ABI");
    let mut bad_bindings = launch.bindings().to_vec();
    bad_bindings[300] = KernelParamBinding::ScalarU32(0);
    let err = validate_stage4_launch_against_abi(
        &kernel.formal_abi,
        &bad_bindings,
        TargetSm::Sm100a,
        &arg_contracts,
        &ret_contracts,
        launch.grid(),
        kernel.formal_abi.required_block,
        kernel.formal_abi.required_cluster,
        kernel.formal_abi.smem_bytes,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err, AbiError::BindingMismatch { param: 300, .. }),
        "expected BindingMismatch at param 300, got {err:?}"
    );

    // Verify `parameterize_loops_with_extra_inputs` accounts for hidden dynamic-work gate slot (`+1`)
    // when hoisting constants right at the 512-param boundary (254 in + 255 out + 3 hoisted scalars = 512).
    let make_edge_loops = |base: f32| {
        let mut parts = Vec::with_capacity(255);
        for i in 0..254 {
            let c = if i < 3 { base + i as f32 } else { 1.0 };
            parts.push(Part {
                dims: vec![len],
                nodes: vec![
                    Node::Load { input: i, at: Index::dim(0) },
                    Node::Const(Ty::F32, c.to_bits() as u64),
                    Node::Binary(Binary::Add, 0, 1),
                ],
                fold: None,
                stores: vec![Store::new(i, Index::dim(0), 2)],
            });
        }
        parts.push(Part {
            dims: vec![len],
            nodes: vec![Node::Load { input: 0, at: Index::dim(0) }],
            fold: None,
            stores: vec![Store::new(254, Index::dim(0), 0)],
        });
        Loops {
            inputs: vec![buffer(Ty::F32, len); 254],
            outputs: vec![buffer(Ty::F32, len); 255],
            parts,
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };
    let l1 = make_edge_loops(10.0);
    let l2 = make_edge_loops(20.0);
    assert!(
        parameterize_loops(&[&l1, &l2]).iter().all(Option::is_some),
        "254 in + 255 out + 3 scalars = 512 fits without gate slot"
    );
    assert!(
        parameterize_loops_with_extra_inputs(&[&l1, &l2], 1).iter().all(Option::is_none),
        "254 in + 1 gate + 255 out + 3 scalars = 513 must decline hoisting so emit_planned_with_launch never fails TooLarge"
    );
}

#[test]
fn in_fold_stores_vectorize_and_preserve_parity_across_targets() {
    use crate::codegen::inst::{PtxInst, PtxStmt, Space};

    // 1. Warp-shared BF16 fold `[rows, cols]` computing `sum(x + y)` AND storing `x + y` via
    //    native stage-0 in-fold store (`Zone::Fold`), verified across Sm80/Sm90a/Sm100a/Sm103a
    //    and emulated on both 16B-aligned (`shift = 0`) and unaligned (`shift = 2`) offsets.
    let make_warp_fold_store = |rows: u64, cols: u64| {
        let elem_at = Index::dim(0).times(cols as i64).plus(&Index::dim(1));
        Loops {
            inputs: vec![buffer(Ty::Bf16, rows * cols), buffer(Ty::Bf16, rows * cols)],
            outputs: vec![buffer(Ty::F32, rows), buffer(Ty::Bf16, rows * cols)],
            parts: vec![Part {
                dims: vec![rows],
                nodes: vec![
                    Node::Const(Ty::F32, 0),                       // 0: init 0.0
                    Node::Held(0),                                 // 1: acc
                    Node::Beside(0),                               // 2: peer acc
                    load(0, elem_at.clone()),                      // 3: x[r, c]
                    load(1, elem_at.clone()),                      // 4: y[r, c]
                    Node::Binary(Binary::Add, 3, 4),               // 5: x + y (Bf16)
                    Node::Convert(Ty::F32, 5),                     // 6: f32(x + y)
                    Node::Binary(Binary::Add, 1, 6),               // 7: acc + f32(x + y)
                    Node::Binary(Binary::Add, 1, 2),               // 8: join acc + peer
                ],
                fold: Some(Fold {
                    dims: vec![cols],
                    inits: vec![0],
                    next: vec![7],
                    joined: vec![8],
                    then: Vec::new(),
                    stages: Vec::new(),
                }),
                stores: vec![
                    Store::new(0, Index::dim(0), 1),               // post-fold row sum
                    Store::new(1, elem_at, 5),                     // in-fold residual store
                ],
            }],
            in_place: Vec::new(),
            scalars: Vec::new(),
        }
    };
    let warp_loops = make_warp_fold_store(8, 256);
    for sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a] {
        let k = emit(&warp_loops, sm).unwrap_or_else(|e| panic!("emit warp in-fold store on {sm:?}: {e:?}"));
        let vec_stores = k.module.kernels[0].body.stmts().expect("parse PTX").iter().filter(|s| {
            matches!(s, PtxStmt::Op { inst: PtxInst::Store { space: Space::Global, src, .. }, .. } if src.len() >= 2)
        }).count();
        assert!(vec_stores >= 1, "warp in-fold BF16 store on {sm:?} must emit vectorized global stores");
    }
    let x_h: Vec<u16> = (0..(8 * 256)).map(|i| f32_to_bf16(((i % 11) as f32 - 5.0) * 0.25)).collect();
    let y_h: Vec<u16> = (0..(8 * 256)).map(|i| f32_to_bf16(((i % 7) as f32 - 3.0) * 0.5)).collect();
    let to_bytes = |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut want_res = Vec::with_capacity(8 * 256);
    let mut want_sum = [0.0f32; 8];
    for (r, sum_slot) in want_sum.iter_mut().enumerate() {
        for c in 0..256 {
            let idx = r * 256 + c;
            let xf = f32::from_bits(u32::from(x_h[idx]) << 16);
            let yf = f32::from_bits(u32::from(y_h[idx]) << 16);
            let rb = f32_to_bf16(xf + yf);
            want_res.push(rb);
            *sum_slot += f32::from_bits(u32::from(rb) << 16);
        }
    }
    for shift in [0u64, 2] {
        let out = run(&warp_loops, &[to_bytes(&x_h), to_bytes(&y_h)], shift);
        assert_eq!(halves(&out[1]), want_res, "warp in-fold residual parity at shift={shift}");
        let got_sum = read(&out[0]);
        for r in 0..8 {
            assert!((got_sum[r] - want_sum[r]).abs() < 1e-4, "warp row {r} sum mismatch at shift={shift}");
        }
    }

    // 2. CTA-wide (`BLOCK = 256`) cooperative fold `[2, 2048]` BF16 with in-fold store.
    let cta_loops = make_warp_fold_store(2, 2048);
    let x_cta: Vec<u16> = (0..(2 * 2048)).map(|i| f32_to_bf16(((i % 9) as f32 - 4.0) * 0.125)).collect();
    let y_cta: Vec<u16> = (0..(2 * 2048)).map(|i| f32_to_bf16(((i % 5) as f32 - 2.0) * 0.25)).collect();
    let out_cta = run(&cta_loops, &[to_bytes(&x_cta), to_bytes(&y_cta)], 0);
    for idx in 0..(2 * 2048) {
        let xf = f32::from_bits(u32::from(x_cta[idx]) << 16);
        let yf = f32::from_bits(u32::from(y_cta[idx]) << 16);
        assert_eq!(halves(&out_cta[1])[idx], f32_to_bf16(xf + yf), "CTA in-fold residual idx={idx}");
    }

    // 3. Non-cooperative fold with vector remainder (`[4, 10]` F32, `lanes=4, rest=2`) + in-fold store.
    let elem_at_10 = Index::dim(0).times(10).plus(&Index::dim(1));
    let tail_loops = Loops {
        inputs: vec![buffer(Ty::F32, 40), buffer(Ty::F32, 40)],
        outputs: vec![buffer(Ty::F32, 4), buffer(Ty::F32, 40)],
        parts: vec![Part {
            dims: vec![4],
            nodes: vec![
                Node::Const(Ty::F32, 0),
                Node::Held(0),
                load(0, elem_at_10.clone()),
                load(1, elem_at_10.clone()),
                Node::Binary(Binary::Add, 2, 3),
                Node::Binary(Binary::Add, 1, 4),
            ],
            fold: Some(Fold::alone(vec![10], vec![0], vec![5])),
            stores: vec![Store::new(0, Index::dim(0), 1), Store::new(1, elem_at_10, 4)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    let a40: Vec<f32> = (0..40).map(|i| (i as f32) * 0.5).collect();
    let b40: Vec<f32> = (0..40).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let out40 = run(&tail_loops, &[floats(&a40), floats(&b40)], 0);
    let want40: Vec<f32> = a40.iter().zip(&b40).map(|(a, b)| a + b).collect();
    assert_eq!(read(&out40[1]), want40, "non-coop remainder in-fold store parity");
    for r in 0..4 {
        let sum: f32 = want40[r * 10..(r + 1) * 10].iter().sum();
        assert!((read(&out40[0])[r] - sum).abs() < 1e-4);
    }

    // 4. In-place alias safety: 1-stage non-`then` fold store aliasing `out1 -> in0` is valid,
    //    whereas a multi-stage fold store aliasing `out1 -> in0` is rejected (`can_update == false`).
    let mut single_stage_inplace = tail_loops.clone();
    single_stage_inplace.in_place = vec![(1, 0)];
    assert!(single_stage_inplace.can_update(1, 0), "1-stage matching-index in-fold store may alias in0");
    let out_ip = run(&single_stage_inplace, &[floats(&a40), floats(&b40)], 0);
    assert_eq!(read(&out_ip[1]), want40, "in-place 1-stage in-fold store parity");

    // The reduction consumes x alone. The first store overwrites y and
    // the second needs its old value even on a tail or unrolled turn.
    for width in [10u64, 128, 2048] {
        let mut loops = tail_loops.clone();
        let at = Index::dim(0).times(width as i64).plus(&Index::dim(1));
        loops.inputs = vec![buffer(Ty::F32, 4 * width); 2];
        loops.outputs = vec![buffer(Ty::F32, 4), buffer(Ty::F32, 4 * width), buffer(Ty::F32, 4 * width)];
        let part = &mut loops.parts[0];
        part.nodes[2] = load(0, at.clone());
        part.nodes[3] = load(1, at.clone());
        part.nodes[5] = Node::Binary(Binary::Add, 1, 2);
        part.fold = Some(Fold::alone(vec![width], vec![0], vec![5]));
        part.stores[1] = Store::new(1, at.clone(), 2);
        part.stores.push(Store::new(2, at, 4));
        loops.in_place = vec![(1, 1)];
        let n = (4 * width) as usize;
        for shift in [0, 4] {
            let results = run(&loops, &[floats(&vec![2.0; n]), floats(&vec![3.0; n])], shift);
            assert_eq!(read(&results[0]), vec![2.0 * width as f32; 4]);
            assert_eq!(read(&results[1]), vec![2.0; n]);
            assert_eq!(read(&results[2]), vec![5.0; n]);
        }
    }

    let elem_at_ms = Index::dim(0).times(10).plus(&Index::dim(1));
    let multi_stage = Loops {
        inputs: vec![buffer(Ty::F32, 40)],
        outputs: vec![buffer(Ty::F32, 4), buffer(Ty::F32, 40)],
        parts: vec![Part {
            dims: vec![4],
            nodes: vec![
                Node::Const(Ty::F32, 0),
                Node::Held(0),
                Node::Held(1),
                load(0, elem_at_ms.clone()),
                Node::Binary(Binary::Add, 1, 3),
                Node::Binary(Binary::Subtract, 3, 1),
                Node::Binary(Binary::Add, 2, 5),
            ],
            fold: Some(Fold {
                dims: vec![10],
                inits: vec![0, 0],
                next: vec![4, 6],
                joined: Vec::new(),
                then: Vec::new(),
                stages: vec![1, 2],
            }),
            stores: vec![Store::new(0, Index::dim(0), 2), Store::new(1, elem_at_ms, 3)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    assert!(!multi_stage.can_update(1, 0), "multi-stage in-fold store must reject in-place aliasing");

    // 5. Malformed fold stores (missing fold dim or reading `Held`) remain rejected.
    let bad_store = Loops {
        inputs: vec![buffer(Ty::F32, 40)],
        outputs: vec![buffer(Ty::F32, 4)],
        parts: vec![Part {
            dims: vec![4],
            nodes: vec![
                Node::Const(Ty::F32, 0),
                Node::Held(0),
                load(0, Index::dim(0).times(10).plus(&Index::dim(1))),
                Node::Binary(Binary::Add, 1, 2),
            ],
            fold: Some(Fold::alone(vec![10], vec![0], vec![3])),
            stores: vec![Store::new(0, Index::dim(0), 2)],
        }],
        in_place: Vec::new(),
        scalars: Vec::new(),
    };
    assert!(emit(&bad_store, TargetSm::Sm100a).is_err(), "fold-only value stored to non-fold index must fail");
}

#[test]
fn expert_order_accounts_for_padded_counter_sweeps_and_full_histogram_reads() {
    let mut facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
    facts.multiprocessors = 148;
    for slots in [8, 65_536] {
        let order = StableOrder::new(slots, 513, false, facts).unwrap();
        let scatter = order.passes().last().unwrap();
        let (abi, _) = scatter.plan(facts).unwrap();
        let threads = u64::from(abi.required_block[0]);
        let blocks = u64::from(order.blocks());
        let turns = u64::from(slots).div_ceil(blocks * threads);
        let lanes = blocks * turns * threads;
        let price = scatter.work();
        let shared_sweeps = lanes * (12 * (threads / 32) + 4);
        assert!(price.shared_bytes >= shared_sweeps as f64);
        assert!(price.l2_bytes >= (blocks * order.scratch_bytes() + lanes * 4) as f64);
        if slots == 8 {
            assert_eq!(order.scratch_bytes(), 0);
            assert!(price.shared_bytes >= (shared_sweeps + 16 * threads) as f64);
        } else {
            let previous = u64::from(slots).div_ceil(threads * (threads / 32));
            assert!(blocks > previous, "previous {previous}, selected {blocks}");
            assert_eq!(order.passes().count(), 2);
        }
    }
}
