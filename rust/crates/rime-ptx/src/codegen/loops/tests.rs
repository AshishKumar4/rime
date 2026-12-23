use std::collections::HashMap;

use rime_facts::TargetSm;

use super::*;
use crate::codegen::inst::{Addr, Operand, PtxInst, PtxStmt, RedOp, Reg, ScalarOp, Space, SpecialReg};
use crate::codegen::machine::eval_scalar;
use crate::codegen::rows::ptx_eval::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};

const TARGETS: [TargetSm; 6] =
    [TargetSm::Sm80, TargetSm::Sm89, TargetSm::Sm90a, TargetSm::Sm100a, TargetSm::Sm103a, TargetSm::Sm120a];

/// What `op` computes, with the target's approximations as good as they can be.
fn scalar(op: ScalarOp, args: [u64; 3]) -> u64 {
    if let Some(val) = eval_scalar(op, args) {
        return val;
    }
    let [a, b] = [args[0], args[1]].map(|bits| f32::from_bits(bits as u32));
    let val = match op {
        ScalarOp::CvtF32Bf16 => bf16_to_f32(args[0] as u16),
        ScalarOp::CvtF32F16 => f16_to_f32(args[0] as u16),
        ScalarOp::CvtBf16F32 => return f32_to_bf16(a).into(),
        ScalarOp::CvtF16F32 => return f32_to_f16(a).into(),
        ScalarOp::DivFullF32 => a / b,
        ScalarOp::Ex2F32 => a.exp2(),
        ScalarOp::RcpF32 => 1.0 / a,
        ScalarOp::RsqrtF32 => 1.0 / a.sqrt(),
        ScalarOp::TanhF32 => a.tanh(),
        other => panic!("{other:?} is not one of a loop's"),
    };
    val.to_bits().into()
}

/// What `op` makes of an element in memory and another.
fn reduced(op: RedOp, old: u64, new: u64) -> u64 {
    let words = [old, new].map(|bits| bits as u32);
    let ([a, b], [c, d]) = (words, words.map(|bits| bits as i32));
    let (x, y) = (old as i64, new as i64);
    match op {
        RedOp::AddF32 => (f32::from_bits(a) + f32::from_bits(b)).to_bits().into(),
        RedOp::AddF64 => (f64::from_bits(old) + f64::from_bits(new)).to_bits(),
        RedOp::AddU32 => a.wrapping_add(b).into(),
        RedOp::AddU64 => old.wrapping_add(new),
        RedOp::AndB32 | RedOp::AndB64 => old & new,
        RedOp::MaxS32 => (c.max(d) as u32).into(),
        RedOp::MaxS64 => x.max(y) as u64,
        RedOp::MaxU32 => a.max(b).into(),
        RedOp::MaxU64 => old.max(new),
        RedOp::MinS32 => (c.min(d) as u32).into(),
        RedOp::MinS64 => x.min(y) as u64,
        RedOp::MinU32 => a.min(b).into(),
        RedOp::MinU64 => old.min(new),
        RedOp::OrB32 | RedOp::OrB64 => old | new,
        RedOp::XorB32 | RedOp::XorB64 => old ^ new,
    }
}

/// Runs the kernel for `loops` on buffers that start `shift` bytes past an aligned address. Outputs start as `0xa5`.
fn run(loops: &Loops, inputs: &[Vec<u8>], shift: u64) -> Vec<Vec<u8>> {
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
    launch(&kernel, &places, &mut memory, shift);
    (0..loops.outputs.len()).map(|nth| memory[places[&format!("out{nth}")]].clone()).collect()
}

/// A thread of a block, by its number, that has got to statement `at`.
struct Thread<'k> {
    number: u64,
    at: usize,
    registers: HashMap<&'k Reg, u64>,
    is_over: bool,
}

/// Runs all of `kernel`, whose parameters are the buffers `places` names, on `memory`: the threads of a block one after
/// the other, each as far as it gets without others.
fn launch(kernel: &GeneratedKernel, places: &HashMap<String, usize>, memory: &mut [Vec<u8>], shift: u64) {
    let body = kernel.module.kernels[0].body.stmts().expect("statements");
    let labels: HashMap<&str, usize> = body.iter().enumerate().filter_map(|(at, statement)| match statement {
        PtxStmt::Label(name) => Some((name.as_str(), at)),
        PtxStmt::Op { .. } => None,
    }).collect();
    let threads = u64::from(kernel.threads_per_block);
    let GridDimRule::Fixed(grid) = kernel.formal_abi.grid_rules[0] else {
        panic!("the grid is fixed");
    };
    for block in 0..u64::from(grid) {
        let mut shared = vec![0xa5; kernel.smem_bytes as usize];
        let start = |number| Thread { number, at: 0, registers: HashMap::new(), is_over: false };
        let mut all: Vec<Thread<'_>> = (0..threads).map(start).collect();
        while all.iter().any(|thread| !thread.is_over) {
            for thread in &mut all {
                go_on(thread, (body, &labels), (block, places), (memory, &mut shared), shift);
            }
            let mut votes = false;
            for warp in all.chunks_mut(32).filter(|warp| !warp[0].is_over) {
                let at = warp[0].at;
                if let PtxStmt::Op { inst: PtxInst::VoteBallot { dst, pred, .. }, .. } = &body[at] {
                    assert!(warp.iter().all(|lane| lane.at == at && !lane.is_over), "a vote of some lanes");
                    let count = warp.iter().enumerate().map(|(nth, lane)| lane.registers[pred] << nth).sum();
                    for lane in warp {
                        lane.registers.insert(dst, count);
                        lane.at += 1;
                    }
                    votes = true;
                }
            }
            if !votes {
                all.iter_mut().filter(|thread| !thread.is_over).for_each(|thread| thread.at += 1);
            }
        }
    }
}

/// Runs `thread` until it is over or waits for others.
fn go_on<'k>(
    thread: &mut Thread<'k>,
    (body, labels): (&'k [PtxStmt], &HashMap<&str, usize>),
    (block, places): (u64, &HashMap<String, usize>),
    (memory, shared): (&mut [Vec<u8>], &mut Vec<u8>),
    shift: u64,
) {
    let Thread { number, at, registers, is_over } = thread;
    while !*is_over {
        let PtxStmt::Op { guard, inst } = &body[*at] else {
            *at += 1;
            continue;
        };
        if matches!(inst, PtxInst::VoteBallot { .. } | PtxInst::BarSync { .. }) {
            return;
        }
        *at += 1;
        if guard.as_ref().is_some_and(|guard| (registers[&guard.pred] != 0) == guard.negated) {
            continue;
        }
        let get = |operand: &Operand, registers: &HashMap<&Reg, u64>| match operand {
            Operand::Reg(register) => registers[register],
            Operand::Imm(bits) => bits.bits(),
            Operand::Special(SpecialReg::Ctaid(_)) => block,
            Operand::Special(_) => *number,
            Operand::Symbol(name) if name == sort::SHARED => 0,
            Operand::Symbol(name) => (places[name] as u64 + 1) << 40 | shift,
        };
        // Where memory of `bytes` bytes is, which has to be aligned.
        let place = |addr: &Addr, bytes: usize, registers: &HashMap<&Reg, u64>| {
            let address = get(&addr.base, registers).wrapping_add(addr.offset as u64);
            assert!(address.is_multiple_of(bytes as u64), "{bytes} bytes at {address:#x}");
            let offset = (address & ((1 << 40) - 1)) - shift;
            ((address >> 40) as usize - 1, offset as usize)
        };
        match inst {
            PtxInst::Scalar { op, dst, srcs } => {
                let mut args = [0; 3];
                srcs.iter().zip(&mut args).for_each(|(from, to)| *to = get(from, registers));
                registers.insert(dst, scalar(*op, args));
            }
            PtxInst::Load { ty, dst, addr, .. } if matches!(addr.base, Operand::Symbol(_)) => {
                assert_eq!(ty.bytes(), 8);
                let pointer = get(&addr.base, registers);
                registers.insert(&dst[0], pointer);
            }
            PtxInst::Load { space: Space::Shared, ty, dst, addr } => {
                let (first, bytes) = (get(&addr.base, registers) + addr.offset as u64, ty.bytes() as usize);
                let mut val = [0; 8];
                val[..bytes].copy_from_slice(&shared[first as usize..][..bytes]);
                registers.insert(&dst[0], u64::from_le_bytes(val));
            }
            PtxInst::Store { space: Space::Shared, ty, addr, src } => {
                let (first, bytes) = (get(&addr.base, registers) + addr.offset as u64, ty.bytes() as usize);
                let val = get(&src[0], registers).to_le_bytes();
                shared[first as usize..][..bytes].copy_from_slice(&val[..bytes]);
            }
            PtxInst::Load { ty, dst, addr, .. } => {
                let bytes = ty.bytes() as usize;
                let (buffer, offset) = place(addr, bytes * dst.len(), registers);
                for (nth, register) in dst.iter().enumerate() {
                    let mut val = [0; 8];
                    val[..bytes].copy_from_slice(&memory[buffer][offset + nth * bytes..][..bytes]);
                    registers.insert(register, u64::from_le_bytes(val));
                }
            }
            PtxInst::Store { ty, addr, src, .. } => {
                let bytes = ty.bytes() as usize;
                let (buffer, offset) = place(addr, bytes * src.len(), registers);
                for (nth, val) in src.iter().enumerate() {
                    let val = get(val, registers).to_le_bytes();
                    memory[buffer][offset + nth * bytes..][..bytes].copy_from_slice(&val[..bytes]);
                }
            }
            PtxInst::RedGlobal { op, addr, src } => {
                let bytes = op.bytes() as usize;
                let (buffer, offset) = place(addr, bytes * src.len(), registers);
                for (own, val) in memory[buffer][offset..].chunks_exact_mut(bytes).zip(src) {
                    let mut old = [0; 8];
                    old[..bytes].copy_from_slice(own);
                    let sum = reduced(*op, u64::from_le_bytes(old), get(val, registers));
                    own.copy_from_slice(&sum.to_le_bytes()[..bytes]);
                }
            }
            PtxInst::AtomGlobalCas { ty, dst, addr, old, new } => {
                let bytes = ty.bytes() as usize;
                let (buffer, offset) = place(addr, bytes, registers);
                let own = &mut memory[buffer][offset..offset + bytes];
                let mut was = [0; 8];
                was[..bytes].copy_from_slice(own);
                if own[..] == get(old, registers).to_le_bytes()[..bytes] {
                    own.copy_from_slice(&get(new, registers).to_le_bytes()[..bytes]);
                }
                registers.insert(dst, u64::from_le_bytes(was));
            }
            PtxInst::Unpack { dst, src } => {
                let word = registers[src];
                for (nth, half) in dst.iter().enumerate() {
                    registers.insert(half, word >> (16 * nth) & 0xffff);
                }
            }
            PtxInst::Pack { dst, srcs } => {
                let word = srcs.iter().rev().fold(0, |word, half| word << 16 | registers[half] & 0xffff);
                registers.insert(dst, word);
            }
            PtxInst::Bra { target } => *at = labels[target.as_str()],
            PtxInst::Ret => *is_over = true,
            other => panic!("{other:?} is not one of a loop's"),
        }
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
    Loops { inputs, outputs: vec![output], parts: vec![part], in_place: Vec::new() }
}

/// Aligned to a vector, and not.
const SHIFTS: [u64; 2] = [0, 8];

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

#[test]
fn folds_go_over_every_element_once() {
    // The sum, and the first largest with its place, over the second and last of three dimensions, or the first.
    let dims = [6u64, 5, 9];
    let vals: Vec<f32> = (0..270).map(|val| ((val * 61) % 97) as f32).collect();
    for over in [vec![1, 2], vec![0], vec![2], vec![0, 1, 2]] {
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
        ];
        let extents: Vec<u64> = kept.iter().map(|dim| dims[*dim]).collect();
        let count: u64 = extents.iter().product();
        let to = (0..kept.len()).fold(Index::default(), |at, dim| at.times(extents[dim] as i64).plus(&Index::dim(dim)));
        let store = |output, of| Store::new(output, to.clone(), of);
        let fold = Fold { dims: over.iter().map(|dim| dims[*dim]).collect(), inits: vec![0, 1, 2], next: vec![7, 9, 11] };
        let part = Part { dims: extents, nodes, fold: Some(fold), stores: vec![store(0, 3), store(1, 4), store(2, 12)] };
        let outputs = vec![buffer(Ty::F32, count); 3];
        let loops = Loops { inputs: vec![buffer(Ty::F32, 270)], outputs, parts: vec![part], in_place: Vec::new() };
        let mut want = vec![vec![0f32; count as usize], vec![-1.0; count as usize], vec![0.0; count as usize]];
        for (nth, val) in vals.iter().enumerate() {
            let index = [nth / 45, nth / 9 % 5, nth % 9];
            let to = kept.iter().fold(0, |at, dim| at * dims[*dim] as usize + index[*dim]);
            want[0][to] += val;
            if *val > want[1][to] {
                (want[1][to], want[2][to]) = (*val, nth as f32);
            }
        }
        for shift in SHIFTS {
            let found: Vec<Vec<f32>> = run(&loops, &[floats(&vals)], shift).iter().map(|bytes| read(bytes)).collect();
            assert_eq!(found, want, "{over:?}");
        }
    }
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
    near_at(&turns, Unary::Sine, 1, f64::sin);
    near_at(&turns, Unary::Cosine, 1, f64::cos);
    near_at(&turns, Unary::Tan, 1, f64::tan);
    let near = |op, by, want| near_at(&points, op, by, want);
    near(Unary::Exp, 3, f64::exp);
    near(Unary::Log, 3, f64::ln);
    near(Unary::Tanh, 4, f64::tanh);
    near(Unary::Logistic, 4, |x| if x < -87.0 { 0.0 } else { 1.0 / (1.0 + (-x).exp()) });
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
    near(Unary::ExpMinusOne, 4, &points, f64::exp_m1);
    near(Unary::Log, 2, &points, f64::ln);
    near(Unary::LogPlusOne, 4, &points, f64::ln_1p);
    near(Unary::Logistic, 4, &points, |x| if x < -709.0 { 0.0 } else { 1.0 / (1.0 + (-x).exp()) });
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
        let loops = Loops { inputs: f32s.clone(), outputs: f32s, parts: vec![part], in_place };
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
    };
    // One input is the memory of two outputs.
    let f32s = |count| vec![buffer(Ty::F32, 37); count];
    let part = Part { dims: vec![37], nodes: vec![Node::Const(Ty::F32, 0)], fold: None, stores: vec![of(0, 0), of(1, 0)] };
    let twice = Loops { inputs: f32s(1), outputs: f32s(2), parts: vec![part], in_place: vec![(0, 0), (1, 0)] };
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

    // Only what was there before can be combined with, or stay; by an instruction there is, where something is true.
    let sums = || scattered(Ty::F32, (5, 8), 8, Some(Binary::Add));
    let is_refused = |change: &dyn Fn(&mut Loops)| {
        let mut loops = sums();
        change(&mut loops);
        matches!(emit(&loops, TargetSm::Sm103a), Err(EmitError::Plan(LoopsError::Malformed(_))))
    };
    assert!(!is_refused(&|_| {}));
    assert!(is_refused(&|loops| loops.in_place.clear()));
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
    let fold = |inits: Vec<usize>, next: Vec<usize>| Some(Fold { dims: vec![4], inits, next });
    let sum = Node::Binary(Binary::Add, 1, 2);
    let each = load(0, Index::dim(1));
    assert!(!part(vec![zero.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0], vec![3]), 1));
    assert!(part(vec![each.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0], vec![3]), 1));
    assert!(part(vec![zero.clone(), Node::Held(0), each.clone(), sum.clone()], fold(vec![0, 1], vec![3, 3]), 1));
    assert!(part(vec![zero.clone(), Node::Held(0), each.clone(), sum], fold(vec![0], vec![4]), 1));
    assert!(part(vec![zero, Node::Held(0), each], fold(vec![0], vec![1]), 2));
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

/// Sorts `lines` lines of `tensors` as far as the first `wanted` of each, by kernels, and gives what is left of them.
fn sorted(of: &[Ty], (lines, length, wanted): (u64, u64, u64), mut tensors: Vec<Vec<u8>>, facts: &NvidiaTargetFacts) -> Vec<Vec<u8>> {
    let bytes = of.iter().map(|ty| ty.bytes()).sum();
    let mut left = length;
    for pass in passes(length, wanted, bytes, facts).expect("passes") {
        let sort = Sort { of: of.to_vec(), lines, length: left, pass, before: lesser(of) };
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
