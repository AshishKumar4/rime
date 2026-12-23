//! Exact symbolic per-store affine verifier for scratch buffers on large or open-shape launches.
//!
//! Proves memory safety, natural alignment, access permissions, cross-cluster race freedom
//! (write-write and read-write), and (for uninitialized producer scratches) complete coverage
//! across every cluster in `[0, counts[0]) x [0, counts[1]) x [0, counts[2])`:
//! - Every CTA/thread of cluster `(0, 0, 0)` is evaluated symbolically over cluster indices
//!   `(ix, iy, iz)`. Every finite-width intermediate (`u32`, `s32`, `u64`) on a cluster-dependent
//!   address path is range-checked across `[0, max_counts[a])` to rule out wrap-around.
//! - Unknown exits, non-reconverging forward branches, and unknown backward branches stop
//!   crediting immediately and reject any scratch access statically reachable from their target or
//!   fallthrough (including revisited loop bodies).
//! - Every *possible* scratch access (unconditional or conditional/diamond) is checked for
//!   writability, affine alignment, wrap-free bounds (against `max_idx` on axes where the scratch
//!   size does not grow), read-before-write initialization, and cross-cluster write-write and
//!   read-write race freedom.
//! - For uninitialized producer scratches (`must_cover == true`), unconditional must-write stores
//!   must share one common cluster stride `[Sx, Sy, Sz]`, merge into one contiguous cluster
//!   footprint `[a0, a0 + W)`, and partition `[0, buffer.bytes)` with zero gaps and zero
//!   cross-cluster overlap (`abs_s == covered` at every active axis).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ops::Range;

use super::{Constant, Launch, Op, ParamValue, Program, reg_of, special_value};
use crate::codegen::inst::{PtxInst, ScalarOp, Space, SpecialReg};
use crate::codegen::machine::values::eval_scalar;

/// Controls whether launch dimensions and scalar parameters are treated as fixed concrete values
/// or symbolically universal across all launches admitted by a `FormalKernelAbi`.
#[derive(Debug, Clone)]
pub(crate) enum AffineScope {
    /// Proves safety/coverage for this exact concrete launch (`counts = grid / cluster`, concrete
    /// `%nctaid`, concrete scalar parameters, concrete buffer sizes).
    Concrete,
    /// Proves safety/coverage across all launches admitted by the ABI: dynamic `%nctaid` axes and
    /// non-`Fixed` scalar parameters evaluate to `Unknown`, and every finite-width intermediate
    /// is range-checked across `max_counts` (exact for `Fixed` axes, exact CUDA grid ceiling or
    /// clamp max for dynamic axes).
    AbiWide {
        fixed_axes: [bool; 3],
        max_counts: [u64; 3],
        fixed_params: Vec<bool>,
    },
}

/// Per-axis guaranteed lower bound on a scratch buffer's factor along one grid axis:
/// either constant `1` (independent of that axis) or `max(1, (slope * n + offset) / div)`
/// for cluster count `n in [1, max_counts[a]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AxisSizeBound {
    Const,
    Linear {
        slope: i128,
        offset: i128,
        div: i128,
    },
}

/// Multilinear guaranteed lower bound on a scratch buffer's byte length across all launches
/// admitted by an ABI: `base_bytes * prod_a bound_a(counts[a])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScratchSizeBound {
    pub(crate) base_bytes: i128,
    pub(crate) axes: [AxisSizeBound; 3],
}

impl ScratchSizeBound {
    fn axis_endpoints(bound: AxisSizeBound, fixed: bool, count: u64, max_count: u64) -> Vec<(i128, i128, i128)> {
        if fixed {
            return vec![(i128::from(count), 1, 1)];
        }
        let max_n = i128::from(max_count);
        match bound {
            AxisSizeBound::Const => {
                if max_n <= 1 {
                    vec![(1, 1, 1)]
                } else {
                    vec![(1, 1, 1), (max_n, 1, 1)]
                }
            }
            AxisSizeBound::Linear { slope, offset, div } => {
                let mut pts = Vec::with_capacity(4);
                // Largest n >= 0 with slope * n + offset <= div.
                let n_break = if div >= offset {
                    ((div - offset) / slope).min(max_n)
                } else {
                    0
                };
                if n_break >= 1 {
                    pts.push((1, 1, 1));
                    if n_break > 1 {
                        pts.push((n_break, 1, 1));
                    }
                }
                let lin_start = (n_break + 1).max(1);
                if lin_start <= max_n {
                    pts.push((lin_start, slope * lin_start + offset, div));
                    if max_n > lin_start {
                        pts.push((max_n, slope * max_n + offset, div));
                    }
                }
                pts
            }
        }
    }

    fn check_access_bounds(
        &self,
        base: i128,
        total: i128,
        coeff: [i128; 3],
        fixed_axes: [bool; 3],
        counts: [u64; 3],
        max_counts: [u64; 3],
    ) -> bool {
        let p0 = Self::axis_endpoints(self.axes[0], fixed_axes[0], counts[0], max_counts[0]);
        let p1 = Self::axis_endpoints(self.axes[1], fixed_axes[1], counts[1], max_counts[1]);
        let p2 = Self::axis_endpoints(self.axes[2], fixed_axes[2], counts[2], max_counts[2]);
        for &(n0, num0, den0) in &p0 {
            for &(n1, num1, den1) in &p1 {
                for &(n2, num2, den2) in &p2 {
                    let Some((lo, hi)) = affine_bounds(base, coeff, [n0 - 1, n1 - 1, n2 - 1]) else {
                        return false;
                    };
                    let Some(end) = hi.checked_add(total) else {
                        return false;
                    };
                    let Some(lhs) = den0
                        .checked_mul(den1)
                        .and_then(|d| d.checked_mul(den2))
                        .and_then(|d| end.checked_mul(d))
                    else {
                        return false;
                    };
                    let Some(rhs) = self
                        .base_bytes
                        .checked_mul(num0)
                        .and_then(|v| v.checked_mul(num1))
                        .and_then(|v| v.checked_mul(num2))
                    else {
                        return false;
                    };
                    if lo < 0 || lhs > rhs {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Scratch buffer target verified by [`verify_affine_scratch_coverage`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScratchTarget {
    pub(crate) scratch: usize,
    pub(crate) buffer: usize,
    pub(crate) must_cover: bool,
    /// Guaranteed multilinear lower bound on this scratch buffer's byte length across all
    /// launches admitted by the ABI (`None` under `Concrete`, which uses exact `buffer.bytes`).
    pub(crate) abi_size_bound: Option<ScratchSizeBound>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sym {
    /// Exact affine expression `base + ix*coeff[0] + iy*coeff[1] + iz*coeff[2]`.
    /// - `buf == None`: integer (when `coeff == [0, 0, 0]`, `base` is the raw `u64` bit pattern).
    /// - `buf == Some(b)`: device pointer into buffer `b` at exact byte offset from buffer start.
    Affine {
        buf: Option<usize>,
        base: i128,
        coeff: [i128; 3],
    },
    /// Address of parameter `idx` (`Constant::Symbol`).
    Param(usize),
    /// Unknown (memory load, non-fixed scalar / dynamic `%nctaid` under `AbiWide`, unsupported or
    /// potentially wrapping arithmetic, or unknown branch).
    Unknown,
}

impl Sym {
    const fn const_u64(bits: u64) -> Self {
        Self::Affine { buf: None, base: bits as i128, coeff: [0, 0, 0] }
    }

    const fn is_const_int(self) -> Option<u64> {
        match self {
            Self::Affine { buf: None, base, coeff: [0, 0, 0] } => Some(base as u64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuardState {
    True,
    False,
    Unknown,
}

#[derive(Debug, Clone, Copy)]
struct AffineSpan {
    base: i128,
    width: i128,
    coeff: [i128; 3],
}

type ScratchSpans = HashMap<usize, Vec<AffineSpan>>;

#[derive(Debug, Clone, Copy)]
struct GlobalAccess {
    base_reg: u32,
    offset: i64,
    bytes: u32,
    align: u32,
    write: bool,
    reads_prior: bool,
}

/// Exact `[min, max]` of `base + ix*coeff[0] + iy*coeff[1] + iz*coeff[2]` over
/// `0 <= ia <= max_idx[a]`. Returns `None` on `i128` overflow.
fn affine_bounds(base: i128, coeff: [i128; 3], max_idx: [i128; 3]) -> Option<(i128, i128)> {
    let (mut lo, mut hi) = (base, base);
    for a in 0..3 {
        let span = coeff[a].checked_mul(max_idx[a])?;
        if span < 0 {
            lo = lo.checked_add(span)?;
        } else {
            hi = hi.checked_add(span)?;
        }
    }
    Some((lo, hi))
}

fn fits_range(base: i128, coeff: [i128; 3], max_idx: [i128; 3], min_v: i128, max_v: i128) -> bool {
    affine_bounds(base, coeff, max_idx).is_some_and(|(lo, hi)| lo >= min_v && hi <= max_v)
}

fn scale_affine(base: i128, coeff: [i128; 3], factor: i128) -> Option<(i128, [i128; 3])> {
    Some((
        base.checked_mul(factor)?,
        [
            coeff[0].checked_mul(factor)?,
            coeff[1].checked_mul(factor)?,
            coeff[2].checked_mul(factor)?,
        ],
    ))
}

fn add_affine(
    a_base: i128,
    a_coeff: [i128; 3],
    b_base: i128,
    b_coeff: [i128; 3],
    sign: i128,
) -> Option<(i128, [i128; 3])> {
    Some((
        a_base.checked_add(b_base.checked_mul(sign)?)?,
        [
            a_coeff[0].checked_add(b_coeff[0].checked_mul(sign)?)?,
            a_coeff[1].checked_add(b_coeff[1].checked_mul(sign)?)?,
            a_coeff[2].checked_add(b_coeff[2].checked_mul(sign)?)?,
        ],
    ))
}

fn eval_affine_mul_add(
    a: Sym,
    b: Sym,
    addend: Option<Sym>,
    in_limit: i128,
    out_limit: i128,
    max_idx: [i128; 3],
) -> Sym {
    let (Sym::Affine { buf: None, base: ab, coeff: ac }, Sym::Affine { buf: None, base: bb, coeff: bc }) =
        (a, b)
    else {
        return Sym::Unknown;
    };
    if !fits_range(ab, ac, max_idx, 0, in_limit) || !fits_range(bb, bc, max_idx, 0, in_limit) {
        return Sym::Unknown;
    }
    let prod = if ac == [0, 0, 0] {
        scale_affine(bb, bc, ab)
    } else if bc == [0, 0, 0] {
        scale_affine(ab, ac, bb)
    } else {
        None
    };
    let Some((pb, pc)) = prod else {
        return Sym::Unknown;
    };
    let (rb, rc) = match addend {
        None => (pb, pc),
        Some(Sym::Affine { buf: None, base: cb, coeff: cc })
            if fits_range(cb, cc, max_idx, 0, out_limit) =>
        {
            let Some(sum) = add_affine(pb, pc, cb, cc, 1) else {
                return Sym::Unknown;
            };
            sum
        }
        Some(_) => return Sym::Unknown,
    };
    if fits_range(rb, rc, max_idx, 0, out_limit) {
        Sym::Affine { buf: None, base: rb, coeff: rc }
    } else {
        Sym::Unknown
    }
}

fn eval_sym_scalar(op: ScalarOp, srcs: &[u32], regs: &[Sym], max_idx: [i128; 3]) -> Sym {
    let get = |i: usize| srcs.get(i).map_or(Sym::Unknown, |&r| regs[r as usize]);
    let (a, b, c) = (get(0), get(1), get(2));

    if matches!(
        op,
        ScalarOp::SelpF32 | ScalarOp::SelpU16 | ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpB64
    ) {
        return match c.is_const_int() {
            Some(pred) => if pred != 0 { a } else { b },
            None => if a == b { a } else { Sym::Unknown },
        };
    }

    if srcs.iter().all(|&r| regs[r as usize].is_const_int().is_some()) {
        let bits = [
            a.is_const_int().unwrap_or(0),
            b.is_const_int().unwrap_or(0),
            c.is_const_int().unwrap_or(0),
        ];
        return eval_scalar(op, bits).map_or(Sym::Unknown, Sym::const_u64);
    }

    let u32_max = i128::from(u32::MAX);
    let u64_max = i128::from(u64::MAX);
    let i32_max = i128::from(i32::MAX);

    match op {
        ScalarOp::MovU64 | ScalarOp::MovB64 | ScalarOp::CvtaGlobalU64 | ScalarOp::CvtaParamU64 => a,
        ScalarOp::MovB32
        | ScalarOp::MovF32
        | ScalarOp::MovS32
        | ScalarOp::MovU32
        | ScalarOp::CvtU32U64
        | ScalarOp::CvtU64U32 => match a {
            Sym::Affine { buf: None, base, coeff } if fits_range(base, coeff, max_idx, 0, u32_max) => a,
            _ => Sym::Unknown,
        },
        ScalarOp::CvtS32U32 | ScalarOp::CvtU32S32 => match a {
            Sym::Affine { buf: None, base, coeff } if fits_range(base, coeff, max_idx, 0, i32_max) => a,
            _ => Sym::Unknown,
        },
        ScalarOp::AddU32 | ScalarOp::SubU32 => {
            let (Sym::Affine { buf: None, base: ab, coeff: ac }, Sym::Affine { buf: None, base: bb, coeff: bc }) =
                (a, b)
            else {
                return Sym::Unknown;
            };
            if !fits_range(ab, ac, max_idx, 0, u32_max) || !fits_range(bb, bc, max_idx, 0, u32_max) {
                return Sym::Unknown;
            }
            let sign = if matches!(op, ScalarOp::AddU32) { 1 } else { -1 };
            match add_affine(ab, ac, bb, bc, sign) {
                Some((rb, rc)) if fits_range(rb, rc, max_idx, 0, u32_max) => {
                    Sym::Affine { buf: None, base: rb, coeff: rc }
                }
                _ => Sym::Unknown,
            }
        }
        ScalarOp::MulLoU32 => eval_affine_mul_add(a, b, None, u32_max, u32_max, max_idx),
        ScalarOp::MulWideU32 => eval_affine_mul_add(a, b, None, u32_max, u64_max, max_idx),
        ScalarOp::MadLoU32 => eval_affine_mul_add(a, b, Some(c), u32_max, u32_max, max_idx),
        ScalarOp::MulLoU64 => eval_affine_mul_add(a, b, None, u64_max, u64_max, max_idx),
        ScalarOp::MadLoU64 => eval_affine_mul_add(a, b, Some(c), u64_max, u64_max, max_idx),
        ScalarOp::ShlB32 | ScalarOp::ShlB64 => {
            let (Sym::Affine { buf: None, base: ab, coeff: ac }, Some(shift_bits)) =
                (a, b.is_const_int())
            else {
                return Sym::Unknown;
            };
            let (width, limit) =
                if matches!(op, ScalarOp::ShlB32) { (32u32, u32_max) } else { (64u32, u64_max) };
            let shift = shift_bits as u32;
            if shift >= width || !fits_range(ab, ac, max_idx, 0, limit) {
                return Sym::Unknown;
            }
            match scale_affine(ab, ac, 1i128 << shift) {
                Some((rb, rc)) if fits_range(rb, rc, max_idx, 0, limit) => {
                    Sym::Affine { buf: None, base: rb, coeff: rc }
                }
                _ => Sym::Unknown,
            }
        }
        ScalarOp::AddU64 | ScalarOp::SubU64 => {
            let (
                Sym::Affine { buf: abuf, base: ab, coeff: ac },
                Sym::Affine { buf: bbuf, base: bb, coeff: bc },
            ) = (a, b)
            else {
                return Sym::Unknown;
            };
            let is_add = matches!(op, ScalarOp::AddU64);
            let res_buf = match (abuf, bbuf, is_add) {
                (None, None, _) => None,
                (Some(p), None, _) => Some(p),
                (None, Some(p), true) => Some(p),
                (Some(p1), Some(p2), false) if p1 == p2 => None,
                _ => return Sym::Unknown,
            };
            if !fits_range(ab, ac, max_idx, 0, u64_max) || !fits_range(bb, bc, max_idx, 0, u64_max) {
                return Sym::Unknown;
            }
            let sign = if is_add { 1 } else { -1 };
            match add_affine(ab, ac, bb, bc, sign) {
                Some((rb, rc)) if fits_range(rb, rc, max_idx, 0, u64_max) => {
                    Sym::Affine { buf: res_buf, base: rb, coeff: rc }
                }
                _ => Sym::Unknown,
            }
        }
        _ => Sym::Unknown,
    }
}

/// Evaluates one non-branch, non-global-memory data operation (`Scalar`, `Load Param`, `Pack`,
/// `Unpack`, or default unknown defs). Shared by both unconditional execution and unknown-branch
/// diamond auditing.
fn eval_data_op(
    op: &Op,
    regs: &mut [Sym],
    launch: &Launch,
    fixed_params: Option<&[bool]>,
    max_idx: [i128; 3],
) {
    match &op.inst {
        PtxInst::Scalar { op: sop, dst, .. } => {
            regs[*dst as usize] = eval_sym_scalar(*sop, &op.srcs, regs, max_idx);
        }
        PtxInst::Load { space: Space::Param, dst, addr, .. } => {
            regs[dst[0] as usize] = match regs[reg_of(&addr.base) as usize] {
                Sym::Param(idx) if addr.offset == 0 => match launch.params.get(idx).map(|(_, v)| v) {
                    Some(ParamValue::Buffer { buffer, offset }) => Sym::Affine {
                        buf: Some(*buffer),
                        base: i128::from(*offset),
                        coeff: [0, 0, 0],
                    },
                    Some(ParamValue::Word(w)) => {
                        if fixed_params.is_none_or(|fp| fp.get(idx) == Some(&true)) {
                            Sym::const_u64(*w)
                        } else {
                            Sym::Unknown
                        }
                    }
                    _ => Sym::Unknown,
                },
                _ => Sym::Unknown,
            };
        }
        PtxInst::Pack { dst, srcs } => {
            let bits = 32 / srcs.len() as u32;
            let low = (1u64 << bits) - 1;
            let mut out = Some(0u64);
            for (i, &r) in srcs.iter().enumerate() {
                if let Some(v) = regs[r as usize].is_const_int() {
                    out = out.map(|acc| acc | ((v & low) << (bits * i as u32)));
                } else {
                    out = None;
                    break;
                }
            }
            regs[*dst as usize] = out.map_or(Sym::Unknown, Sym::const_u64);
        }
        PtxInst::Unpack { dst, src } => {
            let bits = 32 / dst.len() as u32;
            let low = (1u64 << bits) - 1;
            let src_const = regs[*src as usize].is_const_int();
            for (i, &r) in dst.iter().enumerate() {
                regs[r as usize] = src_const
                    .map_or(Sym::Unknown, |v| Sym::const_u64((v >> (bits * i as u32)) & low));
            }
        }
        _ => {
            for &def in &op.defs {
                regs[def as usize] = Sym::Unknown;
            }
        }
    }
}

/// Whether `program.ops[pc + 1..join]` is a strictly loop-free, self-contained forward diamond
/// with no `ret` and no branch jumping backward or past `join`.
fn region_reconverges(program: &Program<'_>, pc: usize, join: usize) -> bool {
    if join <= pc || join > program.ops.len() {
        return false;
    }
    for (at, op) in program.ops.iter().enumerate().take(join).skip(pc + 1) {
        match &op.inst {
            PtxInst::Ret => return false,
            PtxInst::Bra { .. } if op.target <= at || op.target > join => return false,
            _ => {}
        }
    }
    true
}

fn inst_global_base(inst: &PtxInst<u32>) -> Option<u32> {
    match inst {
        PtxInst::Load { space: Space::Global, addr, .. }
        | PtxInst::Store { space: Space::Global, addr, .. }
        | PtxInst::RedGlobal { addr, .. }
        | PtxInst::AtomGlobalCas { addr, .. }
        | PtxInst::AtomGlobalAddU32 { addr, .. }
        | PtxInst::LoadAcquireU32 { addr, .. }
        | PtxInst::StoreReleaseU32 { addr, .. } => Some(reg_of(&addr.base)),
        PtxInst::CpAsync { src, .. } => Some(reg_of(&src.base)),
        _ => None,
    }
}

/// Rejects any scratch-derived global access statically reachable in the CFG from `seeds`
/// (including revisited loop bodies via backward branches and any tail past an unknown exit).
fn reject_reachable_scratch_accesses(
    program: &Program<'_>,
    seeds: &[usize],
    may_scratch: &[bool],
    reason: &str,
) -> Result<(), String> {
    let mut visited = vec![false; program.ops.len()];
    let mut work = VecDeque::new();
    for &seed in seeds {
        if seed < program.ops.len() && !visited[seed] {
            visited[seed] = true;
            work.push_back(seed);
        }
    }
    while let Some(at) = work.pop_front() {
        let op = &program.ops[at];
        if let Some(base) = inst_global_base(&op.inst)
            && may_scratch[base as usize]
        {
            return Err(format!("unverified scratch access at `{}` {reason}", program.text(at)));
        }
        let mut enqueue = |next: usize| {
            if next < program.ops.len() && !visited[next] {
                visited[next] = true;
                work.push_back(next);
            }
        };
        match &op.inst {
            PtxInst::Ret => {
                if op.guard.is_some() {
                    enqueue(at + 1);
                }
            }
            PtxInst::Bra { .. } => {
                enqueue(op.target);
                if op.guard.is_some() {
                    enqueue(at + 1);
                }
            }
            _ => enqueue(at + 1),
        }
    }
    Ok(())
}

/// Computes static provenance: which registers may ever hold a pointer derived from any scratch
/// buffer parameter (conservatively propagating through shared/global stores if any scratch
/// pointer is ever stored to memory).
pub(super) fn compute_may_point_to_scratch(
    program: &Program<'_>,
    launch: &Launch,
    scratch_set: &HashSet<usize>,
) -> Vec<bool> {
    let mut may_scratch = vec![false; program.n_regs];
    for &(reg, ref constant) in &program.constants {
        if let Constant::Symbol(name) = constant
            && let Some((_, ParamValue::Buffer { buffer: b, .. })) =
                launch.params.iter().find(|(p, _)| p == name)
            && scratch_set.contains(b)
        {
            may_scratch[reg as usize] = true;
        }
    }
    let mut mem_tainted = false;
    let mut grew = true;
    while grew {
        grew = false;
        for op in &program.ops {
            let taint_defs = match &op.inst {
                PtxInst::Load { space: Space::Param, addr, .. } => {
                    may_scratch[reg_of(&addr.base) as usize]
                }
                PtxInst::Load { space: Space::Shared | Space::Global, .. } | PtxInst::LoadAcquireU32 { .. } => mem_tainted,
                PtxInst::Store { space: Space::Shared | Space::Global, src, .. } => {
                    if !mem_tainted && src.iter().any(|s| may_scratch[reg_of(s) as usize]) {
                        mem_tainted = true;
                        grew = true;
                    }
                    false
                }
                PtxInst::AtomGlobalCas { new: src, .. }
                | PtxInst::AtomGlobalAddU32 { src, .. }
                | PtxInst::StoreReleaseU32 { src, .. } => {
                    if !mem_tainted && may_scratch[reg_of(src) as usize] {
                        mem_tainted = true;
                        grew = true;
                    }
                    mem_tainted
                }
                _ => op.uses.iter().any(|&r| may_scratch[r as usize]),
            };
            if taint_defs {
                for &def in &op.defs {
                    grew |= !std::mem::replace(&mut may_scratch[def as usize], true);
                }
            }
        }
    }
    may_scratch
}

fn classify_global_access(inst: &PtxInst<u32>, regs: &[Sym]) -> Option<GlobalAccess> {
    match inst {
        PtxInst::Load { space: Space::Global, ty, addr, dst } => {
            let bytes = ty.bytes() * dst.len() as u32;
            Some(GlobalAccess {
                base_reg: reg_of(&addr.base),
                offset: addr.offset,
                bytes,
                align: bytes,
                write: false,
                reads_prior: true,
            })
        }
        PtxInst::Store { space: Space::Global, ty, addr, src } => {
            let bytes = ty.bytes() * src.len() as u32;
            Some(GlobalAccess {
                base_reg: reg_of(&addr.base),
                offset: addr.offset,
                bytes,
                align: bytes,
                write: true,
                reads_prior: false,
            })
        }
        PtxInst::RedGlobal { op, addr, src } => {
            let bytes = op.bytes() * src.len() as u32;
            Some(GlobalAccess {
                base_reg: reg_of(&addr.base),
                offset: addr.offset,
                bytes,
                align: bytes,
                write: true,
                reads_prior: true,
            })
        }
        PtxInst::AtomGlobalCas { ty, addr, .. } => {
            let bytes = ty.bytes();
            Some(GlobalAccess {
                base_reg: reg_of(&addr.base),
                offset: addr.offset,
                bytes,
                align: bytes,
                write: true,
                reads_prior: true,
            })
        }
        PtxInst::AtomGlobalAddU32 { addr, .. } | PtxInst::LoadAcquireU32 { addr, .. } | PtxInst::StoreReleaseU32 { addr, .. } => {
            let write = !matches!(inst, PtxInst::LoadAcquireU32 { .. });
            Some(GlobalAccess {
                base_reg: reg_of(&addr.base),
                offset: addr.offset,
                bytes: 4,
                align: 4,
                write,
                reads_prior: !matches!(inst, PtxInst::StoreReleaseU32 { .. }),
            })
        }
        PtxInst::CpAsync { src, src_bytes, .. } => {
            let bytes = match src_bytes {
                None => 16,
                Some(op) => match regs[reg_of(op) as usize].is_const_int() {
                    Some(0) => return None,
                    Some(n) if n <= 16 => n as u32,
                    _ => 16,
                },
            };
            Some(GlobalAccess {
                base_reg: reg_of(&src.base),
                offset: src.offset,
                bytes,
                align: 16,
                write: false,
                reads_prior: true,
            })
        }
        _ => None,
    }
}

struct CheckCtx<'a> {
    launch: &'a Launch,
    may_scratch: &'a [bool],
    targets: HashMap<usize, ScratchTarget>,
    fixed_axes: [bool; 3],
    counts: [u64; 3],
    max_counts: [u64; 3],
    max_idx: [i128; 3],
    concrete_idx: [i128; 3],
    may_writes: ScratchSpans,
    may_reads: ScratchSpans,
    max_aligns: HashMap<usize, u32>,
}

impl CheckCtx<'_> {
    /// Validates a global access (unconditional or conditional) against scratch permissions,
    /// natural affine alignment, wrap-free bounds (against `max_idx` on axes where the scratch
    /// size does not grow), and read-before-write initialization, recording reads and writes for
    /// cross-cluster race checking.
    fn check_access(
        &mut self,
        access: GlobalAccess,
        regs: &[Sym],
        thread_written: &ScratchSpans,
        stmt_text: &str,
    ) -> Result<Option<(usize, AffineSpan)>, String> {
        let addr_sym = match regs[access.base_reg as usize] {
            Sym::Affine { buf: Some(b), base, coeff } => match base.checked_add(i128::from(access.offset)) {
                Some(new_base) if fits_range(new_base, coeff, self.max_idx, 0, i128::from(u64::MAX)) => {
                    Sym::Affine { buf: Some(b), base: new_base, coeff }
                }
                _ => Sym::Unknown,
            },
            _ => Sym::Unknown,
        };
        match addr_sym {
            Sym::Affine { buf: Some(b), base, coeff } if self.targets.contains_key(&b) => {
                let target = self.targets[&b];
                let total = i128::from(access.bytes);
                let align = i128::from(access.align);
                let buf = &self.launch.buffers[b];
                if access.write && !buf.writable {
                    return Err(format!("scratch access at `{stmt_text}` writes read-only buffer {b}"));
                }
                if align > 1
                    && (base.rem_euclid(align) != 0
                        || (0..3).any(|a| self.max_idx[a] > 0 && coeff[a].rem_euclid(align) != 0))
                {
                    return Err(format!(
                        "scratch access at `{stmt_text}` is not {align}-byte aligned across all clusters"
                    ));
                }
                if !(0..3).all(|a| self.fixed_axes[a] || coeff[a] >= 0) {
                    return Err(format!(
                        "scratch access at `{stmt_text}` has negative stride on a dynamic grid axis"
                    ));
                }
                let buf_bytes = i128::from(buf.bytes);
                let wide_ok = affine_bounds(base, coeff, self.max_idx).is_some_and(|(lo, hi)| {
                    lo >= 0 && hi.checked_add(total).is_some_and(|e| e <= i128::from(u64::MAX))
                });
                let concrete_ok = affine_bounds(base, coeff, self.concrete_idx)
                    .is_some_and(|(lo, hi)| lo >= 0 && hi + total <= buf_bytes);
                let abi_size_ok = target.abi_size_bound.is_none_or(|bound| {
                    bound.check_access_bounds(
                        base,
                        total,
                        coeff,
                        self.fixed_axes,
                        self.counts,
                        self.max_counts,
                    )
                });
                if !wide_ok || !concrete_ok || !abi_size_ok {
                    return Err(format!(
                        "scratch access at `{stmt_text}` may exceed bounds of buffer {b} ({buf_bytes} B)"
                    ));
                }
                if access.reads_prior && !buf.initialized {
                    let covered_by_self = thread_written.get(&b).is_some_and(|written| {
                        written.iter().any(|w| {
                            w.coeff == coeff && w.base <= base && base + total <= w.base + w.width
                        })
                    });
                    if !covered_by_self {
                        return Err(format!(
                            "scratch access at `{stmt_text}` may read uninitialized buffer {b}"
                        ));
                    }
                }
                let span = AffineSpan { base, width: total, coeff };
                if access.write {
                    self.may_writes.entry(b).or_default().push(span);
                }
                if access.reads_prior {
                    self.may_reads.entry(b).or_default().push(span);
                }
                let entry = self.max_aligns.entry(b).or_insert(1);
                *entry = (*entry).max(access.align);
                Ok(Some((b, span)))
            }
            Sym::Affine { buf: Some(_), .. } => Ok(None),
            _ => {
                if self.may_scratch[access.base_reg as usize] {
                    Err(format!("scratch access at `{stmt_text}` has non-affine or wrapping address"))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

/// Checks that every possible read of a multi-cluster writable scratch stays inside the reading
/// cluster's own disjoint write slab `[slab_lo, slab_hi)` at `write_stride`, or is provably
/// disjoint from the union of all clusters' writes.
fn check_reads_race_free(
    scratch: usize,
    reads: &[AffineSpan],
    write_stride: [i128; 3],
    slab_lo: i128,
    slab_hi: i128,
    fixed_axes: [bool; 3],
    concrete_idx: [i128; 3],
) -> Result<(), String> {
    let w_range = affine_bounds(slab_lo, write_stride, concrete_idx).and_then(|(lo, _)| {
        affine_bounds(slab_hi, write_stride, concrete_idx).map(|(_, hi)| (lo, hi))
    });
    let all_fixed = fixed_axes == [true; 3];
    let non_neg_write = (0..3).all(|a| write_stride[a] >= 0);
    for r in reads {
        let own_slab = r.coeff == write_stride && r.base >= slab_lo && r.base + r.width <= slab_hi;
        if own_slab {
            continue;
        }
        let disjoint_from_all_writes = if all_fixed {
            w_range.zip(affine_bounds(r.base, r.coeff, concrete_idx)).is_some_and(
                |((w_lo, w_hi), (r_lo, r_hi))| r_hi + r.width <= w_lo || r_lo >= w_hi,
            )
        } else {
            r.coeff == [0, 0, 0] && r.base + r.width <= slab_lo && non_neg_write
        };
        if !disjoint_from_all_writes {
            return Err(format!(
                "scratch {scratch} read [{}, +{}) with stride {:?} may race with another cluster's write slab [{slab_lo}, {slab_hi}) stride {:?}",
                r.base, r.width, r.coeff, write_stride
            ));
        }
    }
    Ok(())
}

/// Proves memory safety, affine alignment, access permissions, cross-cluster race freedom
/// (write-write and read-write), and (where `must_cover` is true) complete disjoint tiling of
/// `[0, buffer.bytes)` across all clusters. Returns the maximum alignment required per scratch
/// buffer index.
pub(crate) fn verify_affine_scratch_coverage(
    program: &Program<'_>,
    launch: &Launch,
    scratches: &[ScratchTarget],
    scope: &AffineScope,
) -> Result<HashMap<usize, u32>, String> {
    if scratches.is_empty() {
        return Ok(HashMap::new());
    }
    let counts: [u64; 3] = std::array::from_fn(|a| u64::from(launch.grid[a] / launch.cluster[a]));
    if counts.contains(&0) {
        return Err(format!("invalid empty cluster grid {:?}", launch.grid));
    }
    let (fixed_axes, max_counts, fixed_params): ([bool; 3], [u64; 3], Option<&[bool]>) = match scope
    {
        AffineScope::Concrete => ([true; 3], counts, None),
        AffineScope::AbiWide { fixed_axes, max_counts, fixed_params } => (
            *fixed_axes,
            std::array::from_fn(|a| max_counts[a].max(counts[a])),
            Some(fixed_params.as_slice()),
        ),
    };
    let max_idx: [i128; 3] = max_counts.map(|c| i128::from(c - 1));
    let concrete_idx: [i128; 3] = counts.map(|c| i128::from(c - 1));

    let scratch_set: HashSet<usize> = scratches.iter().map(|t| t.buffer).collect();
    let may_scratch = compute_may_point_to_scratch(program, launch, &scratch_set);
    let mut ctx = CheckCtx {
        launch,
        may_scratch: &may_scratch,
        targets: scratches.iter().map(|t| (t.buffer, *t)).collect(),
        fixed_axes,
        counts,
        max_counts,
        max_idx,
        concrete_idx,
        may_writes: HashMap::new(),
        may_reads: HashMap::new(),
        max_aligns: HashMap::new(),
    };
    let mut must_writes: ScratchSpans = HashMap::new();

    let threads: u32 = launch.block.iter().product();
    let mut local_ctas = Vec::new();
    for z in 0..launch.cluster[2] {
        for y in 0..launch.cluster[1] {
            for x in 0..launch.cluster[0] {
                local_ctas.push([x, y, z]);
            }
        }
    }

    const MAX_STEPS: usize = 200_000;
    for (local_idx, local_cta) in local_ctas.into_iter().enumerate() {
        for tid in 0..threads {
            let mut regs = vec![Sym::Unknown; program.n_regs];
            for &(reg, ref constant) in &program.constants {
                regs[reg as usize] = match constant {
                    Constant::Bits(bits) => Sym::const_u64(*bits),
                    Constant::Symbol(name) => {
                        if let Some(idx) = launch.params.iter().position(|(p, _)| p == name) {
                            Sym::Param(idx)
                        } else if launch.shared_symbol.as_deref() == Some(name.as_str()) {
                            Sym::const_u64(0)
                        } else {
                            Sym::Unknown
                        }
                    }
                    Constant::Special(special) => match *special {
                        SpecialReg::Ctaid(axis) => {
                            let a = axis.index();
                            let mut coeff = [0i128; 3];
                            coeff[a] = i128::from(launch.cluster[a]);
                            Sym::Affine { buf: None, base: i128::from(local_cta[a]), coeff }
                        }
                        SpecialReg::Nctaid(axis) => {
                            if fixed_axes[axis.index()] {
                                Sym::const_u64(u64::from(launch.grid[axis.index()]))
                            } else {
                                Sym::Unknown
                            }
                        }
                        other => Sym::const_u64(special_value(
                            launch,
                            (local_idx, local_cta),
                            tid,
                            other,
                        )),
                    },
                };
            }

            let mut thread_written: ScratchSpans = HashMap::new();
            let mut pc = 0usize;
            let mut steps = 0usize;
            while pc < program.ops.len() {
                steps += 1;
                if steps > MAX_STEPS {
                    return Err("symbolic affine scratch audit exceeded step limit".into());
                }
                let op = &program.ops[pc];
                let guard_state = match &op.guard {
                    None => GuardState::True,
                    Some(g) => match regs[g.pred as usize].is_const_int() {
                        Some(v) => if (v != 0) ^ g.negated { GuardState::True } else { GuardState::False },
                        None => GuardState::Unknown,
                    },
                };
                match guard_state {
                    GuardState::False => pc += 1,
                    GuardState::Unknown => match &op.inst {
                        PtxInst::Ret => {
                            reject_reachable_scratch_accesses(
                                program,
                                &[pc + 1],
                                &may_scratch,
                                &format!("reachable past unknown exit `{}`", program.text(pc)),
                            )?;
                            break;
                        }
                        PtxInst::Bra { .. } if op.target > pc && region_reconverges(program, pc, op.target) => {
                            let mut branch_regs = regs.clone();
                            let mut pending_forgets: Vec<(usize, Range<usize>)> = Vec::new();
                            for inner_pc in pc + 1..op.target {
                                for (join, range) in &pending_forgets {
                                    if *join == inner_pc {
                                        for op_in in &program.ops[range.clone()] {
                                            for &def in &op_in.defs {
                                                branch_regs[def as usize] = Sym::Unknown;
                                            }
                                        }
                                    }
                                }
                                let inner = &program.ops[inner_pc];
                                if let Some(acc) = classify_global_access(&inner.inst, &branch_regs) {
                                    ctx.check_access(
                                        acc,
                                        &branch_regs,
                                        &thread_written,
                                        &program.text(inner_pc),
                                    )?;
                                }
                                if matches!(&inner.inst, PtxInst::Bra { .. }) {
                                    if inner.guard.is_none() {
                                        for op_in in &program.ops[pc + 1..inner_pc] {
                                            for &def in &op_in.defs {
                                                branch_regs[def as usize] = Sym::Unknown;
                                            }
                                        }
                                        pending_forgets.push((inner.target, pc + 1..inner.target));
                                    } else {
                                        pending_forgets.push((inner.target, inner_pc + 1..inner.target));
                                    }
                                } else if inner.guard.is_none() {
                                    eval_data_op(inner, &mut branch_regs, launch, fixed_params, max_idx);
                                } else {
                                    for &def in &inner.defs {
                                        branch_regs[def as usize] = Sym::Unknown;
                                    }
                                }
                            }
                            for inner in &program.ops[pc + 1..op.target] {
                                for &def in &inner.defs {
                                    regs[def as usize] = Sym::Unknown;
                                }
                            }
                            pc = op.target;
                        }
                        PtxInst::Bra { .. } => {
                            reject_reachable_scratch_accesses(
                                program,
                                &[op.target, pc + 1],
                                &may_scratch,
                                &format!("reachable from unknown branch `{}`", program.text(pc)),
                            )?;
                            break;
                        }
                        _ => {
                            if let Some(acc) = classify_global_access(&op.inst, &regs) {
                                ctx.check_access(acc, &regs, &thread_written, &program.text(pc))?;
                            }
                            for &def in &op.defs {
                                regs[def as usize] = Sym::Unknown;
                            }
                            pc += 1;
                        }
                    },
                    GuardState::True => match &op.inst {
                        PtxInst::Ret => break,
                        PtxInst::Bra { .. } => pc = op.target,
                        _ => {
                            if let Some(acc) = classify_global_access(&op.inst, &regs)
                                && let Some((b, span)) = ctx.check_access(
                                    acc,
                                    &regs,
                                    &thread_written,
                                    &program.text(pc),
                                )?
                                && acc.write
                                && !acc.reads_prior
                            {
                                must_writes.entry(b).or_default().push(span);
                                thread_written.entry(b).or_default().push(span);
                            }
                            eval_data_op(op, &mut regs, launch, fixed_params, max_idx);
                            pc += 1;
                        }
                    },
                }
            }
        }
    }

    let multi_cluster = counts[0] > 1 || counts[1] > 1 || counts[2] > 1;
    for target in scratches {
        let (s, buf, must_cover) = (target.scratch, target.buffer, target.must_cover);
        let total_bytes = i128::from(launch.buffers[buf].bytes);
        let mut cluster_write_slab: Option<([i128; 3], i128, i128)> = None;
        if must_cover {
            let Some(list) = must_writes.get(&buf) else {
                return Err(format!(
                    "uninitialized producer scratch {s} has no unconditional wrap-free affine stores on grid {:?}",
                    launch.grid
                ));
            };
            let mut by_stride: BTreeMap<[i128; 3], Vec<(i128, i128)>> = BTreeMap::new();
            for span in list {
                by_stride.entry(span.coeff).or_default().push((span.base, span.base + span.width));
            }
            for (coeff, mut intervals) in by_stride {
                if intervals.is_empty() {
                    continue;
                }
                intervals.sort_unstable_by_key(|&(start, _)| start);
                let a0 = intervals[0].0;
                let mut end0 = intervals[0].1;
                let mut contiguous = true;
                for (start, end) in intervals.into_iter().skip(1) {
                    if start > end0 {
                        contiguous = false;
                        break;
                    }
                    end0 = end0.max(end);
                }
                if !contiguous || end0 <= a0 {
                    continue;
                }
                let width = end0 - a0;
                let mut axis_ok = true;
                let mut min_start = a0;
                let mut max_end = end0;
                let mut active: Vec<(u128, u128)> = Vec::new();
                for a in 0..3 {
                    if counts[a] > 1 {
                        if coeff[a] == 0 || (!fixed_axes[a] && coeff[a] < 0) {
                            axis_ok = false;
                            break;
                        }
                        let Some(span) = coeff[a].checked_mul(i128::from(counts[a] - 1)) else {
                            axis_ok = false;
                            break;
                        };
                        if span < 0 {
                            min_start = min_start.saturating_add(span);
                        } else {
                            max_end = max_end.saturating_add(span);
                        }
                        active.push((u128::from(counts[a]), coeff[a].unsigned_abs()));
                    }
                }
                if !axis_ok || min_start != 0 || max_end != total_bytes {
                    continue;
                }
                active.sort_unstable_by_key(|&(_, abs_s)| abs_s);
                let mut covered = width as u128;
                let mut disjoint_exact = true;
                for (count, abs_s) in active {
                    if abs_s != covered {
                        disjoint_exact = false;
                        break;
                    }
                    let Some(next) = count.checked_mul(covered) else {
                        disjoint_exact = false;
                        break;
                    };
                    covered = next;
                }
                if disjoint_exact && covered == total_bytes as u128 {
                    cluster_write_slab = Some((coeff, a0, end0));
                    break;
                }
            }
            let Some((win_coeff, a0, end0)) = cluster_write_slab else {
                return Err(format!(
                    "uninitialized producer scratch {s} lacks a disjoint, wrap-free, common-stride affine tiling of all {total_bytes} B on grid {:?}",
                    launch.grid
                ));
            };
            if multi_cluster && let Some(all_w) = ctx.may_writes.get(&buf) {
                for w in all_w {
                    if w.coeff != win_coeff || w.base < a0 || w.base + w.width > end0 {
                        return Err(format!(
                            "scratch {s} write [{}, +{}) with stride {:?} conflicts with cluster tile [{a0}, {end0}) stride {:?}",
                            w.base, w.width, w.coeff, win_coeff
                        ));
                    }
                }
            }
        } else if multi_cluster && let Some(all_w) = ctx.may_writes.get(&buf) {
            let stride = all_w[0].coeff;
            let mut min_b = all_w[0].base;
            let mut max_e = all_w[0].base + all_w[0].width;
            for w in all_w {
                if w.coeff != stride {
                    return Err(format!(
                        "scratch {s} mixes write strides {:?} and {:?} across clusters",
                        stride, w.coeff
                    ));
                }
                min_b = min_b.min(w.base);
                max_e = max_e.max(w.base + w.width);
            }
            let slab = (max_e - min_b) as u128;
            let mut active: Vec<(u128, u128)> = Vec::new();
            for a in 0..3 {
                if counts[a] > 1 {
                    if stride[a] == 0 {
                        return Err(format!(
                            "scratch {s} write has zero stride on active grid axis {a} (cross-cluster race)"
                        ));
                    }
                    active.push((u128::from(counts[a]), stride[a].unsigned_abs()));
                }
            }
            active.sort_unstable_by_key(|&(_, abs_s)| abs_s);
            let mut span = slab;
            for (count, abs_s) in active {
                if abs_s < span {
                    return Err(format!(
                        "scratch {s} cluster write stride {abs_s} overlaps slab width {span}"
                    ));
                }
                let Some(next) = (count - 1).checked_mul(abs_s).and_then(|v| span.checked_add(v))
                else {
                    return Err(format!("scratch {s} affine write span overflow"));
                };
                span = next;
            }
            cluster_write_slab = Some((stride, min_b, max_e));
        }

        if multi_cluster
            && let Some((write_stride, slab_lo, slab_hi)) = cluster_write_slab
            && let Some(reads) = ctx.may_reads.get(&buf)
        {
            check_reads_race_free(s, reads, write_stride, slab_lo, slab_hi, fixed_axes, concrete_idx)?;
        }
    }

    Ok(ctx.max_aligns)
}
