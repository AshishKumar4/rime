//! Exact symbolic per-store affine verifier for scratch buffers on large or open-shape launches.
//!
//! Proves memory safety, access permissions, cross-cluster race freedom, and (for uninitialized
//! producer scratches) complete coverage across every cluster in `[0, counts[0]) x [0, counts[1])
//! x [0, counts[2])`:
//! - Every CTA/thread of cluster `(0, 0, 0)` is evaluated symbolically over cluster indices
//!   `(ix, iy, iz)`. Every finite-width intermediate (`u32`, `s32`, `u64`) on a cluster-dependent
//!   address path is range-checked across the full certified cluster bounds `[0, max_counts[a])`
//!   to rule out wrap-around.
//! - Unknown backward branches and non-reconverging unknown forward branches stop crediting stores
//!   immediately and reject any unverified scratch access in the skipped/unreached code.
//! - Every *possible* scratch access (unconditional or under an unknown guard/branch) is checked
//!   for writability, wrap-free bounds across all clusters, read-before-write initialization, and
//!   (for writable scratches) strict membership in the cluster's own disjoint tile.
//! - For uninitialized producer scratches (`must_cover == true`), the unconditional must-write
//!   stores must share one common cluster stride `[Sx, Sy, Sz]`, merge into one contiguous
//!   cluster footprint `[a0, a0 + W)`, and partition `[0, buffer.bytes)` with zero gaps and zero
//!   cross-cluster overlap (`abs_s == covered` at every active axis).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use super::{Constant, Launch, ParamValue, Program, reg_of, special_value};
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
    /// is range-checked across `max_counts` (exact for `Fixed` axes, full `u32` grid ceiling
    /// for dynamic axes).
    AbiWide {
        fixed_axes: [bool; 3],
        max_counts: [u64; 3],
        fixed_params: Vec<bool>,
    },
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

fn eval_sym_addr(base_reg: Sym, offset: i64, max_idx: [i128; 3]) -> Sym {
    let Sym::Affine { buf: Some(b), base, coeff } = base_reg else {
        return Sym::Unknown;
    };
    let Some(new_base) = base.checked_add(i128::from(offset)) else {
        return Sym::Unknown;
    };
    if !fits_range(new_base, coeff, max_idx, 0, i128::from(u64::MAX)) {
        return Sym::Unknown;
    }
    Sym::Affine { buf: Some(b), base: new_base, coeff }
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

fn eval_sym_scalar(op: ScalarOp, srcs: &[u32], regs: &[Sym], max_idx: [i128; 3]) -> Sym {
    let get = |i: usize| srcs.get(i).map_or(Sym::Unknown, |&r| regs[r as usize]);
    let a = get(0);
    let b = get(1);
    let c = get(2);

    if matches!(
        op,
        ScalarOp::SelpF32 | ScalarOp::SelpU16 | ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpB64
    ) {
        if let Some(pred) = c.is_const_int() {
            return if pred != 0 { a } else { b };
        }
        return if a == b { a } else { Sym::Unknown };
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
        ScalarOp::MovB32 | ScalarOp::MovF32 | ScalarOp::MovS32 | ScalarOp::MovU32 | ScalarOp::CvtU32U64 => {
            let Sym::Affine { buf: None, base, coeff } = a else {
                return Sym::Unknown;
            };
            if fits_range(base, coeff, max_idx, 0, u32_max) { a } else { Sym::Unknown }
        }
        ScalarOp::CvtU64U32 => {
            let Sym::Affine { buf: None, base, coeff } = a else {
                return Sym::Unknown;
            };
            if fits_range(base, coeff, max_idx, 0, u32_max) { a } else { Sym::Unknown }
        }
        ScalarOp::CvtS32U32 | ScalarOp::CvtU32S32 => {
            let Sym::Affine { buf: None, base, coeff } = a else {
                return Sym::Unknown;
            };
            if fits_range(base, coeff, max_idx, 0, i32_max) { a } else { Sym::Unknown }
        }
        ScalarOp::AddU32 | ScalarOp::SubU32 => {
            let (
                Sym::Affine { buf: None, base: ab, coeff: ac },
                Sym::Affine { buf: None, base: bb, coeff: bc },
            ) = (a, b)
            else {
                return Sym::Unknown;
            };
            if !fits_range(ab, ac, max_idx, 0, u32_max) || !fits_range(bb, bc, max_idx, 0, u32_max) {
                return Sym::Unknown;
            }
            let sign = if matches!(op, ScalarOp::AddU32) { 1 } else { -1 };
            let Some((rb, rc)) = add_affine(ab, ac, bb, bc, sign) else {
                return Sym::Unknown;
            };
            if fits_range(rb, rc, max_idx, 0, u32_max) {
                Sym::Affine { buf: None, base: rb, coeff: rc }
            } else {
                Sym::Unknown
            }
        }
        ScalarOp::MulLoU32 | ScalarOp::MulWideU32 => {
            let (
                Sym::Affine { buf: None, base: ab, coeff: ac },
                Sym::Affine { buf: None, base: bb, coeff: bc },
            ) = (a, b)
            else {
                return Sym::Unknown;
            };
            if !fits_range(ab, ac, max_idx, 0, u32_max) || !fits_range(bb, bc, max_idx, 0, u32_max) {
                return Sym::Unknown;
            }
            let prod = if ac == [0, 0, 0] {
                scale_affine(bb, bc, ab)
            } else if bc == [0, 0, 0] {
                scale_affine(ab, ac, bb)
            } else {
                None
            };
            let Some((rb, rc)) = prod else {
                return Sym::Unknown;
            };
            let limit = if matches!(op, ScalarOp::MulLoU32) { u32_max } else { u64_max };
            if fits_range(rb, rc, max_idx, 0, limit) {
                Sym::Affine { buf: None, base: rb, coeff: rc }
            } else {
                Sym::Unknown
            }
        }
        ScalarOp::MadLoU32 => {
            let (
                Sym::Affine { buf: None, base: ab, coeff: ac },
                Sym::Affine { buf: None, base: bb, coeff: bc },
                Sym::Affine { buf: None, base: cb, coeff: cc },
            ) = (a, b, c)
            else {
                return Sym::Unknown;
            };
            if !fits_range(ab, ac, max_idx, 0, u32_max)
                || !fits_range(bb, bc, max_idx, 0, u32_max)
                || !fits_range(cb, cc, max_idx, 0, u32_max)
            {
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
            let Some((rb, rc)) = add_affine(pb, pc, cb, cc, 1) else {
                return Sym::Unknown;
            };
            if fits_range(rb, rc, max_idx, 0, u32_max) {
                Sym::Affine { buf: None, base: rb, coeff: rc }
            } else {
                Sym::Unknown
            }
        }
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
            let Some((rb, rc)) = scale_affine(ab, ac, 1i128 << shift) else {
                return Sym::Unknown;
            };
            if fits_range(rb, rc, max_idx, 0, limit) {
                Sym::Affine { buf: None, base: rb, coeff: rc }
            } else {
                Sym::Unknown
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
            let Some((rb, rc)) = add_affine(ab, ac, bb, bc, sign) else {
                return Sym::Unknown;
            };
            if fits_range(rb, rc, max_idx, 0, u64_max) {
                Sym::Affine { buf: res_buf, base: rb, coeff: rc }
            } else {
                Sym::Unknown
            }
        }
        ScalarOp::MulLoU64 => {
            let (
                Sym::Affine { buf: None, base: ab, coeff: ac },
                Sym::Affine { buf: None, base: bb, coeff: bc },
            ) = (a, b)
            else {
                return Sym::Unknown;
            };
            if !fits_range(ab, ac, max_idx, 0, u64_max) || !fits_range(bb, bc, max_idx, 0, u64_max) {
                return Sym::Unknown;
            }
            let prod = if ac == [0, 0, 0] {
                scale_affine(bb, bc, ab)
            } else if bc == [0, 0, 0] {
                scale_affine(ab, ac, bb)
            } else {
                None
            };
            let Some((rb, rc)) = prod else {
                return Sym::Unknown;
            };
            if fits_range(rb, rc, max_idx, 0, u64_max) {
                Sym::Affine { buf: None, base: rb, coeff: rc }
            } else {
                Sym::Unknown
            }
        }
        ScalarOp::MadLoU64 => {
            let (
                Sym::Affine { buf: None, base: ab, coeff: ac },
                Sym::Affine { buf: None, base: bb, coeff: bc },
                Sym::Affine { buf: None, base: cb, coeff: cc },
            ) = (a, b, c)
            else {
                return Sym::Unknown;
            };
            if !fits_range(ab, ac, max_idx, 0, u64_max)
                || !fits_range(bb, bc, max_idx, 0, u64_max)
                || !fits_range(cb, cc, max_idx, 0, u64_max)
            {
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
            let Some((rb, rc)) = add_affine(pb, pc, cb, cc, 1) else {
                return Sym::Unknown;
            };
            if fits_range(rb, rc, max_idx, 0, u64_max) {
                Sym::Affine { buf: None, base: rb, coeff: rc }
            } else {
                Sym::Unknown
            }
        }
        _ => Sym::Unknown,
    }
}

/// Whether `program.ops[pc + 1..join]` is a strictly loop-free, self-contained forward diamond
/// with no `ret` and no branch jumping backward or past `join`, guaranteeing both arms of an
/// unknown forward branch at `pc` reconverge at `join`.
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
            && let Some((_, ParamValue::Buffer(b))) = launch.params.iter().find(|(p, _)| p == name)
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
                PtxInst::Load { space: Space::Shared | Space::Global, .. } => mem_tainted,
                PtxInst::Store { space: Space::Shared | Space::Global, src, .. } => {
                    if !mem_tainted
                        && src.iter().any(|s| may_scratch[reg_of(s) as usize])
                    {
                        mem_tainted = true;
                        grew = true;
                    }
                    false
                }
                PtxInst::AtomGlobalCas { new, .. } => {
                    if !mem_tainted && may_scratch[reg_of(new) as usize] {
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

fn eval_param_load(
    base: Sym,
    offset: i64,
    launch: &Launch,
    fixed_params: Option<&[bool]>,
) -> Sym {
    match base {
        Sym::Param(idx) if offset == 0 => match launch.params.get(idx).map(|(_, v)| v) {
            Some(ParamValue::Buffer(b)) => Sym::Affine {
                buf: Some(*b),
                base: 0,
                coeff: [0, 0, 0],
            },
            Some(ParamValue::Word(w)) => {
                let is_fixed = fixed_params.is_none_or(|fp| fp.get(idx) == Some(&true));
                if is_fixed { Sym::const_u64(*w) } else { Sym::Unknown }
            }
            _ => Sym::Unknown,
        },
        _ => Sym::Unknown,
    }
}

#[derive(Debug, Clone, Copy)]
struct GlobalAccess {
    base_reg: u32,
    offset: i64,
    bytes: u32,
    write: bool,
    reads_prior: bool,
}

fn classify_global_access(inst: &PtxInst<u32>) -> Option<GlobalAccess> {
    match inst {
        PtxInst::Load { space: Space::Global, ty, addr, dst } => Some(GlobalAccess {
            base_reg: reg_of(&addr.base),
            offset: addr.offset,
            bytes: ty.bytes() * dst.len() as u32,
            write: false,
            reads_prior: true,
        }),
        PtxInst::Store { space: Space::Global, ty, addr, src } => Some(GlobalAccess {
            base_reg: reg_of(&addr.base),
            offset: addr.offset,
            bytes: ty.bytes() * src.len() as u32,
            write: true,
            reads_prior: false,
        }),
        PtxInst::RedGlobal { op, addr, src } => Some(GlobalAccess {
            base_reg: reg_of(&addr.base),
            offset: addr.offset,
            bytes: op.bytes() * src.len() as u32,
            write: true,
            reads_prior: true,
        }),
        PtxInst::AtomGlobalCas { ty, addr, .. } => Some(GlobalAccess {
            base_reg: reg_of(&addr.base),
            offset: addr.offset,
            bytes: ty.bytes(),
            write: true,
            reads_prior: true,
        }),
        PtxInst::CpAsync { src, .. } => Some(GlobalAccess {
            base_reg: reg_of(&src.base),
            offset: src.offset,
            bytes: 16,
            write: false,
            reads_prior: true,
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct AffineSpan {
    base: i128,
    width: i128,
    coeff: [i128; 3],
}

type ScratchSpans = HashMap<usize, Vec<AffineSpan>>;

/// Validates a global access (whether unconditional or conditional) against scratch buffer
/// permissions, wrap-free bounds over all clusters, and read-before-write initialization,
/// recording any writable scratch access in `may_writes` for cross-cluster race checking.
#[allow(clippy::too_many_arguments)]
fn check_scratch_access(
    access: GlobalAccess,
    regs: &[Sym],
    may_scratch: &[bool],
    scratch_set: &HashSet<usize>,
    launch: &Launch,
    fixed_axes: [bool; 3],
    max_idx: [i128; 3],
    concrete_idx: [i128; 3],
    thread_written: &ScratchSpans,
    may_writes: &mut ScratchSpans,
    stmt_text: &str,
) -> Result<Option<(usize, AffineSpan)>, String> {
    let base_sym = regs[access.base_reg as usize];
    let addr_sym = eval_sym_addr(base_sym, access.offset, max_idx);
    match addr_sym {
        Sym::Affine { buf: Some(b), base, coeff } if scratch_set.contains(&b) => {
            let total = i128::from(access.bytes);
            let buf = &launch.buffers[b];
            if access.write && !buf.writable {
                return Err(format!(
                    "scratch access at `{stmt_text}` writes read-only buffer {b}"
                ));
            }
            let buf_bytes = i128::from(buf.bytes);
            if !(0..3).all(|a| fixed_axes[a] || coeff[a] >= 0) {
                return Err(format!(
                    "scratch access at `{stmt_text}` has negative stride on a dynamic grid axis"
                ));
            }
            let wide_ok = affine_bounds(base, coeff, max_idx).is_some_and(|(lo, hi)| {
                lo >= 0 && hi.checked_add(total).is_some_and(|e| e <= i128::from(u64::MAX))
            });
            let concrete_ok = affine_bounds(base, coeff, concrete_idx)
                .is_some_and(|(lo, hi)| lo >= 0 && hi + total <= buf_bytes);
            if !wide_ok || !concrete_ok {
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
                may_writes.entry(b).or_default().push(span);
            }
            Ok(Some((b, span)))
        }
        Sym::Affine { buf: Some(_), .. } => Ok(None),
        _ => {
            if may_scratch[access.base_reg as usize] {
                Err(format!(
                    "scratch access at `{stmt_text}` has non-affine or wrapping address"
                ))
            } else {
                Ok(None)
            }
        }
    }
}

/// Proves memory safety, access permissions, cross-cluster race freedom, and (where `must_cover`
/// is true) complete disjoint tiling of `[0, buffer.bytes)` for each `(scratch_idx, buf, must_cover)`
/// entry across all clusters in `[0, counts[0]) x [0, counts[1]) x [0, counts[2])`.
pub(crate) fn verify_affine_scratch_coverage(
    program: &Program<'_>,
    launch: &Launch,
    scratches: &[(usize, usize, bool)],
    scope: &AffineScope,
) -> Result<(), String> {
    if scratches.is_empty() {
        return Ok(());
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

    let scratch_set: HashSet<usize> = scratches.iter().map(|&(_, b, _)| b).collect();
    let may_scratch = compute_may_point_to_scratch(program, launch, &scratch_set);
    let mut must_writes: ScratchSpans = HashMap::new();
    let mut may_writes: ScratchSpans = HashMap::new();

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
                let sym = match constant {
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
                regs[reg as usize] = sym;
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
                        Some(v) => {
                            if (v != 0) ^ g.negated {
                                GuardState::True
                            } else {
                                GuardState::False
                            }
                        }
                        None => GuardState::Unknown,
                    },
                };
                match guard_state {
                    GuardState::False => {
                        pc += 1;
                    }
                    GuardState::Unknown => match &op.inst {
                        PtxInst::Ret => {
                            // Remaining instructions may still be executed by non-exiting lanes/CTAs;
                            // reject if any later op touches a scratch buffer without verified bounds.
                            for tail_pc in pc + 1..program.ops.len() {
                                if let Some(acc) = classify_global_access(&program.ops[tail_pc].inst)
                                    && may_scratch[acc.base_reg as usize]
                                {
                                    return Err(format!(
                                        "unverified scratch access at `{}` past unknown exit `{}`",
                                        program.text(tail_pc),
                                        program.text(pc),
                                    ));
                                }
                            }
                            break;
                        }
                        PtxInst::Bra { .. } if op.target > pc => {
                            if !region_reconverges(program, pc, op.target) {
                                for rem_pc in pc + 1..program.ops.len() {
                                    if let Some(acc) =
                                        classify_global_access(&program.ops[rem_pc].inst)
                                        && may_scratch[acc.base_reg as usize]
                                    {
                                        return Err(format!(
                                            "unverified scratch access at `{}` past non-reconverging branch `{}`",
                                            program.text(rem_pc),
                                            program.text(pc),
                                        ));
                                    }
                                }
                                break;
                            }
                            // Check every possible scratch access inside the diamond without
                            // crediting any store for coverage or initialization.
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
                                if let Some(acc) = classify_global_access(&inner.inst) {
                                    check_scratch_access(
                                        acc,
                                        &branch_regs,
                                        &may_scratch,
                                        &scratch_set,
                                        launch,
                                        fixed_axes,
                                        max_idx,
                                        concrete_idx,
                                        &thread_written,
                                        &mut may_writes,
                                        &program.text(inner_pc),
                                    )?;
                                }
                                match &inner.inst {
                                    PtxInst::Bra { .. } => {
                                        if inner.guard.is_none() {
                                            for op_in in &program.ops[pc + 1..inner_pc] {
                                                for &def in &op_in.defs {
                                                    branch_regs[def as usize] = Sym::Unknown;
                                                }
                                            }
                                            pending_forgets.push((inner.target, pc + 1..inner.target));
                                        } else {
                                            pending_forgets
                                                .push((inner.target, inner_pc + 1..inner.target));
                                        }
                                    }
                                    PtxInst::Scalar { op: sop, dst, .. } if inner.guard.is_none() => {
                                        branch_regs[*dst as usize] =
                                            eval_sym_scalar(*sop, &inner.srcs, &branch_regs, max_idx);
                                    }
                                    PtxInst::Load { space: Space::Param, dst, addr, .. }
                                        if inner.guard.is_none() =>
                                    {
                                        branch_regs[dst[0] as usize] = eval_param_load(
                                            branch_regs[reg_of(&addr.base) as usize],
                                            addr.offset,
                                            launch,
                                            fixed_params,
                                        );
                                    }
                                    _ => {
                                        for &def in &inner.defs {
                                            branch_regs[def as usize] = Sym::Unknown;
                                        }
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
                            // Unknown backward branch may iterate arbitrarily or take an exit on a
                            // later turn: never assume fall-through, stop crediting, and reject any
                            // unverified scratch access after it.
                            for tail_pc in pc + 1..program.ops.len() {
                                if let Some(acc) = classify_global_access(&program.ops[tail_pc].inst)
                                    && may_scratch[acc.base_reg as usize]
                                {
                                    return Err(format!(
                                        "unverified scratch access at `{}` past unknown loop backedge `{}`",
                                        program.text(tail_pc),
                                        program.text(pc),
                                    ));
                                }
                            }
                            break;
                        }
                        _ => {
                            if let Some(acc) = classify_global_access(&op.inst) {
                                check_scratch_access(
                                    acc,
                                    &regs,
                                    &may_scratch,
                                    &scratch_set,
                                    launch,
                                    fixed_axes,
                                    max_idx,
                                    concrete_idx,
                                    &thread_written,
                                    &mut may_writes,
                                    &program.text(pc),
                                )?;
                            }
                            for &def in &op.defs {
                                regs[def as usize] = Sym::Unknown;
                            }
                            pc += 1;
                        }
                    },
                    GuardState::True => match &op.inst {
                        PtxInst::Ret => break,
                        PtxInst::Bra { .. } => {
                            pc = op.target;
                        }
                        PtxInst::Scalar { op: sop, dst, .. } => {
                            regs[*dst as usize] = eval_sym_scalar(*sop, &op.srcs, &regs, max_idx);
                            pc += 1;
                        }
                        PtxInst::Load { space: Space::Param, dst, addr, .. } => {
                            regs[dst[0] as usize] = eval_param_load(
                                regs[reg_of(&addr.base) as usize],
                                addr.offset,
                                launch,
                                fixed_params,
                            );
                            pc += 1;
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
                            pc += 1;
                        }
                        PtxInst::Unpack { dst, src } => {
                            let bits = 32 / dst.len() as u32;
                            let low = (1u64 << bits) - 1;
                            let src_const = regs[*src as usize].is_const_int();
                            for (i, &r) in dst.iter().enumerate() {
                                regs[r as usize] = src_const.map_or(Sym::Unknown, |v| {
                                    Sym::const_u64((v >> (bits * i as u32)) & low)
                                });
                            }
                            pc += 1;
                        }
                        _ => {
                            if let Some(acc) = classify_global_access(&op.inst)
                                && let Some((b, span)) = check_scratch_access(
                                    acc,
                                    &regs,
                                    &may_scratch,
                                    &scratch_set,
                                    launch,
                                    fixed_axes,
                                    max_idx,
                                    concrete_idx,
                                    &thread_written,
                                    &mut may_writes,
                                    &program.text(pc),
                                )?
                                && acc.write
                                && !acc.reads_prior
                            {
                                must_writes.entry(b).or_default().push(span);
                                thread_written.entry(b).or_default().push(span);
                            }
                            for &def in &op.defs {
                                regs[def as usize] = Sym::Unknown;
                            }
                            pc += 1;
                        }
                    },
                }
            }
        }
    }

    let multi_cluster = counts[0] > 1 || counts[1] > 1 || counts[2] > 1;
    for &(s, buf, must_cover) in scratches {
        let total_bytes = i128::from(launch.buffers[buf].bytes);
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
            let mut winning: Option<([i128; 3], i128, i128)> = None;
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
                if !contiguous {
                    continue;
                }
                let width = end0 - a0;
                if width <= 0 {
                    continue;
                }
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
                    // Exact equality (`abs_s == covered`) proves both zero gaps and zero
                    // cross-cluster write-write overlap.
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
                    winning = Some((coeff, a0, end0));
                    break;
                }
            }
            let Some((win_coeff, a0, end0)) = winning else {
                return Err(format!(
                    "uninitialized producer scratch {s} lacks a disjoint, wrap-free, common-stride affine tiling of all {total_bytes} B on grid {:?}",
                    launch.grid
                ));
            };
            // Every possible write (including conditional may-writes) to scratch `s` must stay
            // inside this cluster's own disjoint slab `[a0, end0)` at `win_coeff`, proving zero
            // cross-cluster write-write races.
            if multi_cluster && let Some(all_w) = may_writes.get(&buf) {
                for w in all_w {
                    if w.coeff != win_coeff || w.base < a0 || w.base + w.width > end0 {
                        return Err(format!(
                            "scratch {s} write [{}, +{}) with stride {:?} conflicts with cluster tile [{a0}, {end0}) stride {:?}",
                            w.base, w.width, w.coeff, win_coeff
                        ));
                    }
                }
            }
        } else if multi_cluster && let Some(all_w) = may_writes.get(&buf) {
            // Writable initialized scratch on a multi-cluster grid: verify all may-writes share
            // one non-overlapping cluster stride so distinct clusters cannot race on the same byte.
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
        }
    }

    Ok(())
}
