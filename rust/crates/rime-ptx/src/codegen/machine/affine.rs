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
use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
    GridDimRule, ScalarParamRule, ScratchFactor,
};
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

/// Outcome distinction for [`verify_affine_scratch_coverage_classified`]: a proven safety/race
/// defect versus a non-affine control-flow/address pattern the symbolic prover cannot summarize.
#[derive(Debug, Clone)]
pub(crate) enum AffineError {
    Defect(String),
    Unproven(String),
}

impl AffineError {
    pub(crate) fn into_string(self) -> String {
        match self {
            Self::Defect(s) | Self::Unproven(s) => s,
        }
    }
}

/// Scratch buffer target verified by [`verify_affine_scratch_coverage`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScratchTarget {
    pub(crate) scratch: usize,
    pub(crate) buffer: usize,
    pub(crate) must_cover: bool,
    /// True when the scratch starts initialized and the kernel only performs commuting global
    /// reductions (`red.global`) into it: bounds, natural alignment, and writable permission are
    /// still verified across every cluster, while cross-cluster write/read race checks are relaxed.
    pub(crate) commuting_reductions: bool,
    /// Guaranteed multilinear lower bound on this scratch buffer's byte length across all
    /// launches admitted by the ABI (`None` under `Concrete`, which uses exact `buffer.bytes`).
    pub(crate) abi_size_bound: Option<ScratchSizeBound>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sym {
    /// Exact affine expression `base + ix*coeff[0] + iy*coeff[1] + iz*coeff[2] + k*coeff[3]`,
    /// where `(ix, iy, iz)` are cluster coordinates and `k` is the active fixed-trip loop iteration
    /// index (`coeff[3] == 0` outside summarized loops).
    /// - `buf == None`: integer (when `coeff == [0, 0, 0, 0]`, `base` is the raw `u64` bit pattern).
    /// - `buf == Some(b)`: device pointer into buffer `b` at exact byte offset from buffer start.
    Affine {
        buf: Option<usize>,
        base: i128,
        coeff: [i128; 4],
    },
    /// Address of parameter `idx` (`Constant::Symbol`).
    Param(usize),
    /// Unknown (memory load, non-fixed scalar / dynamic `%nctaid` under `AbiWide`, unsupported or
    /// potentially wrapping arithmetic, or unknown branch).
    Unknown,
}

impl Sym {
    const fn const_u64(bits: u64) -> Self {
        Self::Affine { buf: None, base: bits as i128, coeff: [0, 0, 0, 0] }
    }

    const fn is_const_int(self) -> Option<u64> {
        match self {
            Self::Affine { buf: None, base, coeff: [0, 0, 0, 0] } => Some(base as u64),
            _ => None,
        }
    }

    /// Evaluates this symbolic value at loop iteration `k` and clears the loop axis (`coeff[3] = 0`).
    fn eval_at_k(self, k: i128) -> Option<Self> {
        match self {
            Self::Affine { buf, base, coeff } => {
                let delta = coeff[3].checked_mul(k)?;
                let new_base = base.checked_add(delta)?;
                Some(Self::Affine { buf, base: new_base, coeff: [coeff[0], coeff[1], coeff[2], 0] })
            }
            other => Some(other),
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

/// Must-write span produced either by a single execution (`trip == 1, k_stride == 0`) or by a
/// fixed-trip affine loop (`k in 0..trip`, byte address shifted by `k_stride` per iteration).
#[derive(Debug, Clone, Copy)]
struct LoopSpan {
    base: i128,
    width: i128,
    coeff: [i128; 3],
    k_stride: i128,
    trip: i128,
}

impl LoopSpan {
    fn hull_span(self) -> Option<AffineSpan> {
        let span = self.k_stride.checked_mul(self.trip - 1)?;
        let lo = self.base.checked_add(span.min(0))?;
        let w = self.width.checked_add(span.abs())?;
        Some(AffineSpan { base: lo, width: w, coeff: self.coeff })
    }
}

type ScratchSpans = HashMap<usize, Vec<AffineSpan>>;
type LoopScratchSpans = HashMap<usize, Vec<LoopSpan>>;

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

/// Exact `[min, max]` over cluster axes `(ix, iy, iz)` and optional loop iteration `k`.
fn affine_bounds4(base: i128, coeff: [i128; 4], max_idx: [i128; 4]) -> Option<(i128, i128)> {
    let (mut lo, mut hi) = (base, base);
    for a in 0..4 {
        let span = coeff[a].checked_mul(max_idx[a])?;
        if span < 0 {
            lo = lo.checked_add(span)?;
        } else {
            hi = hi.checked_add(span)?;
        }
    }
    Some((lo, hi))
}

fn fits_range(base: i128, coeff: [i128; 4], max_idx: [i128; 4], min_v: i128, max_v: i128) -> bool {
    affine_bounds4(base, coeff, max_idx).is_some_and(|(lo, hi)| lo >= min_v && hi <= max_v)
}

fn scale_affine(base: i128, coeff: [i128; 4], factor: i128) -> Option<(i128, [i128; 4])> {
    Some((
        base.checked_mul(factor)?,
        [
            coeff[0].checked_mul(factor)?,
            coeff[1].checked_mul(factor)?,
            coeff[2].checked_mul(factor)?,
            coeff[3].checked_mul(factor)?,
        ],
    ))
}

fn add_affine(
    a_base: i128,
    a_coeff: [i128; 4],
    b_base: i128,
    b_coeff: [i128; 4],
    sign: i128,
) -> Option<(i128, [i128; 4])> {
    Some((
        a_base.checked_add(b_base.checked_mul(sign)?)?,
        [
            a_coeff[0].checked_add(b_coeff[0].checked_mul(sign)?)?,
            a_coeff[1].checked_add(b_coeff[1].checked_mul(sign)?)?,
            a_coeff[2].checked_add(b_coeff[2].checked_mul(sign)?)?,
            a_coeff[3].checked_add(b_coeff[3].checked_mul(sign)?)?,
        ],
    ))
}

fn eval_affine_mul_add(
    a: Sym,
    b: Sym,
    addend: Option<Sym>,
    in_limit: i128,
    out_limit: i128,
    max_idx: [i128; 4],
) -> Sym {
    let (Sym::Affine { buf: None, base: ab, coeff: ac }, Sym::Affine { buf: None, base: bb, coeff: bc }) =
        (a, b)
    else {
        return Sym::Unknown;
    };
    if !fits_range(ab, ac, max_idx, 0, in_limit) || !fits_range(bb, bc, max_idx, 0, in_limit) {
        return Sym::Unknown;
    }
    let prod = if ac == [0, 0, 0, 0] {
        scale_affine(bb, bc, ab)
    } else if bc == [0, 0, 0, 0] {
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

fn eval_sym_scalar(op: ScalarOp, srcs: &[u32], regs: &[Sym], max_idx: [i128; 4]) -> Sym {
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
        ScalarOp::SetpLtU32
        | ScalarOp::SetpGeU32
        | ScalarOp::SetpGtU32
        | ScalarOp::SetpLeU32
        | ScalarOp::SetpEqU32
        | ScalarOp::SetpNeU32 => {
            let (
                Sym::Affine { buf: None, base: ab, coeff: ac },
                Sym::Affine { buf: None, base: bb, coeff: bc },
            ) = (a, b)
            else {
                return Sym::Unknown;
            };
            let (Some((alo, ahi)), Some((blo, bhi))) =
                (affine_bounds4(ab, ac, max_idx), affine_bounds4(bb, bc, max_idx))
            else {
                return Sym::Unknown;
            };
            if alo < 0 || ahi > u32_max || blo < 0 || bhi > u32_max {
                return Sym::Unknown;
            }
            let res = match op {
                ScalarOp::SetpLtU32 => {
                    if ahi < blo {
                        Some(1)
                    } else if alo >= bhi {
                        Some(0)
                    } else {
                        None
                    }
                }
                ScalarOp::SetpGeU32 => {
                    if alo >= bhi {
                        Some(1)
                    } else if ahi < blo {
                        Some(0)
                    } else {
                        None
                    }
                }
                ScalarOp::SetpGtU32 => {
                    if alo > bhi {
                        Some(1)
                    } else if ahi <= blo {
                        Some(0)
                    } else {
                        None
                    }
                }
                ScalarOp::SetpLeU32 => {
                    if ahi <= blo {
                        Some(1)
                    } else if alo > bhi {
                        Some(0)
                    } else {
                        None
                    }
                }
                ScalarOp::SetpEqU32 => {
                    if alo == ahi && blo == bhi && alo == blo {
                        Some(1)
                    } else if ahi < blo || bhi < alo {
                        Some(0)
                    } else {
                        None
                    }
                }
                ScalarOp::SetpNeU32 => {
                    if ahi < blo || bhi < alo {
                        Some(1)
                    } else if alo == ahi && blo == bhi && alo == blo {
                        Some(0)
                    } else {
                        None
                    }
                }
                _ => unreachable!(),
            };
            res.map_or(Sym::Unknown, Sym::const_u64)
        }
        ScalarOp::AndPred => match (a.is_const_int(), b.is_const_int()) {
            (Some(0), _) | (_, Some(0)) => Sym::const_u64(0),
            (Some(x), Some(y)) => Sym::const_u64(u64::from(x != 0 && y != 0)),
            _ => Sym::Unknown,
        },
        ScalarOp::OrPred => match (a.is_const_int(), b.is_const_int()) {
            (Some(x), _) if x != 0 => Sym::const_u64(1),
            (_, Some(y)) if y != 0 => Sym::const_u64(1),
            (Some(0), Some(0)) => Sym::const_u64(0),
            _ => Sym::Unknown,
        },
        ScalarOp::AndB32 | ScalarOp::OrB32 | ScalarOp::XorB32 => {
            if matches!(op, ScalarOp::AndB32)
                && let (Sym::Affine { buf: None, base, coeff }, Some(bv)) = (a, b.is_const_int())
                && bv <= u64::from(u32::MAX)
                && fits_range(base, coeff, max_idx, 0, u32_max)
                && bv.wrapping_add(1).is_power_of_two()
                && coeff.iter().all(|&c| (c & i128::from(bv)) == 0)
            {
                return Sym::const_u64((base as u64) & bv);
            }
            let (Some(av), Some(bv)) = (a.is_const_int(), b.is_const_int()) else {
                return Sym::Unknown;
            };
            if av > u64::from(u32::MAX) || bv > u64::from(u32::MAX) {
                return Sym::Unknown;
            }
            let (x, y) = (av as u32, bv as u32);
            let r = match op {
                ScalarOp::AndB32 => x & y,
                ScalarOp::OrB32 => x | y,
                ScalarOp::XorB32 => x ^ y,
                _ => unreachable!(),
            };
            Sym::Affine { buf: None, base: i128::from(r), coeff: [0; 4] }
        }
        ScalarOp::AndB64 | ScalarOp::OrB64 | ScalarOp::XorB64 => {
            let (Some(av), Some(bv)) = (a.is_const_int(), b.is_const_int()) else {
                return Sym::Unknown;
            };
            let r = match op {
                ScalarOp::AndB64 => av & bv,
                ScalarOp::OrB64 => av | bv,
                ScalarOp::XorB64 => av ^ bv,
                _ => unreachable!(),
            };
            Sym::Affine { buf: None, base: i128::from(r), coeff: [0; 4] }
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
    max_idx: [i128; 4],
) {
    match &op.inst {
        PtxInst::Scalar { op: sop, dst, .. } => {
            regs[*dst as usize] = eval_sym_scalar(*sop, &op.srcs, regs, max_idx);
        }
        PtxInst::Load { space: Space::Param, ty, dst, addr } => {
            let base = regs[reg_of(&addr.base) as usize];
            for &d in dst {
                regs[d as usize] = Sym::Unknown;
            }
            if let Sym::Param(idx) = base {
                match launch.params.get(idx).map(|(_, v)| v) {
                    Some(ParamValue::Buffer { buffer, offset })
                        if dst.len() == 1 && addr.offset == 0 && ty.bytes() == 8 =>
                    {
                        regs[dst[0] as usize] = Sym::Affine {
                            buf: Some(*buffer),
                            base: i128::from(*offset),
                            coeff: [0, 0, 0, 0],
                        };
                    }
                    Some(ParamValue::Word(w))
                        if fixed_params.is_none_or(|fp| fp.get(idx) == Some(&true)) =>
                    {
                        for (elem, &d) in dst.iter().enumerate() {
                            regs[d as usize] = super::extract_param_elem(*w, *ty, addr.offset, elem)
                                .map_or(Sym::Unknown, Sym::const_u64);
                        }
                    }
                    _ => {}
                }
            }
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
        PtxInst::CpAsync { src, .. } | PtxInst::BulkLoad { src, .. } => Some(reg_of(&src.base)),
        _ => None,
    }
}

/// Whether every access of `program` that may reach scratch buffer `buffer` of `launch` is a reduction into it (`red`),
/// which reads nothing back and commutes with the others: the scratch is an accumulator, as a result of zeros a split
/// product's parts add into is.
pub(crate) fn only_reduces_into(program: &Program<'_>, launch: &Launch, buffer: usize) -> bool {
    let may_scratch = compute_may_point_to_scratch(program, launch, &HashSet::from([buffer]));
    program.ops.iter().all(|op| match inst_global_base(&op.inst) {
        Some(base) if may_scratch[base as usize] => matches!(op.inst, PtxInst::RedGlobal { .. }),
        _ => true,
    })
}

/// Whether every access of `program` that may reach scratch buffer `buffer` of `launch` is a read-only global load,
/// which never mutates the buffer and commutes race-free across all threads and clusters.
pub(crate) fn only_reads_from(program: &Program<'_>, launch: &Launch, buffer: usize) -> bool {
    let may_scratch = compute_may_point_to_scratch(program, launch, &HashSet::from([buffer]));
    program.ops.iter().all(|op| match inst_global_base(&op.inst) {
        Some(base) if may_scratch[base as usize] => matches!(op.inst, PtxInst::Load { space: Space::Global, .. }),
        _ => true,
    })
}

/// Rejects any scratch-derived global access statically reachable in the CFG from `seeds`
/// (including revisited loop bodies via backward branches and any tail past an unknown exit).
fn reject_reachable_scratch_accesses(
    program: &Program<'_>,
    seeds: &[usize],
    may_scratch: &[bool],
    reason: &str,
) -> Result<(), AffineError> {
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
            return Err(AffineError::Unproven(format!(
                "unverified scratch access at `{}` {reason}",
                program.text(at)
            )));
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
                PtxInst::Load { space: Space::Shared | Space::SharedCluster | Space::Global, .. }
                | PtxInst::LoadAcquireU32 { .. } => mem_tainted,
                PtxInst::Store { space: Space::Shared | Space::SharedCluster | Space::Global, src, .. } => {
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
        PtxInst::CpAsync { src, bytes: cp_bytes, src_bytes, .. } => {
            let bytes = match src_bytes {
                None => *cp_bytes,
                Some(op) => match regs[reg_of(op) as usize].is_const_int() {
                    Some(0) => return None,
                    Some(n) if n <= u64::from(*cp_bytes) => n as u32,
                    _ => *cp_bytes,
                },
            };
            Some(GlobalAccess {
                base_reg: reg_of(&src.base),
                offset: src.offset,
                bytes,
                align: *cp_bytes,
                write: false,
                reads_prior: true,
            })
        }
        PtxInst::BulkLoad { src, bytes, .. } => {
            let nbytes = regs[reg_of(bytes) as usize].is_const_int().map_or(16, |n| n as u32);
            Some(GlobalAccess {
                base_reg: reg_of(&src.base),
                offset: src.offset,
                bytes: nbytes,
                align: 16,
                write: false,
                reads_prior: true,
            })
        }
        _ => None,
    }
}

#[derive(Default)]
struct AccessBatch {
    may_writes: ScratchSpans,
    may_reads: ScratchSpans,
    max_aligns: HashMap<usize, u32>,
    must_writes: LoopScratchSpans,
    loop_write_bufs: HashSet<usize>,
}

impl AccessBatch {
    fn record_may(&mut self, buf: usize, span: AffineSpan, align: u32, write: bool, reads_prior: bool) {
        if write {
            self.may_writes.entry(buf).or_default().push(span);
            self.loop_write_bufs.insert(buf);
        }
        if reads_prior {
            self.may_reads.entry(buf).or_default().push(span);
        }
        let entry = self.max_aligns.entry(buf).or_insert(1);
        *entry = (*entry).max(align);
    }

    fn merge_into(&mut self, dst_ctx: &mut CheckCtx<'_>, dst_must: &mut LoopScratchSpans, dst_thread: &mut LoopScratchSpans) {
        for (b, spans) in self.may_writes.drain() {
            dst_ctx.may_writes.entry(b).or_default().extend(spans);
        }
        dst_ctx.loop_write_bufs.extend(self.loop_write_bufs.drain());
        for (b, spans) in self.may_reads.drain() {
            dst_ctx.may_reads.entry(b).or_default().extend(spans);
        }
        for (b, align) in self.max_aligns.drain() {
            let entry = dst_ctx.max_aligns.entry(b).or_insert(1);
            *entry = (*entry).max(align);
        }
        for (b, spans) in self.must_writes.drain() {
            dst_must.entry(b).or_default().extend(spans.iter().copied());
            dst_thread.entry(b).or_default().extend(spans);
        }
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
    loop_write_bufs: HashSet<usize>,
}

impl CheckCtx<'_> {
    fn max_idx4(&self, k_max: i128) -> [i128; 4] {
        [self.max_idx[0], self.max_idx[1], self.max_idx[2], k_max]
    }

    /// Validates a global access (unconditional or conditional, single-shot or across loop
    /// iterations `k in 0..=k_max`) against scratch permissions, natural affine alignment,
    /// wrap-free bounds, and read-before-write initialization.
    fn validate_access(
        &self,
        access: GlobalAccess,
        regs: &[Sym],
        written_ctx: (&LoopScratchSpans, &LoopScratchSpans),
        k_max: i128,
        stmt_text: &str,
    ) -> Result<Option<(usize, AffineSpan, LoopSpan)>, AffineError> {
        let max_idx4 = self.max_idx4(k_max);
        let addr_sym = match regs[access.base_reg as usize] {
            Sym::Affine { buf: Some(b), base, coeff } => match base.checked_add(i128::from(access.offset)) {
                Some(new_base) if fits_range(new_base, coeff, max_idx4, 0, i128::from(u64::MAX)) => {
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
                let coeff3 = [coeff[0], coeff[1], coeff[2]];
                if access.write && !buf.writable {
                    return Err(AffineError::Defect(format!(
                        "scratch access at `{stmt_text}` writes read-only buffer {b}"
                    )));
                }
                if align > 1
                    && (base.rem_euclid(align) != 0
                        || (0..4).any(|a| max_idx4[a] > 0 && coeff[a].rem_euclid(align) != 0))
                {
                    return Err(AffineError::Defect(format!(
                        "scratch access at `{stmt_text}` is not {align}-byte aligned across all clusters"
                    )));
                }
                if !(0..3).all(|a| self.fixed_axes[a] || coeff[a] >= 0) {
                    return Err(AffineError::Defect(format!(
                        "scratch access at `{stmt_text}` has negative stride on a dynamic grid axis"
                    )));
                }
                let buf_bytes = i128::from(buf.bytes);
                let check_endpoint = |ep_base: i128| -> bool {
                    let wide_ok = affine_bounds(ep_base, coeff3, self.max_idx).is_some_and(|(lo, hi)| {
                        lo >= 0 && hi.checked_add(total).is_some_and(|e| e <= i128::from(u64::MAX))
                    });
                    let concrete_ok = affine_bounds(ep_base, coeff3, self.concrete_idx)
                        .is_some_and(|(lo, hi)| lo >= 0 && hi + total <= buf_bytes);
                    let abi_size_ok = target.abi_size_bound.is_none_or(|bound| {
                        bound.check_access_bounds(
                            ep_base,
                            total,
                            coeff3,
                            self.fixed_axes,
                            self.counts,
                            self.max_counts,
                        )
                    });
                    wide_ok && concrete_ok && abi_size_ok
                };
                let end_base = coeff[3].checked_mul(k_max).and_then(|s| base.checked_add(s));
                let endpoints_ok = check_endpoint(base)
                    && (k_max == 0 || end_base.is_some_and(check_endpoint));
                if !endpoints_ok {
                    return Err(AffineError::Defect(format!(
                        "scratch access at `{stmt_text}` may exceed bounds of buffer {b} ({buf_bytes} B)"
                    )));
                }
                let loop_span = LoopSpan {
                    base,
                    width: total,
                    coeff: coeff3,
                    k_stride: coeff[3],
                    trip: k_max + 1,
                };
                let Some(hull_span) = loop_span.hull_span() else {
                    return Err(AffineError::Defect(format!(
                        "scratch access at `{stmt_text}` overflows loop hull"
                    )));
                };
                if access.reads_prior && !buf.initialized {
                    let (prior_written, pass_written) = written_ctx;
                    let covered_by_prior = prior_written.get(&b).is_some_and(|written| {
                        let same_coeff: Vec<LoopSpan> =
                            written.iter().copied().filter(|w| w.coeff == coeff3).collect();
                        if same_coeff.is_empty() {
                            return false;
                        }
                        // 1. Direct lattice containment against any single completed prior
                        // loop/span (every iteration `0..w.trip` finished before `k = 0`), a loop's
                        // lattice joined by the single writes at its adjacent points (`joined_lattice`).
                        let lattice_hit = same_coeff.iter().map(|w| joined_lattice(*w, &same_coeff)).any(|w| {
                            let w = &w;
                            if w.k_stride == 0 {
                                w.base <= hull_span.base
                                    && hull_span.base + hull_span.width <= w.base + w.width
                            } else if coeff[3] == 0 && k_max == 0 {
                                let step = w.k_stride.abs();
                                let diff = base - w.base;
                                let rem = diff.rem_euclid(step);
                                let q = (diff - rem) / w.k_stride;
                                q >= 0 && q < w.trip && rem + total <= w.width
                            } else if coeff[3].rem_euclid(w.k_stride.abs()) == 0 {
                                let step = w.k_stride.abs();
                                let diff = base - w.base;
                                let rem = diff.rem_euclid(step);
                                let q0 = (diff - rem) / w.k_stride;
                                let dq = coeff[3] / w.k_stride;
                                let Some(q_end) = dq.checked_mul(k_max).and_then(|d| q0.checked_add(d))
                                else {
                                    return false;
                                };
                                rem + total <= w.width
                                    && q0 >= 0
                                    && q0 < w.trip
                                    && q_end >= 0
                                    && q_end < w.trip
                            } else {
                                false
                            }
                        });
                        if lattice_hit {
                            return true;
                        }
                        // 2. Coalesced contiguous coverage across completed prior must-writes by
                        // this thread (never includes in-progress same-loop writes whose future
                        // iterations `q > k` have not executed yet).
                        let mut intervals: Vec<(i128, i128)> = collapse_must_writes(&same_coeff)
                            .into_iter()
                            .map(|s| (s.base, s.base + s.width))
                            .collect();
                        intervals.sort_unstable_by_key(|&(lo, _)| lo);
                        let mut merged: Vec<(i128, i128)> = Vec::new();
                        for (lo, hi) in intervals {
                            if let Some(last) = merged.last_mut()
                                && lo <= last.1
                            {
                                last.1 = last.1.max(hi);
                            } else {
                                merged.push((lo, hi));
                            }
                        }
                        let r_lo = hull_span.base;
                        let r_hi = hull_span.base + hull_span.width;
                        merged.iter().any(|&(lo, hi)| lo <= r_lo && r_hi <= hi)
                    });
                    let covered_by_pass = !covered_by_prior
                        && pass_written.get(&b).is_some_and(|written| {
                            let same_coeff: Vec<LoopSpan> =
                                written.iter().copied().filter(|w| w.coeff == coeff3).collect();
                            if same_coeff.is_empty() {
                                return false;
                            }
                            // 1. Causal lattice containment against an earlier store in this same
                            // loop pass: at iteration `k in 0..=k_max`, only store iterations
                            // `q in 0..=k` have executed. Because `q(k)` and `k - q(k)` are both
                            // affine in `k`, `0 <= q(k) <= k` for all `k in 0..=k_max` iff
                            // `q(0) == 0` and `0 <= q(k_max) <= k_max`.
                            let causal_hit = same_coeff.iter().any(|w| {
                                if w.k_stride == 0 {
                                    w.base <= hull_span.base
                                        && hull_span.base + hull_span.width <= w.base + w.width
                                } else if coeff[3] == 0 && k_max == 0 {
                                    let step = w.k_stride.abs();
                                    let diff = base - w.base;
                                    let rem = diff.rem_euclid(step);
                                    let q = (diff - rem) / w.k_stride;
                                    q == 0 && q < w.trip && rem + total <= w.width
                                } else if coeff[3].rem_euclid(w.k_stride.abs()) == 0 {
                                    let step = w.k_stride.abs();
                                    let diff = base - w.base;
                                    let rem = diff.rem_euclid(step);
                                    let q0 = (diff - rem) / w.k_stride;
                                    let dq = coeff[3] / w.k_stride;
                                    let Some(q_end) =
                                        dq.checked_mul(k_max).and_then(|d| q0.checked_add(d))
                                    else {
                                        return false;
                                    };
                                    rem + total <= w.width
                                        && q0 == 0
                                        && q0 < w.trip
                                        && q_end >= 0
                                        && q_end <= k_max
                                        && q_end < w.trip
                                } else {
                                    false
                                }
                            });
                            if causal_hit {
                                return true;
                            }
                            // 2. Same-iteration contiguous piece coalescing: multiple earlier
                            // stores in this pass advancing at the exact same `k_stride == coeff[3]`
                            // all execute at iteration `k` before this load.
                            let mut same_iter: Vec<(i128, i128)> = same_coeff
                                .iter()
                                .filter(|w| w.k_stride == coeff[3] && w.trip > k_max)
                                .map(|w| (w.base, w.base + w.width))
                                .collect();
                            same_iter.sort_unstable_by_key(|&(lo, _)| lo);
                            let mut merged: Vec<(i128, i128)> = Vec::new();
                            for (lo, hi) in same_iter {
                                if let Some(last) = merged.last_mut()
                                    && lo <= last.1
                                {
                                    last.1 = last.1.max(hi);
                                } else {
                                    merged.push((lo, hi));
                                }
                            }
                            merged.iter().any(|&(lo, hi)| lo <= base && base + total <= hi)
                        });
                    if !(covered_by_prior || covered_by_pass) {
                        return Err(AffineError::Defect(format!(
                            "scratch access at `{stmt_text}` may read uninitialized buffer {b}"
                        )));
                    }
                }
                if access.write
                    && self.launch.buffers[b].unique_writes
                    && loop_span.trip > 1
                    && loop_span.k_stride.abs() < loop_span.width
                {
                    return Err(AffineError::Defect(format!(
                        "unique-write scratch buffer {b} loop write overlaps across iterations at `{stmt_text}`"
                    )));
                }
                Ok(Some((b, hull_span, loop_span)))
            }
            Sym::Affine { buf: Some(_), .. } => Ok(None),
            _ => {
                if self.may_scratch[access.base_reg as usize] {
                    Err(AffineError::Unproven(format!(
                        "scratch access at `{stmt_text}` has non-affine or wrapping address"
                    )))
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn check_access(
        &mut self,
        access: GlobalAccess,
        regs: &[Sym],
        thread_written: &LoopScratchSpans,
        stmt_text: &str,
    ) -> Result<Option<(usize, LoopSpan)>, AffineError> {
        let empty_pass = LoopScratchSpans::new();
        let Some((b, hull_span, loop_span)) =
            self.validate_access(access, regs, (thread_written, &empty_pass), 0, stmt_text)?
        else {
            return Ok(None);
        };
        if access.write {
            self.may_writes.entry(b).or_default().push(hull_span);
        }
        if access.reads_prior {
            self.may_reads.entry(b).or_default().push(hull_span);
        }
        let entry = self.max_aligns.entry(b).or_insert(1);
        *entry = (*entry).max(access.align);
        Ok(Some((b, loop_span)))
    }
}

#[derive(Debug, Clone, Copy)]
enum IntCmpRel {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl IntCmpRel {
    const fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
        }
    }

    const fn negate(self) -> Self {
        match self {
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
        }
    }

    const fn eval(self, a: i128, b: i128) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum IntCmpWidth {
    U32,
    S32,
    U64,
    S64,
}

impl IntCmpWidth {
    const fn domain(self) -> (i128, i128) {
        match self {
            Self::U32 => (0, u32::MAX as i128),
            Self::S32 => (i32::MIN as i128, i32::MAX as i128),
            Self::U64 => (0, u64::MAX as i128),
            Self::S64 => (i64::MIN as i128, i64::MAX as i128),
        }
    }

    const fn decode_const(self, raw: i128) -> Option<i128> {
        let bits = raw as u64;
        let v = match self {
            Self::U32 => (bits as u32) as i128,
            Self::S32 => (bits as u32 as i32) as i128,
            Self::U64 => bits as i128,
            Self::S64 => (bits as i64) as i128,
        };
        let (lo, hi) = self.domain();
        if v >= lo && v <= hi { Some(v) } else { None }
    }
}

const fn classify_int_setp(op: ScalarOp) -> Option<(IntCmpRel, IntCmpWidth)> {
    use IntCmpRel::*;
    use IntCmpWidth::*;
    match op {
        ScalarOp::SetpLtU32 => Some((Lt, U32)),
        ScalarOp::SetpLeU32 => Some((Le, U32)),
        ScalarOp::SetpGtU32 => Some((Gt, U32)),
        ScalarOp::SetpGeU32 => Some((Ge, U32)),
        ScalarOp::SetpEqU32 => Some((Eq, U32)),
        ScalarOp::SetpNeU32 => Some((Ne, U32)),
        ScalarOp::SetpLtS32 => Some((Lt, S32)),
        ScalarOp::SetpLeS32 => Some((Le, S32)),
        ScalarOp::SetpGtS32 => Some((Gt, S32)),
        ScalarOp::SetpGeS32 => Some((Ge, S32)),
        ScalarOp::SetpEqS32 => Some((Eq, S32)),
        ScalarOp::SetpLtU64 => Some((Lt, U64)),
        ScalarOp::SetpLeU64 => Some((Le, U64)),
        ScalarOp::SetpGtU64 => Some((Gt, U64)),
        ScalarOp::SetpGeU64 => Some((Ge, U64)),
        ScalarOp::SetpEqU64 => Some((Eq, U64)),
        ScalarOp::SetpNeU64 => Some((Ne, U64)),
        ScalarOp::SetpLtS64 => Some((Lt, S64)),
        ScalarOp::SetpLeS64 => Some((Le, S64)),
        ScalarOp::SetpGtS64 => Some((Gt, S64)),
        ScalarOp::SetpGeS64 => Some((Ge, S64)),
        _ => None,
    }
}

/// Solves exact `n_true >= 0` such that `rel(v0 + step * j, lim)` is TRUE for all `0 <= j < n_true`
/// and FALSE at `j = n_true`, with both operands staying strictly within `width.domain()` across
/// all cluster indices `0..=max_idx` and all `0 <= j <= n_true` (zero finite-width wrap). Returns
/// `None` if non-terminating, wrapping, or non-affine.
fn solve_cmp_true_count(
    rel: IntCmpRel,
    width: IntCmpWidth,
    lhs: Sym,
    rhs: Sym,
    continue_when_true: bool,
    max_idx: [i128; 3],
) -> Option<u64> {
    let (Sym::Affine { buf: lbuf, base: lb, coeff: lc }, Sym::Affine { buf: rbuf, base: rb, coeff: rc }) =
        (lhs, rhs)
    else {
        return None;
    };
    if lbuf != rbuf || lc[..3] != rc[..3] {
        return None;
    }
    if lbuf.is_some() && !matches!(width, IntCmpWidth::U64) {
        return None;
    }
    let (v0_raw, step, lim_raw, norm_rel) = if lc[3] != 0 && rc[3] == 0 {
        (lb, lc[3], rb, rel)
    } else if rc[3] != 0 && lc[3] == 0 {
        (rb, rc[3], lb, rel.flip())
    } else {
        return None;
    };
    let cont_rel = if continue_when_true { norm_rel } else { norm_rel.negate() };
    let (dom_lo, dom_hi) = width.domain();
    let (v0, lim) = if lbuf.is_some() {
        if v0_raw < dom_lo || v0_raw > dom_hi || lim_raw < dom_lo || lim_raw > dom_hi {
            return None;
        }
        (v0_raw, lim_raw)
    } else {
        let lim = width.decode_const(lim_raw)?;
        if v0_raw < dom_lo || v0_raw > dom_hi {
            return None;
        }
        (v0_raw, lim)
    };

    if !cont_rel.eval(v0, lim) {
        let zero_idx = [max_idx[0], max_idx[1], max_idx[2], 0];
        if !fits_range(lb, lc, zero_idx, dom_lo, dom_hi)
            || !fits_range(rb, rc, zero_idx, dom_lo, dom_hi)
        {
            return None;
        }
        return Some(0);
    }
    let n: i128 = match (cont_rel, step > 0) {
        (IntCmpRel::Lt, true) => {
            let diff = lim.checked_sub(v0)?;
            if diff <= 0 { return None; }
            (diff - 1) / step + 1
        }
        (IntCmpRel::Le, true) => {
            let diff = lim.checked_sub(v0)?;
            if diff < 0 { return None; }
            diff / step + 1
        }
        (IntCmpRel::Gt, false) => {
            let diff = v0.checked_sub(lim)?;
            let pos = step.checked_neg()?;
            if diff <= 0 { return None; }
            (diff - 1) / pos + 1
        }
        (IntCmpRel::Ge, false) => {
            let diff = v0.checked_sub(lim)?;
            let pos = step.checked_neg()?;
            if diff < 0 { return None; }
            diff / pos + 1
        }
        (IntCmpRel::Ne, true) => {
            let diff = lim.checked_sub(v0)?;
            if diff <= 0 || diff % step != 0 { return None; }
            diff / step
        }
        (IntCmpRel::Ne, false) => {
            let diff = v0.checked_sub(lim)?;
            let pos = step.checked_neg()?;
            if diff <= 0 || diff % pos != 0 { return None; }
            diff / pos
        }
        (IntCmpRel::Eq, _) => 1,
        _ => return None,
    };
    if n < 0 {
        return None;
    }
    let full_idx = [max_idx[0], max_idx[1], max_idx[2], n];
    if !fits_range(lb, lc, full_idx, dom_lo, dom_hi)
        || !fits_range(rb, rc, full_idx, dom_lo, dom_hi)
    {
        return None;
    }
    let v_last = v0.checked_add(step.checked_mul(n)?)?;
    if v_last < dom_lo || v_last > dom_hi {
        return None;
    }
    if n > 0 {
        let v_prev = v0.checked_add(step.checked_mul(n - 1)?)?;
        if !cont_rel.eval(v_prev, lim) || cont_rel.eval(v_last, lim) {
            return None;
        }
    }
    u64::try_from(n).ok()
}

#[derive(Debug, Clone)]
struct NaturalLoop {
    header: usize,
    latch: usize,
    /// `Some(pc)` for Form A unconditional-latch loop with one conditional exit at `pc` in
    /// `[header..latch]` (covers both top-tested `while` and mid-tested `do-while`);
    /// `None` for Form B bottom-tested `do-while` loop (conditional latch).
    top_exit_pc: Option<usize>,
    loop_exit: usize,
    setp_pc: usize,
    rel: IntCmpRel,
    width: IntCmpWidth,
    continue_when_true: bool,
    /// Verified single-entry, scratch-free nested natural loops inside `[header..latch]` indexed by
    /// their header pc.
    inner_loops: HashMap<usize, NaturalLoop>,
}

fn find_unique_setp_def(
    program: &Program<'_>,
    pred_reg: u32,
    range: Range<usize>,
) -> Option<(usize, IntCmpRel, IntCmpWidth)> {
    let mut found: Option<(usize, IntCmpRel, IntCmpWidth)> = None;
    for at in range {
        let op = &program.ops[at];
        if op.defs.contains(&pred_reg) {
            if op.guard.is_some() || found.is_some() {
                return None;
            }
            if let PtxInst::Scalar { op: sop, .. } = &op.inst
                && let Some((rel, width)) = classify_int_setp(*sop)
            {
                found = Some((at, rel, width));
            } else {
                return None;
            }
        }
    }
    found
}

/// Validates a half-open section `[start..end)` of a loop body, collecting any single-entry,
/// scratch-free nested natural loops when `may_scratch` is `Some`. Rejects `ret`, out-of-section
/// jumps, non-reconverging forward diamonds, and any backward branch that is not a verified
/// scratch-free nested natural loop.
fn validate_loop_section(
    program: &Program<'_>,
    outer_header: usize,
    outer_latch: usize,
    start: usize,
    end: usize,
    may_scratch: Option<&[bool]>,
    inner_loops: &mut HashMap<usize, NaturalLoop>,
) -> bool {
    // Map each potential inner loop header in `[start..end)` to its furthest backedge latch in `[start..end)`.
    let mut backedges: HashMap<usize, usize> = HashMap::new();
    for (at, op) in program.ops.iter().enumerate().take(end).skip(start) {
        if matches!(&op.inst, PtxInst::Bra { .. }) && op.target <= at {
            if op.target < start {
                return false;
            }
            backedges
                .entry(op.target)
                .and_modify(|l| *l = (*l).max(at))
                .or_insert(at);
        }
    }

    let mut at = start;
    while at < end {
        if let Some(&inner_latch) = backedges.get(&at) {
            let Some(ms) = may_scratch else {
                return false;
            };
            // Inner loop must be flat (no depth-3 nesting), single-entry, exit at `inner_latch + 1`,
            // and touch zero `may_scratch` base registers.
            let Some(inner) = analyze_natural_loop(program, at, inner_latch, None) else {
                return false;
            };
            if inner.loop_exit != inner_latch + 1 {
                return false;
            }
            let touches_scratch = program.ops[at..=inner_latch].iter().any(|op| {
                inst_global_base(&op.inst).is_some_and(|base| ms[base as usize])
            });
            if touches_scratch {
                return false;
            }
            // Reject any jump from outside `[at..=inner_latch]` into the middle `(at..=inner_latch]`.
            let has_side_entry = program.ops[outer_header..outer_latch]
                .iter()
                .enumerate()
                .any(|(off, op)| {
                    let pc = outer_header + off;
                    let outside = pc < at || pc > inner_latch;
                    outside
                        && matches!(&op.inst, PtxInst::Bra { .. })
                        && op.target > at
                        && op.target <= inner_latch
                });
            if has_side_entry {
                return false;
            }
            inner_loops.insert(at, inner);
            at = inner_latch + 1;
            continue;
        }
        let op = &program.ops[at];
        match &op.inst {
            PtxInst::Ret => return false,
            PtxInst::Bra { .. } => {
                if op.target <= at
                    || op.target > end
                    || !region_reconverges(program, at, op.target)
                {
                    return false;
                }
                // Forward branch must not jump into the middle of a nested loop.
                if backedges
                    .iter()
                    .any(|(&ih, &il)| op.target > ih && op.target <= il)
                {
                    return false;
                }
            }
            _ => {}
        }
        at += 1;
    }
    true
}

/// Recognizes a single-entry, single-backedge natural loop `[header..=latch]` with no `ret`,
/// optionally containing flat scratch-free inner natural loops when `may_scratch` is `Some`, and
/// a single integer `setp` exit condition (Form A unconditional latch with one conditional exit,
/// covering top-tested `while` and mid-tested `do-while`, or Form B conditional latch `do-while`).
fn analyze_natural_loop(
    program: &Program<'_>,
    header: usize,
    latch: usize,
    may_scratch: Option<&[bool]>,
) -> Option<NaturalLoop> {
    if header > latch || latch >= program.ops.len() {
        return None;
    }
    let latch_op = &program.ops[latch];
    if !matches!(&latch_op.inst, PtxInst::Bra { .. }) || latch_op.target != header {
        return None;
    }

    let mut inner_loops = HashMap::new();
    if let Some(guard) = &latch_op.guard {
        // Form B: bottom-tested `do-while`.
        if !validate_loop_section(program, header, latch, header, latch, may_scratch, &mut inner_loops) {
            return None;
        }
        let (setp_pc, rel, width) = find_unique_setp_def(program, guard.pred, header..latch)?;
        if inner_loops.values().any(|in_l| setp_pc >= in_l.header && setp_pc <= in_l.latch) {
            return None;
        }
        for op in &program.ops[header..setp_pc] {
            if matches!(&op.inst, PtxInst::Bra { .. }) && op.target > setp_pc {
                return None;
            }
        }
        return Some(NaturalLoop {
            header,
            latch,
            top_exit_pc: None,
            loop_exit: latch + 1,
            setp_pc,
            rel,
            width,
            continue_when_true: !guard.negated,
            inner_loops,
        });
    }

    // Form A: unconditional `bra header` at `latch` with one conditional exit `exit_pc` in
    // `[header..latch]` jumping past `latch` (covers both top-tested `while` and mid-tested loops).
    let mut exit_pc: Option<usize> = None;
    for (at, op) in program.ops.iter().enumerate().take(latch).skip(header) {
        match &op.inst {
            PtxInst::Ret => return None,
            PtxInst::Bra { .. } if op.target > latch => {
                if exit_pc.is_some() || op.guard.is_none() {
                    return None;
                }
                exit_pc = Some(at);
            }
            _ => {}
        }
    }
    let exit_pc = exit_pc?;
    let exit_op = &program.ops[exit_pc];
    let guard = exit_op.guard.as_ref()?;
    if !validate_loop_section(program, header, latch, header, exit_pc, may_scratch, &mut inner_loops)
        || !validate_loop_section(
            program,
            header,
            latch,
            exit_pc + 1,
            latch,
            may_scratch,
            &mut inner_loops,
        )
    {
        return None;
    }
    let (setp_pc, rel, width) = find_unique_setp_def(program, guard.pred, header..exit_pc)?;
    if inner_loops.values().any(|in_l| setp_pc >= in_l.header && setp_pc <= in_l.latch) {
        return None;
    }
    for op in &program.ops[header..setp_pc] {
        if matches!(&op.inst, PtxInst::Bra { .. }) && op.target > setp_pc {
            return None;
        }
    }
    Some(NaturalLoop {
        header,
        latch,
        top_exit_pc: Some(exit_pc),
        loop_exit: exit_op.target,
        setp_pc,
        rel,
        width,
        continue_when_true: guard.negated,
        inner_loops,
    })
}

/// Evaluates a loop-free, self-contained forward diamond `(pc..join)` under an unknown guard,
/// checking every scratch access inside it without crediting `must_writes`, and forgetting every
/// register modified inside `(pc..join)` on exit. Shared by both top-level execution and fixed-trip
/// loop summarization.
#[allow(clippy::too_many_arguments)]
fn eval_unknown_diamond(
    program: &Program<'_>,
    pc: usize,
    join: usize,
    regs: &mut [Sym],
    k_max: i128,
    ctx: &CheckCtx<'_>,
    written_ctx: (&LoopScratchSpans, &LoopScratchSpans),
    fixed_params: Option<&[bool]>,
    batch: &mut AccessBatch,
) -> Result<(), AffineError> {
    let max_idx4 = ctx.max_idx4(k_max);
    let mut branch_regs = regs.to_vec();
    let mut pending_forgets: Vec<(usize, Range<usize>)> = Vec::new();
    for inner_pc in pc + 1..join {
        for (target, range) in &pending_forgets {
            if *target == inner_pc {
                for op_in in &program.ops[range.clone()] {
                    for &def in &op_in.defs {
                        branch_regs[def as usize] = Sym::Unknown;
                    }
                }
            }
        }
        let inner = &program.ops[inner_pc];
        if let Some(acc) = classify_global_access(&inner.inst, &branch_regs)
            && let Some((b, hull, _)) = ctx.validate_access(
                acc,
                &branch_regs,
                written_ctx,
                k_max,
                &program.text(inner_pc),
            )?
        {
            batch.record_may(b, hull, acc.align, acc.write, acc.reads_prior);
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
            eval_data_op(inner, &mut branch_regs, ctx.launch, fixed_params, max_idx4);
        } else {
            for &def in &inner.defs {
                branch_regs[def as usize] = Sym::Unknown;
            }
        }
    }
    for inner in &program.ops[pc + 1..join] {
        for &def in &inner.defs {
            regs[def as usize] = Sym::Unknown;
        }
    }
    Ok(())
}

type LoopPassResult = (Vec<Sym>, Sym, Sym, AccessBatch);
type LoopGroupKey = ([i128; 3], i128, i128);

#[derive(Clone, Copy)]
struct LoopSimEnv<'a, 'p, 'c> {
    program: &'a Program<'p>,
    info: &'a NaturalLoop,
    ctx: &'a CheckCtx<'c>,
    prior_written: &'a LoopScratchSpans,
    fixed_params: Option<&'a [bool]>,
    check_accesses: bool,
}

impl<'a, 'p, 'c> LoopSimEnv<'a, 'p, 'c> {
    /// Evaluates one contiguous slice `[start_pc..end_pc)` of a loop body at iteration bound `k_cur`,
    /// capturing `setp` operands if `info.setp_pc` falls within the slice.
    fn simulate_range(
        &self,
        start_pc: usize,
        end_pc: usize,
        regs: &mut [Sym],
        k_cur: i128,
        pass_written: &mut LoopScratchSpans,
        batch: &mut AccessBatch,
    ) -> Result<Option<Option<(Sym, Sym)>>, AffineError> {
        let max_idx4 = self.ctx.max_idx4(k_cur);
        let mut setp_operands: Option<(Sym, Sym)> = None;
        let mut pc = start_pc;
        while pc < end_pc {
            if let Some(inner) = self.info.inner_loops.get(&pc) {
                let Some(inner_post) = summarize_scratch_free_inner_loop(
                    self.program,
                    inner,
                    regs,
                    self.ctx,
                    self.fixed_params,
                ) else {
                    return Ok(None);
                };
                for op_in in &self.program.ops[inner.header..=inner.latch] {
                    for &def in &op_in.defs {
                        regs[def as usize] = inner_post[def as usize];
                    }
                }
                pc = inner.loop_exit;
                continue;
            }
            let op = &self.program.ops[pc];
            if pc == self.info.setp_pc {
                let lhs = op.srcs.first().map_or(Sym::Unknown, |&r| regs[r as usize]);
                let rhs = op.srcs.get(1).map_or(Sym::Unknown, |&r| regs[r as usize]);
                setp_operands = Some((lhs, rhs));
            }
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
                    PtxInst::Bra { .. }
                        if op.target > pc
                            && op.target <= end_pc
                            && region_reconverges(self.program, pc, op.target) =>
                    {
                        if self.check_accesses {
                            eval_unknown_diamond(
                                self.program,
                                pc,
                                op.target,
                                regs,
                                k_cur,
                                self.ctx,
                                (self.prior_written, pass_written),
                                self.fixed_params,
                                batch,
                            )?;
                        } else {
                            for inner in &self.program.ops[pc + 1..op.target] {
                                for &def in &inner.defs {
                                    regs[def as usize] = Sym::Unknown;
                                }
                            }
                        }
                        pc = op.target;
                    }
                    PtxInst::Bra { .. } | PtxInst::Ret => return Ok(None),
                    _ => {
                        if self.check_accesses
                            && let Some(acc) = classify_global_access(&op.inst, regs)
                            && let Some((b, hull, _)) = self.ctx.validate_access(
                                acc,
                                regs,
                                (self.prior_written, pass_written),
                                k_cur,
                                &self.program.text(pc),
                            )?
                        {
                            batch.record_may(b, hull, acc.align, acc.write, acc.reads_prior);
                        }
                        for &def in &op.defs {
                            regs[def as usize] = Sym::Unknown;
                        }
                        pc += 1;
                    }
                },
                GuardState::True => match &op.inst {
                    PtxInst::Ret => return Ok(None),
                    PtxInst::Bra { .. } => {
                        if op.target <= pc || op.target > end_pc {
                            return Ok(None);
                        }
                        pc = op.target;
                    }
                    _ => {
                        if self.check_accesses
                            && let Some(acc) = classify_global_access(&op.inst, regs)
                            && let Some((b, hull, lspan)) = self.ctx.validate_access(
                                acc,
                                regs,
                                (self.prior_written, pass_written),
                                k_cur,
                                &self.program.text(pc),
                            )?
                        {
                            batch.record_may(b, hull, acc.align, acc.write, acc.reads_prior);
                            if acc.write && !acc.reads_prior {
                                batch.must_writes.entry(b).or_default().push(lspan);
                                pass_written.entry(b).or_default().push(lspan);
                            }
                        }
                        eval_data_op(op, regs, self.ctx.launch, self.fixed_params, max_idx4);
                        pc += 1;
                    }
                },
            }
        }
        Ok(Some(setp_operands))
    }

    /// Simulates one symbolic pass of a natural loop body `[header..latch)`, using `k_pre_max` for
    /// `[header..exit_pc)` and `k_post_max` for `(exit_pc..latch)` on Form A loops (so mid-tested
    /// `post_body` decrements over `0..n_true` never wrap on the final exiting iteration), or
    /// `k_post_max` across the whole body on Form B loops.
    fn simulate_pass(
        &self,
        regs_start: &[Sym],
        k_pre_max: i128,
        k_post_max: i128,
    ) -> Result<Option<LoopPassResult>, AffineError> {
        let mut regs = regs_start.to_vec();
        let mut batch = AccessBatch::default();
        let mut pass_written = LoopScratchSpans::new();
        let (tail_start, pre_setp) = if let Some(exit_pc) = self.info.top_exit_pc {
            let Some(s) = self.simulate_range(
                self.info.header, exit_pc, &mut regs, k_pre_max, &mut pass_written, &mut batch,
            )?
            else {
                return Ok(None);
            };
            (exit_pc + 1, Some(s))
        } else {
            (self.info.header, None)
        };
        let Some(tail_setp) = self.simulate_range(
            tail_start, self.info.latch, &mut regs, k_post_max, &mut pass_written, &mut batch,
        )?
        else {
            return Ok(None);
        };
        let Some((lhs, rhs)) = pre_setp.unwrap_or(tail_setp) else {
            return Ok(None);
        };
        Ok(Some((regs, lhs, rhs, batch)))
    }

    /// Executes the Form A exiting prefix `[header..exit_pc)` at `k_cur = 0` in place on `regs`.
    fn simulate_exit_prefix(
        &self,
        regs: &mut [Sym],
        exit_pc: usize,
    ) -> Result<Option<AccessBatch>, AffineError> {
        let mut batch = AccessBatch::default();
        let mut pass_written = LoopScratchSpans::new();
        let Some(_) = self.simulate_range(
            self.info.header,
            exit_pc,
            regs,
            0,
            &mut pass_written,
            &mut batch,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(batch))
    }
}

/// Builds the initial affine-inductive hypothesis centered at `regs_1` (`k' = 0` is iteration 1)
/// from iteration 0's transition `regs_0 -> regs_1`.
fn build_inductive_hypothesis(regs_0: &[Sym], regs_1: &[Sym]) -> Vec<Sym> {
    let mut regs_ind = vec![Sym::Unknown; regs_1.len()];
    for r in 0..regs_1.len() {
        regs_ind[r] = match (regs_0[r], regs_1[r]) {
            (
                Sym::Affine { buf: b0, base: a0, coeff: c0 },
                Sym::Affine { buf: b1, base: a1, coeff: c1 },
            ) if b0 == b1 && c0[..3] == c1[..3] && c0[3] == 0 && c1[3] == 0 => {
                match a1.checked_sub(a0) {
                    Some(step) => Sym::Affine { buf: b1, base: a1, coeff: [c1[0], c1[1], c1[2], step] },
                    None => Sym::Unknown,
                }
            }
            (Sym::Param(p0), Sym::Param(p1)) if p0 == p1 => Sym::Param(p1),
            _ => Sym::Unknown,
        };
    }
    regs_ind
}

fn rem_trip_bounds(info: &NaturalLoop, n_true: u64) -> Option<(i128, i128, u64)> {
    if info.top_exit_pc.is_some() {
        Some((i128::from(n_true), i128::from(n_true.saturating_sub(1)), n_true))
    } else {
        let t = n_true.checked_add(1)?;
        let km = i128::from(t - 1);
        Some((km, km, t))
    }
}

/// Widening fixpoint (height 2 per register: `Affine`/`Param` -> `Unknown`) proving that `regs_ind`
/// is inductive across `0..rem_trip` and re-verifying the exact trip count `rem_trip`.
fn converge_inductive_loop(
    env: &LoopSimEnv<'_, '_, '_>,
    regs_ind: &mut [Sym],
    rem_trip: u64,
    k_pre_max: i128,
    k_post_max: i128,
) -> Result<Option<(Vec<Sym>, bool)>, AffineError> {
    let unchecked = LoopSimEnv { check_accesses: false, ..*env };
    let mut widened_any = false;
    for _ in 0..=regs_ind.len() {
        let Some((regs_after, ind_lhs, ind_rhs, _)) =
            unchecked.simulate_pass(regs_ind, k_pre_max, k_post_max)?
        else {
            return Ok(None);
        };
        let mut widened = false;
        for r in 0..regs_ind.len() {
            let ok = match regs_ind[r] {
                Sym::Unknown => true,
                Sym::Param(p) => regs_after[r] == Sym::Param(p),
                Sym::Affine { buf, base, coeff } => base
                    .checked_add(coeff[3])
                    .map(|nb| Sym::Affine { buf, base: nb, coeff })
                    .is_some_and(|e| regs_after[r] == e),
            };
            if !ok {
                regs_ind[r] = Sym::Unknown;
                widened = true;
            }
        }
        if widened {
            widened_any = true;
            continue;
        }
        let Some(check_n) = solve_cmp_true_count(
            env.info.rel,
            env.info.width,
            ind_lhs,
            ind_rhs,
            env.info.continue_when_true,
            env.ctx.max_idx,
        ) else {
            return Ok(None);
        };
        let Some((_, _, check_trip)) = rem_trip_bounds(env.info, check_n) else {
            return Ok(None);
        };
        if check_trip != rem_trip {
            return Ok(None);
        }
        return Ok(Some((regs_after, widened_any)));
    }
    Ok(None)
}

/// Evaluates post-loop register values after `rem_trip` inductive iterations (running the Form A
/// exiting prefix `[header..exit_pc)` unchecked on `eval_at_k(rem_trip)` or taking Form B's
/// `final_after` at `k_post_max`).
fn eval_post_loop_regs(
    env: &LoopSimEnv<'_, '_, '_>,
    regs_ind: &[Sym],
    final_after: &[Sym],
    rem_trip: u64,
    k_post_max: i128,
) -> Result<Option<Vec<Sym>>, AffineError> {
    let mut post = vec![Sym::Unknown; regs_ind.len()];
    if let Some(exit_pc) = env.info.top_exit_pc {
        for r in 0..regs_ind.len() {
            let Some(v) = regs_ind[r].eval_at_k(i128::from(rem_trip)) else {
                return Ok(None);
            };
            post[r] = v;
        }
        let empty_prior = LoopScratchSpans::new();
        let exit_env = LoopSimEnv {
            prior_written: &empty_prior,
            check_accesses: false,
            ..*env
        };
        if exit_env.simulate_exit_prefix(&mut post, exit_pc)?.is_none() {
            return Ok(None);
        }
    } else {
        for r in 0..final_after.len() {
            let Some(v) = final_after[r].eval_at_k(k_post_max) else {
                return Ok(None);
            };
            post[r] = v;
        }
    }
    Ok(Some(post))
}

/// Proves that a flat scratch-free nested natural loop terminates in a finite `k_outer`-independent
/// number of iterations and returns its post-loop register values for registers defined inside it.
fn summarize_scratch_free_inner_loop(
    program: &Program<'_>,
    inner: &NaturalLoop,
    outer_regs: &[Sym],
    ctx: &CheckCtx<'_>,
    fixed_params: Option<&[bool]>,
) -> Option<Vec<Sym>> {
    // Mask any register carrying an outer-loop `k` coefficient so inner-loop termination is proved
    // uniformly across all outer iterations `0..=k_outer_max`.
    let inner_regs_0: Vec<Sym> = outer_regs
        .iter()
        .map(|&v| match v {
            Sym::Affine { coeff, .. } if coeff[3] != 0 => Sym::Unknown,
            other => other,
        })
        .collect();
    let empty_written = LoopScratchSpans::new();
    let env = LoopSimEnv {
        program,
        info: inner,
        ctx,
        prior_written: &empty_written,
        fixed_params,
        check_accesses: false,
    };
    // Dry iteration 0 on `inner`: evaluate whether the loop exits immediately on iteration 0.
    let Ok(Some((inner_regs_1, init_lhs, init_rhs, _))) = env.simulate_pass(&inner_regs_0, 0, 0) else {
        return None;
    };
    let (Sym::Affine { buf: lbuf, base: lb, coeff: lc }, Sym::Affine { buf: rbuf, base: rb, coeff: rc }) =
        (init_lhs, init_rhs)
    else {
        return None;
    };
    if lbuf != rbuf || lc != [0; 4] || rc != [0; 4] {
        return None;
    }
    let lv = if lbuf.is_some() { lb } else { inner.width.decode_const(lb)? };
    let rv = if rbuf.is_some() { rb } else { inner.width.decode_const(rb)? };
    let cont_rel = if inner.continue_when_true { inner.rel } else { inner.rel.negate() };
    if !cont_rel.eval(lv, rv) {
        // Exits immediately on iteration 0.
        let mut post = inner_regs_0;
        if let Some(exit_pc) = inner.top_exit_pc {
            env.simulate_exit_prefix(&mut post, exit_pc).ok()??;
            return Some(post);
        }
        return Some(inner_regs_1);
    }

    let mut regs_ind = build_inductive_hypothesis(&inner_regs_0, &inner_regs_1);
    let Ok(Some((_, dry_lhs, dry_rhs, _))) = env.simulate_pass(&regs_ind, 0, 0) else {
        return None;
    };
    let n_true = solve_cmp_true_count(
        inner.rel,
        inner.width,
        dry_lhs,
        dry_rhs,
        inner.continue_when_true,
        ctx.max_idx,
    )?;
    let (k_pre_max, k_post_max, rem_trip) = rem_trip_bounds(inner, n_true)?;
    if let Some(exit_pc) = inner.top_exit_pc
        && rem_trip == 0
    {
        let mut post = inner_regs_1;
        env.simulate_exit_prefix(&mut post, exit_pc).ok()??;
        return Some(post);
    }

    let Ok(Some((final_after, _))) =
        converge_inductive_loop(&env, &mut regs_ind, rem_trip, k_pre_max, k_post_max)
    else {
        return None;
    };
    eval_post_loop_regs(&env, &regs_ind, &final_after, rem_trip, k_post_max).ok()?
}

/// Attempts an exact, inductively verified O(body) summary for the remaining iterations of a
/// fixed-trip natural loop `[header..=latch]` starting from `regs_1` (entered after iteration 0
/// transitioned `regs_0 -> regs_1`). Returns `Ok(Some((post_regs, exit_pc)))` on proven summary,
/// `Ok(None)` if the loop is non-inductive (caller falls back to step-by-step execution), or
/// `Err(msg)` on a proven scratch safety error.
#[allow(clippy::too_many_arguments)]
fn try_summarize_fixed_loop(
    program: &Program<'_>,
    header: usize,
    latch: usize,
    regs_0: &[Sym],
    regs_1: &[Sym],
    ctx: &mut CheckCtx<'_>,
    must_writes: &mut LoopScratchSpans,
    thread_written: &mut LoopScratchSpans,
    fixed_params: Option<&[bool]>,
) -> Result<Option<(Vec<Sym>, usize)>, AffineError> {
    let Some(info) = analyze_natural_loop(program, header, latch, Some(ctx.may_scratch)) else {
        return Ok(None);
    };
    let unchecked_env = LoopSimEnv {
        program,
        info: &info,
        ctx,
        prior_written: thread_written,
        fixed_params,
        check_accesses: false,
    };

    let mut regs_ind = build_inductive_hypothesis(regs_0, regs_1);
    // Dry pass at k = 0 to obtain the symbolic `setp` operands and solve exact `rem_trip`.
    let Some((_, dry_lhs, dry_rhs, _)) = unchecked_env.simulate_pass(&regs_ind, 0, 0)? else {
        return Ok(None);
    };
    let Some(n_true) = solve_cmp_true_count(
        info.rel,
        info.width,
        dry_lhs,
        dry_rhs,
        info.continue_when_true,
        ctx.max_idx,
    ) else {
        return Ok(None);
    };
    let Some((k_pre_max, k_post_max, rem_trip)) = rem_trip_bounds(&info, n_true) else {
        return Ok(None);
    };

    // Form A loop with 0 remaining backedges: execute `[header..exit_pc)` once on `regs_1`
    // (checking and recording any scratch accesses in the exiting prefix) and exit.
    if let Some(exit_pc) = info.top_exit_pc
        && rem_trip == 0
    {
        let mut exit_regs = regs_1.to_vec();
        let checked_env = LoopSimEnv { check_accesses: true, ..unchecked_env };
        let Some(mut batch) = checked_env.simulate_exit_prefix(&mut exit_regs, exit_pc)? else {
            return Ok(None);
        };
        let guard = program.ops[exit_pc].guard.as_ref();
        let taken = guard.and_then(|g| {
            exit_regs[g.pred as usize]
                .is_const_int()
                .map(|v| (v != 0) ^ g.negated)
        });
        if taken == Some(true) {
            batch.merge_into(ctx, must_writes, thread_written);
            return Ok(Some((exit_regs, info.loop_exit)));
        }
        return Ok(None);
    }

    let Some((_, widened_any)) =
        converge_inductive_loop(&unchecked_env, &mut regs_ind, rem_trip, k_pre_max, k_post_max)?
    else {
        return Ok(None);
    };

    // Inductive invariant and exact `rem_trip` are now proven: run one checked pass.
    let checked_env = LoopSimEnv { check_accesses: true, ..unchecked_env };
    let Some((regs_after, _, _, mut batch)) = (match checked_env.simulate_pass(
        &regs_ind,
        k_pre_max,
        k_post_max,
    ) {
        Ok(res) => res,
        // If widening lost precision on a non-inductive register (e.g. a periodic slot toggle),
        // fall back cleanly to step-by-step unrolling instead of issuing a false rejection.
        Err(_) if widened_any => return Ok(None),
        Err(err) => return Err(err),
    }) else {
        return Ok(None);
    };

    let Some(post_regs) =
        eval_post_loop_regs(&unchecked_env, &regs_ind, &regs_after, rem_trip, k_post_max)?
    else {
        return Ok(None);
    };
    batch.merge_into(ctx, must_writes, thread_written);
    Ok(Some((post_regs, info.loop_exit)))
}

/// A completed loop's lattice `w` joined by the single completed writes (`k_stride == 0`) at its adjacent
/// points, before its first and past its last: the iteration the top level ran before summarizing the rest of
/// the loop at its first back edge is such a point, so a later read walking the whole lattice (a reverse walk
/// over a forward walk's checkpoints) proves against it whole. Each joined point is a write this thread
/// completed, so the joined lattice holds only written bytes.
fn joined_lattice(w: LoopSpan, spans: &[LoopSpan]) -> LoopSpan {
    if w.k_stride == 0 {
        return w;
    }
    let written = |at: i128| {
        spans.iter().any(|s| s.k_stride == 0 && s.coeff == w.coeff && s.base <= at && at + w.width <= s.base + s.width)
    };
    let mut joined = w;
    while let Some(before) = joined.base.checked_sub(joined.k_stride)
        && written(before)
    {
        joined.base = before;
        joined.trip += 1;
    }
    while let Some(after) = joined.k_stride.checked_mul(joined.trip).and_then(|span| joined.base.checked_add(span))
        && written(after)
    {
        joined.trip += 1;
    }
    joined
}

/// Collapses single-iteration and loop-summarized must-writes across all threads of cluster 0 into
/// 3D `AffineSpan`s, merging thread-strided and thread-contiguous fixed-trip loops into exact
/// contiguous footprints when consecutive iterations meet or overlap across the merged cluster body.
fn collapse_must_writes(spans: &[LoopSpan]) -> Vec<AffineSpan> {
    let mut out = Vec::new();
    let mut grouped: BTreeMap<LoopGroupKey, Vec<(i128, i128)>> = BTreeMap::new();
    for s in spans {
        if s.trip <= 1 || s.k_stride == 0 {
            out.push(AffineSpan { base: s.base, width: s.width, coeff: s.coeff });
        } else {
            grouped
                .entry((s.coeff, s.k_stride, s.trip))
                .or_default()
                .push((s.base, s.base + s.width));
        }
    }
    for ((coeff, k_stride, trip), mut intervals) in grouped {
        intervals.sort_unstable_by_key(|&(lo, _)| lo);
        let mut merged: Vec<(i128, i128)> = Vec::new();
        for (lo, hi) in intervals {
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        let step_abs = k_stride.abs();
        for (r_lo, r_hi) in merged {
            let w = r_hi - r_lo;
            if step_abs <= w
                && let Some(span) = k_stride.checked_mul(trip - 1)
                && let Some(lo) = r_lo.checked_add(span.min(0))
                && let Some(hi) = r_hi.checked_add(span.max(0))
            {
                out.push(AffineSpan { base: lo, width: hi - lo, coeff });
            }
        }
    }
    out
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
) -> Result<(), AffineError> {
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
            return Err(AffineError::Defect(format!(
                "scratch {scratch} read [{}, +{}) with stride {:?} may race with another cluster's write slab [{slab_lo}, {slab_hi}) stride {:?}",
                r.base, r.width, r.coeff, write_stride
            )));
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
    verify_affine_scratch_coverage_classified(program, launch, scratches, scope)
        .map_err(AffineError::into_string)
}

pub(crate) fn verify_affine_scratch_coverage_classified(
    program: &Program<'_>,
    launch: &Launch,
    scratches: &[ScratchTarget],
    scope: &AffineScope,
) -> Result<HashMap<usize, u32>, AffineError> {
    if scratches.is_empty() {
        return Ok(HashMap::new());
    }
    let counts: [u64; 3] = std::array::from_fn(|a| u64::from(launch.grid[a] / launch.cluster[a]));
    if counts.contains(&0) {
        return Err(AffineError::Defect(format!("invalid empty cluster grid {:?}", launch.grid)));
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
        loop_write_bufs: HashSet::new(),
    };
    let mut must_writes: LoopScratchSpans = HashMap::new();
    let max_idx4 = [max_idx[0], max_idx[1], max_idx[2], 0];
    let mut backedge_headers: HashSet<usize> = HashSet::new();
    for (at, op) in program.ops.iter().enumerate() {
        if matches!(&op.inst, PtxInst::Bra { .. }) && op.target <= at {
            backedge_headers.insert(op.target);
        }
    }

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
                            let mut coeff = [0i128; 4];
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

            let mut thread_written: LoopScratchSpans = HashMap::new();
            let mut header_entries: HashMap<usize, Vec<Sym>> = HashMap::new();
            let mut from_backedge = false;
            let mut pc = 0usize;
            let mut steps = 0usize;
            while pc < program.ops.len() {
                if backedge_headers.contains(&pc) && !from_backedge {
                    header_entries.insert(pc, regs.clone());
                }
                from_backedge = false;
                steps += 1;
                if steps > MAX_STEPS {
                    return Err(AffineError::Unproven(
                        "symbolic affine scratch audit exceeded step limit".into(),
                    ));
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
                            let mut diamond_batch = AccessBatch::default();
                            let empty_pass = LoopScratchSpans::new();
                            eval_unknown_diamond(
                                program,
                                pc,
                                op.target,
                                &mut regs,
                                0,
                                &ctx,
                                (&thread_written, &empty_pass),
                                fixed_params,
                                &mut diamond_batch,
                            )?;
                            diamond_batch.merge_into(&mut ctx, &mut must_writes, &mut thread_written);
                            pc = op.target;
                        }
                        PtxInst::Bra { .. }
                            if op.target < pc
                                && op.guard.as_ref().is_some_and(|g| {
                                    let mut has_try_wait = false;
                                    let ok = (op.target..pc).all(|at| {
                                        let inner = &program.ops[at];
                                        if matches!(inner.inst, PtxInst::MbarTryWait { pred, .. } if pred == g.pred) {
                                            has_try_wait = true;
                                        }
                                        !matches!(inner.inst, PtxInst::Bra { .. } | PtxInst::Ret)
                                            && inst_global_base(&inner.inst).is_none()
                                            && inner.defs.iter().all(|&d| d == g.pred)
                                    });
                                    has_try_wait && ok
                                }) =>
                        {
                            // Pure `mbarrier.try_wait` spin-wait (deadlock-freedom certified by
                            // `sync_check`): modifies only the wait predicate and exits once set.
                            if let Some(g) = &op.guard {
                                regs[g.pred as usize] = Sym::const_u64(u64::from(g.negated));
                            }
                            pc += 1;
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
                        PtxInst::Bra { .. } if op.target <= pc => {
                            if let Some(regs_0) = header_entries.remove(&op.target)
                                && let Some((post_regs, exit_pc)) = try_summarize_fixed_loop(
                                    program,
                                    op.target,
                                    pc,
                                    &regs_0,
                                    &regs,
                                    &mut ctx,
                                    &mut must_writes,
                                    &mut thread_written,
                                    fixed_params,
                                )?
                            {
                                regs = post_regs;
                                pc = exit_pc;
                                continue;
                            }
                            from_backedge = true;
                            pc = op.target;
                        }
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
                            eval_data_op(op, &mut regs, launch, fixed_params, max_idx4);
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
        let mut cluster_write_slab: Option<([i128; 3], Vec<(i128, i128)>)> = None;
        if must_cover {
            let Some(raw_list) = must_writes.get(&buf) else {
                return Err(AffineError::Defect(format!(
                    "uninitialized producer scratch {s} has no unconditional wrap-free affine stores on grid {:?}",
                    launch.grid
                )));
            };
            let list = collapse_must_writes(raw_list);
            let mut by_stride: BTreeMap<[i128; 3], Vec<(i128, i128)>> = BTreeMap::new();
            for span in &list {
                by_stride.entry(span.coeff).or_default().push((span.base, span.base + span.width));
            }
            for (coeff, mut intervals) in by_stride {
                if intervals.is_empty() {
                    continue;
                }
                intervals.sort_unstable_by_key(|&(start, _)| start);
                let mut merged: Vec<(i128, i128)> = Vec::new();
                for (start, end) in intervals {
                    if let Some(last) = merged.last_mut()
                        && start <= last.1
                    {
                        last.1 = last.1.max(end);
                    } else if end > start {
                        merged.push((start, end));
                    }
                }
                if merged.is_empty() {
                    continue;
                }
                let a0 = merged[0].0;
                let end0 = merged.last().unwrap().1;
                let width = merged[0].1 - a0;
                if width <= 0 {
                    continue;
                }
                // Check either a single contiguous 1D slab (`merged.len() == 1`) or a uniform 2D
                // row-strided tile (`merged[i] == [a0 + i * row_stride, a0 + i * row_stride + width)`).
                let row_stride = if merged.len() == 1 {
                    width
                } else {
                    let rs = merged[1].0 - a0;
                    if rs <= width
                        || !merged.iter().enumerate().all(|(i, &(lo, hi))| {
                            lo == a0 + (i as i128) * rs && hi - lo == width
                        })
                    {
                        continue;
                    }
                    rs
                };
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
                let mut rows_left = merged.len() as u128;
                let row_str = row_stride as u128;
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
                    if rows_left > 1 && covered == row_str {
                        let Some(slab) = rows_left.checked_mul(row_str) else {
                            disjoint_exact = false;
                            break;
                        };
                        covered = slab;
                        rows_left = 1;
                    }
                }
                if disjoint_exact && rows_left == 1 && covered == total_bytes as u128 {
                    cluster_write_slab = Some((coeff, merged));
                    break;
                }
            }
            let Some((win_coeff, ref win_intervals)) = cluster_write_slab else {
                return Err(AffineError::Defect(format!(
                    "uninitialized producer scratch {s} lacks a disjoint, wrap-free, common-stride affine tiling of all {total_bytes} B on grid {:?}",
                    launch.grid
                )));
            };
            if launch.buffers[buf].unique_writes {
                let Some(all_w) = ctx.may_writes.get(&buf) else {
                    return Err(AffineError::Defect(format!(
                        "unique-write scratch {s} has no recorded writes"
                    )));
                };
                let mut intervals: Vec<(i128, i128)> = Vec::with_capacity(all_w.len());
                for w in all_w {
                    if w.coeff != win_coeff
                        || !win_intervals
                            .iter()
                            .any(|&(a0, end0)| w.base >= a0 && w.base + w.width <= end0)
                    {
                        return Err(AffineError::Defect(format!(
                            "scratch {s} write [{}, +{}) with stride {:?} conflicts with cluster tiles {:?} stride {:?}",
                            w.base, w.width, w.coeff, win_intervals, win_coeff
                        )));
                    }
                    intervals.push((w.base, w.base + w.width));
                }
                intervals.sort_unstable_by_key(|&(start, _)| start);
                for pair in intervals.windows(2) {
                    if pair[1].0 < pair[0].1 {
                        let msg = format!(
                            "unique-write scratch {s} has overlapping intra-cluster writes at byte {}",
                            pair[1].0
                        );
                        return Err(if ctx.loop_write_bufs.contains(&buf) {
                            AffineError::Unproven(msg)
                        } else {
                            AffineError::Defect(msg)
                        });
                    }
                }
            } else if multi_cluster && let Some(all_w) = ctx.may_writes.get(&buf) {
                for w in all_w {
                    let inside = w.coeff == win_coeff
                        && win_intervals
                            .iter()
                            .any(|&(lo, hi)| w.base >= lo && w.base + w.width <= hi);
                    if !inside {
                        return Err(AffineError::Defect(format!(
                            "scratch {s} write [{}, +{}) with stride {:?} conflicts with cluster tile {:?} stride {:?}",
                            w.base, w.width, w.coeff, win_intervals, win_coeff
                        )));
                    }
                }
            }
        } else if multi_cluster && !target.commuting_reductions && let Some(all_w) = ctx.may_writes.get(&buf) {
            let stride = all_w[0].coeff;
            let mut min_b = all_w[0].base;
            let mut max_e = all_w[0].base + all_w[0].width;
            for w in all_w {
                if w.coeff != stride {
                    return Err(AffineError::Defect(format!(
                        "scratch {s} mixes write strides {:?} and {:?} across clusters",
                        stride, w.coeff
                    )));
                }
                min_b = min_b.min(w.base);
                max_e = max_e.max(w.base + w.width);
            }
            let slab = (max_e - min_b) as u128;
            let mut active: Vec<(u128, u128)> = Vec::new();
            for a in 0..3 {
                if counts[a] > 1 {
                    if stride[a] == 0 {
                        return Err(AffineError::Defect(format!(
                            "scratch {s} write has zero stride on active grid axis {a} (cross-cluster race)"
                        )));
                    }
                    active.push((u128::from(counts[a]), stride[a].unsigned_abs()));
                }
            }
            active.sort_unstable_by_key(|&(_, abs_s)| abs_s);
            let mut span = slab;
            for (count, abs_s) in active {
                if abs_s < span {
                    return Err(AffineError::Defect(format!(
                        "scratch {s} cluster write stride {abs_s} overlaps slab width {span}"
                    )));
                }
                let Some(next) = (count - 1).checked_mul(abs_s).and_then(|v| span.checked_add(v))
                else {
                    return Err(AffineError::Defect(format!("scratch {s} affine write span overflow")));
                };
                span = next;
            }
            cluster_write_slab = Some((stride, vec![(min_b, max_e)]));
        }

        if multi_cluster
            && let Some((write_stride, ref win_intervals)) = cluster_write_slab
            && let Some(reads) = ctx.may_reads.get(&buf)
        {
            if let &[(slab_lo, slab_hi)] = win_intervals.as_slice() {
                check_reads_race_free(s, reads, write_stride, slab_lo, slab_hi, fixed_axes, concrete_idx)?;
            } else {
                return Err(AffineError::Defect(format!(
                    "scratch {s} has multi-interval strided writes and concurrent reads across clusters"
                )));
            }
        }
    }

    Ok(ctx.max_aligns)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Linear2D {
    base_lo: u128,
    base_hi: u128,
    row: Option<(u32, u128)>,
    col: u32,
    scale: u128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SymAtom {
    Dim(u8, u8),
    Div(u8, u8, u16),
    CeilDiv(u8, u8, u32),
    Sub(u8, u8, u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SymProd {
    atoms: Vec<SymAtom>,
    scale: u64,
}

impl SymProd {
    fn constant(scale: u64) -> Self {
        Self { atoms: Vec::new(), scale }
    }

    fn simplify(mut atoms: Vec<SymAtom>, mut scale: u64) -> Self {
        for atom in &mut atoms {
            if let SymAtom::Div(a, d, div) = *atom
                && div > 0
                && scale.is_multiple_of(u64::from(div))
            {
                scale /= u64::from(div);
                *atom = SymAtom::Dim(a, d);
            }
        }
        atoms.sort_unstable();
        Self { atoms, scale }
    }

    fn mul(&self, other: &Self) -> Option<Self> {
        let scale = self.scale.checked_mul(other.scale)?;
        let mut atoms = Vec::with_capacity(self.atoms.len() + other.atoms.len());
        atoms.extend_from_slice(&self.atoms);
        atoms.extend_from_slice(&other.atoms);
        Some(Self::simplify(atoms, scale))
    }

    fn mul_const(&self, c: u64) -> Option<Self> {
        Some(Self::simplify(self.atoms.clone(), self.scale.checked_mul(c)?))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SymBound {
    dim: SymProd,
    slack: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SymTerm {
    reg: Option<u32>,
    stride: SymProd,
    frozen_bounds: Vec<SymBound>,
    frozen_hi: Option<u128>,
}

impl SymTerm {
    fn from_reg(reg: u32, stride: SymProd, state: &AbsState) -> Self {
        let frozen_hi = match state.regs[reg as usize] {
            AbsVal::Int { hi, .. } => Some(hi),
            _ => None,
        };
        Self {
            reg: Some(reg),
            stride,
            frozen_bounds: state.sym_bounds[reg as usize].clone(),
            frozen_hi,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AbsVal {
    Top,
    Param(usize),
    Int { lo: u128, hi: u128, align: u64 },
    /// Symbolic positive ABI extent `prod(atoms) * scale` (`>= scale`). `fits_u32` is true only
    /// when the ABI guarantees the value fits in `u32` (e.g. loaded from a `.u32` kernel param),
    /// so 32-bit PTX ops never silently drop truncation on 64-bit symbolic values.
    Sym(SymProd, bool),
    /// Symbolic byte offset `sum(reg_i * stride_i) + [lo, hi]`.
    SymOff { terms: Vec<SymTerm>, lo: u128, hi: u128, align: u64 },
    Ptr {
        buf: usize,
        lo: u128,
        hi: u128,
        align: u64,
        linear: Option<Linear2D>,
        sym: Option<(Vec<SymTerm>, u128, u128)>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Mod4Atom {
    Reg(u32),
    WordTag(u32),
}

/// Exact linear congruence `val ≡ c + sum(coeff * atom) (mod 4)` (up to 2 symbolic terms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Mod4Lin {
    c: u8,
    terms: [(Mod4Atom, u8); 2],
    len: u8,
}

impl Mod4Lin {
    const fn constant(c: u8) -> Self {
        Self { c: c & 3, terms: [(Mod4Atom::Reg(0), 0); 2], len: 0 }
    }

    const fn atom(a: Mod4Atom) -> Self {
        Self { c: 0, terms: [(a, 1), (Mod4Atom::Reg(0), 0)], len: 1 }
    }

    const fn is_zero(&self) -> bool {
        self.len == 0 && self.c == 0
    }

    fn neg(&self) -> Self {
        let mut out = *self;
        out.c = (4 - out.c) & 3;
        for i in 0..usize::from(out.len) {
            out.terms[i].1 = (4 - out.terms[i].1) & 3;
        }
        out
    }

    fn add(&self, other: &Self) -> Option<Self> {
        let mut combined = [(Mod4Atom::Reg(0), 0u8); 4];
        let mut n = 0usize;
        for &(a, k) in &self.terms[..usize::from(self.len)] {
            combined[n] = (a, k);
            n += 1;
        }
        for &(a, k) in &other.terms[..usize::from(other.len)] {
            if let Some(slot) = combined[..n].iter_mut().find(|(ea, _)| *ea == a) {
                slot.1 = (slot.1 + k) & 3;
            } else {
                combined[n] = (a, k);
                n += 1;
            }
        }
        let mut terms = [(Mod4Atom::Reg(0), 0u8); 2];
        let mut len = 0usize;
        for &(a, k) in &combined[..n] {
            if k == 0 {
                continue;
            }
            if len == 2 {
                return None;
            }
            terms[len] = (a, k);
            len += 1;
        }
        if len == 2 && terms[0].0 > terms[1].0 {
            terms.swap(0, 1);
        }
        Some(Self { c: (self.c + other.c) & 3, terms, len: len as u8 })
    }

    fn sub(&self, other: &Self) -> Option<Self> {
        self.add(&other.neg())
    }

    fn mentions_reg(&self, reg: u32) -> bool {
        self.terms[..usize::from(self.len)].iter().any(|(a, _)| *a == Mod4Atom::Reg(reg))
    }

    fn mentions_tag(&self, tag: u32) -> bool {
        self.terms[..usize::from(self.len)].iter().any(|(a, _)| *a == Mod4Atom::WordTag(tag))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RegOrigin {
    None,
    Alias(u32),
    AddConst(u32, u128),
    MulConst(u32, u128),
    DivConst(u32, u128),
    FloorMul(u32, u128),
    RemConst(u32, u128),
    MulSym(u32, SymProd),
    SubFromSym { dim: SymProd, sub_reg: u32 },
    SubFromSymRaw { dim: SymProd, sub_reg: u32 },
    SubFromConst { total: u128, sub_reg: u32 },
    SubFromConstRaw { total: u128, sub_reg: u32 },
    SubMul { minuend: u32, factor: u32, scale: u128 },
    AddSymConst { arg: u8, dim: u8, add: u128 },
    SumLinear { row: u32, stride: u128, col: u32 },
    ScaledLinear { row: u32, stride: u128, col: u32, scale: u128 },
    LowBitsOf(u32),
    MaskedPtr(u32, u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PredFact {
    Contradiction,
    Upper(u32, u128),
    Lower(u32, u128),
    AlignPtr(u32, u64),
    SymUpper(u32, SymProd, u64),
    SubSymGe(u32, SymProd, u64),
    SubConstGe(u32, u128, u128),
    LtReg(u32, u32),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct PredInfo {
    when_true: Vec<PredFact>,
    when_false: Vec<PredFact>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AbsState {
    regs: Vec<AbsVal>,
    origins: Vec<RegOrigin>,
    preds: Vec<PredInfo>,
    sym_bounds: Vec<Vec<SymBound>>,
    lt_regs: Vec<Vec<u32>>,
    mod4: Vec<Option<Mod4Lin>>,
    word_mod4: Vec<Option<Mod4Lin>>,
}

fn pow2_align(v: u64) -> u64 {
    if v == 0 { 1u64 << 63 } else { 1u64 << v.trailing_zeros().min(63) }
}

fn gcd_pow2(a: u64, b: u64) -> u64 {
    a.min(b).max(1)
}

fn mul_pow2(a: u64, b: u64) -> u64 {
    let sa = a.trailing_zeros().min(63);
    let sb = b.trailing_zeros().min(63);
    1u64 << (sa + sb).min(63)
}

/// Normalizes a 32-bit PTX operand modulo `2^32` (matching `values.rs:158` so e.g. `Imm::Neg(-1)`
/// whose raw 64-bit bits are `u64::MAX` compares as `0xFFFF_FFFF` in `setp.*.u32`).
fn norm_u32(v: &AbsVal) -> AbsVal {
    const U32_MAX: u128 = u32::MAX as u128;
    match v {
        AbsVal::Int { lo, hi, .. } if lo == hi => {
            let w = lo & U32_MAX;
            AbsVal::Int { lo: w, hi: w, align: pow2_align(w as u64) }
        }
        AbsVal::Int { hi, .. } if *hi <= U32_MAX => v.clone(),
        AbsVal::Int { .. } | AbsVal::Sym(_, false) => AbsVal::Int { lo: 0, hi: U32_MAX, align: 1 },
        other => other.clone(),
    }
}

/// Normalizes a 16-bit PTX operand modulo `2^16` (matching `values.rs:104`).
fn norm_u16(v: &AbsVal) -> AbsVal {
    const U16_MAX: u128 = u16::MAX as u128;
    match v {
        AbsVal::Int { lo, hi, .. } if lo == hi => {
            let w = lo & U16_MAX;
            AbsVal::Int { lo: w, hi: w, align: pow2_align(w as u64) }
        }
        AbsVal::Int { hi, .. } if *hi <= U16_MAX => v.clone(),
        AbsVal::Int { .. } | AbsVal::Sym(_, _) => AbsVal::Int { lo: 0, hi: U16_MAX, align: 1 },
        other => other.clone(),
    }
}

fn join_sym_bounds(a: &[SymBound], b: &[SymBound]) -> Vec<SymBound> {
    let mut out = Vec::new();
    for ba in a {
        if let Some(bb) = b.iter().find(|x| x.dim == ba.dim) {
            out.push(SymBound { dim: ba.dim.clone(), slack: ba.slack.min(bb.slack) });
        }
    }
    out
}

fn insert_sym_bound(bounds: &mut Vec<SymBound>, dim: SymProd, slack: u64) {
    if let Some(existing) = bounds.iter_mut().find(|b| b.dim == dim) {
        existing.slack = existing.slack.max(slack);
    } else {
        bounds.push(SymBound { dim, slack });
    }
}

fn join_sym_terms(a: &[SymTerm], b: &[SymTerm]) -> Option<Vec<SymTerm>> {
    if a.len() != b.len() {
        return None;
    }
    let mut out = Vec::with_capacity(a.len());
    for (ta, tb) in a.iter().zip(b) {
        if ta.stride != tb.stride {
            return None;
        }
        let reg = if ta.reg == tb.reg { ta.reg } else { None };
        let frozen_bounds = join_sym_bounds(&ta.frozen_bounds, &tb.frozen_bounds);
        let frozen_hi = match (ta.frozen_hi, tb.frozen_hi) {
            (Some(ha), Some(hb)) => Some(ha.max(hb)),
            _ => None,
        };
        out.push(SymTerm { reg, stride: ta.stride.clone(), frozen_bounds, frozen_hi });
    }
    Some(out)
}

fn join_val(a: &AbsVal, b: &AbsVal) -> AbsVal {
    match (a, b) {
        (AbsVal::Param(x), AbsVal::Param(y)) if x == y => AbsVal::Param(*x),
        (AbsVal::Sym(x, fx), AbsVal::Sym(y, fy)) if x == y => AbsVal::Sym(x.clone(), *fx && *fy),
        (
            AbsVal::Int { lo: l1, hi: h1, align: a1 },
            AbsVal::Int { lo: l2, hi: h2, align: a2 },
        ) => AbsVal::Int { lo: (*l1).min(*l2), hi: (*h1).max(*h2), align: gcd_pow2(*a1, *a2) },
        (
            AbsVal::SymOff { terms: t1, lo: l1, hi: h1, align: a1 },
            AbsVal::SymOff { terms: t2, lo: l2, hi: h2, align: a2 },
        ) => match join_sym_terms(t1, t2) {
            Some(terms) => AbsVal::SymOff {
                terms,
                lo: (*l1).min(*l2),
                hi: (*h1).max(*h2),
                align: gcd_pow2(*a1, *a2),
            },
            None => AbsVal::Top,
        },
        (
            AbsVal::Ptr { buf: b1, lo: l1, hi: h1, align: a1, linear: lin1, sym: s1 },
            AbsVal::Ptr { buf: b2, lo: l2, hi: h2, align: a2, linear: lin2, sym: s2 },
        ) if b1 == b2 => {
            let linear = match (lin1, lin2) {
                (Some(x), Some(y))
                    if x.row == y.row && x.col == y.col && x.scale == y.scale =>
                {
                    Some(Linear2D {
                        base_lo: x.base_lo.min(y.base_lo),
                        base_hi: x.base_hi.max(y.base_hi),
                        ..*x
                    })
                }
                _ => None,
            };
            let sym = match (s1, s2) {
                (Some((t1, sl1, sh1)), Some((t2, sl2, sh2))) => join_sym_terms(t1, t2)
                    .map(|terms| (terms, (*sl1).min(*sl2), (*sh1).max(*sh2))),
                _ => None,
            };
            AbsVal::Ptr {
                buf: *b1,
                lo: (*l1).min(*l2),
                hi: (*h1).max(*h2),
                align: gcd_pow2(*a1, *a2),
                linear,
                sym,
            }
        }
        _ => AbsVal::Top,
    }
}

fn widen_val(old: &AbsVal, joined: &AbsVal) -> AbsVal {
    if old == joined { old.clone() } else { AbsVal::Top }
}

fn join_facts(a: &[PredFact], b: &[PredFact]) -> Vec<PredFact> {
    a.iter().filter(|f| b.contains(f)).cloned().collect()
}

fn fact_mentions(f: &PredFact, reg: u32) -> bool {
    match f {
        PredFact::Contradiction => false,
        PredFact::Upper(r, _)
        | PredFact::Lower(r, _)
        | PredFact::AlignPtr(r, _)
        | PredFact::SymUpper(r, _, _)
        | PredFact::SubSymGe(r, _, _)
        | PredFact::SubConstGe(r, _, _) => *r == reg,
        PredFact::LtReg(a, b) => *a == reg || *b == reg,
    }
}

fn origin_mentions(o: &RegOrigin, reg: u32) -> bool {
    match o {
        RegOrigin::None | RegOrigin::AddSymConst { .. } => false,
        RegOrigin::Alias(r)
        | RegOrigin::AddConst(r, _)
        | RegOrigin::MulConst(r, _)
        | RegOrigin::DivConst(r, _)
        | RegOrigin::FloorMul(r, _)
        | RegOrigin::RemConst(r, _)
        | RegOrigin::MulSym(r, _)
        | RegOrigin::SubFromSym { sub_reg: r, .. }
        | RegOrigin::SubFromSymRaw { sub_reg: r, .. }
        | RegOrigin::SubFromConst { sub_reg: r, .. }
        | RegOrigin::SubFromConstRaw { sub_reg: r, .. }
        | RegOrigin::LowBitsOf(r)
        | RegOrigin::MaskedPtr(r, _) => *r == reg,
        RegOrigin::SubMul { minuend, factor, .. } => *minuend == reg || *factor == reg,
        RegOrigin::SumLinear { row, col, .. } | RegOrigin::ScaledLinear { row, col, .. } => {
            *row == reg || *col == reg
        }
    }
}

impl AbsState {
    fn val_mod4(&self, reg: Option<u32>, val: &AbsVal) -> Option<Mod4Lin> {
        match val {
            AbsVal::Int { lo, hi, .. } if lo == hi => Some(Mod4Lin::constant((lo & 3) as u8)),
            AbsVal::Int { align, .. } if *align >= 4 => Some(Mod4Lin::constant(0)),
            _ => reg.map(|r| self.mod4[r as usize].unwrap_or(Mod4Lin::atom(Mod4Atom::Reg(r)))),
        }
    }

    fn clear_word_tag(&mut self, tag: u32) {
        for m in &mut self.mod4 {
            if m.is_some_and(|x| x.mentions_tag(tag)) {
                *m = None;
            }
        }
        for m in &mut self.word_mod4 {
            if m.is_some_and(|x| x.mentions_tag(tag)) {
                *m = None;
            }
        }
    }

    fn invalidate(&mut self, reg: u32) {
        self.origins[reg as usize] = RegOrigin::None;
        for o in &mut self.origins {
            if origin_mentions(o, reg) {
                *o = RegOrigin::None;
            }
        }
        self.mod4[reg as usize] = None;
        self.word_mod4[reg as usize] = None;
        for m in &mut self.mod4 {
            if m.is_some_and(|x| x.mentions_reg(reg)) {
                *m = None;
            }
        }
        for m in &mut self.word_mod4 {
            if m.is_some_and(|x| x.mentions_reg(reg)) {
                *m = None;
            }
        }
        let freeze_bounds = self.sym_bounds[reg as usize].clone();
        let freeze_hi = match self.regs[reg as usize] {
            AbsVal::Int { hi, .. } => Some(hi),
            _ => None,
        };
        self.sym_bounds[reg as usize].clear();
        self.lt_regs[reg as usize].clear();
        for lts in &mut self.lt_regs {
            lts.retain(|&y| y != reg);
        }
        let detach_terms = |terms: &mut [SymTerm]| {
            for t in terms {
                if t.reg == Some(reg) {
                    for b in &freeze_bounds {
                        insert_sym_bound(&mut t.frozen_bounds, b.dim.clone(), b.slack);
                    }
                    if let Some(hi) = freeze_hi {
                        t.frozen_hi = Some(t.frozen_hi.map_or(hi, |old| old.min(hi)));
                    }
                    t.reg = None;
                }
            }
        };
        for v in &mut self.regs {
            match v {
                AbsVal::Ptr { linear, sym, .. } => {
                    if let Some(lin) = linear
                        && (lin.row.is_some_and(|(r, _)| r == reg) || lin.col == reg)
                    {
                        *linear = None;
                    }
                    if let Some((terms, _, _)) = sym {
                        detach_terms(terms);
                    }
                }
                AbsVal::SymOff { terms, .. } => {
                    detach_terms(terms);
                }
                _ => {}
            }
        }
        for p in &mut self.preds {
            p.when_true.retain(|f| !fact_mentions(f, reg));
            p.when_false.retain(|f| !fact_mentions(f, reg));
        }
        self.preds[reg as usize] = PredInfo::default();
    }

    fn join(&self, other: &Self) -> Self {
        let regs = self.regs.iter().zip(&other.regs).map(|(a, b)| join_val(a, b)).collect();
        let origins = self
            .origins
            .iter()
            .zip(&other.origins)
            .map(|(a, b)| if a == b { a.clone() } else { RegOrigin::None })
            .collect();
        let preds = self
            .preds
            .iter()
            .zip(&other.preds)
            .map(|(a, b)| PredInfo {
                when_true: join_facts(&a.when_true, &b.when_true),
                when_false: join_facts(&a.when_false, &b.when_false),
            })
            .collect();
        let sym_bounds = self
            .sym_bounds
            .iter()
            .zip(&other.sym_bounds)
            .map(|(a, b)| join_sym_bounds(a, b))
            .collect();
        let lt_regs = self
            .lt_regs
            .iter()
            .zip(&other.lt_regs)
            .map(|(a, b)| a.iter().copied().filter(|x| b.contains(x)).collect())
            .collect();
        let mod4 = self
            .mod4
            .iter()
            .zip(&other.mod4)
            .map(|(a, b)| if a == b { *a } else { None })
            .collect();
        let word_mod4 = self
            .word_mod4
            .iter()
            .zip(&other.word_mod4)
            .map(|(a, b)| if a == b { *a } else { None })
            .collect();
        Self { regs, origins, preds, sym_bounds, lt_regs, mod4, word_mod4 }
    }

    fn widen(&self, joined: &Self) -> Self {
        let regs = self.regs.iter().zip(&joined.regs).map(|(a, b)| widen_val(a, b)).collect();
        let origins = self
            .origins
            .iter()
            .zip(&joined.origins)
            .map(|(a, b)| if a == b { a.clone() } else { RegOrigin::None })
            .collect();
        let preds = self
            .preds
            .iter()
            .zip(&joined.preds)
            .map(|(a, b)| PredInfo {
                when_true: join_facts(&a.when_true, &b.when_true),
                when_false: join_facts(&a.when_false, &b.when_false),
            })
            .collect();
        let sym_bounds = self
            .sym_bounds
            .iter()
            .zip(&joined.sym_bounds)
            .map(|(a, b)| join_sym_bounds(a, b))
            .collect();
        let lt_regs = self
            .lt_regs
            .iter()
            .zip(&joined.lt_regs)
            .map(|(a, b)| a.iter().copied().filter(|x| b.contains(x)).collect())
            .collect();
        let mod4 = self
            .mod4
            .iter()
            .zip(&joined.mod4)
            .map(|(a, b)| if a == b { *a } else { None })
            .collect();
        let word_mod4 = self
            .word_mod4
            .iter()
            .zip(&joined.word_mod4)
            .map(|(a, b)| if a == b { *a } else { None })
            .collect();
        Self { regs, origins, preds, sym_bounds, lt_regs, mod4, word_mod4 }
    }

    /// Applies predicate guard facts; returns `None` when the refined branch is provably unreachable.
    fn refine(&self, pred: u32, want_true: bool) -> Option<Self> {
        let mut out = self.clone();
        if let AbsVal::Int { lo, hi, .. } = out.regs[pred as usize] {
            if want_true && hi == 0 {
                return None;
            }
            if !want_true && lo > 0 {
                return None;
            }
        }
        let facts = if want_true {
            out.preds[pred as usize].when_true.clone()
        } else {
            out.preds[pred as usize].when_false.clone()
        };
        for fact in facts {
            match fact {
                PredFact::Contradiction => return None,
                PredFact::Upper(r, ub) => match out.regs[r as usize] {
                    AbsVal::Int { lo, hi, align } => {
                        if lo > ub {
                            return None;
                        }
                        out.regs[r as usize] = AbsVal::Int { lo, hi: hi.min(ub), align };
                    }
                    AbsVal::Top => {
                        out.regs[r as usize] = AbsVal::Int { lo: 0, hi: ub, align: 1 };
                    }
                    _ => {}
                },
                PredFact::Lower(r, lb) => {
                    if let AbsVal::Int { lo, hi, align } = out.regs[r as usize] {
                        if lb > hi {
                            return None;
                        }
                        out.regs[r as usize] = AbsVal::Int { lo: lo.max(lb), hi, align };
                    }
                }
                PredFact::AlignPtr(r, align) => {
                    if let AbsVal::Ptr { align: cur, .. } = &mut out.regs[r as usize] {
                        *cur = (*cur).max(align);
                    }
                }
                PredFact::SymUpper(r, dim, slack) => {
                    insert_sym_bound(&mut out.sym_bounds[r as usize], dim, slack);
                }
                PredFact::SubSymGe(_, _, _) | PredFact::SubConstGe(_, _, _) => {}
                PredFact::LtReg(a, b) => {
                    if !out.lt_regs[a as usize].contains(&b) {
                        out.lt_regs[a as usize].push(b);
                    }
                }
            }
        }
        Some(out)
    }

    fn const_u128_of(v: &AbsVal) -> Option<u128> {
        match v {
            AbsVal::Int { lo, hi, .. } if lo == hi => Some(*lo),
            _ => None,
        }
    }

    fn const_u128(&self, r: u32) -> Option<u128> {
        Self::const_u128_of(&self.regs[r as usize])
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_scalar(
        &mut self,
        pc: u32,
        sop: ScalarOp,
        dst: u32,
        srcs: &[u32],
        is_const_bits: &[bool],
        is_wide_reg: &[bool],
        valid_divs: &[(u8, u8, u16)],
    ) {
        let u32_max = u128::from(u32::MAX);
        let u64_max = u128::from(u64::MAX);
        let r0 = srcs.first().copied();
        let r1 = srcs.get(1).copied();
        let r2 = srcs.get(2).copied();
        let raw0 = r0.map_or(AbsVal::Top, |r| self.regs[r as usize].clone());
        let raw1 = r1.map_or(AbsVal::Top, |r| self.regs[r as usize].clone());
        let raw2 = r2.map_or(AbsVal::Top, |r| self.regs[r as usize].clone());
        let is_u32_op = matches!(
            sop,
            ScalarOp::MovU32
                | ScalarOp::MovB32
                | ScalarOp::MovS32
                | ScalarOp::CvtU64U32
                | ScalarOp::AddU32
                | ScalarOp::SubU32
                | ScalarOp::MulLoU32
                | ScalarOp::MulWideU32
                | ScalarOp::MadLoU32
                | ScalarOp::DivU32
                | ScalarOp::RemU32
                | ScalarOp::MinU32
                | ScalarOp::MaxU32
                | ScalarOp::ShlB32
                | ScalarOp::ShrU32
                | ScalarOp::AndB32
                | ScalarOp::SelpU32
                | ScalarOp::SelpB32
                | ScalarOp::SetpLtU32
                | ScalarOp::SetpGeU32
                | ScalarOp::SetpLeU32
                | ScalarOp::SetpGtU32
                | ScalarOp::SetpEqU32
                | ScalarOp::SetpNeU32
        );
        // Never emit predicate refinements against a constant-bits register or a raw register whose
        // value may exceed 32 bits under a 32-bit comparison: refining raw registers with truncated
        // facts would falsely mark reachable branches dead (e.g. `setp.le.u32 %p, -1, %r1`).
        let may_exceed_u32 = |v: &AbsVal| {
            matches!(v, AbsVal::Int { hi, .. } if *hi > u32_max)
                || matches!(
                    v,
                    AbsVal::Sym(_, false) | AbsVal::Ptr { .. } | AbsVal::SymOff { .. } | AbsVal::Param(_)
                )
        };
        let can_refine = |r: u32, raw: &AbsVal| {
            !is_const_bits[r as usize]
                && (!is_u32_op || (!is_wide_reg[r as usize] && !may_exceed_u32(raw)))
        };
        let can_refine_reg = |r: u32| can_refine(r, &self.regs[r as usize]);
        let ref_r0 = r0.filter(|&r| can_refine(r, &raw0));
        let ref_r1 = r1.filter(|&r| can_refine(r, &raw1));
        let v0 = if is_u32_op { norm_u32(&raw0) } else { raw0 };
        let v1 = if is_u32_op { norm_u32(&raw1) } else { raw1 };
        let v2 = if matches!(sop, ScalarOp::MadLoU32) { norm_u32(&raw2) } else { raw2 };
        let o0 = r0.map_or(RegOrigin::None, |r| self.origins[r as usize].clone());
        let o1 = r1.map_or(RegOrigin::None, |r| self.origins[r as usize].clone());
        let o2 = r2.map_or(RegOrigin::None, |r| self.origins[r as usize].clone());
        let p0 = r0.map(|r| self.preds[r as usize].clone());
        let p1 = r1.map(|r| self.preds[r as usize].clone());
        let c1 = Self::const_u128_of(&v1);
        let sb0 = r0.map_or_else(Vec::new, |r| self.sym_bounds[r as usize].clone());
        let sb1 = r1.map_or_else(Vec::new, |r| self.sym_bounds[r as usize].clone());
        let sb2 = r2.map_or_else(Vec::new, |r| self.sym_bounds[r as usize].clone());
        let lt0 = r0.map_or_else(Vec::new, |r| self.lt_regs[r as usize].clone());

        let mut new_val = AbsVal::Top;
        let mut new_origin = RegOrigin::None;
        let mut new_pred = PredInfo::default();
        let mut new_sym_bounds: Vec<SymBound> = Vec::new();
        let mut new_lt_regs: Vec<u32> = Vec::new();
        let mut new_mod4: Option<Mod4Lin> = None;
        let mut new_word_mod4: Option<Mod4Lin> = None;
        let mut mint_word_tag = false;
        let propagate_const_div_bounds = |bounds: &[SymBound], div_c: u64, out: &mut Vec<SymBound>| {
            if div_c == 0 {
                return;
            }
            for b in bounds {
                if b.slack < 1 {
                    continue;
                }
                if b.dim.scale.is_multiple_of(div_c) {
                    let mut dim = b.dim.clone();
                    dim.scale /= div_c;
                    insert_sym_bound(out, dim, 1);
                } else if b.dim.scale == 1
                    && let [atom] = b.dim.atoms.as_slice()
                {
                    let next = match *atom {
                        SymAtom::Dim(ca, cd) => u16::try_from(div_c).ok().map(|k| (ca, cd, k)),
                        SymAtom::Div(ca, cd, d1) => u64::from(d1)
                            .checked_mul(div_c)
                            .and_then(|v| u16::try_from(v).ok())
                            .map(|k| (ca, cd, k)),
                        _ => None,
                    };
                    if let Some((ca, cd, k)) = next
                        && valid_divs
                            .iter()
                            .any(|&(va, vd, vk)| va == ca && vd == cd && vk.is_multiple_of(k))
                    {
                        insert_sym_bound(
                            out,
                            SymProd { atoms: vec![SymAtom::Div(ca, cd, k)], scale: 1 },
                            1,
                        );
                    }
                }
            }
        };

        match sop {
            ScalarOp::MovU64 | ScalarOp::MovB64 | ScalarOp::CvtaGlobalU64 | ScalarOp::CvtaParamU64 => {
                new_val = v0;
                new_origin = o0;
                new_sym_bounds = sb0;
                new_word_mod4 = r0.and_then(|r| self.word_mod4[r as usize]);
            }
            ScalarOp::MovU32 | ScalarOp::MovB32 | ScalarOp::MovS32 | ScalarOp::MovF32 => {
                let alias_or_o0 = if !matches!(sop, ScalarOp::MovF32) && matches!(o0, RegOrigin::None) {
                    ref_r0.map_or(RegOrigin::None, RegOrigin::Alias)
                } else {
                    o0
                };
                match &v0 {
                    AbsVal::Int { hi, .. } if *hi <= u32_max => {
                        new_val = v0.clone();
                        new_origin = alias_or_o0;
                    }
                    AbsVal::Sym(_, true) => {
                        new_val = v0.clone();
                        new_origin = alias_or_o0;
                    }
                    _ => {}
                }
                new_sym_bounds = sb0;
                if !matches!(sop, ScalarOp::MovF32) {
                    if ref_r0.is_some() {
                        new_lt_regs = lt0;
                    }
                    new_mod4 = self.val_mod4(r0, &v0);
                }
            }
            ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => {
                new_val = norm_u16(&v0);
            }
            ScalarOp::CvtU64U32 => {
                new_val = match &v0 {
                    AbsVal::Int { hi, .. } if *hi <= u32_max => v0.clone(),
                    AbsVal::Sym(sp, true) => AbsVal::Sym(sp.clone(), true),
                    _ => AbsVal::Int { lo: 0, hi: u32_max, align: 1 },
                };
                new_origin = ref_r0.map_or(RegOrigin::None, RegOrigin::Alias);
                new_sym_bounds = sb0;
            }
            ScalarOp::CvtU32U64 => {
                new_word_mod4 = r0.and_then(|r| self.word_mod4[r as usize]);
                match &v0 {
                    AbsVal::Int { hi, .. } if *hi <= u32_max => {
                        new_val = v0;
                        new_origin = o0;
                    }
                    AbsVal::Sym(sp, true) => {
                        new_val = AbsVal::Sym(sp.clone(), true);
                        new_origin = o0;
                    }
                    AbsVal::Ptr { align, .. } => {
                        new_val = AbsVal::Int { lo: 0, hi: u32_max, align: (*align).min(1 << 32) };
                        new_origin = r0.map_or(RegOrigin::None, RegOrigin::LowBitsOf);
                    }
                    _ => {}
                }
            }
            ScalarOp::AddU32 => {
                if let (Some(m0), Some(m1)) = (self.val_mod4(r0, &v0), self.val_mod4(r1, &v1)) {
                    new_mod4 = m0.add(&m1);
                }
                if let (
                    AbsVal::Int { lo: l0, hi: h0, align: a0 },
                    AbsVal::Int { lo: l1, hi: h1, align: a1 },
                ) = (&v0, &v1)
                    && *h0 <= u32_max
                    && *h1 <= u32_max
                    && h0 + h1 <= u32_max
                {
                    new_val = AbsVal::Int { lo: l0 + l1, hi: h0 + h1, align: gcd_pow2(*a0, *a1) };
                    if let (Some(base_r), Some(c)) = (ref_r0, c1) {
                        new_origin = RegOrigin::AddConst(base_r, c);
                    }
                } else if let (AbsVal::Sym(sp, true), Some(c)) = (&v0, c1)
                    && sp.scale == 1
                    && let [SymAtom::Dim(arg, dim)] = sp.atoms.as_slice()
                    && c <= u32_max
                {
                    new_origin = RegOrigin::AddSymConst { arg: *arg, dim: *dim, add: c };
                }
            }
            ScalarOp::NegS32 => {
                if let Some(m0) = self.val_mod4(r0, &v0) {
                    new_mod4 = Some(m0.neg());
                }
            }
            ScalarOp::SubU32 => {
                if let (Some(m0), Some(m1)) = (self.val_mod4(r0, &v0), self.val_mod4(r1, &v1)) {
                    new_mod4 = m0.sub(&m1);
                }
                let sub_x = match &o0 {
                    RegOrigin::Alias(orig) => Some(*orig),
                    _ => r0,
                };
                if let (Some(x), RegOrigin::FloorMul(fx, c)) = (sub_x, &o1)
                    && x == *fx
                    && *c > 0
                    && *c <= u32_max
                {
                    let hi = match &v0 {
                        AbsVal::Int { hi: h0, .. } => (*h0).min(*c - 1),
                        _ => *c - 1,
                    };
                    new_val = AbsVal::Int { lo: 0, hi, align: 1 };
                    new_origin = RegOrigin::RemConst(x, *c);
                } else if let (AbsVal::Sym(dim, true), Some(sub_r)) = (&v0, ref_r1) {
                    if sb1.iter().any(|b| b.dim == *dim && b.slack >= 1) {
                        new_val = AbsVal::Int { lo: 1, hi: u32_max, align: 1 };
                        new_origin = RegOrigin::SubFromSym { dim: dim.clone(), sub_reg: sub_r };
                    } else {
                        new_origin = RegOrigin::SubFromSymRaw { dim: dim.clone(), sub_reg: sub_r };
                    }
                } else if let (AbsVal::Int { lo: l0, hi: h0, align: a0 }, Some(sub_r)) = (&v0, ref_r1)
                    && l0 == h0
                    && *l0 <= u32_max
                {
                    if let AbsVal::Int { lo: l1, hi: h1, align: a1 } = &v1
                        && *h1 <= u32_max
                        && l0 >= h1
                    {
                        new_val = AbsVal::Int { lo: l0 - h1, hi: h0 - l1, align: gcd_pow2(*a0, *a1) };
                        new_origin = RegOrigin::SubFromConst { total: *l0, sub_reg: sub_r };
                    } else {
                        new_origin = RegOrigin::SubFromConstRaw { total: *l0, sub_reg: sub_r };
                    }
                } else if let Some(x) = sub_x
                    && let Some((factor, scale)) = match &o1 {
                        RegOrigin::MulConst(f, k) if *k > 0 && *k <= u32_max => Some((*f, *k)),
                        RegOrigin::MulSym(f, sp)
                            if sp.atoms.is_empty() && sp.scale > 0 && u128::from(sp.scale) <= u32_max =>
                        {
                            Some((*f, u128::from(sp.scale)))
                        }
                        _ => None,
                    }
                {
                    if let (
                        AbsVal::Int { lo: l0, hi: h0, align: a0 },
                        AbsVal::Int { lo: l1, hi: h1, align: a1 },
                    ) = (&v0, &v1)
                        && *h0 <= u32_max
                        && *h1 <= u32_max
                        && l0 >= h1
                    {
                        new_val = AbsVal::Int { lo: l0 - h1, hi: h0 - l1, align: gcd_pow2(*a0, *a1) };
                    }
                    new_origin = RegOrigin::SubMul { minuend: x, factor, scale };
                } else if let (
                    AbsVal::Int { lo: l0, hi: h0, align: a0 },
                    AbsVal::Int { lo: l1, hi: h1, align: a1 },
                ) = (&v0, &v1)
                    && *h0 <= u32_max
                    && *h1 <= u32_max
                    && l0 >= h1
                {
                    new_val = AbsVal::Int { lo: l0 - h1, hi: h0 - l1, align: gcd_pow2(*a0, *a1) };
                }
            }
            ScalarOp::MulLoU32 => {
                if Self::const_u128_of(&v0).is_some_and(|k| k.is_multiple_of(4))
                    || c1.is_some_and(|k| k.is_multiple_of(4))
                {
                    new_mod4 = Some(Mod4Lin::constant(0));
                }
                let x0 = match &o0 {
                    RegOrigin::Alias(orig) => Some(*orig),
                    _ => r0,
                };
                if let (RegOrigin::DivConst(x, c), Some(k)) = (&o0, c1)
                    && *c == k
                    && k > 0
                {
                    new_origin = RegOrigin::FloorMul(*x, k);
                } else if let (Some(x), AbsVal::Sym(sp, true)) = (x0, &v1) {
                    new_origin = RegOrigin::MulSym(x, sp.clone());
                } else if let (AbsVal::Sym(sp, true), Some(x)) = (&v0, r1) {
                    new_origin = RegOrigin::MulSym(x, sp.clone());
                } else if let (Some(x), Some(k)) = (x0, c1)
                    && k > 0
                    && k <= u32_max
                {
                    new_origin = RegOrigin::MulSym(x, SymProd::constant(k as u64));
                }
                if let (
                    AbsVal::Int { lo: l0, hi: h0, align: a0 },
                    AbsVal::Int { lo: l1, hi: h1, align: a1 },
                ) = (&v0, &v1)
                    && *h0 <= u32_max
                    && *h1 <= u32_max
                    && h0 * h1 <= u32_max
                {
                    new_val = AbsVal::Int { lo: l0 * l1, hi: h0 * h1, align: mul_pow2(*a0, *a1) };
                }
            }
            ScalarOp::MulWideU32 => {
                if c1 == Some(4) {
                    new_word_mod4 = self.val_mod4(r0, &v0);
                }
                match (&v0, &v1) {
                    (AbsVal::Sym(a, true), AbsVal::Sym(b, true)) => {
                        if let Some(p) = a.mul(b) {
                            new_val = AbsVal::Sym(p, false);
                        }
                    }
                    (AbsVal::Sym(a, true), _) if c1.is_some_and(|c| c > 0 && c <= u64_max) => {
                        if let Some(p) = a.mul_const(c1.unwrap() as u64) {
                            new_val = AbsVal::Sym(p, false);
                        }
                    }
                    (_, AbsVal::Sym(b, true)) if r0.is_some() => {
                        let reg = r0.unwrap();
                        new_val = AbsVal::SymOff {
                            terms: vec![SymTerm::from_reg(reg, b.clone(), self)],
                            lo: 0,
                            hi: 0,
                            align: pow2_align(b.scale),
                        };
                    }
                    _ => {
                        let u32_range = |v: &AbsVal| match v {
                            AbsVal::Int { lo, hi, align } if *hi <= u32_max => Some((*lo, *hi, *align)),
                            AbsVal::Top => Some((0, u32_max, 1)),
                            _ => None,
                        };
                        if let (Some((l0, h0, a0)), Some((l1, h1, a1))) =
                            (u32_range(&v0), u32_range(&v1))
                        {
                            new_val =
                                AbsVal::Int { lo: l0 * l1, hi: h0 * h1, align: mul_pow2(a0, a1) };
                            if let (Some(row_r), Some(stride)) = (ref_r0, c1) {
                                new_origin = RegOrigin::MulConst(row_r, stride);
                            }
                        }
                    }
                }
            }
            ScalarOp::MadLoU32 => {
                if c1.is_some_and(|k| k.is_multiple_of(4)) {
                    new_mod4 = self.val_mod4(r2, &v2);
                }
                let f0 = match &o0 {
                    RegOrigin::Alias(orig) => Some(*orig),
                    _ => r0,
                };
                if let (RegOrigin::DivConst(x, c), Some(k), RegOrigin::RemConst(rx, rc)) =
                    (&o0, c1, &o2)
                    && *c == k
                    && *rc == k
                    && *x == *rx
                {
                    new_val = norm_u32(&self.regs[*x as usize]);
                    new_origin = RegOrigin::Alias(*x);
                    if !matches!(self.regs[*x as usize], AbsVal::Int { hi, .. } if hi > u32_max)
                        && !matches!(self.regs[*x as usize], AbsVal::Sym(_, false))
                    {
                        new_sym_bounds = self.sym_bounds[*x as usize].clone();
                    }
                } else if let (Some(f), Some(k), RegOrigin::SubMul { minuend, factor, scale }) =
                    (f0, c1, &o2)
                    && f == *factor
                    && k == *scale
                {
                    // `f * k + (minuend - f * k) == minuend (mod 2^32)`.
                    new_val = norm_u32(&self.regs[*minuend as usize]);
                    new_origin = RegOrigin::Alias(*minuend);
                    if !matches!(self.regs[*minuend as usize], AbsVal::Int { hi, .. } if hi > u32_max)
                        && !matches!(self.regs[*minuend as usize], AbsVal::Sym(_, false))
                    {
                        new_sym_bounds = self.sym_bounds[*minuend as usize].clone();
                    }
                } else {
                    if let (Some(k), AbsVal::Int { hi: h2, .. }) = (c1, &v2)
                        && k > 0
                        && k <= u32_max
                        && *h2 < k
                    {
                        for b in &sb0 {
                            if b.slack >= 1
                                && let Some(prod) = b.dim.mul_const(k as u64)
                            {
                                insert_sym_bound(&mut new_sym_bounds, prod, 1);
                            }
                        }
                    }
                    // `a < pa ∧ b <= pb ∧ c < pb ⇒ a * b + c < pa * pb` (2D symbolic linearization).
                    for ba in &sb0 {
                        if ba.slack < 1 {
                            continue;
                        }
                        for bc in &sb2 {
                            if bc.slack < 1 {
                                continue;
                            }
                            let b_le_bc = matches!(&v1, AbsVal::Sym(pb, _) if *pb == bc.dim)
                                || sb1.iter().any(|bb| bb.dim == bc.dim);
                            if b_le_bc
                                && let Some(prod) = ba.dim.mul(&bc.dim)
                            {
                                insert_sym_bound(&mut new_sym_bounds, prod, 1);
                            }
                        }
                    }
                    if let (
                        AbsVal::Int { lo: l0, hi: h0, align: a0 },
                        AbsVal::Int { lo: l1, hi: h1, align: a1 },
                        AbsVal::Int { lo: l2, hi: h2, align: a2 },
                    ) = (&v0, &v1, &v2)
                        && *h0 <= u32_max
                        && *h1 <= u32_max
                        && *h2 <= u32_max
                        && h0 * h1 + h2 <= u32_max
                    {
                        new_val = AbsVal::Int {
                            lo: l0 * l1 + l2,
                            hi: h0 * h1 + h2,
                            align: gcd_pow2(mul_pow2(*a0, *a1), *a2),
                        };
                    }
                }
            }
            ScalarOp::DivU32 | ScalarOp::DivU64 => {
                let lim = if matches!(sop, ScalarOp::DivU32) { u32_max } else { u64_max };
                if matches!(sop, ScalarOp::DivU32) {
                    if let (RegOrigin::AddSymConst { arg, dim, add }, Some(div)) = (&o0, c1)
                        && div > 0
                        && div <= u32_max
                        && *add + 1 == div
                    {
                        // `((dim + (div - 1)) mod 2^32) / div <= ceil(dim / div)` holds universally,
                        // even on 32-bit wrap (which yields 0 <= ceil(dim / div)).
                        insert_sym_bound(
                            &mut new_sym_bounds,
                            SymProd { atoms: vec![SymAtom::CeilDiv(*arg, *dim, div as u32)], scale: 1 },
                            0,
                        );
                    }
                    if let (Some(x), Some(c)) = (r0, c1)
                        && c > 0
                        && c <= u32_max
                    {
                        let orig = match &o0 {
                            RegOrigin::Alias(orig) => *orig,
                            _ => x,
                        };
                        new_origin = RegOrigin::DivConst(orig, c);
                        propagate_const_div_bounds(&sb0, c as u64, &mut new_sym_bounds);
                    }
                    if let Some(div_r) = r1 {
                        for &bound_r in &lt0 {
                            if let RegOrigin::MulSym(m_reg, dim) = &self.origins[bound_r as usize]
                                && *m_reg == div_r
                            {
                                insert_sym_bound(&mut new_sym_bounds, dim.clone(), 1);
                                if dim.atoms.is_empty() && dim.scale > 0 {
                                    let hi = u128::from(dim.scale - 1);
                                    new_val = match new_val {
                                        AbsVal::Int { lo, hi: old_hi, .. } => {
                                            AbsVal::Int { lo, hi: old_hi.min(hi), align: 1 }
                                        }
                                        _ => AbsVal::Int { lo: 0, hi, align: 1 },
                                    };
                                }
                            }
                        }
                    }
                }
                if let (AbsVal::Int { lo: l0, hi: h0, .. }, AbsVal::Int { lo: l1, hi: h1, .. }) =
                    (&v0, &v1)
                    && *h0 <= lim
                    && *h1 <= lim
                    && *l1 > 0
                {
                    new_val = AbsVal::Int { lo: l0 / h1, hi: h0 / l1, align: 1 };
                }
            }
            ScalarOp::RemU32 | ScalarOp::RemU64 => {
                let lim = if matches!(sop, ScalarOp::RemU32) { u32_max } else { u64_max };
                if matches!(sop, ScalarOp::RemU32)
                    && let Some(div_r) = ref_r1
                {
                    let div_pos = matches!(&v1, AbsVal::Int { lo, .. } if *lo > 0)
                        || matches!(&v1, AbsVal::Sym(_, true))
                        || lt0.iter().any(|&r| {
                            r == div_r
                                || matches!(self.origins[r as usize], RegOrigin::MulSym(m, _) if m == div_r)
                        });
                    if div_pos {
                        new_lt_regs.push(div_r);
                        if let AbsVal::Sym(dim, true) = &v1 {
                            insert_sym_bound(&mut new_sym_bounds, dim.clone(), 1);
                        }
                    }
                }
                if let (AbsVal::Int { hi: h0, .. }, AbsVal::Int { lo: l1, hi: h1, .. }) = (&v0, &v1)
                    && *h0 <= lim
                    && *h1 <= lim
                    && *l1 > 0
                {
                    new_val = AbsVal::Int { lo: 0, hi: (*h0).min(h1 - 1), align: 1 };
                }
            }
            ScalarOp::MinU32 | ScalarOp::MinU64 => {
                let lim = if matches!(sop, ScalarOp::MinU32) { u32_max } else { u64_max };
                if let (
                    AbsVal::Int { lo: l0, hi: h0, align: a0 },
                    AbsVal::Int { lo: l1, hi: h1, align: a1 },
                ) = (&v0, &v1)
                    && *h0 <= lim
                    && *h1 <= lim
                {
                    new_val = AbsVal::Int {
                        lo: (*l0).min(*l1),
                        hi: (*h0).min(*h1),
                        align: gcd_pow2(*a0, *a1),
                    };
                }
            }
            ScalarOp::MaxU32 | ScalarOp::MaxU64 => {
                let lim = if matches!(sop, ScalarOp::MaxU32) { u32_max } else { u64_max };
                if let (
                    AbsVal::Int { lo: l0, hi: h0, align: a0 },
                    AbsVal::Int { lo: l1, hi: h1, align: a1 },
                ) = (&v0, &v1)
                    && *h0 <= lim
                    && *h1 <= lim
                {
                    new_val = AbsVal::Int {
                        lo: (*l0).max(*l1),
                        hi: (*h0).max(*h1),
                        align: gcd_pow2(*a0, *a1),
                    };
                }
            }
            ScalarOp::ShlB32 | ScalarOp::ShlB64 => {
                let is_64 = matches!(sop, ScalarOp::ShlB64);
                let (w, lim) = if is_64 { (64u32, u64_max) } else { (32u32, u32_max) };
                if let Some(sh) = c1
                    && sh < u128::from(w)
                {
                    let scale = 1u64 << (sh as u32);
                    match &v0 {
                        AbsVal::Sym(sp, _) if is_64 => {
                            if let Some(p) = sp.mul_const(scale) {
                                new_val = AbsVal::Sym(p, false);
                            }
                        }
                        AbsVal::SymOff { terms, lo, hi, align } if is_64 => {
                            let scaled_terms: Option<Vec<SymTerm>> = terms
                                .iter()
                                .map(|t| {
                                    t.stride.mul_const(scale).map(|s| SymTerm { stride: s, ..t.clone() })
                                })
                                .collect();
                            if let (Some(st), Some(sl), Some(sh_v)) = (
                                scaled_terms,
                                lo.checked_shl(sh as u32),
                                hi.checked_shl(sh as u32),
                            ) && sh_v <= lim
                            {
                                let al = mul_pow2(*align, scale);
                                new_val = AbsVal::SymOff {
                                    terms: st,
                                    lo: sl,
                                    hi: sh_v,
                                    align: al,
                                };
                                if al >= 16 {
                                    new_word_mod4 = Some(Mod4Lin::constant(0));
                                } else if al >= 4 {
                                    mint_word_tag = true;
                                }
                            }
                        }
                        AbsVal::Int { lo: l0, hi: h0, align: a0 }
                            if h0.checked_shl(sh as u32).is_some_and(|v| v <= lim) =>
                        {
                            new_val = AbsVal::Int {
                                lo: l0 << (sh as u32),
                                hi: h0 << (sh as u32),
                                align: mul_pow2(*a0, scale),
                            };
                            match &o0 {
                                RegOrigin::SumLinear { row, stride, col } => {
                                    new_origin = RegOrigin::ScaledLinear {
                                        row: *row,
                                        stride: *stride,
                                        col: *col,
                                        scale: u128::from(scale),
                                    };
                                }
                                RegOrigin::Alias(col) => {
                                    new_origin = RegOrigin::MulConst(*col, u128::from(scale));
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
            ScalarOp::ShrU32 | ScalarOp::ShrU64 => {
                let (w, lim) = if matches!(sop, ScalarOp::ShrU32) { (32u32, u32_max) } else { (64u32, u64_max) };
                if let Some(sh) = c1
                    && sh < u128::from(w)
                {
                    if matches!(sop, ScalarOp::ShrU32) {
                        if sh == 2 {
                            new_mod4 = r0.and_then(|r| self.word_mod4[r as usize]);
                        }
                        if let Some(x) = r0 {
                            let orig = match &o0 {
                                RegOrigin::Alias(orig) => *orig,
                                _ => x,
                            };
                            new_origin = RegOrigin::DivConst(orig, 1u128 << (sh as u32));
                            propagate_const_div_bounds(&sb0, 1u64 << (sh as u32), &mut new_sym_bounds);
                        }
                    }
                    if let AbsVal::Int { lo: l0, hi: h0, .. } = &v0
                        && *h0 <= lim
                    {
                        let nlo = l0 >> (sh as u32);
                        let nhi = h0 >> (sh as u32);
                        let nal = if nlo == nhi && nhi <= u64_max {
                            pow2_align(nlo as u64)
                        } else {
                            1
                        };
                        new_val = AbsVal::Int { lo: nlo, hi: nhi, align: nal };
                    }
                }
            }
            ScalarOp::AndB32 | ScalarOp::AndB64 => {
                let lim = if matches!(sop, ScalarOp::AndB32) { u32_max } else { u64_max };
                if let Some(m) = c1
                    && m <= lim
                {
                    if matches!(sop, ScalarOp::AndB32) && m == 3 {
                        new_mod4 = self.val_mod4(r0, &v0);
                    }
                    let hi = match &v0 {
                        AbsVal::Int { hi, .. } => (*hi).min(m),
                        _ => m,
                    };
                    let al = if m > 0 { 1u64 << m.trailing_zeros().min(63) } else { 1u64 << 63 };
                    new_val = AbsVal::Int { lo: 0, hi, align: al };
                    if let RegOrigin::LowBitsOf(ptr_r) = &o0
                        && m < u128::from(u64::MAX)
                        && (m + 1).is_power_of_two()
                    {
                        new_origin = RegOrigin::MaskedPtr(*ptr_r, (m + 1) as u64);
                    }
                }
            }
            ScalarOp::AddU64 => {
                let merge_ptr_sym = |buf: usize,
                                     pl: u128,
                                     ph: u128,
                                     pa: u64,
                                     psym: &Option<(Vec<SymTerm>, u128, u128)>,
                                     other_v: &AbsVal,
                                     other_o: &RegOrigin|
                 -> AbsVal {
                    match other_v {
                        AbsVal::SymOff { terms, lo: ol, hi: oh, align: oa } => {
                            let sym = psym.as_ref().and_then(|(base_t, sl, sh)| {
                                if terms.iter().any(|t| t.reg == Some(dst)) {
                                    return None;
                                }
                                let nl = sl.checked_add(*ol)?;
                                let nh = sh.checked_add(*oh)?;
                                let mut merged = base_t.clone();
                                merged.extend(terms.iter().cloned());
                                Some((merged, nl, nh))
                            });
                            AbsVal::Ptr {
                                buf,
                                lo: 0,
                                hi: u64_max,
                                align: gcd_pow2(pa, *oa),
                                linear: None,
                                sym,
                            }
                        }
                        AbsVal::Int { lo: il, hi: ih, align: ia } => {
                            let fits = ph.checked_add(*ih).is_some_and(|s| s <= u64_max);
                            let (nlo, nhi, lin) = if fits {
                                let lin = match other_o {
                                    RegOrigin::ScaledLinear { row, stride, col, scale }
                                        if *row != dst && *col != dst =>
                                    {
                                        Some(Linear2D {
                                            base_lo: pl,
                                            base_hi: ph,
                                            row: Some((*row, *stride)),
                                            col: *col,
                                            scale: *scale,
                                        })
                                    }
                                    RegOrigin::MulConst(col, scale) if *col != dst => {
                                        Some(Linear2D {
                                            base_lo: pl,
                                            base_hi: ph,
                                            row: None,
                                            col: *col,
                                            scale: *scale,
                                        })
                                    }
                                    _ => None,
                                };
                                (pl + il, ph + ih, lin)
                            } else {
                                (0, u64_max, None)
                            };
                            let sym = psym.as_ref().and_then(|(base_t, sl, sh)| match other_o {
                                RegOrigin::MulConst(col, scale)
                                    if *col != dst && *scale <= u64_max =>
                                {
                                    let mut merged = base_t.clone();
                                    merged.push(SymTerm::from_reg(
                                        *col,
                                        SymProd::constant(*scale as u64),
                                        self,
                                    ));
                                    Some((merged, *sl, *sh))
                                }
                                RegOrigin::ScaledLinear { row, stride, col, scale }
                                    if *row != dst
                                        && *col != dst
                                        && *stride <= u64_max
                                        && *scale <= u64_max =>
                                {
                                    let r_stride = (*stride as u64).checked_mul(*scale as u64)?;
                                    let mut merged = base_t.clone();
                                    merged.push(SymTerm::from_reg(
                                        *row,
                                        SymProd::constant(r_stride),
                                        self,
                                    ));
                                    merged.push(SymTerm::from_reg(
                                        *col,
                                        SymProd::constant(*scale as u64),
                                        self,
                                    ));
                                    Some((merged, *sl, *sh))
                                }
                                _ => Some((
                                    base_t.clone(),
                                    sl.checked_add(*il)?,
                                    sh.checked_add(*ih)?,
                                )),
                            });
                            if fits || sym.is_some() {
                                AbsVal::Ptr {
                                    buf,
                                    lo: nlo,
                                    hi: nhi,
                                    align: gcd_pow2(pa, *ia),
                                    linear: lin,
                                    sym,
                                }
                            } else {
                                AbsVal::Top
                            }
                        }
                        _ => AbsVal::Top,
                    }
                };
                match (&v0, &v1) {
                    (
                        AbsVal::Ptr { buf, lo: pl, hi: ph, align: pa, sym: psym, .. },
                        other,
                    ) => {
                        new_val = merge_ptr_sym(*buf, *pl, *ph, *pa, psym, other, &o1);
                        let pw = if *pa >= 16 {
                            Some(Mod4Lin::constant(0))
                        } else {
                            r0.and_then(|r| self.word_mod4[r as usize])
                        };
                        let ow = match other {
                            AbsVal::Int { align, .. } | AbsVal::SymOff { align, .. } if *align >= 16 => {
                                Some(Mod4Lin::constant(0))
                            }
                            _ => r1.and_then(|r| self.word_mod4[r as usize]),
                        };
                        if let (Some(p), Some(o)) = (pw, ow)
                            && let Some(sum) = p.add(&o)
                        {
                            new_word_mod4 = Some(sum);
                            if sum.is_zero()
                                && let AbsVal::Ptr { align, .. } = &mut new_val
                            {
                                *align = (*align).max(16);
                            }
                        }
                    }
                    (
                        other,
                        AbsVal::Ptr { buf, lo: pl, hi: ph, align: pa, sym: psym, .. },
                    ) => {
                        new_val = merge_ptr_sym(*buf, *pl, *ph, *pa, psym, other, &o0);
                        let pw = if *pa >= 16 {
                            Some(Mod4Lin::constant(0))
                        } else {
                            r1.and_then(|r| self.word_mod4[r as usize])
                        };
                        let ow = match other {
                            AbsVal::Int { align, .. } | AbsVal::SymOff { align, .. } if *align >= 16 => {
                                Some(Mod4Lin::constant(0))
                            }
                            _ => r0.and_then(|r| self.word_mod4[r as usize]),
                        };
                        if let (Some(p), Some(o)) = (pw, ow)
                            && let Some(sum) = p.add(&o)
                        {
                            new_word_mod4 = Some(sum);
                            if sum.is_zero()
                                && let AbsVal::Ptr { align, .. } = &mut new_val
                            {
                                *align = (*align).max(16);
                            }
                        }
                    }
                    (
                        AbsVal::SymOff { terms: t0, lo: l0, hi: h0, align: a0 },
                        AbsVal::SymOff { terms: t1, lo: l1, hi: h1, align: a1 },
                    ) if h0.checked_add(*h1).is_some_and(|s| s <= u64_max) => {
                        let mut merged = t0.clone();
                        merged.extend(t1.iter().cloned());
                        new_val = AbsVal::SymOff {
                            terms: merged,
                            lo: l0 + l1,
                            hi: h0 + h1,
                            align: gcd_pow2(*a0, *a1),
                        };
                    }
                    (
                        AbsVal::SymOff { terms: t0, lo: l0, hi: h0, align: a0 },
                        AbsVal::Int { lo: l1, hi: h1, align: a1 },
                    ) => {
                        if let RegOrigin::Alias(col) = &o1 {
                            let mut merged = t0.clone();
                            merged.push(SymTerm::from_reg(*col, SymProd::constant(1), self));
                            new_val = AbsVal::SymOff {
                                terms: merged,
                                lo: *l0,
                                hi: *h0,
                                align: 1,
                            };
                        } else if let RegOrigin::MulConst(col, scale) = &o1
                            && *scale <= u64_max
                        {
                            let mut merged = t0.clone();
                            merged.push(SymTerm::from_reg(
                                *col,
                                SymProd::constant(*scale as u64),
                                self,
                            ));
                            new_val = AbsVal::SymOff {
                                terms: merged,
                                lo: *l0,
                                hi: *h0,
                                align: gcd_pow2(*a0, pow2_align(*scale as u64)),
                            };
                        } else if h0.checked_add(*h1).is_some_and(|s| s <= u64_max) {
                            new_val = AbsVal::SymOff {
                                terms: t0.clone(),
                                lo: l0 + l1,
                                hi: h0 + h1,
                                align: gcd_pow2(*a0, *a1),
                            };
                        }
                    }
                    (
                        AbsVal::Int { lo: l0, hi: h0, align: a0 },
                        AbsVal::Int { lo: l1, hi: h1, align: a1 },
                    ) if h0.checked_add(*h1).is_some_and(|s| s <= u64_max) => {
                        new_val = AbsVal::Int { lo: l0 + l1, hi: h0 + h1, align: gcd_pow2(*a0, *a1) };
                        if let RegOrigin::MulConst(row, stride) = &o0 {
                            let col = match &o1 {
                                RegOrigin::Alias(c) => Some(*c),
                                _ => r1,
                            };
                            if let Some(col) = col {
                                new_origin = RegOrigin::SumLinear { row: *row, stride: *stride, col };
                            }
                        }
                    }
                    _ => {}
                }
            }
            ScalarOp::MulLoU64 => match (&v0, &v1) {
                (AbsVal::Sym(a, _), AbsVal::Sym(b, _)) => {
                    if let Some(p) = a.mul(b) {
                        new_val = AbsVal::Sym(p, false);
                    }
                }
                (AbsVal::Sym(a, _), _) if c1.is_some_and(|c| c > 0 && c <= u64_max) => {
                    if let Some(p) = a.mul_const(c1.unwrap() as u64) {
                        new_val = AbsVal::Sym(p, false);
                    }
                }
                (AbsVal::SymOff { terms, lo, hi, align }, _)
                    if c1.is_some_and(|c| c > 0 && c <= u64_max) =>
                {
                    let c = c1.unwrap() as u64;
                    let scaled: Option<Vec<SymTerm>> = terms
                        .iter()
                        .map(|t| t.stride.mul_const(c).map(|s| SymTerm { stride: s, ..t.clone() }))
                        .collect();
                    if let (Some(st), Some(sl), Some(sh)) =
                        (scaled, lo.checked_mul(u128::from(c)), hi.checked_mul(u128::from(c)))
                        && sh <= u64_max
                    {
                        let al = mul_pow2(*align, pow2_align(c));
                        new_val = AbsVal::SymOff {
                            terms: st,
                            lo: sl,
                            hi: sh,
                            align: al,
                        };
                        if al >= 16 {
                            new_word_mod4 = Some(Mod4Lin::constant(0));
                        } else if al >= 4 {
                            mint_word_tag = true;
                        }
                    }
                }
                (AbsVal::SymOff { terms, lo: 0, hi: 0, align }, AbsVal::Sym(stride, _))
                | (AbsVal::Sym(stride, _), AbsVal::SymOff { terms, lo: 0, hi: 0, align }) => {
                    let scaled: Option<Vec<SymTerm>> = terms
                        .iter()
                        .map(|t| t.stride.mul(stride).map(|s| SymTerm { stride: s, ..t.clone() }))
                        .collect();
                    if let Some(st) = scaled {
                        let al = mul_pow2(*align, pow2_align(stride.scale));
                        new_val = AbsVal::SymOff { terms: st, lo: 0, hi: 0, align: al };
                        if al >= 16 {
                            new_word_mod4 = Some(Mod4Lin::constant(0));
                        } else if al >= 4 {
                            mint_word_tag = true;
                        }
                    }
                }
                (_, AbsVal::Sym(stride, _)) => {
                    let src_reg = match &o0 {
                        RegOrigin::Alias(orig) => Some(*orig),
                        _ => r0,
                    };
                    if let Some(reg) = src_reg {
                        new_val = AbsVal::SymOff {
                            terms: vec![SymTerm::from_reg(reg, stride.clone(), self)],
                            lo: 0,
                            hi: 0,
                            align: pow2_align(stride.scale),
                        };
                    }
                }
                (
                    AbsVal::Int { lo: l0, hi: h0, align: a0 },
                    AbsVal::Int { lo: l1, hi: h1, align: a1 },
                ) if h0.checked_mul(*h1).is_some_and(|p| p <= u64_max) => {
                    new_val = AbsVal::Int { lo: l0 * l1, hi: h0 * h1, align: mul_pow2(*a0, *a1) };
                }
                _ => {}
            },
            ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpB64 | ScalarOp::SelpU16 | ScalarOp::SelpF32 => {
                let norm_selp = |v: &AbsVal| match sop {
                    ScalarOp::SelpU16 => norm_u16(v),
                    ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpF32 => norm_u32(v),
                    _ => v.clone(),
                };
                let selp_bounds = |st: &AbsState, reg: Option<u32>| -> Vec<SymBound> {
                    if matches!(sop, ScalarOp::SelpU16) {
                        return Vec::new();
                    }
                    reg.filter(|&r| {
                        !matches!(sop, ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpF32)
                            || (!is_wide_reg[r as usize] && !may_exceed_u32(&st.regs[r as usize]))
                    })
                    .map_or_else(Vec::new, |r| st.sym_bounds[r as usize].clone())
                };
                match r2 {
                    Some(pr) if self.const_u128(pr).is_some() => {
                        let pick_true = self.const_u128(pr).unwrap() != 0;
                        new_val = if pick_true { norm_selp(&v0) } else { norm_selp(&v1) };
                        new_sym_bounds = if pick_true {
                            selp_bounds(self, r0)
                        } else {
                            selp_bounds(self, r1)
                        };
                    }
                    Some(pr) => {
                        let ts = self.refine(pr, true);
                        let fs = self.refine(pr, false);
                        match (ts, fs) {
                            (Some(t), None) => {
                                new_val = r0.map_or(AbsVal::Top, |r| norm_selp(&t.regs[r as usize]));
                                new_sym_bounds = selp_bounds(&t, r0);
                            }
                            (None, Some(f)) => {
                                new_val = r1.map_or(AbsVal::Top, |r| norm_selp(&f.regs[r as usize]));
                                new_sym_bounds = selp_bounds(&f, r1);
                            }
                            (Some(t), Some(f)) => {
                                let tv = r0.map_or(AbsVal::Top, |r| norm_selp(&t.regs[r as usize]));
                                let fv = r1.map_or(AbsVal::Top, |r| norm_selp(&f.regs[r as usize]));
                                new_val = join_val(&tv, &fv);
                                let t_sb = selp_bounds(&t, r0);
                                let f_sb = selp_bounds(&f, r1);
                                new_sym_bounds = join_sym_bounds(&t_sb, &f_sb);
                                // Every canonical ABI extent `dim` is strictly positive (`>= 1`),
                                // so constant `0` satisfies `0 + 1 <= dim`.
                                if Self::const_u128_of(&fv) == Some(0) {
                                    for b in &t_sb {
                                        if b.slack >= 1 {
                                            insert_sym_bound(&mut new_sym_bounds, b.dim.clone(), 1);
                                        }
                                    }
                                }
                                if Self::const_u128_of(&tv) == Some(0) {
                                    for b in &f_sb {
                                        if b.slack >= 1 {
                                            insert_sym_bound(&mut new_sym_bounds, b.dim.clone(), 1);
                                        }
                                    }
                                }
                            }
                            (None, None) => {
                                new_val = join_val(&norm_selp(&v0), &norm_selp(&v1));
                            }
                        }
                    }
                    None => {
                        new_val = join_val(&norm_selp(&v0), &norm_selp(&v1));
                    }
                }
            }
            ScalarOp::SetpLtU32 | ScalarOp::SetpLtU64 | ScalarOp::SetpGeU32 | ScalarOp::SetpGeU64 => {
                let is_lt = matches!(sop, ScalarOp::SetpLtU32 | ScalarOp::SetpLtU64);
                let mut lt_facts = Vec::new();
                let mut ge_facts = Vec::new();
                if let (Some(x), Some(y)) = (ref_r0, ref_r1) {
                    lt_facts.push(PredFact::LtReg(x, y));
                }
                if let (Some(x), AbsVal::Sym(dim, _)) = (ref_r0, &v1) {
                    lt_facts.push(PredFact::SymUpper(x, dim.clone(), 1));
                }
                if ref_r0.is_some()
                    && let (RegOrigin::SubFromSym { dim, sub_reg }, Some(c)) = (&o0, c1)
                    && can_refine_reg(*sub_reg)
                    && c > 0
                    && c <= u64_max
                {
                    ge_facts.push(PredFact::SymUpper(*sub_reg, dim.clone(), c as u64));
                }
                if ref_r0.is_some()
                    && let (RegOrigin::SubFromSymRaw { dim, sub_reg }, Some(c)) = (&o0, c1)
                    && can_refine_reg(*sub_reg)
                    && c > 0
                    && c <= u64_max
                {
                    ge_facts.push(PredFact::SubSymGe(*sub_reg, dim.clone(), c as u64));
                }
                if ref_r0.is_some()
                    && let (RegOrigin::SubFromConst { total, sub_reg }, Some(c)) = (&o0, c1)
                    && can_refine_reg(*sub_reg)
                {
                    if *total < c {
                        ge_facts.push(PredFact::Contradiction);
                    } else {
                        ge_facts.push(PredFact::Upper(*sub_reg, *total - c));
                    }
                }
                if ref_r0.is_some()
                    && let (RegOrigin::SubFromConstRaw { total, sub_reg }, Some(c)) = (&o0, c1)
                    && can_refine_reg(*sub_reg)
                    && c > 0
                {
                    ge_facts.push(PredFact::SubConstGe(*sub_reg, *total, c));
                }
                if let (Some(x), AbsVal::Int { lo: lb, hi: ub, .. }) = (ref_r0, &v1) {
                    if *ub == 0 {
                        lt_facts.push(PredFact::Contradiction);
                    } else {
                        lt_facts.push(PredFact::Upper(x, ub - 1));
                        if let RegOrigin::AddConst(base, c) = &o0
                            && can_refine_reg(*base)
                        {
                            if ub - 1 < *c {
                                lt_facts.push(PredFact::Contradiction);
                            } else {
                                lt_facts.push(PredFact::Upper(*base, (ub - 1) - c));
                            }
                        }
                    }
                    ge_facts.push(PredFact::Lower(x, *lb));
                }
                new_pred = if is_lt {
                    PredInfo { when_true: lt_facts, when_false: ge_facts }
                } else {
                    PredInfo { when_true: ge_facts, when_false: lt_facts }
                };
                if let (AbsVal::Int { lo: l0, hi: h0, .. }, AbsVal::Int { lo: l1, hi: h1, .. }) =
                    (&v0, &v1)
                {
                    if h0 < l1 {
                        let b = u128::from(is_lt);
                        new_val = AbsVal::Int { lo: b, hi: b, align: 1 };
                    } else if l0 >= h1 {
                        let b = u128::from(!is_lt);
                        new_val = AbsVal::Int { lo: b, hi: b, align: 1 };
                    }
                }
            }
            ScalarOp::SetpLeU32 | ScalarOp::SetpLeU64 | ScalarOp::SetpGtU32 | ScalarOp::SetpGtU64 => {
                let is_le = matches!(sop, ScalarOp::SetpLeU32 | ScalarOp::SetpLeU64);
                let mut le_facts = Vec::new();
                let mut gt_facts = Vec::new();
                if let (Some(x), AbsVal::Sym(dim, _)) = (ref_r0, &v1) {
                    le_facts.push(PredFact::SymUpper(x, dim.clone(), 0));
                    if let RegOrigin::AddConst(base, c) = &o0
                        && can_refine_reg(*base)
                        && *c <= u64_max
                    {
                        le_facts.push(PredFact::SymUpper(*base, dim.clone(), *c as u64));
                    }
                }
                if let (Some(x), AbsVal::Int { lo: lb, hi: ub, .. }) = (ref_r0, &v1) {
                    le_facts.push(PredFact::Upper(x, *ub));
                    if let RegOrigin::AddConst(base, c) = &o0
                        && can_refine_reg(*base)
                    {
                        if *ub < *c {
                            le_facts.push(PredFact::Contradiction);
                        } else {
                            le_facts.push(PredFact::Upper(*base, ub - c));
                        }
                    }
                    if let Some(lb1) = lb.checked_add(1) {
                        gt_facts.push(PredFact::Lower(x, lb1));
                    }
                }
                new_pred = if is_le {
                    PredInfo { when_true: le_facts, when_false: gt_facts }
                } else {
                    PredInfo { when_true: gt_facts, when_false: le_facts }
                };
                if let (AbsVal::Int { lo: l0, hi: h0, .. }, AbsVal::Int { lo: l1, hi: h1, .. }) =
                    (&v0, &v1)
                {
                    if h0 <= l1 {
                        let b = u128::from(is_le);
                        new_val = AbsVal::Int { lo: b, hi: b, align: 1 };
                    } else if l0 > h1 {
                        let b = u128::from(!is_le);
                        new_val = AbsVal::Int { lo: b, hi: b, align: 1 };
                    }
                }
            }
            ScalarOp::SetpEqU32 | ScalarOp::SetpEqU64 | ScalarOp::SetpNeU32 | ScalarOp::SetpNeU64 => {
                let is_eq = matches!(sop, ScalarOp::SetpEqU32 | ScalarOp::SetpEqU64);
                let mut eq_facts = Vec::new();
                if let Some(c) = c1 {
                    if c == 0 && ref_r0.is_some() && let RegOrigin::MaskedPtr(ptr_r, align) = &o0 {
                        eq_facts.push(PredFact::AlignPtr(*ptr_r, *align));
                    }
                    if let Some(x) = ref_r0 {
                        eq_facts.push(PredFact::Lower(x, c));
                        eq_facts.push(PredFact::Upper(x, c));
                    }
                }
                new_pred = if is_eq {
                    PredInfo { when_true: eq_facts, when_false: Vec::new() }
                } else {
                    PredInfo { when_true: Vec::new(), when_false: eq_facts }
                };
                if let (Some(a), Some(b)) = (Self::const_u128_of(&v0), c1) {
                    let bit = u128::from((a == b) == is_eq);
                    new_val = AbsVal::Int { lo: bit, hi: bit, align: 1 };
                }
            }
            ScalarOp::AndPred => {
                if let (Some(a), Some(b)) = (p0, p1) {
                    let mut wt = a.when_true;
                    for f in b.when_true {
                        if !wt.contains(&f) {
                            wt.push(f);
                        }
                    }
                    // `x < dim` (no u32 underflow in `dim - x`) ∧ `dim - x >= c` ⇒ `x + c <= dim`.
                    let mut derived = Vec::new();
                    for f in &wt {
                        match f {
                            PredFact::SubSymGe(x, dim, c)
                                if wt.iter().any(|g| {
                                    matches!(g, PredFact::SymUpper(gx, gdim, s) if gx == x && gdim == dim && *s >= 1)
                                }) =>
                            {
                                derived.push(PredFact::SymUpper(*x, dim.clone(), *c));
                            }
                            PredFact::SubConstGe(x, total, c)
                                if wt.iter().any(|g| {
                                    matches!(g, PredFact::Upper(gx, u) if gx == x && u < total)
                                }) =>
                            {
                                if *c > *total {
                                    derived.push(PredFact::Contradiction);
                                } else {
                                    derived.push(PredFact::Upper(*x, total - c));
                                }
                            }
                            _ => {}
                        }
                    }
                    for f in derived {
                        if !wt.contains(&f) {
                            wt.push(f);
                        }
                    }
                    new_pred = PredInfo { when_true: wt, when_false: Vec::new() };
                }
            }
            ScalarOp::OrPred => {
                if let (Some(a), Some(b)) = (p0, p1) {
                    let mut wf = a.when_false;
                    for f in b.when_false {
                        if !wf.contains(&f) {
                            wf.push(f);
                        }
                    }
                    new_pred = PredInfo { when_true: Vec::new(), when_false: wf };
                }
            }
            ScalarOp::NotPred => {
                if let Some(a) = p0 {
                    new_pred = PredInfo { when_true: a.when_false, when_false: a.when_true };
                }
            }
            ScalarOp::MovPred => {
                if let Some(a) = p0 {
                    new_pred = a;
                }
            }
            _ => {}
        }

        if origin_mentions(&new_origin, dst) {
            new_origin = RegOrigin::None;
        }
        new_lt_regs.retain(|&y| y != dst);
        if new_mod4.is_some_and(|m| m.mentions_reg(dst)) {
            new_mod4 = None;
        }
        if new_word_mod4.is_some_and(|m| m.mentions_reg(dst)) {
            new_word_mod4 = None;
        }
        self.invalidate(dst);
        if mint_word_tag {
            self.clear_word_tag(pc);
            new_word_mod4 = Some(Mod4Lin::atom(Mod4Atom::WordTag(pc)));
        }
        self.regs[dst as usize] = new_val;
        self.origins[dst as usize] = new_origin;
        self.preds[dst as usize] = new_pred;
        self.sym_bounds[dst as usize] = new_sym_bounds;
        self.lt_regs[dst as usize] = new_lt_regs;
        self.mod4[dst as usize] = new_mod4;
        self.word_mod4[dst as usize] = new_word_mod4;
    }

    fn effective_ptr(&self, base_reg: u32) -> Option<(usize, u128, u128, u64)> {
        let AbsVal::Ptr { buf, lo, hi, align, linear, .. } = &self.regs[base_reg as usize] else {
            return None;
        };
        let (buf, mut lo, mut hi, align) = (*buf, *lo, *hi, *align);
        if let Some(lin) = linear
            && let AbsVal::Int { lo: clo, hi: chi, .. } = self.regs[lin.col as usize]
        {
            let row_bounds = match lin.row {
                None => Some((0u128, 0u128)),
                Some((r, stride)) => match self.regs[r as usize] {
                    AbsVal::Int { lo: rlo, hi: rhi, .. } => rlo
                        .checked_mul(stride)
                        .and_then(|lo_r| rhi.checked_mul(stride).map(|hi_r| (lo_r, hi_r))),
                    _ => None,
                },
            };
            if let Some((row_lo, row_hi)) = row_bounds
                && let Some(lin_hi) = row_hi
                    .checked_add(chi)
                    .and_then(|v| v.checked_mul(lin.scale))
                    .and_then(|v| v.checked_add(lin.base_hi))
                && let Some(lin_lo) = row_lo
                    .checked_add(clo)
                    .and_then(|v| v.checked_mul(lin.scale))
                    .and_then(|v| v.checked_add(lin.base_lo))
            {
                lo = lo.max(lin_lo);
                hi = hi.min(lin_hi);
            }
        }
        Some((buf, lo, hi, align))
    }
}

/// Effective dimension constraint enforced by `FormalKernelAbi::eval_launch` (`abi.rs:2013–2017`):
/// `spec.dims[dim]` only when `spec.rank` is `Some(r)` with `dim < r`, `AnyPos` when `spec.rank`
/// is `None` (`dim < 5`), and `None` otherwise.
pub(crate) const fn effective_dim_rule(
    spec: &FormalBufferSpec,
    dim: u8,
) -> Option<DimConstraint> {
    let d = dim as usize;
    if d >= 5 {
        return None;
    }
    match spec.rank {
        Some(rank) if d < rank as usize => Some(spec.dims[d]),
        Some(_) => None,
        None => Some(DimConstraint::AnyPos),
    }
}

fn canon_arg_dim_walk(
    abi: &FormalKernelAbi,
    mut arg: u8,
    mut dim: u8,
    seen: &mut Vec<(u8, u8)>,
) -> Result<SymAtom, u64> {
    while !seen.contains(&(arg, dim)) {
        seen.push((arg, dim));
        let Some(spec) = abi.arg_specs.get(usize::from(arg)) else {
            break;
        };
        match effective_dim_rule(spec, dim) {
            Some(DimConstraint::Fixed(c)) => return Err(c),
            Some(DimConstraint::LogicalFixed(c)) => {
                let u8_bit = crate::codegen::abi::dtype_bit(crate::codegen::tma::BufferDType::U8);
                if !abi.subbyte_fp4 || (spec.dtype_mask & u8_bit) == 0 {
                    return Err(c);
                }
                if spec.dtype_mask == u8_bit && c.is_multiple_of(2) {
                    return Err(c / 2);
                }
                break;
            }
            Some(DimConstraint::EqArgDim { arg: a2, dim: d2 })
            | Some(DimConstraint::DivArgDim { arg: a2, dim: d2, div: 1 }) => {
                arg = a2;
                dim = d2;
            }
            Some(DimConstraint::DivArgDim { arg: a2, dim: d2, div }) if div > 1 => {
                return match canon_arg_dim_walk(abi, a2, d2, seen) {
                    Err(c) if c.is_multiple_of(u64::from(div)) => Err(c / u64::from(div)),
                    Ok(SymAtom::Dim(ca, cd)) => Ok(SymAtom::Div(ca, cd, div)),
                    _ => Ok(SymAtom::Dim(arg, dim)),
                };
            }
            _ => break,
        }
    }
    Ok(SymAtom::Dim(arg, dim))
}

fn canon_arg_dim(abi: &FormalKernelAbi, arg: u8, dim: u8) -> Result<SymAtom, u64> {
    let mut seen = Vec::new();
    canon_arg_dim_walk(abi, arg, dim, &mut seen)
}

fn canon_scratch_factor(abi: &FormalKernelAbi, factor: ScratchFactor) -> Option<SymProd> {
    match factor {
        ScratchFactor::One => Some(SymProd::constant(1)),
        ScratchFactor::Fixed(c) if c > 0 => Some(SymProd::constant(c)),
        ScratchFactor::ArgDim { arg, dim } => match canon_arg_dim(abi, arg, dim) {
            Err(c) if c > 0 => Some(SymProd::constant(c)),
            Err(_) => None,
            Ok(atom) => Some(SymProd { atoms: vec![atom], scale: 1 }),
        },
        ScratchFactor::CeilDivArgDim { arg, dim, div } if div > 0 => match canon_arg_dim(abi, arg, dim) {
            Err(c) if c > 0 => Some(SymProd::constant(c.div_ceil(u64::from(div)))),
            Err(_) => None,
            Ok(SymAtom::Dim(a, d)) => {
                Some(SymProd { atoms: vec![SymAtom::CeilDiv(a, d, div)], scale: 1 })
            }
            Ok(_) => None,
        },
        ScratchFactor::SubArgDim { arg, dim, sub } => match canon_arg_dim(abi, arg, dim) {
            Err(c) if c > u64::from(sub) => Some(SymProd::constant(c - u64::from(sub))),
            Err(_) => None,
            Ok(SymAtom::Dim(a, d)) => {
                Some(SymProd { atoms: vec![SymAtom::Sub(a, d, sub)], scale: 1 })
            }
            Ok(_) => None,
        },
        ScratchFactor::ArgDims { arg, first, count } => {
            let mut acc = SymProd::constant(1);
            for i in 0..count {
                let part = canon_scratch_factor(abi, ScratchFactor::ArgDim { arg, dim: first + i })?;
                acc = acc.mul(&part)?;
            }
            Some(acc)
        }
        ScratchFactor::RetDim { ret, dim } => {
            let spec = abi.ret_specs.get(usize::from(ret))?;
            match effective_dim_rule(spec, dim) {
                Some(DimConstraint::Fixed(c)) if c > 0 => Some(SymProd::constant(c)),
                Some(DimConstraint::EqArgDim { arg, dim: adim }) => {
                    canon_scratch_factor(abi, ScratchFactor::ArgDim { arg, dim: adim })
                }
                _ => None,
            }
        }
        ScratchFactor::GridDim(ax) => match abi.grid_rules.get(usize::from(ax)).copied() {
            Some(GridDimRule::Fixed(c)) if c > 0 => Some(SymProd::constant(u64::from(c))),
            Some(GridDimRule::EqArgDim { arg, dim }) => {
                canon_scratch_factor(abi, ScratchFactor::ArgDim { arg, dim })
            }
            Some(GridDimRule::EqRetDim { ret, dim }) => {
                canon_scratch_factor(abi, ScratchFactor::RetDim { ret, dim })
            }
            _ => None,
        },
        _ => None,
    }
}

fn canon_scratch_spec_size(abi: &FormalKernelAbi, spec: &FormalScratchSpec) -> Option<SymProd> {
    let mut acc = SymProd::constant(1);
    for &f in &spec.size_factors {
        let part = canon_scratch_factor(abi, f)?;
        acc = acc.mul(&part)?;
    }
    Some(acc)
}

fn canon_scalar_rule(abi: &FormalKernelAbi, rule: ScalarParamRule) -> Option<SymProd> {
    match rule {
        ScalarParamRule::Fixed(v) => Some(SymProd::constant(u64::from(v))),
        ScalarParamRule::EqArgDim { arg, dim } => {
            canon_scratch_factor(abi, ScratchFactor::ArgDim { arg, dim })
        }
        ScalarParamRule::SubArgDim { arg, dim, sub } => {
            canon_scratch_factor(abi, ScratchFactor::SubArgDim { arg, dim, sub })
        }
        _ => None,
    }
}

fn is_submultiset(sub: &[SymAtom], sup: &[SymAtom]) -> bool {
    let mut j = 0usize;
    for a in sub {
        while j < sup.len() && sup[j] < *a {
            j += 1;
        }
        if j >= sup.len() || sup[j] != *a {
            return false;
        }
        j += 1;
    }
    true
}

/// Telescoping universal proof that `sum_i (reg_i * stride_i) + c_hi + off + bytes <= spec_size`
/// holds for ALL ABI-valid realizations simultaneously (`FormalScratchSpec::eval_bytes` rejects
/// any zero factor at launch, so every factor in `spec_size.atoms` is strictly positive `>= 1`).
fn verify_sym_scratch_bounds(
    spec_size: &SymProd,
    terms: &[SymTerm],
    c_hi: u128,
    off: u128,
    bytes: u128,
    exec_state: &AbsState,
) -> bool {
    let Some(tail) = c_hi.checked_add(off).and_then(|v| v.checked_add(bytes)) else {
        return false;
    };
    if terms.is_empty() {
        return tail <= u128::from(spec_size.scale);
    }
    let mut sorted = terms.to_vec();
    sorted.sort_by(|a, b| {
        a.stride
            .atoms
            .len()
            .cmp(&b.stride.atoms.len())
            .then_with(|| a.stride.scale.cmp(&b.stride.scale))
            .then_with(|| a.stride.atoms.cmp(&b.stride.atoms))
    });
    let term_bounds = |t: &SymTerm| -> Vec<SymBound> {
        let mut all = t.frozen_bounds.clone();
        if let Some(r) = t.reg {
            for b in &exec_state.sym_bounds[r as usize] {
                insert_sym_bound(&mut all, b.dim.clone(), b.slack);
            }
        }
        all
    };
    let term_hi = |t: &SymTerm| -> Option<u128> {
        let live = t.reg.and_then(|r| match exec_state.regs[r as usize] {
            AbsVal::Int { hi, .. } => Some(hi),
            _ => None,
        });
        match (t.frozen_hi, live) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    };
    let fits_step = |prod: &SymProd, next: Option<&SymTerm>| -> bool {
        match next {
            Some(nt) => prod.atoms == nt.stride.atoms && prod.scale <= nt.stride.scale,
            None => is_submultiset(&prod.atoms, &spec_size.atoms) && prod.scale <= spec_size.scale,
        }
    };
    let t0 = &sorted[0];
    if !t0.stride.atoms.is_empty() || t0.stride.scale == 0 {
        return false;
    }
    let e0 = u128::from(t0.stride.scale);
    let need_elems = tail.div_ceil(e0);
    let next0 = sorted.get(1);
    // Find a proven upper bound `reg_0 + need_elems <= dim_0` that telescopes into the next stride (or fits `spec_size`).
    let mut covered: Option<SymProd> = None;
    for b in term_bounds(t0) {
        if u128::from(b.slack) >= need_elems
            && let Some(prod) = b.dim.mul_const(t0.stride.scale)
            && fits_step(&prod, next0)
        {
            covered = Some(prod);
            break;
        }
    }
    if covered.is_none()
        && let Some(hi) = term_hi(t0)
        && let Some(lim) = hi.checked_add(need_elems).and_then(|v| v.checked_mul(e0))
        && lim <= u128::from(u64::MAX)
    {
        let prod = SymProd::constant(lim as u64);
        if fits_step(&prod, next0) {
            covered = Some(prod);
        }
    }
    if covered.is_none() {
        return false;
    }
    for (idx, tj) in sorted[1..].iter().enumerate() {
        let next = sorted.get(idx + 2);
        let mut next_cov: Option<SymProd> = None;
        for b in term_bounds(tj) {
            if b.slack >= 1
                && let Some(prod) = b.dim.mul(&tj.stride)
                && fits_step(&prod, next)
            {
                next_cov = Some(prod);
                break;
            }
        }
        if next_cov.is_none()
            && let Some(hi) = term_hi(tj)
            && let Some(lim) = hi.checked_add(1)
            && lim <= u128::from(u64::MAX)
            && let Some(prod) = tj.stride.mul_const(lim as u64)
            && fits_step(&prod, next)
        {
            next_cov = Some(prod);
        }
        if next_cov.is_none() {
            return false;
        }
    }
    true
}

/// Sound CFG interval + symbolic ABI-stride + alignment abstract interpreter proving bounds,
/// natural alignment, and writability for commuting reduction-only scratches (`red.global`) across
/// ALL clusters `0..grid`, ALL threads `0..block`, and (under `AffineScope::AbiWide`) ALL ABI-valid
/// shapes and unconstrained scalar parameters simultaneously (zero sampling; refuses any unprovable,
/// wrapping, misaligned, or out-of-bounds access).
pub(crate) fn verify_reduction_bounds_sound(
    program: &Program<'_>,
    launch: &Launch,
    scratches: &[ScratchTarget],
    scope: &AffineScope,
    abi: &FormalKernelAbi,
) -> Result<HashMap<usize, u32>, String> {
    if scratches.is_empty() || program.ops.is_empty() {
        return Ok(HashMap::new());
    }
    let target_map: HashMap<usize, ScratchTarget> = scratches.iter().map(|t| (t.buffer, *t)).collect();
    let scratch_set: HashSet<usize> = target_map.keys().copied().collect();
    let may_scratch = compute_may_point_to_scratch(program, launch, &scratch_set);

    let is_abi_wide = matches!(scope, AffineScope::AbiWide { .. });
    let (fixed_axes, max_grid, fixed_params): ([bool; 3], [u64; 3], Option<&[bool]>) = match scope {
        AffineScope::Concrete => (
            [true; 3],
            std::array::from_fn(|a| u64::from(launch.grid[a])),
            None,
        ),
        AffineScope::AbiWide { fixed_axes, max_counts, fixed_params } => (
            *fixed_axes,
            std::array::from_fn(|a| {
                let max_g = max_counts[a].saturating_mul(u64::from(launch.cluster[a]));
                max_g.max(u64::from(launch.grid[a]))
            }),
            Some(fixed_params.as_slice()),
        ),
    };

    let cluster_size = u64::from(launch.cluster[0]) * u64::from(launch.cluster[1]) * u64::from(launch.cluster[2]);
    let mut init = AbsState {
        regs: vec![AbsVal::Top; program.n_regs],
        origins: vec![RegOrigin::None; program.n_regs],
        preds: vec![PredInfo::default(); program.n_regs],
        sym_bounds: vec![Vec::new(); program.n_regs],
        lt_regs: vec![Vec::new(); program.n_regs],
        mod4: vec![None; program.n_regs],
        word_mod4: vec![None; program.n_regs],
    };
    let mut is_const_bits = vec![false; program.n_regs];
    let mut is_wide_reg = vec![false; program.n_regs];
    for &(reg, ref constant) in &program.constants {
        match constant {
            Constant::Bits(bits) => {
                is_const_bits[reg as usize] = true;
                if *bits > u64::from(u32::MAX) {
                    is_wide_reg[reg as usize] = true;
                }
                init.regs[reg as usize] = AbsVal::Int {
                    lo: u128::from(*bits),
                    hi: u128::from(*bits),
                    align: pow2_align(*bits),
                };
            }
            Constant::Symbol(name) => {
                init.regs[reg as usize] = if let Some(idx) = launch.params.iter().position(|(p, _)| p == name) {
                    AbsVal::Param(idx)
                } else if launch.shared_symbol.as_deref() == Some(name.as_str()) {
                    AbsVal::Int { lo: 0, hi: 0, align: 1 << 16 }
                } else {
                    AbsVal::Top
                };
            }
            Constant::Special(special) => match *special {
                SpecialReg::Ctaid(ax) => {
                    let a = ax.index();
                    let g = if fixed_axes[a] { u128::from(launch.grid[a]) } else { u128::from(max_grid[a]) };
                    init.regs[reg as usize] =
                        if g == 0 { AbsVal::Top } else { AbsVal::Int { lo: 0, hi: g - 1, align: 1 } };
                    if is_abi_wide
                        && let Some(dim) = match abi.grid_rules[a] {
                            GridDimRule::EqArgDim { arg, dim } => {
                                canon_scratch_factor(abi, ScratchFactor::ArgDim { arg, dim })
                            }
                            GridDimRule::EqRetDim { ret, dim } => {
                                canon_scratch_factor(abi, ScratchFactor::RetDim { ret, dim })
                            }
                            GridDimRule::CeilDivArgDim { arg, dim, div, mul } if div > 0 && mul > 0 => {
                                canon_scratch_factor(abi, ScratchFactor::CeilDivArgDim { arg, dim, div })
                                    .and_then(|p| p.mul_const(u64::from(mul)))
                            }
                            _ => None,
                        }
                    {
                        insert_sym_bound(&mut init.sym_bounds[reg as usize], dim, 1);
                    }
                }
                SpecialReg::Nctaid(ax) => {
                    let a = ax.index();
                    init.regs[reg as usize] = if fixed_axes[a] {
                        let g = u64::from(launch.grid[a]);
                        AbsVal::Int { lo: u128::from(g), hi: u128::from(g), align: pow2_align(g) }
                    } else {
                        AbsVal::Int {
                            lo: u128::from(launch.cluster[a].max(1)),
                            hi: u128::from(max_grid[a].max(1)),
                            align: 1,
                        }
                    };
                }
                SpecialReg::Tid(ax) => {
                    let b = u128::from(launch.block[ax.index()]);
                    init.regs[reg as usize] =
                        if b == 0 { AbsVal::Top } else { AbsVal::Int { lo: 0, hi: b - 1, align: 1 } };
                }
                SpecialReg::Ntid(ax) => {
                    let b = u64::from(launch.block[ax.index()]);
                    init.regs[reg as usize] =
                        AbsVal::Int { lo: u128::from(b), hi: u128::from(b), align: pow2_align(b) };
                }
                SpecialReg::LaneId => {
                    init.regs[reg as usize] = AbsVal::Int { lo: 0, hi: 31, align: 1 };
                }
                SpecialReg::ClusterCtaRank => {
                    init.regs[reg as usize] = if cluster_size == 0 {
                        AbsVal::Top
                    } else {
                        AbsVal::Int { lo: 0, hi: u128::from(cluster_size - 1), align: 1 }
                    };
                }
            },
        }
    }

    for op in &program.ops {
        match &op.inst {
            PtxInst::Load { ty, dst, .. } if ty.bytes() > 4 => {
                for &d in dst {
                    is_wide_reg[d as usize] = true;
                }
            }
            PtxInst::Scalar { op: sop, dst, .. } if sop.result_bits() > 32 => {
                is_wide_reg[*dst as usize] = true;
            }
            _ => {}
        }
    }

    let n_ops = program.ops.len();
    let mut is_block_head = vec![false; n_ops];
    if n_ops > 0 {
        is_block_head[0] = true;
    }
    for (pc, op) in program.ops.iter().enumerate() {
        match &op.inst {
            PtxInst::Bra { .. } => {
                if op.target < n_ops {
                    is_block_head[op.target] = true;
                }
                if pc + 1 < n_ops {
                    is_block_head[pc + 1] = true;
                }
            }
            PtxInst::Ret if pc + 1 < n_ops => {
                is_block_head[pc + 1] = true;
            }
            _ => {}
        }
    }

    let mut in_states: Vec<Option<AbsState>> = vec![None; n_ops];
    let mut backedge_visits: Vec<u8> = vec![0; n_ops];
    let mut work: std::collections::BinaryHeap<std::cmp::Reverse<usize>> =
        std::collections::BinaryHeap::new();
    let mut in_queue = vec![false; n_ops];
    if n_ops > 0 {
        in_states[0] = Some(init);
        work.push(std::cmp::Reverse(0usize));
        in_queue[0] = true;
    }

    let propagate = |from_pc: usize,
                     next_pc: usize,
                     next_state: AbsState,
                     in_states: &mut [Option<AbsState>],
                     backedge_visits: &mut [u8],
                     work: &mut std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
                     in_queue: &mut [bool]| {
        if next_pc >= n_ops {
            return;
        }
        match &in_states[next_pc] {
            None => {
                in_states[next_pc] = Some(next_state);
                if !in_queue[next_pc] {
                    in_queue[next_pc] = true;
                    work.push(std::cmp::Reverse(next_pc));
                }
            }
            Some(old) => {
                let joined = old.join(&next_state);
                if joined == *old {
                    return;
                }
                let is_backedge = from_pc >= next_pc;
                if is_backedge {
                    backedge_visits[next_pc] = backedge_visits[next_pc].saturating_add(1);
                }
                let updated = if is_backedge && backedge_visits[next_pc] >= 4 {
                    old.widen(&joined)
                } else {
                    joined
                };
                if updated != *old {
                    in_states[next_pc] = Some(updated);
                    if !in_queue[next_pc] {
                        in_queue[next_pc] = true;
                        work.push(std::cmp::Reverse(next_pc));
                    }
                }
            }
        }
    };

    let valid_divs: Vec<(u8, u8, u16)> = abi
        .arg_specs
        .iter()
        .flat_map(|spec| {
            (0..5u8).filter_map(|d| {
                if let Some(DimConstraint::DivArgDim { arg: a2, dim: d2, div }) =
                    effective_dim_rule(spec, d)
                    && div > 1
                    && let Ok(SymAtom::Dim(ca, cd)) = canon_arg_dim(abi, a2, d2)
                {
                    Some((ca, cd, div))
                } else {
                    None
                }
            })
        })
        .collect();
    let step_non_branch = |pc: usize, op: &Op, state: AbsState| -> Option<AbsState> {
        let apply_step = |s: &mut AbsState| match &op.inst {
            PtxInst::Scalar { op: sop, dst, .. } => s.eval_scalar(
                pc as u32,
                *sop,
                *dst,
                &op.srcs,
                &is_const_bits,
                &is_wide_reg,
                &valid_divs,
            ),
            PtxInst::Load { space: Space::Param, ty, dst, addr } => {
                let base_val = s.regs[reg_of(&addr.base) as usize].clone();
                let mut loaded = vec![AbsVal::Top; dst.len()];
                if let AbsVal::Param(idx) = base_val {
                    match launch.params.get(idx).map(|(_, v)| v) {
                        Some(ParamValue::Buffer { buffer, offset })
                            if dst.len() == 1 && addr.offset == 0 && ty.bytes() == 8 =>
                        {
                            loaded[0] = AbsVal::Ptr {
                                buf: *buffer,
                                lo: u128::from(*offset),
                                hi: u128::from(*offset),
                                align: pow2_align(*offset),
                                linear: None,
                                sym: Some((
                                    Vec::new(),
                                    u128::from(*offset),
                                    u128::from(*offset),
                                )),
                            };
                        }
                        Some(ParamValue::Word(w)) => {
                            let is_fixed = fixed_params
                                .is_none_or(|fp| fp.get(idx).copied().unwrap_or(false));
                            for (elem, slot) in loaded.iter_mut().enumerate() {
                                *slot = if is_fixed {
                                    super::extract_param_elem(*w, *ty, addr.offset, elem)
                                        .map_or(AbsVal::Top, |val| AbsVal::Int {
                                            lo: u128::from(val),
                                            hi: u128::from(val),
                                            align: pow2_align(val),
                                        })
                                } else if let Some(rule) = abi.scalar_rules.get(idx).copied()
                                    && let Some(sp) = canon_scalar_rule(abi, rule)
                                {
                                    if sp.atoms.is_empty() {
                                        super::extract_param_elem(
                                            sp.scale,
                                            *ty,
                                            addr.offset,
                                            elem,
                                        )
                                        .map_or(AbsVal::Top, |val| AbsVal::Int {
                                            lo: u128::from(val),
                                            hi: u128::from(val),
                                            align: pow2_align(val),
                                        })
                                    } else {
                                        let role_bytes = match abi.param_roles.get(idx).copied() {
                                            Some(FormalParamRole::ScalarU32 | FormalParamRole::ScalarF32) => {
                                                Some(4u32)
                                            }
                                            Some(FormalParamRole::ScalarU64 | FormalParamRole::ScalarF64) => {
                                                Some(8u32)
                                            }
                                            _ => None,
                                        };
                                        // Retain symbolic ABI extent only for a single
                                        // offset-0 load wide enough for the parameter role.
                                        if dst.len() == 1
                                            && addr.offset == 0
                                            && role_bytes.is_some_and(|rb| ty.bytes() >= rb)
                                            && ty.bytes() <= 8
                                        {
                                            AbsVal::Sym(sp, role_bytes == Some(4))
                                        } else {
                                            super::extract_param_elem(
                                                u64::MAX,
                                                *ty,
                                                addr.offset,
                                                elem,
                                            )
                                            .map_or(AbsVal::Top, |max_v| AbsVal::Int {
                                                lo: 0,
                                                hi: u128::from(max_v),
                                                align: 1,
                                            })
                                        }
                                    }
                                } else {
                                    // Unconstrained `ScalarParamRule::Any` (or dynamic
                                    // scalar not tied to a scratch dimension): must stay
                                    // Top so arbitrary values like k==17 are explored.
                                    AbsVal::Top
                                };
                            }
                        }
                        _ => {}
                    }
                }
                for &d in &op.defs {
                    s.invalidate(d);
                    s.regs[d as usize] = AbsVal::Top;
                }
                for (&d, val) in dst.iter().zip(loaded) {
                    s.regs[d as usize] = val;
                }
            }
            _ => {
                for &d in &op.defs {
                    s.invalidate(d);
                    s.regs[d as usize] = AbsVal::Top;
                }
            }
        };

        match &op.guard {
            None => {
                let mut s = state;
                apply_step(&mut s);
                Some(s)
            }
            Some(g) => {
                let taken = state.refine(g.pred, !g.negated).map(|mut s| {
                    apply_step(&mut s);
                    s
                });
                let skip = state.refine(g.pred, g.negated);
                match (taken, skip) {
                    (Some(a), Some(b)) => Some(a.join(&b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            }
        }
    };

    while let Some(std::cmp::Reverse(block_start)) = work.pop() {
        in_queue[block_start] = false;
        let mut state = in_states[block_start].clone().unwrap();
        let mut pc = block_start;
        while pc < n_ops {
            if pc > block_start && is_block_head[pc] {
                propagate(pc - 1, pc, state, &mut in_states, &mut backedge_visits, &mut work, &mut in_queue);
                break;
            }
            let op = &program.ops[pc];
            match &op.inst {
                PtxInst::Ret => {
                    if let Some(g) = &op.guard
                        && let Some(fall) = state.refine(g.pred, g.negated)
                    {
                        propagate(pc, pc + 1, fall, &mut in_states, &mut backedge_visits, &mut work, &mut in_queue);
                    }
                    break;
                }
                PtxInst::Bra { .. } => {
                    match &op.guard {
                        None => {
                            propagate(pc, op.target, state, &mut in_states, &mut backedge_visits, &mut work, &mut in_queue);
                        }
                        Some(g) => {
                            if let Some(taken) = state.refine(g.pred, !g.negated) {
                                propagate(pc, op.target, taken, &mut in_states, &mut backedge_visits, &mut work, &mut in_queue);
                            }
                            if let Some(fall) = state.refine(g.pred, g.negated) {
                                propagate(pc, pc + 1, fall, &mut in_states, &mut backedge_visits, &mut work, &mut in_queue);
                            }
                        }
                    }
                    break;
                }
                _ => match step_non_branch(pc, op, state) {
                    Some(ns) => {
                        state = ns;
                        pc += 1;
                    }
                    None => break,
                },
            }
        }
    }

    let mut max_aligns: HashMap<usize, u32> = HashMap::new();
    for block_start in 0..n_ops {
        if !is_block_head[block_start] {
            continue;
        }
        let Some(mut state) = in_states[block_start].clone() else {
            continue;
        };
        let mut pc = block_start;
        while pc < n_ops {
            if pc > block_start && is_block_head[pc] {
                break;
            }
            let op = &program.ops[pc];
            if let Some(base) = inst_global_base(&op.inst)
                && may_scratch[base as usize]
            {
                let exec_state = match &op.guard {
                    None => Some(state.clone()),
                    Some(g) => state.refine(g.pred, !g.negated),
                };
                if let Some(exec_state) = exec_state {
                    let (addr, bytes, is_write) = match &op.inst {
                        PtxInst::RedGlobal { op: red_op, addr, src } => {
                            (addr, red_op.bytes() * src.len() as u32, true)
                        }
                        PtxInst::Load { space: Space::Global, ty, dst, addr } => {
                            (addr, ty.bytes() * dst.len() as u32, false)
                        }
                        _ => {
                            return Err(format!(
                                "non-commuting scratch access at `{}` in commuting scratch audit",
                                program.text(pc)
                            ));
                        }
                    };
                    let Some((buf, lo, hi, align)) = exec_state.effective_ptr(base) else {
                        return Err(format!(
                            "unproven commuting scratch address at `{}` across grid {:?}",
                            program.text(pc),
                            launch.grid
                        ));
                    };
                    let Some(&target) = target_map.get(&buf) else {
                        return Err(format!(
                            "commuting scratch access at `{}` targets non-scratch buffer {buf}",
                            program.text(pc)
                        ));
                    };
                    let buffer = &launch.buffers[buf];
                    if is_write && !buffer.writable {
                        return Err(format!(
                            "reduction at `{}` writes read-only scratch buffer {buf}",
                            program.text(pc)
                        ));
                    }
                    if addr.offset < 0 {
                        return Err(format!(
                            "reduction at `{}` uses negative offset {}",
                            program.text(pc),
                            addr.offset
                        ));
                    }
                    let off = addr.offset as u128;
                    if is_abi_wide {
                        let Some(spec_size) = abi
                            .scratch_specs
                            .get(target.scratch)
                            .and_then(|spec| canon_scratch_spec_size(abi, spec))
                        else {
                            return Err(format!(
                                "reduction at `{}` targets scratch {} without canonical ABI size factors",
                                program.text(pc),
                                target.scratch
                            ));
                        };
                        let sym_ok = match &exec_state.regs[base as usize] {
                            AbsVal::Ptr { sym: Some((terms, _, c_hi)), .. } => {
                                verify_sym_scratch_bounds(
                                    &spec_size,
                                    terms,
                                    *c_hi,
                                    off,
                                    u128::from(bytes),
                                    &exec_state,
                                )
                            }
                            _ => false,
                        };
                        if !sym_ok {
                            return Err(format!(
                                "reduction at `{}` is not provably within ABI-wide scratch {} bounds",
                                program.text(pc),
                                target.scratch,
                            ));
                        }
                    } else {
                        let Some(end) =
                            hi.checked_add(off).and_then(|v| v.checked_add(u128::from(bytes)))
                        else {
                            return Err(format!(
                                "reduction at `{}` overflows address range",
                                program.text(pc)
                            ));
                        };
                        if lo.checked_add(off).is_none() || end > u128::from(buffer.bytes) {
                            return Err(format!(
                                "reduction at `{}` may exceed scratch buffer {buf} ({} B, max end {end} B)",
                                program.text(pc),
                                buffer.bytes
                            ));
                        }
                    }
                    let need_align = u64::from(bytes);
                    if align < need_align || !(addr.offset as u64).is_multiple_of(need_align) {
                        return Err(format!(
                            "reduction at `{}` is not {bytes}-byte aligned (proven align {align})",
                            program.text(pc)
                        ));
                    }
                    let entry = max_aligns.entry(buf).or_insert(1);
                    *entry = (*entry).max(bytes);
                }
            }
            if matches!(&op.inst, PtxInst::Bra { .. } | PtxInst::Ret) {
                break;
            }
            match step_non_branch(pc, op, state) {
                Some(ns) => {
                    state = ns;
                    pc += 1;
                }
                None => break,
            }
        }
    }

    Ok(max_aligns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::inst::PtxBody;
    use crate::codegen::machine::Buffer;

    fn run_affine(
        lines: &[&str],
        grid: [u32; 3],
        block: u32,
        scratch_bytes: u64,
        initialized: bool,
        must_cover: bool,
    ) -> Result<HashMap<usize, u32>, String> {
        let body = PtxBody::from(lines.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
        let stmts = body.stmts()?;
        let program = Program::lower(stmts)?;
        let launch = Launch {
            grid,
            block: [block, 1, 1],
            cluster: [1, 1, 1],
            smem_bytes: 0,
            params: vec![
                ("p_in".into(), ParamValue::Buffer { buffer: 0, offset: 0 }),
                ("p_scratch".into(), ParamValue::Buffer { buffer: 1, offset: 0 }),
            ],
            shared_symbol: None,
            buffers: vec![
                Buffer {
                    bytes: 65536,
                    first: 0,
                    words: None,
                    word_bytes: 4,
                    writable: false,
                    initialized: true,
                    is_scratch: false,
                    unique_writes: false,
                    async_rows: true,
                },
                Buffer {
                    bytes: scratch_bytes,
                    first: 0,
                    words: None,
                    word_bytes: 4,
                    writable: true,
                    initialized,
                    is_scratch: true,
                    unique_writes: false,
                    async_rows: true,
                },
            ],
            vector_reductions: false,
            in_bounds: true,
            track_scratch_races: false,
            pending_tiles: Vec::new(),
            turns: 0,
        };
        let target = ScratchTarget {
            scratch: 0,
            buffer: 1,
            must_cover,
            commuting_reductions: false,
            abi_size_bound: None,
        };
        verify_affine_scratch_coverage(&program, &launch, &[target], &AffineScope::Concrete)
    }

    #[test]
    fn fixed_trip_thread_strided_do_while_and_while_loops_summarize_beyond_step_budget() {
        // 128 threads × 16B = 2048B per iteration × 6000 iterations = 12,288,000B per CTA;
        // 4×2 = 8 CTAs => 98,304,000B total. Simulating 6000 iterations step-by-step per thread
        // would blow past MAX_STEPS; inductive summarization proves it in O(body).
        let trip: u64 = 6000;
        let cta_bytes: u64 = 128 * 16 * trip;
        let total_bytes: u64 = 8 * cta_bytes;

        // Form B (bottom-tested do-while) with a data-dependent inner reconverging diamond.
        let do_while = [
            "ld.param.u64 %rd_in, [p_in];",
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_by, %ctaid.y;",
            "mov.u32 %r_tid, %tid.x;",
            "mul.lo.u32 %r_cta, %r_by, 4;",
            "add.u32 %r_cta, %r_cta, %r_bx;",
            "cvt.u64.u32 %rd_cta, %r_cta;",
            "mul.lo.u64 %rd_cta, %rd_cta, 12288000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_ptr, %rd_s, %rd_cta;",
            "add.u64 %rd_ptr, %rd_ptr, %rd_t;",
            "ld.global.f32 %f0, [%rd_in];",
            "setp.gt.f32 %p_dyn, %f0, 0f00000000;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "mov.f32 %f1, 0f00000000;",
            "@%p_dyn bra L_SKIP;",
            "mov.f32 %f1, 0f3F800000;",
            "L_SKIP:",
            "st.global.v4.f32 [%rd_ptr], {%f1, %f1, %f1, %f1};",
            "add.u64 %rd_ptr, %rd_ptr, 2048;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_cont, %r_i, 6000;",
            "@%p_cont bra L_LOOP;",
            "ret;",
        ];
        let aligns = run_affine(&do_while, [4, 2, 1], 128, total_bytes, false, true)
            .expect("do-while 6000-trip loop must certify");
        assert_eq!(aligns.get(&1), Some(&16));

        // Form A (top-tested while) with 6000 iterations.
        let while_loop = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_by, %ctaid.y;",
            "mov.u32 %r_tid, %tid.x;",
            "mul.lo.u32 %r_cta, %r_by, 4;",
            "add.u32 %r_cta, %r_cta, %r_bx;",
            "cvt.u64.u32 %rd_cta, %r_cta;",
            "mul.lo.u64 %rd_cta, %rd_cta, 12288000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_ptr, %rd_s, %rd_cta;",
            "add.u64 %rd_ptr, %rd_ptr, %rd_t;",
            "mov.f32 %f1, 0f3F800000;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "setp.ge.u32 %p_done, %r_i, 6000;",
            "@%p_done bra L_DONE;",
            "st.global.v4.f32 [%rd_ptr], {%f1, %f1, %f1, %f1};",
            "add.u64 %rd_ptr, %rd_ptr, 2048;",
            "add.u32 %r_i, %r_i, 1;",
            "bra L_LOOP;",
            "L_DONE:",
            "ret;",
        ];
        let aligns_w = run_affine(&while_loop, [4, 2, 1], 128, total_bytes, false, true)
            .expect("while 6000-trip loop must certify");
        assert_eq!(aligns_w.get(&1), Some(&16));
    }

    /// A forward walk's checkpoints, a thread's 4 bytes of every 8 a turn (no turn's writes contiguous with the
    /// next's), read back by a reverse walk down to the first turn: `first` the forward walk's first turn,
    /// `trip` its last plus one.
    fn checkpoints_read_back(first: u32, trip: u32) -> Vec<String> {
        let program = format!(
            "ld.param.u64 %rd_s, [p_scratch];
             mov.u32 %r_tid, %tid.x;
             cvt.u64.u32 %rd_t, %r_tid;
             shl.b64 %rd_t, %rd_t, 3;
             add.u64 %rd_base, %rd_s, %rd_t;
             mov.f32 %f0, 0f3F800000;
             mov.u32 %r_k, {first};
             L_F:
             mul.wide.u32 %rd_k, %r_k, 256;
             add.u64 %rd_ptr, %rd_base, %rd_k;
             st.global.f32 [%rd_ptr], %f0;
             add.u32 %r_k, %r_k, 1;
             setp.lt.u32 %p_more, %r_k, {trip};
             @%p_more bra L_F;
             mov.u32 %r_k, {last};
             L_B:
             mul.wide.u32 %rd_k, %r_k, 256;
             add.u64 %rd_ptr, %rd_base, %rd_k;
             ld.global.f32 %f1, [%rd_ptr];
             setp.eq.u32 %p_done, %r_k, 0;
             @%p_done bra L_BE;
             sub.u32 %r_k, %r_k, 1;
             bra L_B;
             L_BE:
             ret;",
            last = trip - 1
        );
        program.lines().map(|line| line.trim().to_string()).collect()
    }

    #[test]
    fn a_reverse_walk_over_a_forward_walks_checkpoints_summarizes_to_the_first_turn() {
        // 50,000 turns a walk, 32 threads: stepped turn by turn the reverse walk alone runs 350,000 steps a
        // thread, past MAX_STEPS. Its reads reach the forward walk's first turn, which the top level ran before
        // summarizing the rest: the forward walk's lattice joined by that turn's write proves them whole.
        let trip = 50_000;
        let lines = checkpoints_read_back(0, trip);
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        run_affine(&lines, [1, 1, 1], 32, u64::from(trip) * 256, false, false)
            .expect("a reverse walk over every checkpoint the forward walk wrote must certify");

        // The forward walk from its second turn writes no first checkpoint: the reverse walk's last read is of
        // bytes nothing wrote, and the joined lattice holds none of them.
        let lines = checkpoints_read_back(1, 100);
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        assert!(run_affine(&lines, [1, 1, 1], 32, 100 * 256, false, false).is_err());
    }

    #[test]
    fn fixed_trip_loop_summary_rejects_late_oob_mutation_skip_misalign_and_uninit_read() {
        let total_bytes: u64 = 4 * 32 * 16 * 1000;

        // 1. OOB store triggered only on iteration i == 3.
        let oob_at_3 = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_tid, %tid.x;",
            "cvt.u64.u32 %rd_cta, %r_bx;",
            "mul.lo.u64 %rd_cta, %rd_cta, 512000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_ptr, %rd_s, %rd_cta;",
            "add.u64 %rd_ptr, %rd_ptr, %rd_t;",
            "mov.f32 %f0, 0f00000000;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "st.global.v4.f32 [%rd_ptr], {%f0, %f0, %f0, %f0};",
            "setp.eq.u32 %p_bad, %r_i, 3;",
            "@%p_bad st.global.v4.f32 [%rd_s + 2048000], {%f0, %f0, %f0, %f0};",
            "add.u64 %rd_ptr, %rd_ptr, 512;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 1000;",
            "@%p_c bra L_LOOP;",
            "ret;",
        ];
        assert!(run_affine(&oob_at_3, [4, 1, 1], 32, total_bytes, false, true).is_err());

        // 2. Conditional mutation of loop-invariant offset at i == 3 caught by widening fixpoint.
        let mutate_at_3 = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_tid, %tid.x;",
            "cvt.u64.u32 %rd_cta, %r_bx;",
            "mul.lo.u64 %rd_cta, %rd_cta, 512000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_ptr, %rd_s, %rd_cta;",
            "add.u64 %rd_ptr, %rd_ptr, %rd_t;",
            "mov.u64 %rd_extra, 0;",
            "mov.f32 %f0, 0f00000000;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "setp.eq.u32 %p_bad, %r_i, 3;",
            "@%p_bad mov.u64 %rd_extra, 2048000;",
            "add.u64 %rd_dst, %rd_ptr, %rd_extra;",
            "st.global.v4.f32 [%rd_dst], {%f0, %f0, %f0, %f0};",
            "add.u64 %rd_ptr, %rd_ptr, 512;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 1000;",
            "@%p_c bra L_LOOP;",
            "ret;",
        ];
        assert!(run_affine(&mutate_at_3, [4, 1, 1], 32, total_bytes, false, true).is_err());

        // 3. Skipping coverage store at i == 3 must fail must_cover.
        let skip_at_3 = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_tid, %tid.x;",
            "cvt.u64.u32 %rd_cta, %r_bx;",
            "mul.lo.u64 %rd_cta, %rd_cta, 512000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_ptr, %rd_s, %rd_cta;",
            "add.u64 %rd_ptr, %rd_ptr, %rd_t;",
            "mov.f32 %f0, 0f00000000;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "setp.eq.u32 %p_skip, %r_i, 3;",
            "@%p_skip bra L_SKIP;",
            "st.global.v4.f32 [%rd_ptr], {%f0, %f0, %f0, %f0};",
            "L_SKIP:",
            "add.u64 %rd_ptr, %rd_ptr, 512;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 1000;",
            "@%p_c bra L_LOOP;",
            "ret;",
        ];
        assert!(run_affine(&skip_at_3, [4, 1, 1], 32, total_bytes, false, true).is_err());

        // 4. Misaligned loop stride (+4 bytes on 16-byte v4.f32 store, aligned at k=0, misaligned at k=1).
        let misalign = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.f32 %f0, 0f00000000;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "st.global.v4.f32 [%rd_s], {%f0, %f0, %f0, %f0};",
            "add.u64 %rd_s, %rd_s, 4;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 100;",
            "@%p_c bra L_LOOP;",
            "ret;",
        ];
        assert!(run_affine(&misalign, [1, 1, 1], 1, 4096, true, false).is_err());

        // 5. Read-before-write inside loop on uninitialized scratch must fail.
        let uninit_read = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_tid, %tid.x;",
            "cvt.u64.u32 %rd_cta, %r_bx;",
            "mul.lo.u64 %rd_cta, %rd_cta, 512000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_ptr, %rd_s, %rd_cta;",
            "add.u64 %rd_ptr, %rd_ptr, %rd_t;",
            "mov.u32 %r_i, 0;",
            "L_LOOP:",
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_ptr];",
            "st.global.v4.f32 [%rd_ptr], {%f0, %f1, %f2, %f3};",
            "add.u64 %rd_ptr, %rd_ptr, 512;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 1000;",
            "@%p_c bra L_LOOP;",
            "ret;",
        ];
        assert!(run_affine(&uninit_read, [4, 1, 1], 32, total_bytes, false, true).is_err());

        // 6. Valid non-inductive periodic offset (`(i & 1) * 16`) must fall back cleanly without false OOB.
        let valid_periodic = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.f32 %f0, 0f00000000;",
            "mov.u32 %r_i, 0;",
            "mov.u32 %r_slot, 0;",
            "L_LOOP:",
            "cvt.u64.u32 %rd_off, %r_slot;",
            "add.u64 %rd_ptr, %rd_s, %rd_off;",
            "st.global.v4.f32 [%rd_ptr], {%f0, %f0, %f0, %f0};",
            "add.u32 %r_i, %r_i, 1;",
            "and.b32 %r_slot, %r_i, 1;",
            "shl.b32 %r_slot, %r_slot, 4;",
            "setp.lt.u32 %p_c, %r_i, 16;",
            "@%p_c bra L_LOOP;",
            "ret;",
        ];
        assert!(run_affine(&valid_periodic, [1, 1, 1], 1, 32, false, true).is_ok());

        // 7. Forward summarized write loop followed by reverse summarized read loop on uninitialized
        // scratch (the streamed conv1d backward pattern) must certify, while reading past the
        // written slab must still fail.
        let fwd_write_rev_read = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_tid, %tid.x;",
            "cvt.u64.u32 %rd_cta, %r_bx;",
            "mul.lo.u64 %rd_cta, %rd_cta, 102400;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_base, %rd_s, %rd_cta;",
            "add.u64 %rd_base, %rd_base, %rd_t;",
            "mov.f32 %f0, 0f00000000;",
            "mov.u64 %rd_p, %rd_base;",
            "mov.u32 %r_i, 0;",
            "L_WR:",
            "st.global.v4.f32 [%rd_p], {%f0, %f0, %f0, %f0};",
            "add.u64 %rd_p, %rd_p, 512;",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_w, %r_i, 200;",
            "@%p_w bra L_WR;",
            "add.u64 %rd_q, %rd_base, 101888;",
            "mov.u32 %r_j, 0;",
            "L_RD:",
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_q];",
            "sub.u64 %rd_q, %rd_q, 512;",
            "add.u32 %r_j, %r_j, 1;",
            "setp.lt.u32 %p_r, %r_j, 200;",
            "@%p_r bra L_RD;",
            "ret;",
        ];
        assert!(run_affine(&fwd_write_rev_read, [4, 1, 1], 32, 4 * 102400, false, true).is_ok());

        // 8. Mid-tested outer loop (50,000 iters, impossible to unroll under MAX_STEPS) containing
        // a scratch-free fixed-trip 48-tap inner loop writes the slab, then a mid-tested 50,000-iter
        // read loop reads it back in reverse (proving outer+nested summarization actually fired).
        let mid_tested_nested = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_bx, %ctaid.x;",
            "mov.u32 %r_tid, %tid.x;",
            "cvt.u64.u32 %rd_cta, %r_bx;",
            "mul.lo.u64 %rd_cta, %rd_cta, 25600000;",
            "cvt.u64.u32 %rd_t, %r_tid;",
            "shl.b64 %rd_t, %rd_t, 4;",
            "add.u64 %rd_base, %rd_s, %rd_cta;",
            "add.u64 %rd_base, %rd_base, %rd_t;",
            "mov.f32 %f0, 0f00000000;",
            "mov.u32 %r_r, 49999;",
            "L_A:",
            "mov.u32 %r_j, 0;",
            "L_AJ:",
            "add.f32 %f0, %f0, %f0;",
            "add.u32 %r_j, %r_j, 1;",
            "setp.lt.u32 %p_j, %r_j, 48;",
            "@%p_j bra L_AJ;",
            "mul.wide.u32 %rd_off, %r_r, 512;",
            "add.u64 %rd_sl, %rd_base, %rd_off;",
            "st.global.v4.f32 [%rd_sl], {%f0, %f0, %f0, %f0};",
            "setp.eq.u32 %p_done, %r_r, 0;",
            "@%p_done bra L_AE;",
            "sub.u32 %r_r, %r_r, 1;",
            "bra L_A;",
            "L_AE:",
            "mov.u32 %r_r, 49999;",
            "L_WT:",
            "mul.wide.u32 %rd_off, %r_r, 512;",
            "add.u64 %rd_sl, %rd_base, %rd_off;",
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_sl];",
            "setp.eq.u32 %p_done, %r_r, 0;",
            "@%p_done bra L_WTE;",
            "sub.u32 %r_r, %r_r, 1;",
            "bra L_WT;",
            "L_WTE:",
            "ret;",
        ];
        assert!(run_affine(&mid_tested_nested, [2, 1, 1], 32, 2 * 25_600_000, false, true).is_ok());
    }

    #[test]
    fn fixed_trip_loop_summary_enforces_same_loop_write_causality() {
        // 1. Exact counterexample: initialize scratch[4] only; loop i=0..3 writes scratch[i] and
        // reads scratch[4-i]. Iteration 0 passes (reads scratch[4]), but i=1 reads uninitialized
        // scratch[3] before i=3 writes it. Same-loop lattice must require q(k) <= k.
        let reverse_future_read = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_z, 0;",
            "st.global.u32 [%rd_s + 16], %r_z;",
            "mov.u32 %r_i, 0;",
            "L_REV:",
            "mul.wide.u32 %rd_w, %r_i, 4;",
            "add.u64 %rd_pw, %rd_s, %rd_w;",
            "st.global.u32 [%rd_pw], %r_z;",
            "sub.u32 %r_ri, 4, %r_i;",
            "mul.wide.u32 %rd_r, %r_ri, 4;",
            "add.u64 %rd_pr, %rd_s, %rd_r;",
            "ld.global.u32 %r_v, [%rd_pr];",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 4;",
            "@%p_c bra L_REV;",
            "ret;",
        ];
        let err = run_affine(&reverse_future_read, [1, 1, 1], 1, 20, false, true).unwrap_err();
        assert!(err.contains("uninitialized"), "expected uninitialized read error, got: {err}");

        // 2. Multi-store future-hull counterexample: two adjacent stores in the same pass whose
        // union across all iterations covers [4..20), read in reverse. Must not coalesce future
        // pass iterations into a hull.
        let hull_future_read = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_z, 0;",
            "st.global.u32 [%rd_s + 20], %r_z;",
            "mov.u32 %r_i, 0;",
            "L_HULL:",
            "mul.wide.u32 %rd_w, %r_i, 4;",
            "add.u64 %rd_pw, %rd_s, %rd_w;",
            "st.global.u32 [%rd_pw], %r_z;",
            "st.global.u32 [%rd_pw + 4], %r_z;",
            "sub.u32 %r_ri, 5, %r_i;",
            "mul.wide.u32 %rd_r, %r_ri, 4;",
            "add.u64 %rd_pr, %rd_s, %rd_r;",
            "ld.global.u32 %r_v, [%rd_pr];",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 4;",
            "@%p_c bra L_HULL;",
            "ret;",
        ];
        let err = run_affine(&hull_future_read, [1, 1, 1], 1, 24, false, true).unwrap_err();
        assert!(err.contains("uninitialized"), "expected uninitialized read error, got: {err}");

        // 3. Valid causal same-loop read (q(k) == k) and same-iteration split stores + wide load.
        let causal_same_iter = [
            "ld.param.u64 %rd_s, [p_scratch];",
            "mov.u32 %r_z, 0;",
            "mov.u32 %r_i, 0;",
            "L_OK:",
            "mul.wide.u32 %rd_w, %r_i, 8;",
            "add.u64 %rd_pw, %rd_s, %rd_w;",
            "st.global.u32 [%rd_pw], %r_z;",
            "st.global.u32 [%rd_pw + 4], %r_z;",
            "ld.global.v2.u32 {%r_a, %r_b}, [%rd_pw];",
            "add.u32 %r_i, %r_i, 1;",
            "setp.lt.u32 %p_c, %r_i, 1000;",
            "@%p_c bra L_OK;",
            "ret;",
        ];
        assert!(run_affine(&causal_same_iter, [1, 1, 1], 1, 8000, false, true).is_ok());
    }
}
