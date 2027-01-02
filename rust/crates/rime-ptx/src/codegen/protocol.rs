//! Audits a kernel's synchronization by running it on launches its own ABI allows
//! (`#![forbid(unsafe_code)]`).
//!
//! The only inputs are the kernel, its [`FormalKernelAbi`] and the facts of its device, so every emitter gets
//! the same audit and none has to describe its own protocol. Launches are derived from the ABI's
//! dimension rules: extents below, at and past one tile, and along each looped dimension enough
//! tiles for every barrier parity to repeat. [`FormalKernelAbi::eval_launch`] accepts or rejects
//! each candidate, so nothing outside the ABI is ever run. Integer operands steer a kernel (group
//! offsets, document ids, routes), so they are swept over ordinary and hostile contents.
//!
//! A kernel that moves several elements at once needs buffers that start at a multiple of so many bytes, unless it looks
//! at their addresses first. Where it does, the audit finds out by running it again with buffers that start elsewhere.
//!
//! The audit passes only if every synchronizing instruction ran in some launch, and every launch
//! with ordinary operands wrote each byte of its results. What it does not show: that the results
//! are right (the families' execution tests do that), or anything about extents whose control flow
//! no audited launch reaches. Nor does it try every start with every launch: it moves the buffers whose addresses the
//! kernel looks at, each alone and then all together, in the first and the last launch where a statement moves several
//! elements.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::num::NonZero;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Scope};

use rime_facts::TargetSm;

use crate::codegen::audit_dump;
use crate::codegen::abi::{
    BufferStarts, CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z, CertifiedLaunch,
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
    GridDimRule, ScalarParamRule, ScratchFactor, logical_pack_factor,
};
use crate::codegen::ir::PtxKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::machine::{
    AffineError, AffineScope, AxisSizeBound, BoxShape, Buffer, Coverage, Launch, Machine, MapGeometry, ParamValue,
    Pattern, Program, Rounds, Run, ScratchRace, ScratchSizeBound, ScratchTarget, Tally, TensorMapTarget, Watch, Words,
    effective_dim_rule, only_reads_from, only_reduces_into, verify_affine_scratch_coverage,
    verify_affine_scratch_coverage_classified, verify_reduction_bounds_sound,
};
pub use crate::codegen::machine::EmittedWork;
use crate::codegen::semantics::Swizzle;
use crate::codegen::pipeline::Defect;
use crate::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, TmaSwizzle, target_reduces_vectors,
};

/// Tiles assumed along a looped dimension whose tile the ABI does not state.
const UNKNOWN_TILE: u64 = 4;
/// A parity bit repeats after 2 phases, so the third phase starts the second lap.
const REPEATED_PHASES: u32 = 3;
/// Tiles along one looped dimension in every audit: a few, and more than most rings have stages.
const SHORT_RUNS: [u64; 2] = [4, 16];
/// Tiles one CTA takes in turn, so that a buffer kept for the next tile is used twice.
const TILES_PER_CTA: u64 = 3;
/// Longer runs, until the phases above are reached and every synchronizing loop repeats.
const LONG_RUNS: [u64; 3] = [64, 256, 1024];
/// Clusters run along one grid axis: the first few, whose neighbours differ, and the last, whose tile
/// is partial. The ones between repeat them.
const CLUSTERS_PER_AXIS: u32 = 4;
/// The same while sweeping the contents of integer operands: the first cluster and the last.
const SWEPT_CLUSTERS_PER_AXIS: u32 = 2;
/// Maximum total clusters run exhaustively in one lockstep pass for uninitialized producer scratch.
/// Larger grids must pass the sound CTA-affine per-cluster tiling proof.
const FULL_SCRATCH_CLUSTERS: u32 = 64;

/// A launch the audit tried: its buffers' extents, its integer contents, its scalar's bits and the axis whose every
/// cluster it ran.
type Tried = (Vec<[u64; 5]>, Integers, u32, Option<usize>);

/// The clusters of a launch the audit runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Clusters {
    /// Along each axis its first `.0 - 1` and its last (all of them where a grid with scratch is small).
    Sampled(u32),
    /// Every cluster along axis `.0`, the other axes' first.
    Along(usize),
}

/// What an audit finds in a kernel it accepts.
#[derive(Debug, Clone)]
pub struct Audited {
    /// The overlap rules it breaks.
    pub defects: Vec<Defect>,
    /// Where its buffers have to start.
    pub starts: BufferStarts,
    /// The clusters it ran, what its time goes by: none where an earlier audit of the same kernel stands for it.
    pub clusters: usize,
    /// The turns of loops its warps took at once, which it ran no statement of (`machine::alike`).
    pub alike_turns: u64,
}

/// Runs `kernel` on launches of `abi`. The error is the first undefined or unsynchronized step.
/// The audit of `kernel` under `abi` on `facts`, whose threads take at most `turns` turns around loops that walk none of
/// its launches' memory (`GeneratedKernel::turns`).
pub fn audit_protocol(
    kernel: &PtxKernel,
    abi: &FormalKernelAbi,
    facts: NvidiaTargetFacts,
    turns: u64,
) -> Result<Audited, String> {
    let program = Program::lower(kernel.body.stmts()?)?;
    audit_program(kernel, abi, facts, turns, &program)
}

fn audit_program(
    kernel: &PtxKernel,
    abi: &FormalKernelAbi,
    facts: NvidiaTargetFacts,
    turns: u64,
    program: &Program<'_>,
) -> Result<Audited, String> {
    let mut audit = Audit {
        kernel,
        abi,
        facts,
        turns,
        free: free_dims(abi),
        coverage: Coverage::new(program, abi.smem_bytes),
        launches: 0,
        clusters: 0,
        moved_clusters: Cell::new(0),
        seen: HashSet::new(),
        looks: Vec::new(),
        audited: Vec::new(),
        checked_scratches: vec![false; abi.scratch_specs.len()],
        program,
    };
    audit.looks = audit.looked_at();
    let audited = audit.sweep().and_then(|defects| {
        let starts = audit.starts()?;
        let (clusters, alike_turns) = (audit.clusters + audit.moved_clusters.get(), audit.coverage.alike_turns);
        Ok(Audited { defects, starts, clusters, alike_turns })
    });
    audited.map_err(|why| format!("kernel {}: {why}", kernel.name))
}

// ------------------------------------------------------------------------------------------------
// Extents
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Arg,
    Ret,
}

/// One buffer dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DimRef {
    side: Side,
    buffer: usize,
    dim: usize,
}

/// A dimension the ABI leaves to the caller.
#[derive(Debug, Clone, Copy)]
struct FreeDim {
    at: DimRef,
    /// Every extent is a multiple of this.
    step: u64,
    least: u64,
    /// Elements one CTA (or one copy box) covers.
    tile: Option<u64>,
    /// Smallest extent past a `CeilDivArgDimClamped` grid ceiling so CTA 0 takes a second
    /// persistent iteration during protocol audit (proving synchronizing loop turnover).
    clamp_extent: Option<u64>,
    /// Tiles that launch together: the grid holds whole clusters of CTAs.
    cluster_tiles: u64,
    /// Whether the grid grows with it, as opposed to a loop inside each CTA.
    in_grid: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Extent {
    /// The smallest legal extent.
    Least,
    /// This many clusters of tiles exactly.
    Whole(u64),
    /// This many clusters of tiles and one whose last tile is partial.
    Tiles(u64),
    /// A case supplied by the emitter, in the dimension's own units.
    Elements(u64),
}

impl FreeDim {
    /// The tile, or the granularity the ABI requires if that is more than a guess would be.
    fn stated_tile(&self) -> Option<u64> {
        self.tile.or((self.step > UNKNOWN_TILE).then_some(self.step))
    }

    fn size(&self, extent: Extent) -> u64 {
        let tile = self.stated_tile().unwrap_or(UNKNOWN_TILE);
        let clusters = |n: u64| n * self.cluster_tiles;
        let elems = match extent {
            Extent::Least => (clusters(1) - 1) * tile + 1,
            Extent::Whole(n) => clusters(n) * tile,
            Extent::Tiles(n) => (clusters(n + 1) - 1) * tile + 1,
            Extent::Elements(n) => n,
        };
        elems.max(self.least).next_multiple_of(self.step)
    }
}

const fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

const fn lcm(a: u64, b: u64) -> u64 {
    a / gcd(a, b) * b
}

fn spec_of(abi: &FormalKernelAbi, at: DimRef) -> &FormalBufferSpec {
    match at.side {
        Side::Arg => &abi.arg_specs[at.buffer],
        Side::Ret => &abi.ret_specs[at.buffer],
    }
}

fn rank_of(spec: &FormalBufferSpec) -> usize {
    spec.rank.map_or(1, usize::from)
}

fn arg_dim(arg: u8, dim: u8) -> DimRef {
    DimRef { side: Side::Arg, buffer: arg.into(), dim: dim.into() }
}

pub(crate) fn dtype_of(abi: &FormalKernelAbi, spec: &FormalBufferSpec) -> Option<BufferDType> {
    let spec = match spec.same_dtype_as_arg {
        Some(arg) => &abi.arg_specs[usize::from(arg)],
        None => spec,
    };
    BufferDType::from_u8(spec.dtype_mask.trailing_zeros() as u8)
}

fn pack_of(abi: &FormalKernelAbi, at: DimRef) -> u64 {
    dtype_of(abi, spec_of(abi, at)).map_or(1, |dtype| logical_pack_factor(dtype, abi.subbyte_fp4))
}

const fn is_free(rule: DimConstraint) -> bool {
    matches!(
        rule,
        DimConstraint::AnyPos
            | DimConstraint::AtLeast(_)
            | DimConstraint::AtLeastMultipleOf { .. }
            | DimConstraint::MultipleOf(_)
            | DimConstraint::LogicalMultipleOf(_)
    )
}

/// The dimension `rule` computes its own from, and by what factor that one is larger.
fn source_of(rule: DimConstraint) -> Option<(DimRef, u64)> {
    match rule {
        DimConstraint::EqArgDim { arg, dim }
        | DimConstraint::AddArgDim { arg, dim, .. }
        | DimConstraint::SubMulArgDim { arg, dim, .. }
        | DimConstraint::MultipleOfArgDim { arg, dim } => Some((arg_dim(arg, dim), 1)),
        DimConstraint::DivArgDim { arg, dim, div }
        | DimConstraint::LogicalDivArgDim { arg, dim, div }
        | DimConstraint::CeilDivArgDim { arg, dim, div }
        | DimConstraint::LogicalCeilDivArgDim { arg, dim, div } => {
            Some((arg_dim(arg, dim), div.into()))
        }
        DimConstraint::MulDivArgDim { arg, dim, mul, div }
        | DimConstraint::CeilDivMulArgDim { arg, dim, div, mul } => {
            Some((arg_dim(arg, dim), u64::from(div).div_ceil(mul.into())))
        }
        DimConstraint::EqRetDim { ret, dim } => Some((
            DimRef { side: Side::Ret, buffer: ret.into(), dim: dim.into() },
            1,
        )),
        DimConstraint::AnyPos
        | DimConstraint::AtLeast(_)
        | DimConstraint::AtLeastMultipleOf { .. }
        | DimConstraint::MultipleOf(_)
        | DimConstraint::LogicalMultipleOf(_)
        | DimConstraint::Fixed(_)
        | DimConstraint::LogicalFixed(_) => None,
    }
}

/// The caller-chosen dimension `at` follows from, and how much larger it is.
fn root_of(abi: &FormalKernelAbi, mut at: DimRef) -> Option<(DimRef, u64)> {
    let mut factor = 1u64;
    // Each step names another dimension, so a longer walk is a cycle and has no root.
    for _ in 0..=5 * (abi.arg_specs.len() + abi.ret_specs.len()) {
        let spec = spec_of(abi, at);
        let rule = effective_dim_rule(spec, at.dim as u8)?;
        if is_free(rule) {
            return Some((at, factor));
        }
        let (next, larger) = source_of(rule)?;
        (at, factor) = (next, factor * larger);
    }
    None
}

/// The fewest bytes one `cp.async` copies, and so what the place it copies from is a multiple of.
const CP_ASYNC_LEAST_BYTES: u64 = 4;

/// What every extent the ABI lets `at` have is a multiple of, `walked` dimensions after the one asked about.
fn multiple_of(abi: &FormalKernelAbi, free: &[FreeDim], at: DimRef, walked: usize) -> u64 {
    // Each step names another dimension, so a longer walk is a cycle.
    let from = |at: DimRef| {
        if walked < 5 * (abi.arg_specs.len() + abi.ret_specs.len()) { multiple_of(abi, free, at, walked + 1) } else { 1 }
    };
    let Some(rule) = effective_dim_rule(spec_of(abi, at), at.dim as u8) else {
        return 1;
    };
    match rule {
        _ if is_free(rule) => free.iter().find(|dim| dim.at == at).map_or(1, |dim| dim.step),
        DimConstraint::Fixed(extent) => extent,
        DimConstraint::LogicalFixed(extent) => extent / pack_of(abi, at),
        DimConstraint::EqArgDim { arg, dim } | DimConstraint::MultipleOfArgDim { arg, dim } => from(arg_dim(arg, dim)),
        DimConstraint::EqRetDim { ret, dim } => from(DimRef { side: Side::Ret, buffer: ret.into(), dim: dim.into() }),
        DimConstraint::DivArgDim { arg, dim, div } => {
            let multiple = from(arg_dim(arg, dim));
            multiple / gcd(multiple, div.into())
        }
        DimConstraint::SubMulArgDim { mul, .. } | DimConstraint::CeilDivMulArgDim { mul, .. } => mul.into(),
        _ => 1,
    }
}

fn all_dims(abi: &FormalKernelAbi) -> impl Iterator<Item = (DimRef, DimConstraint)> + '_ {
    let args = abi.arg_specs.iter().enumerate().map(|(i, s)| (Side::Arg, i, s));
    let rets = abi.ret_specs.iter().enumerate().map(|(i, s)| (Side::Ret, i, s));
    args.chain(rets).flat_map(|(side, buffer, spec)| {
        (0..rank_of(spec)).map(move |dim| {
            let rule = effective_dim_rule(spec, dim as u8).unwrap_or(DimConstraint::AnyPos);
            (DimRef { side, buffer, dim }, rule)
        })
    })
}

fn free_dims(abi: &FormalKernelAbi) -> Vec<FreeDim> {
    let mut free: Vec<FreeDim> = all_dims(abi)
        .filter(|(_, rule)| is_free(*rule))
        .map(|(at, rule)| {
            let (step, least) = match rule {
                DimConstraint::MultipleOf(m) => (m.into(), 1),
                DimConstraint::LogicalMultipleOf(m) => {
                    (u64::from(m) / gcd(m.into(), pack_of(abi, at)), 1)
                }
                DimConstraint::AtLeast(least) => (1, least.into()),
                DimConstraint::AtLeastMultipleOf { min, mul } => (mul.into(), min.into()),
                _ => (1, 1),
            };
            FreeDim { at, step, least, tile: None, clamp_extent: None, cluster_tiles: 1, in_grid: false }
        })
        .collect();
    for (rule, cluster) in abi.grid_rules.iter().zip(abi.required_cluster) {
        if let GridDimRule::CeilDivArgDim { arg, dim, mul, .. }
        | GridDimRule::CeilDivArgDimClamped { arg, dim, mul, .. } = *rule
            && let Some((root, factor)) = root_of(abi, arg_dim(arg, dim))
            && let Some(free) = free.iter_mut().find(|f| f.at == root)
        {
            free.cluster_tiles = u64::from(cluster) / gcd(cluster.into(), mul.into());
            if let GridDimRule::CeilDivArgDimClamped { div, max, .. } = *rule {
                // `grid = min(ceil(extent / div) * mul, max)`: once `extent` exceeds
                // `ceil(max / mul) * div`, CTA 0 wraps past `nctaid` and executes a second
                // persistent iteration.
                let tiles = u64::from(max.div_ceil(mul.max(1)));
                let past_cap = tiles
                    .saturating_mul(u64::from(div))
                    .saturating_add(1)
                    .saturating_mul(factor);
                if past_cap <= u64::from(u32::MAX) {
                    free.clamp_extent = Some(
                        free.clamp_extent
                            .map_or(past_cap, |prev| prev.min(past_cap)),
                    );
                }
            }
        }
    }
    let mut refine = |at: DimRef, multiple: u64, tile: Option<u64>, in_grid: bool| {
        let Some((root, factor)) = root_of(abi, at) else {
            return;
        };
        if let Some(dim) = free.iter_mut().find(|f| f.at == root) {
            dim.step = lcm(dim.step, multiple * if multiple > 1 { factor } else { 1 });
            dim.tile = dim.tile.max(tile.map(|t| t * factor));
            dim.in_grid |= in_grid;
        }
    };
    for (_, rule) in all_dims(abi) {
        match rule {
            DimConstraint::DivArgDim { arg, dim, div } => {
                refine(arg_dim(arg, dim), div.into(), None, false);
            }
            DimConstraint::MulDivArgDim { arg, dim, mul, div } => {
                let div = u64::from(div);
                refine(arg_dim(arg, dim), div / gcd(div, mul.into()), None, false);
            }
            DimConstraint::LogicalDivArgDim { arg, dim, div } => {
                let (at, div) = (arg_dim(arg, dim), u64::from(div));
                refine(at, div / gcd(div, pack_of(abi, at)), None, false);
            }
            _ => {}
        }
    }
    for rule in &abi.scalar_rules {
        match *rule {
            ScalarParamRule::EqArgDiv { arg, dim, div } => {
                refine(arg_dim(arg, dim), div.into(), None, false);
            }
            ScalarParamRule::EqArgLogicalDiv { arg, dim, div } => {
                let (at, div) = (arg_dim(arg, dim), u64::from(div));
                refine(at, div / gcd(div, pack_of(abi, at)), None, false);
            }
            ScalarParamRule::Any
            | ScalarParamRule::EqArgDim { .. }
            | ScalarParamRule::SubArgDim { .. }
            | ScalarParamRule::Fixed(_) => {}
        }
    }
    for (rule, cluster) in abi.grid_rules.iter().zip(abi.required_cluster) {
        match *rule {
            GridDimRule::Fixed(_) => {}
            GridDimRule::EqArgDim { arg, dim } => {
                refine(arg_dim(arg, dim), cluster.into(), Some(1), true);
            }
            GridDimRule::EqRetDim { ret, dim } => {
                let at = DimRef { side: Side::Ret, buffer: ret.into(), dim: dim.into() };
                refine(at, cluster.into(), Some(1), true);
            }
            GridDimRule::CeilDivArgDim { arg, dim, div, .. }
            | GridDimRule::CeilDivArgDimClamped { arg, dim, div, .. } => {
                refine(arg_dim(arg, dim), 1, Some(div.into()), true);
            }
        }
    }
    for exp in &abi.tma_expectations {
        let at = match abi.param_roles.get(usize::from(exp.param_index)) {
            Some(FormalParamRole::TmaInput(arg)) => (Side::Arg, usize::from(*arg)),
            Some(FormalParamRole::TmaOutput(ret)) => (Side::Ret, usize::from(*ret)),
            _ => continue,
        };
        let last = rank_of(spec_of(abi, DimRef { side: at.0, buffer: at.1, dim: 0 })) - 1;
        let inner = DimRef { side: at.0, buffer: at.1, dim: last };
        let bits = match dtype_of(abi, spec_of(abi, inner)) {
            Some(BufferDType::F4E2M1Fn) => 4,
            Some(dtype) => 8 * dtype.element_bytes(),
            None => continue,
        };
        let copied = exp.data_type.inner_box_bytes(exp.box_dim[0]).unwrap_or(0);
        // A tensor map strides rows in multiples of what its address has to be one of.
        refine(inner, 8 * exp.interleave.required_addr_alignment() / bits, Some(copied * 8 / bits), false);
        // Each outer dimension the box takes more than one of: rows, past any head of `[B, S, H, D]` it takes one of.
        for (outer, &extent) in exp.box_dim.iter().enumerate().take(last + 1).skip(1) {
            if extent > 1 {
                refine(DimRef { dim: last - outer, ..inner }, 1, Some(extent.into()), false);
            }
        }
    }
    free
}

/// Every extent, given the free ones; `None` where the rules have no solution.
fn solve(abi: &FormalKernelAbi, free: &[(DimRef, u64)]) -> Option<[Vec<[u64; 5]>; 2]> {
    let mut args = vec![[0u64; 5]; abi.arg_specs.len()];
    let mut rets = vec![[0u64; 5]; abi.ret_specs.len()];
    let mut open: Vec<(DimRef, DimConstraint)> = all_dims(abi).collect();
    while !open.is_empty() {
        let before = open.len();
        let mut later = Vec::new();
        for (at, rule) in open {
            let of = |r: DimRef| {
                let side = match r.side {
                    Side::Arg => &args,
                    Side::Ret => &rets,
                };
                side.get(r.buffer).and_then(|dims| dims.get(r.dim)).copied().filter(|v| *v > 0)
            };
            let source = source_of(rule).map(|(source, _)| of(source));
            let value = match (rule, source) {
                (_, Some(None)) => {
                    later.push((at, rule));
                    continue;
                }
                (DimConstraint::Fixed(v), _) => v,
                (DimConstraint::LogicalFixed(v), _) => v / pack_of(abi, at),
                (_, None) => free.iter().find(|(f, _)| *f == at)?.1,
                (DimConstraint::DivArgDim { div, .. }, Some(Some(v))) => v / u64::from(div),
                (DimConstraint::CeilDivArgDim { div, .. }, Some(Some(v))) => {
                    v.div_ceil(div.into())
                }
                (DimConstraint::MulDivArgDim { mul, div, .. }, Some(Some(v))) => {
                    v * u64::from(mul) / u64::from(div)
                }
                (DimConstraint::CeilDivMulArgDim { div, mul, .. }, Some(Some(v))) => {
                    v.div_ceil(div.into()) * u64::from(mul)
                }
                (DimConstraint::LogicalDivArgDim { arg, dim, div }, Some(Some(v))) => {
                    v * pack_of(abi, arg_dim(arg, dim)) / u64::from(div)
                }
                (DimConstraint::LogicalCeilDivArgDim { arg, dim, div }, Some(Some(v))) => {
                    (v * pack_of(abi, arg_dim(arg, dim))).div_ceil(u64::from(div))
                }
                (DimConstraint::AddArgDim { add, .. }, Some(Some(v))) => v + u64::from(add),
                (DimConstraint::SubMulArgDim { sub, mul, .. }, Some(Some(v))) => {
                    v.saturating_sub(sub.into()) * u64::from(mul)
                }
                (DimConstraint::MultipleOfArgDim { .. }, Some(Some(v))) => 2 * v,
                (_, Some(Some(v))) => v,
            };
            match at.side {
                Side::Arg => args[at.buffer][at.dim] = value,
                Side::Ret => rets[at.buffer][at.dim] = value,
            }
        }
        if later.len() == before {
            return None;
        }
        open = later;
    }
    Some([args, rets])
}

// ------------------------------------------------------------------------------------------------
// Launches
// ------------------------------------------------------------------------------------------------

/// Contents of the integer operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Integers {
    Each(Pattern),
    Walk(crate::codegen::inst::WalkExtent),
    /// 0 in the first integer operand and the largest in every one past it: bounds `[start, end)` in the first two then
    /// hold every element, however late their place (lengths past every end, a cache's keys a row of its table's pages
    /// holds among them), while the operands past them agree, as ids that must match do, and hold bits.
    Raised,
    /// `[0, i32::MAX)` bounds in operands 0..2, `i32::MAX` length in operand 2, and `0` in trailing index tables
    /// (e.g. `page_table` after `span_start`, `span_end`, `kv_lens`) so valid-page loops execute alongside `Raised`'s
    /// out-of-bounds skip coverage.
    RaisedIndexed,
    /// `i32::MAX` in the single integer operand at index `idx` and `0` in every other integer operand:
    /// covers kernels whose limit precedes an offset (`(live, offset)` or `(table, live, offset)`), where
    /// `Raised` and `RaisedIndexed` set `offset >= live` and skip the active path on single-row launches.
    OnlyRaised(usize),
}

impl Integers {
    const ZERO: Self = Self::Each(Pattern::Constant(0));
    const LARGEST: Self = Self::Each(Pattern::Constant(i32::MAX as u32));

    fn pattern(self, arg: usize, before: usize) -> Pattern {
        match self {
            Self::Each(pattern) => pattern,
            Self::Walk(walk) => Pattern::Constant(if arg == usize::from(walk.lengths)
                || walk.spans.is_some_and(|start| arg == usize::from(start) + 1)
            {
                walk.keys
            } else if walk.bits.map(usize::from) == Some(arg) {
                u32::MAX
            } else {
                0
            }),
            Self::Raised => Pattern::Constant(if before == 0 { 0 } else { i32::MAX as u32 }),
            Self::RaisedIndexed => Pattern::Constant(if before == 1 || before == 2 { i32::MAX as u32 } else { 0 }),
            Self::OnlyRaised(idx) => Pattern::Constant(if before == idx { i32::MAX as u32 } else { 0 }),
        }
    }
}

/// Which contents of integer operands and free scalars a shape is launched with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Values {
    /// Exact length, covering spans and valid page indices for a cache walk.
    Walk(crate::codegen::inst::WalkExtent),
    /// One set that gives the kernel work to do.
    Ordinary,
    /// The same integer everywhere, for few CTAs: one group of everything, or lengths past every end.
    Uniform,
    /// Every set, hostile ones included.
    All,
}

/// Variable-size integer tensors can carry group offsets. The header
/// never sizes a dimension and is deliberately outside this set.
const fn is_integer(dtype: BufferDType) -> bool {
    matches!(dtype, BufferDType::S32 | BufferDType::U32 | BufferDType::S64 | BufferDType::U64)
}

/// Steering follows the ABI's logical word width. The dynamic work page
/// is byte-addressed storage but its launch limits are aligned u32 words.
/// An ordinary U8 tensor, including one of page size, stays opaque.
fn steering_width(kernel: &PtxKernel, abi: &FormalKernelAbi, arg: usize, contract: &BufferContract) -> Option<u32> {
    match contract.dtype {
        dtype if is_integer(dtype) => Some(dtype.element_bytes() as u32),
        BufferDType::U8 if contract.rank == 1
            && abi.arg_specs[arg].dims[0] == DimConstraint::Fixed(rime_schedule::dynamic_work::DYNAMIC_WORK_HEADER_BYTES as u64)
            && abi.param_roles.iter().zip(&kernel.params).any(|(role, param)| {
                matches!(role, FormalParamRole::DeviceArg(i) if usize::from(*i) == arg)
                    && param.name == "p_dyn_hdr"
            }) => Some(4),
        _ => None,
    }
}

fn steering_count(kernel: &PtxKernel, abi: &FormalKernelAbi, args: &[BufferContract]) -> usize {
    args.iter().enumerate().filter(|(i, contract)| steering_width(kernel, abi, *i, contract).is_some()).count()
}

/// Buffer whose every byte must be written by a launch (an uninitialized result or producer scratch).
#[derive(Clone, Copy)]
enum OwedTarget {
    Result(usize),
    Scratch(usize),
}

/// A launch the ABI allows.
#[derive(Clone)]
struct Planned {
    launch: Launch,
    /// The first CTA of each cluster to run.
    origins: Vec<[u32; 3]>,
    /// The buffers it has to write every byte of, each with its slot in `launch.buffers`.
    owes: Vec<(OwedTarget, usize)>,
    /// Scratches verified by symbolic per-store affine range/stride/race prover.
    affine_scratches: Vec<ScratchTarget>,
    /// Growing commuting-reduction scratch indices eligible for `verify_reduction_bounds_sound`
    /// when persistent/non-affine control flow cannot be summarized by the affine prover.
    accum_scratches: Vec<usize>,
    /// Scope controlling which grid axes and scalar params are symbolically universal.
    affine_scope: AffineScope,
    /// Its operands, for diagnostics.
    about: String,
}

pub(crate) fn storage_slot(abi: &FormalKernelAbi, ret: usize) -> usize {
    abi.allowed_aliases
        .iter()
        .find(|rule| rule.required && usize::from(rule.ret_index) == ret)
        .map_or(abi.arg_specs.len() + ret, |rule| rule.arg_index.into())
}

const CUDA_MAX_GRID: [u32; 3] = [CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z];

fn abi_wide_scope(abi: &FormalKernelAbi, grid: [u32; 3]) -> AffineScope {
    let fixed_axes: [bool; 3] =
        std::array::from_fn(|a| matches!(abi.grid_rules[a], GridDimRule::Fixed(_)));
    let max_counts: [u64; 3] = std::array::from_fn(|a| match abi.grid_rules[a] {
        GridDimRule::Fixed(_) => u64::from(grid[a] / abi.required_cluster[a]),
        GridDimRule::CeilDivArgDimClamped { max, .. } => {
            u64::from(max.min(CUDA_MAX_GRID[a]) / abi.required_cluster[a]).max(1)
        }
        _ => u64::from(CUDA_MAX_GRID[a] / abi.required_cluster[a]).max(1),
    });
    let fixed_params: Vec<bool> = abi
        .param_roles
        .iter()
        .zip(&abi.scalar_rules)
        .map(|(role, rule)| match role {
            FormalParamRole::ScalarU32
            | FormalParamRole::ScalarU64
            | FormalParamRole::ScalarF32
            | FormalParamRole::ScalarF64 => matches!(rule, ScalarParamRule::Fixed(_)),
            _ => true,
        })
        .collect();
    AffineScope::AbiWide { fixed_axes, max_counts, fixed_params }
}

/// Builds a [`Launch`] from a certified ABI evaluation, optionally populating integer operand
/// steering words (used by the audit sweep; `None` for concrete bound-launch verification).
#[allow(clippy::too_many_arguments)]
fn build_launch(
    kernel: &PtxKernel,
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    args: &[BufferContract],
    rets: &[BufferContract],
    certified: &CertifiedLaunch,
    integers: Option<Integers>,
    turns: u64,
) -> Result<Launch, String> {
    let grid = certified.grid();
    let scratch_base = args.len() + rets.len();
    let steered = integers.is_some() && steering_count(kernel, abi, args) != 0;
    let mut buffers = Vec::with_capacity(scratch_base + abi.scratch_specs.len());
    let mut integers_before = 0;
    let free = free_dims(abi);
    for (i, contract) in args.iter().chain(rets).enumerate() {
        let is_arg = i < args.len();
        let at = |dim| if is_arg { DimRef { side: Side::Arg, buffer: i, dim } } else { DimRef { side: Side::Ret, buffer: i - args.len(), dim } };
        let rank = rank_of(spec_of(abi, at(0)));
        // A row of a buffer of one dimension is all of it, and where it starts is the kernel's to ask.
        let row_bytes = multiple_of(abi, &free, at(rank - 1), 0) * contract.dtype.element_bytes();
        let async_rows = rank == 1 || row_bytes.is_multiple_of(CP_ASYNC_LEAST_BYTES);
        let bytes = contract.checked_byte_len().ok_or("launch buffer size overflow")?;
        let width = if is_arg { steering_width(kernel, abi, i, contract) } else { None };
        let words = integers.zip(width).map(|(ints, stride)| {
            let pattern = ints.pattern(i, integers_before);
            integers_before += 1;
            Words { count: bytes / u64::from(stride), pattern }
        });
        buffers.push(Buffer {
            bytes,
            first: 0,
            words,
            word_bytes: width.unwrap_or(contract.dtype.element_bytes() as u32),
            writable: !is_arg || (0..rets.len()).any(|ret| storage_slot(abi, ret) == i),
            initialized: is_arg || abi.zeroed_ret_indices.contains(&((i - args.len()) as u8)),
            is_scratch: false,
            unique_writes: false,
            async_rows,
        });
    }
    for spec in &abi.scratch_specs {
        let bytes = spec.eval_size_bytes(args, rets, grid)?;
        buffers.push(Buffer {
            bytes,
            first: 0,
            words: None,
            word_bytes: 4,
            writable: spec.writes_output,
            initialized: spec.needs_initialized,
            is_scratch: true,
            unique_writes: spec.unique_writes,
            async_rows: true,
        });
    }
    let mut params = Vec::with_capacity(abi.param_roles.len());
    for (param, binding) in kernel.params.iter().zip(certified.bindings()) {
        let value = match *binding {
            KernelParamBinding::DeviceArg(arg) => ParamValue::Buffer { buffer: arg.into(), offset: 0 },
            KernelParamBinding::DeviceRet(ret) => {
                ParamValue::Buffer { buffer: storage_slot(abi, ret.into()), offset: 0 }
            }
            KernelParamBinding::Scratch(s) => {
                ParamValue::Buffer { buffer: scratch_base + usize::from(s), offset: 0 }
            }
            KernelParamBinding::ScalarU32(v) | KernelParamBinding::ScalarF32Bits(v) => {
                ParamValue::Word(v.into())
            }
            KernelParamBinding::ScalarU64(v) | KernelParamBinding::ScalarF64Bits(v) => {
                ParamValue::Word(v)
            }
            KernelParamBinding::TmaInput { spec, .. } => {
                let row = spec
                    .data_type
                    .inner_box_bytes(spec.box_dim[0])
                    .map_err(|e| format!("tensor map of `{}`: {e:?}", param.name))?;
                let rows: u32 = spec.box_dim[1..spec.rank as usize].iter().product();
                let swizzle = match spec.swizzle {
                    TmaSwizzle::None => Swizzle::None,
                    TmaSwizzle::B32 => Swizzle::B32,
                    TmaSwizzle::B64 => Swizzle::B64,
                    TmaSwizzle::B128 => Swizzle::B128,
                    other => {
                        return Err(format!(
                            "tensor map of `{}`: {other:?} is not modelled",
                            param.name
                        ));
                    }
                };
                ParamValue::TensorMap(
                    BoxShape {
                        rows,
                        row_bytes: row as u32,
                        swizzle,
                        rank: spec.rank as u8,
                        data_type: spec.data_type,
                        is_output: false,
                        writable: false,
                        initialized: true,
                    },
                    TensorMapTarget::ReadOnlyInput,
                )
            }
            KernelParamBinding::TmaOutput { ret_index, spec } => {
                let row = spec
                    .data_type
                    .inner_box_bytes(spec.box_dim[0])
                    .map_err(|e| format!("tensor map of `{}`: {e:?}", param.name))?;
                let rows: u32 = spec.box_dim[1..spec.rank as usize].iter().product();
                let swizzle = match spec.swizzle {
                    TmaSwizzle::None => Swizzle::None,
                    TmaSwizzle::B32 => Swizzle::B32,
                    TmaSwizzle::B64 => Swizzle::B64,
                    TmaSwizzle::B128 => Swizzle::B128,
                    other => {
                        return Err(format!(
                            "tensor map of `{}`: {other:?} is not modelled",
                            param.name
                        ));
                    }
                };
                let slot = storage_slot(abi, usize::from(ret_index));
                let element_bytes = spec
                    .data_type
                    .element_bytes()
                    .ok_or_else(|| format!("tensor map of `{}` packs elements", param.name))?;
                ParamValue::TensorMap(
                    BoxShape {
                        rows,
                        row_bytes: row as u32,
                        swizzle,
                        rank: spec.rank as u8,
                        data_type: spec.data_type,
                        is_output: true,
                        writable: buffers[slot].writable,
                        initialized: buffers[slot].initialized,
                    },
                    TensorMapTarget::Output(MapGeometry {
                        buffer: slot,
                        rank: spec.rank as usize,
                        dims: spec.global_dim,
                        strides: spec.global_stride_bytes,
                        boxes: spec.box_dim,
                        element_bytes,
                    }),
                )
            }
        };
        params.push((param.name.clone(), value));
    }
    Ok(Launch {
        grid,
        block: abi.required_block,
        cluster: abi.required_cluster,
        smem_bytes: abi.smem_bytes,
        params,
        shared_symbol: kernel.extern_shared_sym.clone(),
        buffers,
        vector_reductions: target_reduces_vectors(target_sm),
        in_bounds: integers.is_none_or(|ints| !steered || ints == Integers::ZERO),
        track_scratch_races: false,
        pending_tiles: Vec::new(),
        turns,
    })
}

fn min_dim_lower_bound(constraint: Option<DimConstraint>) -> i128 {
    match constraint {
        Some(DimConstraint::Fixed(v)) => i128::from(v.max(1)),
        Some(DimConstraint::MultipleOf(v)) | Some(DimConstraint::AtLeast(v)) => i128::from(v.max(1)),
        Some(DimConstraint::AtLeastMultipleOf { min, mul }) => {
            let m = u64::from(mul.max(1));
            let lo = u64::from(min.max(1)).div_ceil(m) * m;
            i128::from(lo)
        }
        _ => 1,
    }
}

/// Exact integer-ceiling lower bound for `ceil(arg[arg].dim[dim] / sdiv)` in terms of the grid
/// axis driven by `(arg, dim)`: dividing `(gdiv, sdiv)` by `gcd(gdiv, sdiv)` preserves exact
/// ceiling ratios (`ceil(((k-1)*gdiv + 1) / sdiv) == ceil(((k-1)*gd' + 1) / sd')`), so equal
/// divisors (`gd' == sd' == 1`) and exact multiples lose zero precision.
fn arg_dim_ceil_div_axis_bound(
    abi: &FormalKernelAbi,
    arg: u8,
    dim: u8,
    sdiv: u32,
) -> Option<(usize, AxisSizeBound)> {
    let sd = u64::from(sdiv.max(1));
    for a in 0..3 {
        let cluster = i128::from(abi.required_cluster[a]);
        match abi.grid_rules[a] {
            GridDimRule::EqArgDim { arg: ga, dim: gd } if ga == arg && gd == dim => {
                return Some((
                    a,
                    AxisSizeBound::Linear { slope: cluster, offset: 0, div: i128::from(sd) },
                ));
            }
            GridDimRule::CeilDivArgDim { arg: ga, dim: gd, div: gdiv, mul: gmul }
            | GridDimRule::CeilDivArgDimClamped { arg: ga, dim: gd, div: gdiv, mul: gmul, .. }
                if ga == arg && gd == dim && gdiv > 0 && gmul > 0 =>
            {
                let g = gcd(u64::from(gdiv), sd);
                let gd_i = i128::from(u64::from(gdiv) / g);
                let sd_i = i128::from(sd / g);
                let gm_i = i128::from(gmul);
                return Some((
                    a,
                    AxisSizeBound::Linear {
                        slope: cluster * gd_i,
                        offset: (1 - gd_i) * gm_i,
                        div: gm_i * sd_i,
                    },
                ));
            }
            _ => {}
        }
    }
    None
}

fn scratch_size_bound(abi: &FormalKernelAbi, spec: &FormalScratchSpec) -> ScratchSizeBound {
    fn bind_axis(
        axes: &mut [AxisSizeBound; 3],
        base_bytes: &mut i128,
        axis: usize,
        bound: AxisSizeBound,
    ) {
        if matches!(axes[axis], AxisSizeBound::Const) {
            axes[axis] = bound;
        } else if let AxisSizeBound::Linear { slope, offset, div } = bound {
            let at_one = ((slope + offset).max(1) / div).max(1);
            *base_bytes = base_bytes.saturating_mul(at_one);
        }
    }
    // An argument's dim: fixed, bound by a grid axis, or at least its least extent.
    fn arg_dim(abi: &FormalKernelAbi, axes: &mut [AxisSizeBound; 3], base_bytes: &mut i128, (arg, dim): (u8, u8)) {
        let c = abi.arg_specs.get(usize::from(arg)).and_then(|s| effective_dim_rule(s, dim));
        if let Some(DimConstraint::Fixed(v)) = c {
            *base_bytes = base_bytes.saturating_mul(i128::from(v));
        } else if let Some((a, bound)) = arg_dim_ceil_div_axis_bound(abi, arg, dim, 1) {
            bind_axis(axes, base_bytes, a, bound);
        } else {
            *base_bytes = base_bytes.saturating_mul(min_dim_lower_bound(c));
        }
    }
    let mut base_bytes: i128 = 1;
    let mut axes = [AxisSizeBound::Const; 3];
    for factor in &spec.size_factors {
        match *factor {
            ScratchFactor::One => {}
            ScratchFactor::Fixed(v) => base_bytes = base_bytes.saturating_mul(i128::from(v)),
            ScratchFactor::GridDim(ax) => {
                let a = usize::from(ax);
                match abi.grid_rules[a] {
                    GridDimRule::Fixed(g) => base_bytes = base_bytes.saturating_mul(i128::from(g)),
                    _ => bind_axis(
                        &mut axes,
                        &mut base_bytes,
                        a,
                        AxisSizeBound::Linear {
                            slope: i128::from(abi.required_cluster[a]),
                            offset: 0,
                            div: 1,
                        },
                    ),
                }
            }
            ScratchFactor::ArgDim { arg, dim } => arg_dim(abi, &mut axes, &mut base_bytes, (arg, dim)),
            ScratchFactor::ArgDims { arg, first, count } => {
                for dim in first..first.saturating_add(count) {
                    arg_dim(abi, &mut axes, &mut base_bytes, (arg, dim));
                }
            }
            ScratchFactor::SubArgDim { arg, dim, sub } => {
                let c = abi
                    .arg_specs
                    .get(usize::from(arg))
                    .and_then(|s| effective_dim_rule(s, dim));
                let lb = match c {
                    Some(DimConstraint::Fixed(v)) => i128::from(v).saturating_sub(i128::from(sub)).max(1),
                    _ => min_dim_lower_bound(c).saturating_sub(i128::from(sub)).max(1),
                };
                base_bytes = base_bytes.saturating_mul(lb);
            }
            ScratchFactor::CeilDivArgDim { arg, dim, div } => {
                let d = i128::from(div.max(1));
                let c = abi
                    .arg_specs
                    .get(usize::from(arg))
                    .and_then(|s| effective_dim_rule(s, dim));
                if let Some(DimConstraint::Fixed(v)) = c {
                    base_bytes = base_bytes.saturating_mul((i128::from(v) + d - 1) / d);
                } else if let Some((a, bound)) = arg_dim_ceil_div_axis_bound(abi, arg, dim, div) {
                    bind_axis(&mut axes, &mut base_bytes, a, bound);
                } else {
                    let lb = min_dim_lower_bound(c);
                    base_bytes = base_bytes.saturating_mul(((lb + d - 1) / d).max(1));
                }
            }
            ScratchFactor::RetDim { ret, dim } => {
                let c = abi
                    .ret_specs
                    .get(usize::from(ret))
                    .and_then(|s| effective_dim_rule(s, dim));
                if let Some(DimConstraint::Fixed(v)) = c {
                    base_bytes = base_bytes.saturating_mul(i128::from(v));
                } else if let Some(a) = (0..3).find(|&a| {
                    matches!(abi.grid_rules[a], GridDimRule::EqRetDim { ret: gr, dim: gd } if gr == ret && gd == dim)
                }) {
                    bind_axis(
                        &mut axes,
                        &mut base_bytes,
                        a,
                        AxisSizeBound::Linear {
                            slope: i128::from(abi.required_cluster[a]),
                            offset: 0,
                            div: 1,
                        },
                    );
                } else if let Some(DimConstraint::EqArgDim { arg, dim: ad }) = c
                    && let Some((a, bound)) = arg_dim_ceil_div_axis_bound(abi, arg, ad, 1)
                {
                    bind_axis(&mut axes, &mut base_bytes, a, bound);
                } else {
                    base_bytes = base_bytes.saturating_mul(min_dim_lower_bound(c));
                }
            }
        }
    }
    ScratchSizeBound { base_bytes, axes }
}

/// Whether scratch `target` is an accumulator of zeros laid over the operands as a result is: initialized before the
/// launch, which only reduces into it (`only_reduces_into`), its bytes growing with the operands' extents
/// (`grows_with_operands`), so that the sweep's shapes bound it as they bound a result.
/// Whether an initialized scratch is accessed solely through race-free commuting operations:
/// atomic global reductions (`red.global`) or read-only global loads (`!writes_output`).
fn is_commuting_scratch(
    program: &Program<'_>,
    launch: &Launch,
    spec: &crate::codegen::abi::FormalScratchSpec,
    buffer: usize,
) -> bool {
    spec.needs_initialized
        && (only_reduces_into(program, launch, buffer)
            || (!spec.writes_output && only_reads_from(program, launch, buffer)))
}

fn accumulates(program: &Program<'_>, launch: &Launch, abi: &FormalKernelAbi, target: ScratchTarget) -> bool {
    let spec = &abi.scratch_specs[target.scratch];
    grows_with_operands(spec, abi) && is_commuting_scratch(program, launch, spec, target.buffer)
}

/// Whether operand axis `(arg, dim)` can grow across launches admitted by `abi` (not pinned to a
/// constant `DimConstraint::Fixed(_)` directly or through a single-hop constraint).
fn arg_dim_grows(abi: &FormalKernelAbi, arg: u8, dim: u8) -> bool {
    let Some(spec) = abi.arg_specs.get(usize::from(arg)) else {
        return false;
    };
    let Some(c) = effective_dim_rule(spec, dim) else {
        return false;
    };
    match c {
        DimConstraint::Fixed(_) => false,
        DimConstraint::EqArgDim { arg: a2, dim: d2 }
        | DimConstraint::DivArgDim { arg: a2, dim: d2, .. }
        | DimConstraint::SubMulArgDim { arg: a2, dim: d2, .. }
            if (a2, d2) != (arg, dim) =>
        {
            !matches!(
                abi.arg_specs.get(usize::from(a2)).and_then(|s| effective_dim_rule(s, d2)),
                Some(DimConstraint::Fixed(_)) | None
            )
        }
        _ => true,
    }
}

/// Whether a scratch's bytes grow with its launch's operands: either every factor is an operand extent (`ArgDim`,
/// `ArgDims`, `SubArgDim` on non-fixed axes) plus at most one fixed element width up to 16 bytes, or the scratch is a
/// validated gathered query-shared band accumulator (`[Fixed(4 * W), B, (Hq), CeilDivArgDim(Skv, block_kv)]`) whose
/// `CeilDivArgDim` matches `grid_rules[0]` and whose `W` matches `dims[3]` of a rank-4 F32 `[_, _, 1, W]` band operand.
fn grows_with_operands(spec: &FormalScratchSpec, abi: &FormalKernelAbi) -> bool {
    if is_gathered_band_scratch(spec, abi) {
        return true;
    }
    let (mut extents, mut widths) = (0, 0);
    for factor in spec.size_factors {
        match factor {
            ScratchFactor::One => {}
            ScratchFactor::ArgDim { arg, dim } | ScratchFactor::SubArgDim { arg, dim, .. } => {
                if arg_dim_grows(abi, arg, dim) {
                    extents += 1;
                }
            }
            ScratchFactor::ArgDims { arg, first, count } => {
                if (first..first.saturating_add(count)).any(|dim| arg_dim_grows(abi, arg, dim)) {
                    extents += 1;
                }
            }
            ScratchFactor::Fixed(bytes) if bytes <= 16 => widths += 1,
            _ => return false,
        }
    }
    extents > 0 && widths <= 1
}

/// Strictly validates the 4-factor per-key-tile gathered band scratch emitted by `attention::gathered_bias_grads`:
/// - BSHD (`Q` rank 4): `[Fixed(4 * W), ArgDim(Q, 0), ArgDim(Q, 2), CeilDivArgDim(K, 1, div)]`
/// - BHSD (`Q` rank 3): `[Fixed(4 * W), ArgDim(Q, 0), CeilDivArgDim(K, 1, div), One]`
///
/// `div > 0` matches `abi.grid_rules[0]` (`CeilDivArgDim { arg: 1, dim: 1, div, mul >= 1 }`) and `W` matches
/// `dims[3] == Fixed(W)` of an actual rank-4 F32 operand with `dims[2] == Fixed(1)` (query-shared band bias).
fn is_gathered_band_scratch(spec: &FormalScratchSpec, abi: &FormalKernelAbi) -> bool {
    use crate::codegen::abi::{GridDimRule, dtype_bit};
    use crate::codegen::tma::BufferDType;

    let q_rank = abi.arg_specs.first().and_then(|a| a.rank);
    let k_ok = abi.arg_specs.get(1).and_then(|a| a.rank).is_some_and(|r| r >= 2);
    if !k_ok {
        return false;
    }
    let (bytes, div) = match (q_rank, spec.size_factors) {
        (
            Some(4),
            [
                ScratchFactor::Fixed(bytes),
                ScratchFactor::ArgDim { arg: 0, dim: 0 },
                ScratchFactor::ArgDim { arg: 0, dim: 2 },
                ScratchFactor::CeilDivArgDim { arg: 1, dim: 1, div },
            ],
        )
        | (
            Some(3),
            [
                ScratchFactor::Fixed(bytes),
                ScratchFactor::ArgDim { arg: 0, dim: 0 },
                ScratchFactor::CeilDivArgDim { arg: 1, dim: 1, div },
                ScratchFactor::One,
            ],
        ) => (bytes, div),
        _ => return false,
    };
    if bytes == 0 || !bytes.is_multiple_of(4) || div == 0 {
        return false;
    }
    let matches_grid_x = matches!(
        abi.grid_rules[0],
        GridDimRule::CeilDivArgDim { arg: 1, dim: 1, div: g_div, mul } if g_div == div && mul >= 1
    );
    if !matches_grid_x {
        return false;
    }
    let f32_mask = dtype_bit(BufferDType::F32);
    let width = bytes / 4;
    abi.arg_specs.iter().any(|arg| {
        arg.dtype_mask == f32_mask
            && arg.rank == Some(4)
            && arg.dims[2] == DimConstraint::Fixed(1)
            && arg.dims[3] == DimConstraint::Fixed(width)
    })
}

fn scratch_targets(abi: &FormalKernelAbi, scratch_base: usize, abi_wide: bool) -> Vec<ScratchTarget> {
    abi.scratch_specs
        .iter()
        .enumerate()
        .map(|(s, spec)| ScratchTarget {
            scratch: s,
            buffer: scratch_base + s,
            must_cover: spec.writes_output && !spec.needs_initialized,
            commuting_reductions: false,
            abi_size_bound: abi_wide.then(|| scratch_size_bound(abi, spec)),
        })
        .collect()
}

/// The work a launch of `kernel` (whose threads take at most `turns` turns around loops that walk no memory,
/// `GeneratedKernel::turns`) on operands `args` and results `rets` does: nvgpu-lean's `NV.Bounds.Work` of it
/// (`EmittedWork`), its clusters run one after another, its integer operands holding what the audit's ordinary
/// launches hold (offsets that split the longest extent evenly), `free_scalars` what the ABI leaves to the caller.
pub fn emitted_work(
    (kernel, turns): (&PtxKernel, u64),
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    (args, rets): (&[BufferContract], &[BufferContract]),
    free_scalars: &[KernelParamBinding],
) -> Result<EmittedWork, String> {
    let program = Program::lower(kernel.body.stmts()?)?;
    let certified =
        abi.eval_launch(target_sm, args, rets, free_scalars, None).map_err(|e| format!("the launch: {e}"))?;
    let most = args.iter().flat_map(|arg| arg.dims.into_iter().take(arg.rank.into())).max().unwrap_or(0);
    let integers = Some(Integers::Each(Pattern::Split { end: most }));
    let launch = build_launch(kernel, abi, target_sm, args, rets, &certified, integers, turns)?;
    let mut maps = BTreeMap::new();
    for (param, binding) in certified.bindings().iter().enumerate() {
        let (buffer, spec) = match *binding {
            KernelParamBinding::TmaInput { arg_index, spec } => (usize::from(arg_index), spec),
            KernelParamBinding::TmaOutput { ret_index, spec } => (storage_slot(abi, ret_index.into()), spec),
            _ => continue,
        };
        let element_bytes = spec.data_type.element_bytes().ok_or_else(|| format!("tensor map {param} packs elements"))?;
        let geometry = MapGeometry {
            buffer,
            rank: spec.rank as usize,
            dims: spec.global_dim,
            strides: spec.global_stride_bytes,
            boxes: spec.box_dim,
            element_bytes,
        };
        maps.insert(param, geometry);
    }
    let (grid, cluster) = (launch.grid, launch.cluster);
    let along = |axis: usize| (0..grid[axis]).step_by(cluster[axis] as usize);
    let origins: Vec<[u32; 3]> =
        along(2).flat_map(|z| along(1).flat_map(move |y| along(0).map(move |x| [x, y, z]))).collect();
    let mut coverage = Coverage::new(&program, launch.smem_bytes);
    coverage.begin(std::iter::once((&launch, Vec::new())));
    coverage.pipelines.start(0);
    let mut tally = Tally::new(maps);
    let needless = AtomicBool::new(false);
    for origin in origins {
        let watch = Watch { left: &|_| (), needless: &needless };
        let run = Run { launch: &launch, index: 0, origin };
        Machine::run(&program, run, (&[], watch), &mut coverage, (None, Some(&mut tally)))?;
    }
    Ok(tally.work())
}

fn format_scratch_race(buf: usize, race: ScratchRace) -> String {
    match race {
        ScratchRace::CrossCluster(byte) => {
            format!("cross-cluster data race on byte {byte} of scratch buffer {buf}")
        }
        ScratchRace::DuplicateWrite(byte) => {
            format!("duplicate write race on byte {byte} of scratch buffer {buf}")
        }
    }
}

/// Whether `abi` is a closed, static-grid launch (fixed grid on all axes, fixed scalars, no free
/// operand/result dims) producing a non-commuting scratch buffer. Such launches admit one shape and
/// are verified exhaustively across all clusters (with `Followers` replay, `strict_unwritten`, and
/// both cross-cluster and intra-cluster write-once race checks) instead of affine slab matching.
fn closed_static_noncommuting_producer(
    program: &Program<'_>,
    launch: &Launch,
    abi: &FormalKernelAbi,
    scratch_base: usize,
) -> bool {
    let has_open_abi = matches!(
        abi_wide_scope(abi, launch.grid),
        AffineScope::AbiWide { fixed_axes, fixed_params, .. }
            if fixed_axes.contains(&false) || fixed_params.contains(&false)
    );
    if has_open_abi || !free_dims(abi).is_empty() {
        return false;
    }
    scratch_targets(abi, scratch_base, false).into_iter().any(|t| {
        let spec = &abi.scratch_specs[t.scratch];
        spec.writes_output && !is_commuting_scratch(program, launch, spec, t.buffer)
    })
}

/// Verifies scratch safety, natural alignment, cross-cluster race freedom (write-write and
/// read-write), and (for uninitialized producer scratches) complete coverage for a concrete
/// bound launch. Uses exhaustive simulation for `<= FULL_SCRATCH_CLUSTERS` clusters and exact
/// symbolic per-store affine verification for larger grids.
pub fn verify_launch_scratch_coverage(
    kernel: &PtxKernel,
    abi: &FormalKernelAbi,
    target_sm: TargetSm,
    args: &[BufferContract],
    rets: &[BufferContract],
    free_scalars: &[KernelParamBinding],
) -> Result<(), String> {
    if abi.scratch_specs.is_empty() {
        return Ok(());
    }
    let scratch_base = args.len() + rets.len();
    let targets = scratch_targets(abi, scratch_base, false);
    let stmts = kernel.body.stmts()?;
    let program = Program::lower(stmts)?;
    let certified = abi
        .eval_launch(target_sm, args, rets, free_scalars, None)
        .map_err(|e| format!("concrete scratch launch certification failed: {e}"))?;
    let mut launch = build_launch(kernel, abi, target_sm, args, rets, &certified, None, 0)?;
    let grid = launch.grid;
    let cluster = launch.cluster;
    let total_clusters = u64::from(grid[0] / cluster[0])
        * u64::from(grid[1] / cluster[1])
        * u64::from(grid[2] / cluster[2]);
    let mut commuting = Vec::new();
    let mut other = Vec::new();
    for mut target in targets {
        let spec = &abi.scratch_specs[target.scratch];
        let is_commuting = is_commuting_scratch(&program, &launch, spec, target.buffer);
        target.commuting_reductions = is_commuting;
        if is_commuting {
            commuting.push(target);
        } else {
            other.push(target);
        }
    }
    let check_aligns =
        |checked: &[ScratchTarget], aligns: &std::collections::HashMap<usize, u32>| -> Result<(), String> {
            for target in checked {
                if let Some(&need) = aligns.get(&target.buffer) {
                    let certified_align = u32::from(
                        abi.starts.scratches.get(target.scratch).copied().unwrap_or(0),
                    )
                    .max(abi.scratch_specs[target.scratch].min_align);
                    if need > certified_align {
                        return Err(format!(
                            "scratch {} requires {need}-byte alignment, exceeding ABI alignment {certified_align}",
                            target.scratch
                        ));
                    }
                }
            }
            Ok(())
        };
    if !commuting.is_empty() {
        let aligns = match verify_affine_scratch_coverage_classified(
            &program,
            &launch,
            &commuting,
            &AffineScope::Concrete,
        ) {
            Ok(aligns) => aligns,
            Err(AffineError::Defect(why)) => return Err(why),
            Err(AffineError::Unproven(_)) => verify_reduction_bounds_sound(
                &program,
                &launch,
                &commuting,
                &AffineScope::Concrete,
                abi,
            )?,
        };
        check_aligns(&commuting, &aligns)?;
    }
    if other.is_empty() {
        return Ok(());
    }
    if total_clusters <= u64::from(FULL_SCRATCH_CLUSTERS)
        || closed_static_noncommuting_producer(&program, &launch, abi, scratch_base)
    {
        launch.track_scratch_races = other.iter().any(|t| abi.scratch_specs[t.scratch].writes_output);
        let mut origins = Vec::with_capacity(total_clusters as usize);
        for z in 0..(grid[2] / cluster[2]) {
            for y in 0..(grid[1] / cluster[1]) {
                for x in 0..(grid[0] / cluster[0]) {
                    origins.push([x * cluster[0], y * cluster[1], z * cluster[2]]);
                }
            }
        }
        let mut coverage = Coverage::new(&program, launch.smem_bytes);
        let owed: Vec<usize> =
            other.iter().filter(|t| t.must_cover).map(|t| t.buffer).collect();
        coverage.begin(std::iter::once((&launch, owed)));
        let runs: Vec<Run<'_>> = origins
            .iter()
            .map(|&origin| Run { launch: &launch, index: 0, origin })
            .collect();
        if let Some((_, why)) = Queue::run(&program, &runs, 0, &mut coverage) {
            return Err(why);
        }
        coverage.end(0);
        if let Some((buf, race)) = coverage.scratch_race(0) {
            return Err(format_scratch_race(buf, race));
        }
        for target in &other {
            if target.must_cover
                && let Some(byte) = coverage.strict_unwritten(0, target.buffer)
            {
                return Err(format!(
                    "nothing writes byte {byte} of scratch {}",
                    target.scratch
                ));
            }
        }
        Ok(())
    } else {
        let aligns =
            verify_affine_scratch_coverage(&program, &launch, &other, &AffineScope::Concrete)?;
        check_aligns(&other, &aligns)?;
        Ok(())
    }
}

/// Clusters to run, and the threads that do.
struct Queue<'r, 'l> {
    program: &'r Program<'l>,
    runs: &'r [Run<'l>],
    /// Clusters the audit had before these.
    before: usize,
    /// What threads that join later start from: a coverage of the same launches that saw nothing.
    blank: Coverage,
    /// For each cluster, whether it ran, or one that does the same.
    done: Vec<AtomicBool>,
    left: Mutex<Left>,
    /// Told when there may be more to run, or nothing.
    changed: Condvar,
}

struct Left {
    /// For each cluster, whether a thread runs it, and how many of those that others run it follows so far.
    led: Vec<bool>,
    followed: Vec<usize>,
    /// Those that follow one which others left again and again. They may too, so there is reason to run them.
    doubted: Vec<bool>,
    /// The first that failed so far, and why. Nothing after it matters, and what is before it may fail earlier.
    failed: Option<(usize, String)>,
    /// How many more threads may start, and how many have nothing to do.
    threads: usize,
    idle: usize,
    /// What the threads that are done saw.
    seen: Vec<Coverage>,
}

/// The clusters that follow the one a thread runs, a bit of `on` each.
struct Led<'q, 'r, 'l> {
    queue: &'q Queue<'r, 'l>,
    runs: Vec<usize>,
    on: Cell<u64>,
    /// Whether some have left.
    parted: Cell<bool>,
}

impl Led<'_, '_, '_> {
    /// Notes in `left` that those of `gone` follow no longer.
    fn let_go(&self, gone: u64, left: &mut Left) {
        let gone = gone & self.on.replace(self.on.get() & !gone);
        let runs = self.runs.iter().enumerate().filter(|(bit, _)| gone >> bit & 1 == 1);
        runs.for_each(|(_, run)| left.followed[*run] -= 1);
    }

    /// Notes in `left` that those of `gone` did something else.
    fn part(&self, gone: u64, left: &mut Left) {
        self.let_go(gone, left);
        if self.parted.replace(true) {
            let runs = self.runs.iter().enumerate().filter(|(bit, _)| self.on.get() >> bit & 1 == 1);
            runs.for_each(|(_, run)| left.doubted[*run] = true);
        }
    }
}

impl Drop for Led<'_, '_, '_> {
    /// However the run ends, nobody waits for it any more.
    fn drop(&mut self) {
        self.let_go(u64::MAX, &mut self.queue.left());
        self.queue.changed.notify_all();
    }
}

impl<'r, 'l> Queue<'r, 'l> {
    fn left(&self) -> MutexGuard<'_, Left> {
        self.left.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `runs` and notes in `coverage` what they do; the first that fails, if one does. Which thread runs which
    /// cluster changes neither: of those that do the same the first is always one that runs.
    fn run(
        program: &'r Program<'l>,
        runs: &'r [Run<'l>],
        before: usize,
        coverage: &mut Coverage,
    ) -> Option<(usize, String)> {
        let left = Left {
            led: vec![false; runs.len()],
            followed: vec![0; runs.len()],
            doubted: vec![false; runs.len()],
            failed: None,
            threads: thread::available_parallelism().map_or(1, NonZero::get) - 1,
            idle: 0,
            seen: Vec::new(),
        };
        let queue = Queue {
            program,
            runs,
            before,
            blank: coverage.apart(),
            done: runs.iter().map(|_| AtomicBool::new(false)).collect(),
            left: Mutex::new(left),
            changed: Condvar::new(),
        };
        thread::scope(|scope| queue.work(scope, coverage));
        let left = queue.left.into_inner().unwrap_or_else(PoisonError::into_inner);
        left.seen.into_iter().for_each(|other| coverage.add(other));
        left.failed
    }

    /// The clusters that nobody runs and that no other stands for yet.
    fn open<'q>(&'q self, left: &'q Left) -> impl Iterator<Item = usize> + 'q {
        let end = left.failed.as_ref().map_or(self.runs.len(), |(run, _)| *run);
        (0..end).filter(|run| !left.led[*run] && !self.done[*run].load(Ordering::Relaxed))
    }

    /// Those of them worth running now, the most promising first: those that follow none, then those that may stop.
    fn worthwhile<'q>(&'q self, left: &'q Left) -> impl Iterator<Item = usize> + 'q {
        let follows = move |run: &usize| left.followed[*run] > 0;
        let alone = self.open(left).filter(move |run| !follows(run));
        // A translated scratch footprint belongs to exactly one cluster.
        // Never count a speculative rerun as a second writer of its bytes.
        alone.chain(self.open(left).filter(move |run| {
            follows(run) && left.doubted[*run] && !self.runs[*run].launch.track_scratch_races
        }))
    }

    /// Starts a thread for each cluster worth running, as far as there are any.
    fn start<'scope, 'env: 'scope>(&'env self, scope: &'scope Scope<'scope, 'env>, mut left: MutexGuard<'_, Left>) {
        let more = self.worthwhile(&left).count().saturating_sub(left.idle).min(left.threads);
        left.threads -= more;
        drop(left);
        self.changed.notify_all();
        for _ in 0..more {
            scope.spawn(move || {
                let mut coverage = self.blank.apart();
                self.work(scope, &mut coverage);
                self.left().seen.push(coverage);
            });
        }
    }

    /// Runs clusters until none is left, each with those that do the same.
    fn work<'scope, 'env: 'scope>(&'env self, scope: &'scope Scope<'scope, 'env>, coverage: &mut Coverage) {
        loop {
            let mut left = self.left();
            let first = loop {
                if let Some(first) = self.worthwhile(&left).next() {
                    break first;
                }
                if self.open(&left).next().is_none() {
                    return;
                }
                left.idle += 1;
                left = self.changed.wait(left).unwrap_or_else(PoisonError::into_inner);
                left.idle -= 1;
            };
            left.led[first] = true;
            let others: Vec<usize> = self.open(&left)
                .filter(|&run| run > first && (left.followed[run] == 0 || !self.runs[run].launch.track_scratch_races))
                .take(u64::BITS as usize)
                .collect();
            for run in &others {
                left.followed[*run] += 1;
                left.doubted[*run] = false;
            }
            let on = others.iter().fold(0, |all, _| all << 1 | 1);
            let led = Led { queue: self, runs: others, on: Cell::new(on), parted: Cell::new(false) };
            self.start(scope, left);

            let followers: Vec<Run<'_>> = led.runs.iter().map(|run| self.runs[*run]).collect();
            let let_go = |gone: u64| {
                let mut left = self.left();
                led.part(gone, &mut left);
                self.start(scope, left);
            };
            coverage.pipelines.start(self.before + first);
            let watch = Watch { left: &let_go, needless: &self.done[first] };
            match Machine::run(self.program, self.runs[first], (&followers, watch), coverage, (None, None)) {
                Ok(Some(same)) => {
                    let same = led.runs.iter().enumerate().filter(|(bit, _)| same >> bit & 1 == 1);
                    same.for_each(|(_, run)| self.done[*run].store(true, Ordering::Relaxed));
                    self.done[first].store(true, Ordering::Relaxed);
                }
                Ok(None) => {}
                Err(why) => {
                    let mut left = self.left();
                    if left.failed.as_ref().is_none_or(|(run, _)| first < *run) {
                        left.failed = Some((first, why));
                    }
                }
            }
        }
    }
}

struct Audit<'a> {
    kernel: &'a PtxKernel,
    abi: &'a FormalKernelAbi,
    facts: NvidiaTargetFacts,
    /// `GeneratedKernel::turns` of the kernel.
    turns: u64,
    program: &'a Program<'a>,
    free: Vec<FreeDim>,
    coverage: Coverage,
    launches: usize,
    /// Clusters in them that were to be run.
    clusters: usize,
    /// Those run again at moved starts (`starts`).
    moved_clusters: Cell<usize>,
    /// Launches tried so far.
    seen: HashSet<Tried>,
    /// For each buffer, whether the kernel does anything with its address but read and write there.
    looks: Vec<bool>,
    /// Those that ran, in the order of [`Coverage::moves`], if the kernel looks at an address: some run again.
    audited: Vec<Planned>,
    /// Per scratch index, whether at least one full-grid audited launch proved full unconditional coverage.
    checked_scratches: Vec<bool>,
}

impl Audit<'_> {
    fn sweep(&mut self) -> Result<Vec<Defect>, String> {
        let dims = self.free.len();
        let mut shapes = vec![
            (vec![Extent::Least; dims], Values::Ordinary),
            (vec![Extent::Whole(1); dims], Values::Ordinary),
            (vec![Extent::Tiles(2); dims], Values::All),
        ];
        let (gridded, looped): (Vec<usize>, Vec<usize>) =
            (0..dims).partition(|&i| self.free[i].in_grid);
        let has_uninit_producer_scratch = self
            .abi
            .scratch_specs
            .iter()
            .any(|s| s.writes_output && !s.needs_initialized);
        for &i in &gridded {
            let mut shape = vec![Extent::Whole(1); dims];
            shape[i] = Extent::Tiles(2);
            shapes.push((shape, Values::Ordinary));
            if has_uninit_producer_scratch {
                for count in [8u64, u64::from(FULL_SCRATCH_CLUSTERS) + 1] {
                    let mut wide = vec![Extent::Whole(1); dims];
                    wide[i] = Extent::Whole(count);
                    shapes.push((wide, Values::Ordinary));
                }
            }
        }
        self.run_shapes(&shapes)?;
        if self.missed().is_some() {
            let mut clamped_shapes = Vec::new();
            for &i in &gridded {
                if let Some(past_cap) = self.free[i].clamp_extent {
                    let mut shape = vec![Extent::Whole(1); dims];
                    shape[i] = Extent::Elements(past_cap);
                    clamped_shapes.push((shape, Values::Ordinary));
                }
            }
            if !clamped_shapes.is_empty() {
                self.run_shapes(&clamped_shapes)?;
            }
        }
        let turns = &self.kernel.body.samples.turns;
        if !turns.is_empty() && self.missed().is_some() {
            let mut shape = vec![Extent::Whole(1); dims];
            for &(arg, dim, elements) in turns {
                if let Some(i) = self.free.iter().position(|d| d.at == arg_dim(arg, dim)) {
                    shape[i] = Extent::Elements(elements);
                }
            }
            self.run_shapes(&[(shape, Values::Ordinary)])?;
        }
        if let Some(walk) = self.kernel.body.samples.walk
            && (self.missed().is_some() || !self.coverage.pipelines.turned_over())
        {
            let mut long = vec![Extent::Whole(1); dims];
            for &(arg, dim, elements) in turns {
                if let Some(i) = self.free.iter().position(|d| d.at == arg_dim(arg, dim)) {
                    long[i] = Extent::Elements(elements);
                }
            }
            for (arg, size) in std::iter::once((walk.arg, walk.elements))
                .chain(walk.bits.map(|arg| (arg, u64::from(walk.keys.div_ceil(32)))))
            {
                let Some(i) = self.free.iter().position(|dim| dim.at == arg_dim(arg, 1)) else {
                    return Err(format!("walk extent does not name a free dimension: {walk:?}"));
                };
                long[i] = Extent::Elements(size);
            }
            self.run_shapes(&[(long, Values::Walk(walk))])?;
        }
        // A grid the ABI fixes shares out any number of tiles, one CTA taking every `ctas`-th.
        let fixed = |rule: &GridDimRule| match rule {
            GridDimRule::Fixed(ctas) => u64::from(*ctas),
            _ => 1,
        };
        let ctas: u64 = self.abi.grid_rules.iter().map(fixed).product();
        let cluster_ctas: u64 = self.abi.required_cluster.iter().map(|&c| u64::from(c.max(1))).product();
        let clusters = ctas.div_ceil(cluster_ctas);
        // Phases completed at the previous length, until that stops growing or parities repeated.
        let mut growing = Vec::new();
        let mut tile_dims = Vec::new();
        let mut step_dims = Vec::new();
        for &i in &looped {
            let few = self.run_long(i, SHORT_RUNS[0])?;
            let more = self.run_long(i, SHORT_RUNS[1])?;
            // An extent that gives a tile no more steps gives the launch more tiles. Copies show steps, and so do barriers
            // where no CTA has had a second tile: a guessed one may be a single element.
            let waits_more = more.phases > few.phases || more.meetings > few.meetings;
            let free = self.free[i];
            let tiles = free.size(Extent::Tiles(SHORT_RUNS[1])).div_ceil(free.stated_tile().unwrap_or(1));
            if ctas > 1 && more.trip <= few.trip && (!waits_more || clusters < tiles) {
                tile_dims.push(i);
                // A tile only a multiple states may be many of it, as a guessed one may be many elements.
                let scale = if free.tile.is_some() || self.steers(free.at) { 1 } else { 64 };
                self.run_long(i, TILES_PER_CTA * clusters * scale)?;
            } else if more.trip > few.trip {
                step_dims.push(i);
            }
            let grows_phases = more.phases < REPEATED_PHASES && more.phases != few.phases;
            let grows_ring = !self.coverage.pipelines.turned_over() && more.trip > few.trip;
            if grows_phases || grows_ring {
                growing.push((i, more.phases, more.trip));
            }
        }
        // A fixed-grid persistent kernel whose TMA box is narrower than its tile (e.g. single-row A or an N-minor
        // swizzle atom) or whose split-K skips empty splits at 1 K-tile may not assign two non-empty tiles to any CTA
        // in the single-axis sweeps above. Give each tile axis enough boxes for `TILES_PER_CTA` full tiles per cluster
        // with non-trivial depth along the step axes whenever tensor memory has not yet turned over.
        // Order output-sizing non-offset axes first (smallest buffer footprint first) so growing a cheap result
        // dimension turns over TMEM immediately instead of allocating gigabytes on non-tiling or offset axes.
        if ctas > 1 && self.coverage.pipelines.idle_tmem() {
            let mut ordered = tile_dims.clone();
            ordered.sort_by_key(|&i| {
                let at = self.free[i].at;
                let is_offset_group = self.abi.arg_specs.iter().any(|spec| {
                    dtype_of(self.abi, spec).is_some_and(is_integer)
                        && spec.dims[..rank_of(spec)].iter().any(|rule| {
                            matches!(rule, DimConstraint::AddArgDim { arg, dim, .. } if arg_dim(*arg, *dim) == at)
                        })
                });
                let sizes_result = self.abi.ret_specs.iter().enumerate().any(|(ret, spec)| {
                    (0..rank_of(spec)).any(|dim| {
                        root_of(self.abi, DimRef { side: Side::Ret, buffer: ret, dim })
                            .is_some_and(|(root, _)| root == at)
                    })
                });
                let base_unit_bytes: u64 = self
                    .abi
                    .arg_specs
                    .iter()
                    .enumerate()
                    .filter(|&(arg, spec)| {
                        (0..rank_of(spec)).any(|dim| {
                            root_of(self.abi, arg_dim(arg as u8, dim as u8)).is_some_and(|(r, _)| r == at)
                        })
                    })
                    .map(|(_, spec)| {
                        let elem = dtype_of(self.abi, spec).map_or(4, BufferDType::element_bytes);
                        let fixed_other: u64 = spec.dims[..rank_of(spec)]
                            .iter()
                            .filter_map(|r| match *r {
                                DimConstraint::Fixed(v) | DimConstraint::LogicalFixed(v) => Some(v),
                                _ => None,
                            })
                            .product();
                        elem.saturating_mul(fixed_other.max(1))
                    })
                    .sum();
                (is_offset_group, !sizes_result, base_unit_bytes)
            });
            for i in ordered {
                if !self.coverage.pipelines.idle_tmem() {
                    break;
                }
                let box_elems = self.free[i].stated_tile().unwrap_or(UNKNOWN_TILE).max(1);
                let atom_mult = 256u64.div_ceil(box_elems);
                let mut shape = vec![Extent::Whole(1); self.free.len()];
                for &k in &step_dims {
                    shape[k] = Extent::Whole(LONG_RUNS[0]);
                }
                shape[i] = Extent::Tiles(TILES_PER_CTA * clusters * atom_mult);
                self.run_shapes(&[(shape, Values::Ordinary)])?;
            }
        }
        // A mask or the integer operands may leave a loop one step where the launches above ran it.
        'turn: for tiles in [SHORT_RUNS[1], LONG_RUNS[0], LONG_RUNS[1]] {
            for &i in &looped {
                if self.coverage.pipelines.turned_over() && self.missed().is_none() {
                    break 'turn;
                }
                // The longest run is for loops whose tile is a guess, as it may be many times that, and for rings too deep
                // for the runs before it to turn over (a stage refilled past them runs in none of those).
                let deep = self.coverage.pipelines.may_outrun(LONG_RUNS[0]);
                if tiles == LONG_RUNS[1] && self.free[i].stated_tile().is_some() && !deep {
                    continue;
                }
                self.run_windowed(i, tiles)?;
            }
        }
        for tiles in LONG_RUNS {
            // A synchronizing instruction no launch ran yet, or a ring none turned over, takes these runs along every
            // looped dimension: the windows above give a grouped kernel's uniform offsets no rows, and a guessed tile
            // may give its tiles a step or two in the runs before.
            if self.missed().is_some() || !self.coverage.pipelines.turned_over() {
                growing = looped.iter().map(|&i| (i, 0, 0)).collect();
            }
            let mut still = Vec::new();
            for (i, phases, trip) in growing {
                if phases >= REPEATED_PHASES
                    && self.coverage.pipelines.turned_over()
                    && self.missed().is_none()
                {
                    continue;
                }
                let reached = self.run_long(i, tiles)?;
                let need_phases = reached.phases < REPEATED_PHASES && reached.phases != phases;
                let need_turns = !self.coverage.pipelines.turned_over() && reached.trip > trip;
                if need_phases || need_turns {
                    still.push((i, reached.phases, reached.trip));
                }
            }
            growing = still;
        }
        if self.missed().is_some() {
            self.run_along(&shapes)?;
        }
        if self.launches == 0 {
            return Err("no launch satisfies the kernel's own ABI".into());
        }
        if let Some(pc) = self.missed() {
            return Err(format!("{} ran in none of {} audited launches", self.program.place(pc), self.launches));
        }
        for (s, spec) in self.abi.scratch_specs.iter().enumerate() {
            if spec.writes_output && !spec.needs_initialized && !self.checked_scratches[s] {
                return Err(format!(
                    "uninitialized producer scratch {s} had no full-grid audited launch to prove coverage"
                ));
            }
        }
        let text = |pc| self.program.text(pc);
        Ok(self.coverage.pipelines.defects(self.abi.smem_bytes, self.facts.max_smem_bytes, text))
    }

    /// Whether a kernel goes through `at` an element at a time: through an integer operand, or through groups, which one
    /// of offsets tells apart.
    fn steers(&self, at: DimRef) -> bool {
        let integers = |spec: &FormalBufferSpec| dtype_of(self.abi, spec).is_some_and(is_integer);
        let offsets = |rule: DimConstraint| {
            matches!(rule, DimConstraint::AddArgDim { arg, dim, .. } if arg_dim(arg, dim) == at)
        };
        integers(spec_of(self.abi, at))
            || self.abi.arg_specs.iter().any(|spec| {
                integers(spec)
                    && (0..rank_of(spec))
                        .filter_map(|dim| effective_dim_rule(spec, dim as u8))
                        .any(offsets)
            })
    }

    /// Launches with `tiles` tiles along the free dimension `i` and one along the others; how far they got.
    fn run_long(&mut self, i: usize, tiles: u64) -> Result<Rounds, String> {
        let mut shape = vec![Extent::Whole(1); self.free.len()];
        shape[i] = Extent::Tiles(tiles);
        self.run_shapes(&[(shape.clone(), Values::Ordinary)])?;
        let mut rounds = self.coverage.rounds;
        // Some kernels copy rows of whole vectors another way than others.
        if self.missed().is_some() {
            shape[i] = Extent::Whole(tiles);
            self.run_shapes(&[(shape, Values::Ordinary)])?;
            rounds = rounds.most(self.coverage.rounds);
        }
        Ok(rounds)
    }

    /// Launches with `tiles` tiles along the looped dimension `i` and as many elements along the grid, so that
    /// the last CTAs reach far into a window that grows with their place. A short window is only whole there if
    /// the last tile is.
    fn run_windowed(&mut self, i: usize, tiles: u64) -> Result<(), String> {
        // Pure integer/bitmask axis (e.g. `spans.bits` `key_words`): lives on an integer operand
        // and does not size any non-integer operand or result (unlike `offsets[G+1]` which sizes
        // grouped GEMM's `G` axis on weights/outputs).
        let is_bitmask_companion = |at: DimRef| {
            dtype_of(self.abi, spec_of(self.abi, at)).is_some_and(is_integer)
                && !all_dims(self.abi).any(|(other, _)| {
                    !dtype_of(self.abi, spec_of(self.abi, other)).is_some_and(is_integer)
                        && root_of(self.abi, other).is_some_and(|(root, _)| root == at)
                })
        };
        let int_args: Vec<&FormalBufferSpec> = self
            .abi
            .arg_specs
            .iter()
            .filter(|s| dtype_of(self.abi, s).is_some_and(is_integer))
            .collect();
        let single_offset_arg = int_args.len() == 1
            && int_args[0].dims[..rank_of(int_args[0])]
                .iter()
                .any(|rule| matches!(rule, DimConstraint::AddArgDim { .. }));
        let has_grid_window = self
            .free
            .iter()
            .enumerate()
            .any(|(j, dim)| j != i && dim.tile.is_some_and(|tile| dim.in_grid && tile > 1));
        let has_int_companion = self
            .free
            .iter()
            .enumerate()
            .any(|(j, dim)| j != i && !dim.in_grid && dim.tile.is_none() && is_bitmask_companion(dim.at));
        // A single `AddArgDim` offsets operand (`offsets[G + 1]`) under `Values::Uniform` has no
        // `Raised` pair and sets every offset equal (zero rows per group); non-offset single
        // integer operands such as `kv_lens[B]` still need `Integers::LARGEST` to reach ring refills.
        if single_offset_arg && !has_grid_window && !has_int_companion {
            return Ok(());
        }
        for extent in [Extent::Tiles(tiles), Extent::Whole(tiles)] {
            let mut shape = vec![Extent::Whole(1); self.free.len()];
            shape[i] = extent;
            let reach = self.free[i].size(extent);
            let mut grew_companion = false;
            for (j, (dim, ext)) in self.free.iter().zip(&mut shape).enumerate() {
                if j == i {
                    continue;
                }
                // A grid axis of single elements counts batches or heads, not positions.
                if let Some(tile) = dim.tile.filter(|tile| dim.in_grid && *tile > 1) {
                    *ext = Extent::Whole(reach.div_ceil(tile * dim.cluster_tiles));
                }
            }
            self.run_shapes(&[(shape.clone(), Values::Uniform)])?;
            if self.missed().is_some() || !self.coverage.pipelines.turned_over() {
                for (j, (dim, ext)) in self.free.iter().zip(&mut shape).enumerate() {
                    if j != i && !dim.in_grid && dim.tile.is_none() && is_bitmask_companion(dim.at) {
                        // Grow companion integer/bitmask axes (e.g. `key_words` for `spans.bits`)
                        // alongside the walked loop so tiles past word 0 are audited too.
                        *ext = Extent::Whole(reach.div_ceil(16).max(tiles));
                        grew_companion = true;
                    }
                }
                if grew_companion {
                    self.run_shapes(&[(shape, Values::Uniform)])?;
                }
            }
            if self.missed().is_none() && self.coverage.pipelines.turned_over() {
                break;
            }
        }
        Ok(())
    }

    /// A synchronizing instruction no launch has run yet.
    fn missed(&self) -> Option<usize> {
        self.program.protocol_ops().find(|&pc| !self.coverage.executed[pc])
    }

    /// Audits the launches of `shapes`, which do not depend on what any of them shows.
    fn run_shapes(&mut self, shapes: &[(Vec<Extent>, Values)]) -> Result<(), String> {
        let mut planned = Vec::new();
        let plans =
            shapes.iter().try_for_each(|(shape, values)| self.plan_shape(shape, *values, None, &mut planned));
        self.run_planned(planned)?;
        plans
    }

    /// A synchronizing instruction a program reaches by its place along an axis the sampled clusters pass over (a
    /// conv piece's head sums, its piece its channel block's): the launches of `shapes` with every cluster along one
    /// axis and the other axes' first, an axis at a time, the one of fewest clusters first, until each has run.
    fn run_along(&mut self, shapes: &[(Vec<Extent>, Values)]) -> Result<(), String> {
        let mut sweeps = Vec::new();
        for axis in 0..3 {
            let mut planned = Vec::new();
            for (shape, _) in shapes {
                self.plan_shape(shape, Values::Ordinary, Some(axis), &mut planned)?;
            }
            sweeps.push(planned);
        }
        sweeps.sort_by_key(|planned| planned.iter().map(|plan| plan.origins.len()).sum::<usize>());
        for planned in sweeps {
            if self.missed().is_none() {
                break;
            }
            self.run_planned(planned)?;
        }
        Ok(())
    }

    /// Runs `planned` and keeps what its launches proved.
    fn run_planned(&mut self, planned: Vec<Planned>) -> Result<(), String> {
        self.launches += planned.len();
        audit_dump::batch("sweep")?;
        let ran = Self::run((self.program, self.abi), &planned, self.clusters, &mut self.coverage);
        audit_dump::verdict(&ran)?;
        self.clusters += ran?;
        for plan in &planned {
            for (target, _) in &plan.owes {
                if let OwedTarget::Scratch(s) = *target {
                    self.checked_scratches[s] = true;
                }
            }
            for target in &plan.affine_scratches {
                if target.must_cover {
                    self.checked_scratches[target.scratch] = true;
                }
            }
        }
        if self.looks.contains(&true) {
            self.audited.extend(planned);
        }
        Ok(())
    }

    /// Runs the clusters of `planned`, before which there were `before`: those that do the same as one, and those that
    /// differ at the same time. How many they are.
    fn run(
        (program, abi): (&Program<'_>, &FormalKernelAbi),
        planned: &[Planned],
        before: usize,
        coverage: &mut Coverage,
    ) -> Result<usize, String> {
        let owed = |plan: &Planned| plan.owes.iter().map(|(_, buffer)| *buffer).collect();
        coverage.begin(planned.iter().map(|plan| (&plan.launch, owed(plan))));
        // Stealing CTAs also run with tiles left to take, which none of the others has.
        let stealing: Vec<Option<Launch>> = planned
            .iter()
            .map(|Planned { launch, origins, .. }| {
                (program.steals_tiles && origins.len() > 1).then(|| Launch {
                    pending_tiles: origins.iter().skip(1).copied().take(TILES_PER_CTA as usize).collect(),
                    ..launch.clone()
                })
            })
            .collect();
        let mut runs: Vec<Run<'_>> = Vec::new();
        for (index, (Planned { launch, origins, .. }, stealing)) in planned.iter().zip(&stealing).enumerate() {
            let steals = stealing.iter().map(|launch| Run { launch, index, origin: origins[0] });
            let mut clusters = origins.iter().map(|&origin| Run { launch, index, origin });
            runs.extend(clusters.next().into_iter().chain(steals).chain(clusters));
        }
        audit_dump::runs(&runs)?;
        let failed = Queue::run(program, &runs, before, coverage);
        // Launches are judged in their order, whichever ended first.
        type AbiWideRedKey = (
            [bool; 3],
            [u64; 3],
            [u32; 3],
            [u32; 3],
            [u32; 3],
            Vec<(u8, u64, u64)>,
            Vec<(usize, usize, bool, bool, bool)>,
        );
        let mut proven_abi_wide_red: BTreeMap<AbiWideRedKey, Vec<(usize, u32)>> = BTreeMap::new();
        for (index, plan) in planned.iter().enumerate() {
            let describe = |why: String| format!("{}: {why}", plan.about);
            if let Some((_, why)) = failed.as_ref().filter(|(run, _)| runs[*run].index == index) {
                return Err(describe(why.clone()));
            }
            coverage.end(index);
            if let Some((buf, race)) = coverage.scratch_race(index) {
                return Err(describe(format_scratch_race(buf, race)));
            }
            for (target, buffer) in &plan.owes {
                let missing = match target {
                    OwedTarget::Result(_) => coverage.unwritten(index, *buffer),
                    OwedTarget::Scratch(_) => coverage.strict_unwritten(index, *buffer),
                };
                if let Some(byte) = missing {
                    return Err(match target {
                        OwedTarget::Result(ret) => {
                            describe(format!("nothing writes byte {byte} of result {ret}"))
                        }
                        OwedTarget::Scratch(s) => {
                            describe(format!("nothing writes byte {byte} of scratch {s}"))
                        }
                    });
                }
            }
            if !plan.affine_scratches.is_empty() {
                let (accum, other): (Vec<ScratchTarget>, Vec<ScratchTarget>) = plan
                    .affine_scratches
                    .iter()
                    .copied()
                    .partition(|t| t.commuting_reductions && plan.accum_scratches.contains(&t.scratch));
                if !other.is_empty() {
                    let aligns = verify_affine_scratch_coverage(
                        program,
                        &plan.launch,
                        &other,
                        &plan.affine_scope,
                    )
                    .map_err(describe)?;
                    for (buf, align) in aligns {
                        coverage.note_need(buf, align);
                    }
                }
                if !accum.is_empty() {
                    let abi_key = match &plan.affine_scope {
                        AffineScope::AbiWide { fixed_axes, max_counts, fixed_params } => {
                            let fixed_grid = std::array::from_fn(|a| {
                                if fixed_axes[a] { plan.launch.grid[a] } else { 0 }
                            });
                            let params_key: Vec<(u8, u64, u64)> = plan
                                .launch
                                .params
                                .iter()
                                .enumerate()
                                .map(|(idx, (_, v))| match v {
                                    ParamValue::Buffer { buffer, offset } => {
                                        (0, *buffer as u64, *offset)
                                    }
                                    ParamValue::Word(w)
                                        if fixed_params.get(idx).copied().unwrap_or(false) =>
                                    {
                                        (1, *w, 0)
                                    }
                                    ParamValue::Word(_) => (2, 0, 0),
                                    ParamValue::TensorMap(_, _) => (3, 0, 0),
                                })
                                .collect();
                            let accum_key: Vec<(usize, usize, bool, bool, bool)> = accum
                                .iter()
                                .map(|t| {
                                    (
                                        t.scratch,
                                        t.buffer,
                                        t.must_cover,
                                        t.commuting_reductions,
                                        plan.launch.buffers[t.buffer].writable,
                                    )
                                })
                                .collect();
                            Some((
                                *fixed_axes,
                                *max_counts,
                                fixed_grid,
                                plan.launch.block,
                                plan.launch.cluster,
                                params_key,
                                accum_key,
                            ))
                        }
                        AffineScope::Concrete => None,
                    };
                    if let Some(ref key) = abi_key
                        && let Some(cached) = proven_abi_wide_red.get(key)
                    {
                        for &(buf, align) in cached {
                            coverage.note_need(buf, align);
                        }
                        continue;
                    }
                    let aligns = match verify_affine_scratch_coverage_classified(
                        program,
                        &plan.launch,
                        &accum,
                        &plan.affine_scope,
                    ) {
                        Ok(aligns) => aligns,
                        Err(AffineError::Defect(why)) => return Err(describe(why)),
                        Err(AffineError::Unproven(_)) => {
                            verify_reduction_bounds_sound(
                                program,
                                &plan.launch,
                                &accum,
                                &plan.affine_scope,
                                abi,
                            )
                            .map_err(describe)?
                        }
                    };
                    if let Some(key) = abi_key {
                        proven_abi_wide_red
                            .insert(key, aligns.iter().map(|(&b, &a)| (b, a)).collect());
                    }
                    for (buf, align) in aligns {
                        coverage.note_need(buf, align);
                    }
                }
            }
        }
        Ok(runs.len())
    }

    /// The buffer that holds result `ret`: one that the ABI requires in place shares its operand's.
    fn storage(&self, ret: usize) -> usize {
        storage_slot(self.abi, ret)
    }

    /// For each buffer, whether the kernel does anything with its address but read and write there.
    fn looked_at(&self) -> Vec<bool> {
        let scratch_base = self.abi.arg_specs.len() + self.abi.ret_specs.len();
        let mut looks = vec![false; scratch_base + self.abi.scratch_specs.len()];
        let buffers: Vec<(&str, usize)> = (self.kernel.params.iter().zip(&self.abi.param_roles))
            .filter_map(|(param, role)| {
                let buffer = match *role {
                    FormalParamRole::DeviceArg(arg) => usize::from(arg),
                    FormalParamRole::DeviceRet(ret) => self.storage(ret.into()),
                    FormalParamRole::Scratch(s) => scratch_base + usize::from(s),
                    _ => return None,
                };
                Some((param.name.as_str(), buffer))
            })
            .collect();
        let names: Vec<&str> = buffers.iter().map(|(name, _)| *name).collect();
        for ((_, buffer), looked) in buffers.iter().zip(self.program.looks_at(&names)) {
            looks[*buffer] |= looked;
        }
        looks
    }

    /// The least bytes that each buffer has to start at a multiple of for the kernel to run.
    fn starts(&self) -> Result<BufferStarts, String> {
        let specs = self.abi.arg_specs.iter().chain(&self.abi.ret_specs);
        let element = |spec| dtype_of(self.abi, spec).map_or(1, |dtype| dtype.element_bytes() as u32);
        let mut elements: Vec<u32> = specs.map(element).collect();
        let scratch_base = elements.len();
        elements.extend(
            self.abi
                .scratch_specs
                .iter()
                .map(|s| s.min_align.min(128)),
        );
        let mut starts = elements.clone();
        for map in &self.abi.tma_expectations {
            let buffer = match self.abi.param_roles.get(usize::from(map.param_index)) {
                Some(FormalParamRole::TmaInput(arg)) => usize::from(*arg),
                Some(FormalParamRole::TmaOutput(ret)) => self.storage(usize::from(*ret)),
                _ => continue,
            };
            starts[buffer] = starts[buffer].max(map.interleave.required_addr_alignment() as u32);
        }
        // Where the kernel does not look at the address, the buffer needs what it moves at once. Where it does: the
        // launches in which it first and last moves more than an element.
        let mut wide = vec![BTreeSet::new(); starts.len()];
        for (&(buffer, _), moves) in &self.coverage.moves {
            if !self.looks[buffer] {
                starts[buffer] = starts[buffer].max(moves.bytes);
            } else if moves.bytes > elements[buffer] {
                wide[buffer].extend(moves.launches);
            }
        }
        for (&buffer, &need) in &self.coverage.needs {
            if buffer < starts.len() {
                starts[buffer] = starts[buffer].max(need);
            }
        }
        // Each alone starts past a multiple of 16 bytes, everywhere it may.
        let mut moved = Vec::new();
        for buffer in 0..starts.len() {
            for first in [8, 4, 2, 1].into_iter().filter(|first| *first >= starts[buffer]) {
                let mut firsts = vec![0; starts.len()];
                firsts[buffer] = first;
                moved.extend(wide[buffer].iter().map(|launch| self.moved(*launch, &firsts)));
            }
        }
        self.raise(&mut starts, &moved)?;
        // Then all together.
        let launches: BTreeSet<usize> = wide.into_iter().flatten().collect();
        let anywhere = |starts: &[u32]| (0..starts.len()).filter(|i| self.looks[*i] && starts[*i] < 16).count();
        while anywhere(&starts) > 1 {
            let firsts: Vec<u32> = starts.iter().map(|start| start % 16).collect();
            let moved: Vec<Planned> = launches.iter().map(|launch| self.moved(*launch, &firsts)).collect();
            if !self.raise(&mut starts, &moved)? {
                break;
            }
        }
        let start = |buffer: usize| starts[buffer] as u8;
        Ok(BufferStarts {
            args: (0..self.abi.arg_specs.len()).map(start).collect(),
            rets: (0..self.abi.ret_specs.len()).map(|ret| start(self.storage(ret))).collect(),
            scratches: (0..self.abi.scratch_specs.len())
                .map(|s| start(scratch_base + s))
                .collect(),
        })
    }

    /// A logical tile may have several CTA roles. Sample all of them at
    /// both ends: for a causal walk the first tile can take many steps
    /// while its last takes just one. Each cluster covers `stride` CTAs.
    fn samples(&self, axis: usize, stride: u32, count: u32, per_axis: u32) -> (u32, u32) {
        let extra = if axis == 0 { self.kernel.body.samples.extra_x_roles } else { 0 };
        let roles = 1 + extra / stride;
        ((per_axis - 1).max(roles).min(count), count.saturating_sub(roles))
    }

    /// Launch `index` of those audited, with buffers that start `firsts` bytes past a multiple of 16.
    fn moved(&self, index: usize, firsts: &[u32]) -> Planned {
        let mut plan = self.audited[index].clone();
        for (buffer, first) in plan.launch.buffers.iter_mut().zip(firsts) {
            buffer.first = u64::from(*first);
        }
        // What a buffer's start decides, it decides alike in every cluster but the first few and the last, which may
        // take part of a tile: those of a launch that ran every cluster along an axis, which showed its results whole.
        // Clusters that may share scratch all run, as some may read what others write; where the audit tracked their
        // scratch, it showed that none reads or writes what another wrote, and so the few run alone.
        let (grid, cluster) = (plan.launch.grid, plan.launch.cluster);
        let sampled = |origin: &[u32; 3]| {
            (0..3).all(|axis| {
                let (nth, count) = (origin[axis] / cluster[axis], grid[axis] / cluster[axis]);
                let (first, last) = self.samples(axis, cluster[axis], count, CLUSTERS_PER_AXIS);
                nth < first || nth >= last
                    || (axis == 0 && self.kernel.body.samples.fold_blocks.binary_search(&origin[0]).is_ok())
            })
        };
        let apart = self.abi.scratch_specs.is_empty() || plan.launch.track_scratch_races;
        if apart && !plan.origins.iter().all(sampled) {
            plan.origins.retain(sampled);
            plan.owes.clear();
        }
        plan.about = format!("{}, buffers {firsts:?} bytes past a multiple of 16", plan.about);
        plan
    }

    /// Runs `moved`, and raises `starts` to what the kernel then needs. Whether any needs more.
    fn raise(&self, starts: &mut [u32], moved: &[Planned]) -> Result<bool, String> {
        let mut coverage = Coverage::new(self.program, self.abi.smem_bytes);
        audit_dump::batch("alignment")?;
        let ran = Self::run((self.program, self.abi), moved, 0, &mut coverage);
        audit_dump::verdict(&ran)?;
        self.moved_clusters.set(self.moved_clusters.get() + ran?);
        let moves = coverage.moves.iter().map(|((buffer, _), moves)| (*buffer, moves.bytes));
        let needs = moves.filter(|(buffer, _)| !self.looks[*buffer]).chain(coverage.needs);
        let mut raised = false;
        for (buffer, need) in needs {
            raised |= need > starts[buffer];
            starts[buffer] = starts[buffer].max(need);
        }
        Ok(raised)
    }

    /// Adds the launches of one shape to `planned`: its sampled clusters, or with `along` its ordinary contents'
    /// launch of every cluster along that axis (`Clusters::Along`).
    fn plan_shape(
        &mut self,
        shape: &[Extent],
        values: Values,
        along: Option<usize>,
        planned: &mut Vec<Planned>,
    ) -> Result<(), String> {
        let sizes: Vec<(DimRef, u64)> = self
            .free
            .iter()
            .zip(shape)
            .map(|(dim, extent)| (dim.at, dim.size(*extent)))
            .collect();
        let Some([args, rets]) = solve(self.abi, &sizes) else {
            return Ok(());
        };
        let contracts = |specs: &[FormalBufferSpec], dims: Vec<[u64; 5]>| {
            specs
                .iter()
                .zip(dims)
                .map(|(spec, dims)| {
                    let rank = rank_of(spec) as u8;
                    Some(BufferContract { dtype: dtype_of(self.abi, spec)?, rank, dims })
                })
                .collect::<Option<Vec<_>>>()
        };
        let (Some(args), Some(rets)) = (
            contracts(&self.abi.arg_specs, args),
            contracts(&self.abi.ret_specs, rets),
        ) else {
            return Err("a buffer rule names no storage type".into());
        };
        let ends: BTreeSet<u64> = args
            .iter()
            .flat_map(|arg| arg.dims.into_iter().take(arg.rank.into()))
            .collect();
        let split = |end: u64| Integers::Each(Pattern::Split { end });
        let integer_operands = steering_count(self.kernel, self.abi, &args);
        let steered = integer_operands > 0;
        let most = ends.last().copied().unwrap_or(0);
        // Bounds in two operands hold elements only where the operands differ; one integer operand has nothing to raise.
        let raised = (integer_operands > 1).then_some(Integers::Raised);
        let raised_indexed = (integer_operands > 2).then_some(Integers::RaisedIndexed);
        let limit_before_offset = (integer_operands > 1).then(|| Integers::OnlyRaised(integer_operands - 2));
        let contents = match (steered, values) {
            (false, _) => vec![Integers::ZERO],
            (true, Values::Walk(walk)) => vec![Integers::Walk(walk)],
            (true, Values::Ordinary) => vec![split(most)],
            (true, Values::Uniform) => [Integers::ZERO, Integers::LARGEST].into_iter().chain(raised).collect(),
            (true, Values::All) => [
                split(most),
                Integers::ZERO,
                Integers::Each(Pattern::Index),
                Integers::Each(Pattern::Reversed),
                Integers::Each(Pattern::Alternating),
                Integers::Each(Pattern::Constant(u32::MAX)),
                Integers::LARGEST,
            ]
            .into_iter()
            .chain(raised)
            .chain(raised_indexed)
            .chain(limit_before_offset)
            .chain(ends.iter().map(|end| split(*end)))
            .collect(),
        };
        if let Some(axis) = along {
            planned.extend(self.plan_launch(&args, &rets, contents[0], 1.0, Clusters::Along(axis))?);
            return Ok(());
        }
        let scalars: &[f32] = match values {
            Values::All if self.free_scalars(0.0, Integers::ZERO).next().is_some() => &[1.0, 0.0],
            _ => &[1.0],
        };
        let clusters = match values {
            Values::Uniform | Values::Walk(_) => SWEPT_CLUSTERS_PER_AXIS,
            Values::Ordinary | Values::All => CLUSTERS_PER_AXIS,
        };
        let swept_clusters = if self
            .abi
            .scratch_specs
            .iter()
            .any(|s| s.writes_output && !s.needs_initialized)
        {
            CLUSTERS_PER_AXIS
        } else {
            SWEPT_CLUSTERS_PER_AXIS
        };
        for &scalar in scalars {
            planned.extend(self.plan_launch(&args, &rets, contents[0], scalar, Clusters::Sampled(clusters))?);
        }
        for &integers in &contents[1..] {
            planned.extend(self.plan_launch(&args, &rets, integers, 1.0, Clusters::Sampled(swept_clusters))?);
        }
        Ok(())
    }

    /// Values for the parameters the ABI leaves to the caller.
    fn free_scalars(
        &self,
        value: f32,
        integers: Integers,
    ) -> impl Iterator<Item = KernelParamBinding> + '_ {
        let u32_val = match integers {
            Integers::Walk(walk) => walk.keys,
            _ => value as u32,
        };
        self.abi
            .param_roles
            .iter()
            .zip(&self.abi.scalar_rules)
            .filter(|(_, rule)| matches!(rule, ScalarParamRule::Any))
            .filter_map(move |(role, _)| match role {
                FormalParamRole::ScalarU32 => Some(KernelParamBinding::ScalarU32(u32_val)),
                FormalParamRole::ScalarU64 => Some(KernelParamBinding::ScalarU64(u64::from(u32_val))),
                FormalParamRole::ScalarF32 => {
                    Some(KernelParamBinding::ScalarF32Bits(value.to_bits()))
                }
                FormalParamRole::ScalarF64 => {
                    Some(KernelParamBinding::ScalarF64Bits(f64::from(value).to_bits()))
                }
                FormalParamRole::DeviceArg(_)
                | FormalParamRole::DeviceRet(_)
                | FormalParamRole::TmaInput(_)
                | FormalParamRole::TmaOutput(_)
                | FormalParamRole::Scratch(_) => None,
            })
    }

    /// The launch with these operands running `clusters`, unless the ABI rejects it, it was planned before, or its
    /// sampled launch already ran every cluster along its axis.
    fn plan_launch(
        &mut self,
        args: &[BufferContract],
        rets: &[BufferContract],
        integers: Integers,
        scalar: f32,
        clusters: Clusters,
    ) -> Result<Option<Planned>, String> {
        let abi = self.abi;
        let shape = args.iter().chain(rets).map(|buffer| buffer.dims).collect();
        let swept = match clusters {
            Clusters::Sampled(_) => None,
            Clusters::Along(axis) => Some(axis),
        };
        if !self.seen.insert((shape, integers, scalar.to_bits(), swept)) {
            return Ok(None);
        }
        let free: Vec<KernelParamBinding> = self.free_scalars(scalar, integers).collect();
        let Ok(certified) = abi.eval_launch(self.facts.target_sm, args, rets, &free, None) else {
            return Ok(None);
        };
        let steered = steering_count(self.kernel, abi, args) != 0;
        let scratch_base = args.len() + rets.len();
        let mut launch = build_launch(
            self.kernel,
            abi,
            self.facts.target_sm,
            args,
            rets,
            &certified,
            Some(integers),
            self.turns,
        )?;
        let grid = launch.grid;
        let cluster = launch.cluster;
        let total_clusters = u64::from(grid[0] / cluster[0])
            * u64::from(grid[1] / cluster[1])
            * u64::from(grid[2] / cluster[2]);
        let run_all_clusters = !abi.scratch_specs.is_empty()
            && (total_clusters <= u64::from(FULL_SCRATCH_CLUSTERS)
                || closed_static_noncommuting_producer(self.program, &launch, abi, scratch_base));
        if let Clusters::Along(axis) = clusters
            && (run_all_clusters || grid[axis] / cluster[axis] <= CLUSTERS_PER_AXIS)
        {
            return Ok(None);
        }
        // A fused loop can put an entire warp reduction between two
        // arbitrarily large pointwise parts. Execute its boundary CTAs
        // as well as the usual samples. The same coverage checker still
        // demands every synchronization site, with run_along for any miss.
        let along = |axis: usize| -> Vec<u32> {
            let stride = cluster[axis];
            let count = grid[axis] / stride;
            match clusters {
                Clusters::Sampled(per_axis) if !run_all_clusters && count > per_axis => {
                    let (first, last) = self.samples(axis, stride, count, per_axis);
                    let mut starts: Vec<_> = (0..first).chain(last.max(first)..count).map(|i| i * stride).collect();
                    if axis == 0 {
                        let blocks = self.kernel.body.samples.fold_blocks.iter().copied().take_while(|&block| block < grid[0]);
                        starts.extend(blocks.map(|block| block / stride * stride));
                    }
                    starts.sort_unstable();
                    starts.dedup();
                    starts
                }
                Clusters::Along(whole) if axis != whole => vec![0],
                _ => (0..count).map(|i| i * stride).collect(),
            }
        };
        let (xs, ys, zs) = (along(0), along(1), along(2));
        let every = [&xs, &ys, &zs]
            .iter()
            .zip(grid.iter().zip(cluster))
            .all(|(along, (grid, cluster))| along.len() as u32 * cluster == *grid);
        let origins: Vec<[u32; 3]> = zs
            .iter()
            .flat_map(|&z| ys.iter().map(move |&y| (y, z)))
            .flat_map(|(y, z)| xs.iter().map(move |&x| [x, y, z]))
            .collect();
        let mut owes = Vec::new();
        let mut affine_scratches = Vec::new();
        if every && !steered {
            for ret in 0..rets.len() {
                let buf = self.storage(ret);
                if !launch.buffers[buf].initialized {
                    owes.push((OwedTarget::Result(ret), buf));
                }
            }
        }
        let affine_scope = abi_wide_scope(abi, grid);
        let has_open_abi = matches!(
            &affine_scope,
            AffineScope::AbiWide { fixed_axes, fixed_params, .. }
                if fixed_axes.contains(&false) || fixed_params.contains(&false)
        );
        // A sweep along an axis runs a sampled launch's clusters again: its scratch's affine proof is the sampled one's.
        // An initialized scratch the launch only reduces into (`only_reduces_into`: a split product's sums) is an
        // accumulator of zeros, checked as such a result is, its bounds and its races with other clusters (reductions
        // commuting) on the clusters run.
        let run_affine = (!every || has_open_abi) && swept.is_none();
        let mut accum_scratches = Vec::new();
        for mut target in scratch_targets(abi, scratch_base, true) {
            if target.must_cover && every {
                owes.push((OwedTarget::Scratch(target.scratch), target.buffer));
            }
            if run_affine {
                let spec = &abi.scratch_specs[target.scratch];
                target.commuting_reductions =
                    is_commuting_scratch(self.program, &launch, spec, target.buffer);
                if accumulates(self.program, &launch, abi, target) {
                    accum_scratches.push(target.scratch);
                }
                affine_scratches.push(target);
            }
        }
        let proved = |s: usize| affine_scratches.iter().any(|target: &ScratchTarget| target.scratch == s);
        launch.track_scratch_races = abi
            .scratch_specs
            .iter()
            .enumerate()
            .any(|(s, spec)| spec.writes_output && (!proved(s) || spec.unique_writes));
        let dims = |buffers: &[BufferContract]| -> Vec<Vec<u64>> {
            buffers.iter().map(|b| b.dims[..b.rank.into()].to_vec()).collect()
        };
        let about = format!(
            "operands {:?}, results {:?}, integer operands {integers:?}, grid {grid:?}",
            dims(args),
            dims(rets)
        );
        Ok(Some(Planned { launch, origins, owes, affine_scratches, accum_scratches, affine_scope, about }))
    }
}

#[cfg(test)]
mod tests;
