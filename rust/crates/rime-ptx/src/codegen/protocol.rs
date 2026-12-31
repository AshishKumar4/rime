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

const fn is_integer(dtype: BufferDType) -> bool {
    matches!(
        dtype,
        BufferDType::S32 | BufferDType::U32 | BufferDType::S64 | BufferDType::U64
    )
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
    let steered = integers.is_some() && args.iter().any(|arg| is_integer(arg.dtype));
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
        let count = contract.checked_numel().unwrap_or(0);
        let words = integers.and_then(|ints| {
            (is_arg && is_integer(contract.dtype)).then(|| {
                let pattern = ints.pattern(i, integers_before);
                integers_before += 1;
                Words { count, pattern }
            })
        });
        buffers.push(Buffer {
            bytes: contract.checked_byte_len().unwrap_or(0),
            first: 0,
            words,
            word_bytes: contract.dtype.element_bytes() as u32,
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
        let integer_operands = args.iter().filter(|arg| is_integer(arg.dtype)).count();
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
        let steered = args.iter().any(|arg| is_integer(arg.dtype));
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
mod tests {
    use super::*;
    use crate::codegen::pipeline::OverlapRule;
    use rime_facts::TargetSm;
    use crate::codegen::abi::{FormalScratchSpec, decode_formal_abi, dtype_bit, encode_formal_abi};
    use crate::codegen::attention::{
        AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionPlanRequest, GRADIENTS_MADE, AttentionScheduleKind, AttentionSurface,
        emit_attention_ptx,
    };
    use crate::codegen::gemm::{GemmCodegenSpec, emit_gemm_ptx};
    use crate::codegen::inst::{Guard, Imm, Operand, PtxInst, PtxStmt, ScalarOp, parse_ptx_body};
    use crate::codegen::ir::{
        GeneratedKernel, KernelDirectives, MmaDType, PtxParam, PtxParamKind, PtxType, SwizzleMode,
        encode_smem_matrix_desc, swizzle_lbo_sbo,
    };
    use crate::codegen::tma::TmaInterleave;

    fn facts(target: TargetSm) -> NvidiaTargetFacts {
        NvidiaTargetFacts::for_sm(target).expect("a catalogued target")
    }

    fn gemm(target_sm: TargetSm, cluster_ctas: u32) -> GeneratedKernel {
        gemm_of(target_sm, cluster_ctas, 64, SwizzleMode::B128)
    }

    fn gemm_of(target_sm: TargetSm, cluster_ctas: u32, tile_k: u32, swizzle: SwizzleMode) -> GeneratedKernel {
        let paired = cluster_ctas == 2;
        emit_gemm_ptx(&GemmCodegenSpec {
            symbol: "audited".into(),
            target_sm,
            dtype: MmaDType::Bf16,
            tile_m: if paired { 256 } else { 128 },
            tile_n: if paired { 128 } else { 64 },
            tile_k,
            stages: 2,
            cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: paired,
            uses_pdl: false,
            swizzle,
        })
        .expect("legal GEMM")
    }

    type Edit = fn(&mut Vec<PtxStmt>);

    fn inst(stmt: &PtxStmt) -> Option<&PtxInst> {
        match stmt {
            PtxStmt::Op { inst, .. } => Some(inst),
            PtxStmt::Label(_) => None,
        }
    }

    fn inst_mut(stmt: &mut PtxStmt) -> Option<&mut PtxInst> {
        match stmt {
            PtxStmt::Op { inst, .. } => Some(inst),
            PtxStmt::Label(_) => None,
        }
    }

    fn all(stmts: &[PtxStmt], want: fn(&PtxInst) -> bool) -> Vec<usize> {
        let found: Vec<usize> = (0..stmts.len())
            .filter(|&i| inst(&stmts[i]).is_some_and(want))
            .collect();
        assert!(!found.is_empty(), "the kernel lacks the instruction this mutant edits");
        found
    }

    fn drop_first(stmts: &mut Vec<PtxStmt>, want: fn(&PtxInst) -> bool) {
        stmts.remove(all(stmts, want)[0]);
    }

    fn drop_last(stmts: &mut Vec<PtxStmt>, want: fn(&PtxInst) -> bool) {
        let at = all(stmts, want);
        stmts.remove(at[at.len() - 1]);
    }

    /// Lets every lane reach the first `want`: drops the guarded branch around it, or the guard of the branch
    /// into its block where only a branch leads there.
    fn let_every_lane_in(stmts: &mut Vec<PtxStmt>, want: fn(&PtxInst) -> bool) {
        let end = all(stmts, want)[0];
        let skips = |i: usize| match &stmts[i] {
            PtxStmt::Op { guard: Some(guard), inst: PtxInst::Bra { target } } => {
                let label = PtxStmt::Label(target.clone());
                guard.negated && stmts[end..].contains(&label)
            }
            _ => false,
        };
        if let Some(branch) = (0..end).rev().find(|&i| skips(i)) {
            stmts.remove(branch);
            return;
        }
        let leaves =
            |i: usize| matches!(&stmts[i], PtxStmt::Op { guard: None, inst: PtxInst::Bra { .. } });
        let block = (1..end).rev().find_map(|i| match &stmts[i] {
            PtxStmt::Label(label) if leaves(i - 1) => Some(label.clone()),
            _ => None,
        });
        let block = block.expect("a branch around it or a block of its own");
        let enters = stmts[..end].iter_mut().find_map(|stmt| match stmt {
            PtxStmt::Op { guard, inst: PtxInst::Bra { target } } if *target == block => Some(guard),
            _ => None,
        });
        *enters.expect("a branch into the block") = None;
    }

    fn audit(generated: &GeneratedKernel, target: TargetSm, edit: Edit) -> Result<Vec<Defect>, String> {
        let mut kernel = generated.module.kernels[0].clone();
        let mut stmts = kernel.body.stmts().expect("typed body").to_vec();
        edit(&mut stmts);
        kernel.body = stmts.into();
        audit_protocol(&kernel, &generated.formal_abi, facts(target), generated.turns).map(|audited| audited.defects)
    }

    fn rejects(target: TargetSm, cluster_ctas: u32, mutants: &[(&str, Edit)]) {
        let generated = gemm(target, cluster_ctas);
        assert_eq!(audit(&generated, target, |_| {}).map(|_| ()), Ok(()));
        for (name, edit) in mutants {
            assert!(
                audit(&generated, target, *edit).is_err(),
                "{target:?} x{cluster_ctas}: `{name}` passes the audit"
            );
        }
    }

    const IS_RELEASE: fn(&PtxInst) -> bool =
        |i| matches!(i, PtxInst::MbarArrive { expect_tx: None, .. });
    const IS_EXPECT: fn(&PtxInst) -> bool =
        |i| matches!(i, PtxInst::MbarArrive { expect_tx: Some(_), .. });
    const IS_INIT: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::MbarInit { .. });
    const IS_TMA: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::TmaLoad { .. });
    const IS_POLL: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::MbarTryWait { .. });
    const IS_PROXY_FENCE: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::ProxyFence { .. });
    const IS_BAR: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::BarSync { .. });
    const IS_FLIP: fn(&PtxInst) -> bool =
        |i| matches!(i, PtxInst::Scalar { op: ScalarOp::XorB32, .. });

    /// Drops a barrier wait together with the branch that repeats it.
    fn drop_poll(stmts: &mut Vec<PtxStmt>, pick: fn(&[usize]) -> Option<&usize>) {
        let polls = all(stmts, IS_POLL);
        let at = *pick(&polls).expect("a poll");
        stmts.drain(at..at + 2);
    }

    /// Makes the last poll watch the barrier after the one its slot belongs to.
    fn watch_next_slot(stmts: &mut [PtxStmt]) {
        let polls = all(stmts, IS_POLL);
        if let Some(PtxInst::MbarTryWait { addr, .. }) = inst_mut(&mut stmts[polls[polls.len() - 1]])
        {
            addr.offset += 8;
        }
    }

    fn set_first_count(stmts: &mut [PtxStmt], change: fn(u64) -> u64) {
        let at = all(stmts, IS_INIT)[0];
        if let Some(PtxInst::MbarInit { arrivals: Operand::Imm(imm), .. }) = inst_mut(&mut stmts[at])
        {
            *imm = Imm::Dec(change(imm.bits()));
        }
    }

    fn expect_more_bytes(stmts: &mut [PtxStmt]) {
        let at = all(stmts, IS_EXPECT)[0];
        if let Some(PtxInst::MbarArrive { expect_tx: Some(Operand::Imm(tx)), .. }) =
            inst_mut(&mut stmts[at])
        {
            *tx = Imm::Dec(tx.bits() + 64);
        }
    }

    /// Sends the last copy of a stage where the first one lands.
    fn overlap_copies(stmts: &mut [PtxStmt]) {
        let at = all(stmts, IS_TMA);
        let Some(PtxInst::TmaLoad { dst: first, .. }) = inst(&stmts[at[0]]).cloned() else {
            unreachable!()
        };
        if let Some(PtxInst::TmaLoad { dst, .. }) = inst_mut(&mut stmts[at[at.len() - 1]]) {
            *dst = first;
        }
    }

    const TMA_RING: &[(&str, Edit)] = &[
        ("a barrier waits for one arrival too many", |s| set_first_count(s, |n| n + 1)),
        ("a copy is never issued", |s| drop_first(s, IS_TMA)),
        ("the barrier expects more bytes than the copies bring", |s| expect_more_bytes(s)),
        ("copies are not announced", |s| drop_first(s, IS_EXPECT)),
        ("two copies land on the same bytes", |s| overlap_copies(s)),
        ("every lane issues the copies", |s| let_every_lane_in(s, IS_EXPECT)),
        ("parity never flips", |s| {
            while s.iter().filter_map(inst).any(IS_FLIP) {
                drop_first(s, IS_FLIP);
            }
        }),
        ("TMA uses barriers it cannot see initialized", |s| drop_first(s, IS_PROXY_FENCE)),
        ("lanes use barriers before they are initialized", |s| drop_first(s, IS_BAR)),
        ("the consumer does not wait for its data", |s| drop_poll(s, <[usize]>::last)),
    ];

    /// The ring must turn over both for contiguous pages and for sparse
    /// gathers, where one entry in the page table names just one key.
    #[test]
    fn a_split_decode_within_spans_walks_its_ring_round() {
        use crate::codegen::attention::{AttentionLayout, KeyCache, KeySpans, Pages, derive_attention_plan};
        for (target_sm, splits, page_size) in [
            (TargetSm::Sm100a, 3, 16), (TargetSm::Sm100a, 8, 16),
            (TargetSm::Sm90a, 8, 16), (TargetSm::Sm103a, 22, 1),
        ] {
            let indexed = page_size == 1;
            let width = if indexed { 256 } else { 128 };
            let req = AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeSplitKv,
                dtype: MmaDType::Bf16,
                batch: 5,
                seq_q: if indexed { 1 } else { 128 },
                seq_kv: if indexed { 2051 } else { 1024 },
                num_q_heads: if indexed { 24 } else { 16 },
                num_kv_heads: if indexed { 2 } else { 4 },
                head_dim: width,
                value_dim: width,
                page_size,
                mask: AttentionMask::Full,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: splits,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            };
            let plan = derive_attention_plan(req, facts(target_sm)).unwrap();
            let surface = AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: req.num_q_heads,
                spans: (!indexed).then_some(KeySpans { runs: 1, ids: false, bits: false }),
                cache: Some(KeyCache { pages: Some(Pages { size: page_size, head_major: true }), sources: false, partials: true, codes: None }),
                ..AttentionSurface::default()
            };
            let spec = AttentionCodegenSpec::decoding("split_decode".into(), target_sm, &req, &plan, surface);
            emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("{target_sm:?} split {splits}: {e}"));
            if indexed {
                let window = AttentionMask::SlidingWindow { window_size: 2048 };
                emit_attention_ptx(&AttentionCodegenSpec { mask: window, ..spec }).unwrap();
            }
        }
    }

    /// The work an attention forward does, counted as its clusters run, is that of its plan (nvgpu-lean's
    /// `NV.Bounds.Work` of the launch): the multiply-adds of every tile's scores and values (Lean `forwardMacs`), each
    /// operand byte read once and each result byte written once, whether `mma.sync`, `wgmma` or `tcgen05` multiplies;
    /// and no plain load's latency binds it.
    #[test]
    fn an_attention_forward_does_the_work_of_its_tiles() {
        use crate::codegen::attention::derive_attention_plan;
        let (heads, seq, dim) = (2u32, 256u32, 64u32);
        for target_sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            let req = AttentionPlanRequest {
                kind: AttentionScheduleKind::PrefillForward,
                dtype: MmaDType::Bf16,
                batch: 1,
                seq_q: seq,
                seq_kv: seq,
                num_q_heads: heads,
                num_kv_heads: heads,
                head_dim: dim,
                value_dim: dim,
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
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: GRADIENTS_MADE,
                split_grads: false,
            };
            let plan = derive_attention_plan(req, facts(target_sm)).unwrap();
            let spec = AttentionCodegenSpec {
                symbol: "work".into(),
                target_sm,
                direction: AttentionDirection::Forward,
                dtype: MmaDType::Bf16,
                block_q: plan.block_q,
                block_kv: plan.block_kv,
                head_dim: dim,
                value_dim: dim,
                stages: plan.stages,
                cluster_ctas: plan.cluster_ctas,
                allow_nonportable_cluster: false,
                uses_cta_group_2: plan.uses_cta_group_2,
                uses_pdl: false,
                mask: AttentionMask::Full,
                softcap: false,
                gqa_ratio: 1,
                swizzle: plan.swizzle,
                surface: AttentionSurface::default(),
                kv_splits: 1,
                packed_heads: 1,
            };
            let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("{target_sm:?}: {e}"));
            let contract = |dtype: BufferDType, dims: &[u64]| {
                let mut all = [0; 5];
                all[..dims.len()].copy_from_slice(dims);
                BufferContract { dtype, rank: dims.len() as u8, dims: all }
            };
            let (heads, seq, dim) = (u64::from(heads), u64::from(seq), u64::from(dim));
            let rows = contract(BufferDType::Bf16, &[heads, seq, dim]);
            let stats = contract(BufferDType::F32, &[heads, seq]);
            let args = [rows, rows, rows];
            let rets = [contract(BufferDType::F32, &[heads, seq, dim]), stats, stats];
            let scale = [KernelParamBinding::ScalarF32Bits(1f32.to_bits())];
            let kernel = &generated.module.kernels[0];
            let work = emitted_work((kernel, generated.turns), &generated.formal_abi, target_sm, (&args, &rets), &scale)
                .unwrap_or_else(|e| panic!("{target_sm:?}: {e}"));
            let (bq, bkv) = (u64::from(plan.block_q), u64::from(plan.block_kv));
            // Blackwell multiplies `P` by `V` a whole `tcgen05` step of 16 keys at a time.
            let pv_k = if target_sm == TargetSm::Sm100a { bkv.next_multiple_of(16) } else { bkv };
            let macs = heads * seq.div_ceil(bq) * seq.div_ceil(bkv) * bq * (bkv * dim + pv_k * dim);
            assert_eq!(work.macs, BTreeMap::from([(16, macs)]), "{target_sm:?}");
            assert_eq!(work.read_bytes, 3 * heads * seq * dim * 2, "{target_sm:?}");
            assert_eq!(work.dram_candidates, work.read_bytes, "{target_sm:?}");
            assert_eq!(work.write_bytes, heads * seq * (dim + 2) * 4, "{target_sm:?}");
            // Bound by its work, not by waiting on its plain loads (`floor::work_binds`).
            let ctas = seq.div_ceil(bq) * heads * u64::from(plan.cluster_ctas.max(1));
            let shape = crate::codegen::floor::LaunchShape {
                ctas,
                threads: generated.threads_per_block,
                smem_bytes: generated.smem_bytes,
            };
            let floor = crate::codegen::floor::emitted_floor(target_sm, &work, shape).unwrap();
            assert_eq!(crate::codegen::floor::work_binds(&floor), Ok(()), "{target_sm:?}");
        }
    }

    /// A GEMM's work, counted as its clusters run, is its product's: `M · N · K` multiply-adds of its tiles, each operand
    /// byte read once and each result byte written once, on Hopper and Blackwell, alone and as a pair of CTAs.
    #[test]
    fn a_gemm_does_the_work_of_its_product() {
        for (target, cluster) in [(TargetSm::Sm90a, 1), (TargetSm::Sm100a, 1), (TargetSm::Sm100a, 2)] {
            let generated = gemm_of(target, cluster, 64, SwizzleMode::B128);
            // Every extent the caller chooses 512, whole tiles of every one.
            let (work, args, rets) = work_of(&generated, target, |_| 512);
            let bytes = |contract: &BufferContract| contract.checked_byte_len().unwrap();
            assert_eq!(work.read_bytes, args.iter().map(bytes).sum::<u64>(), "{target:?} x{cluster}");
            assert_eq!(work.write_bytes, rets.iter().map(bytes).sum::<u64>(), "{target:?} x{cluster}");
            let (rows, product) = (rets[0].dims[0], rets[0].checked_numel().unwrap());
            let depth = args[0].checked_numel().unwrap() / rows;
            assert_eq!(work.macs, BTreeMap::from([(16, product * depth)]), "{target:?} x{cluster}");
        }
    }

    /// The work of a launch of `generated` on `target` whose every extent the caller chooses is a multiple of its step, the
    /// least at least `extent` of where it lies (`DimRef`), its free scalars 1, with the operands and results it took.
    fn work_of(
        generated: &GeneratedKernel,
        target: TargetSm,
        extent: impl Fn(DimRef) -> u64,
    ) -> (EmittedWork, Vec<BufferContract>, Vec<BufferContract>) {
        let abi = &generated.formal_abi;
        let sizes: Vec<(DimRef, u64)> = free_dims(abi).iter().map(|dim| (dim.at, lcm(dim.step, extent(dim.at)))).collect();
        let [args, rets] = solve(abi, &sizes).expect("extents");
        let contracts = |specs: &[FormalBufferSpec], dims: Vec<[u64; 5]>| -> Vec<BufferContract> {
            let contract = |(spec, dims)| BufferContract { dtype: dtype_of(abi, spec).unwrap(), rank: rank_of(spec) as u8, dims };
            specs.iter().zip(dims).map(contract).collect()
        };
        let (args, rets) = (contracts(&abi.arg_specs, args), contracts(&abi.ret_specs, rets));
        let any = abi.param_roles.iter().zip(&abi.scalar_rules).filter(|(_, rule)| matches!(rule, ScalarParamRule::Any));
        let scalars: Vec<KernelParamBinding> = any
            .filter_map(|(role, _)| match role {
                FormalParamRole::ScalarU32 => Some(KernelParamBinding::ScalarU32(1)),
                FormalParamRole::ScalarU64 => Some(KernelParamBinding::ScalarU64(1)),
                FormalParamRole::ScalarF32 => Some(KernelParamBinding::ScalarF32Bits(1f32.to_bits())),
                FormalParamRole::ScalarF64 => Some(KernelParamBinding::ScalarF64Bits(1f64.to_bits())),
                _ => None,
            })
            .collect();
        let work = emitted_work((&generated.module.kernels[0], generated.turns), abi, target, (&args, &rets), &scalars)
            .unwrap_or_else(|e| panic!("{target:?}: {e}"));
        (work, args, rets)
    }

    /// An attention backward of every gradient on `target_sm`, of 2 heads of 256 tokens 64 wide, as the planner tiles it.
    fn backward_of(target_sm: TargetSm) -> (crate::codegen::attention::AttentionLaunchPlan, GeneratedKernel) {
        use crate::codegen::attention::derive_attention_plan;
        let (heads, seq, dim) = (2u64, 256u64, 64u32);
        let req = AttentionPlanRequest {
            kind: AttentionScheduleKind::PrefillBackward,
            dtype: MmaDType::Bf16,
            batch: 1,
            seq_q: seq as u32,
            seq_kv: seq as u32,
            num_q_heads: heads as u32,
            num_kv_heads: heads as u32,
            head_dim: dim,
            value_dim: dim,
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
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        };
        let plan = derive_attention_plan(req, facts(target_sm)).unwrap();
        let spec = AttentionCodegenSpec {
            symbol: "work".into(),
            target_sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: plan.block_q,
            block_kv: plan.block_kv,
            head_dim: dim,
            value_dim: dim,
            stages: plan.stages,
            cluster_ctas: plan.cluster_ctas,
            allow_nonportable_cluster: false,
            uses_cta_group_2: plan.uses_cta_group_2,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: plan.swizzle,
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        let generated = emit_attention_ptx(&spec).unwrap_or_else(|e| panic!("{target_sm:?}: {e}"));
        (plan, generated)
    }

    /// An attention backward's work, counted as its clusters run, is that of its tiles: over every pair of a tile of
    /// queries and one of keys, `S = Q·Kᵀ`, `dP = dO·Vᵀ`, `dV += Pᵀ·dO`, `dK += dSᵀ·Q` and `dQ += dS·K`, three products over
    /// the heads' columns and two over the values', with no tile padded where the tiles divide the sequence; and no plain
    /// load's latency binds it, whether `mma.sync`, `wgmma` or `tcgen05` multiplies (`floor::work_binds`).
    #[test]
    fn an_attention_backward_does_the_work_of_its_tiles_bound_by_it() {
        let (heads, seq, dim) = (2u64, 256u64, 64u32);
        for target_sm in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            let (plan, generated) = backward_of(target_sm);
            // Heads (the leading extent of every operand) 2, the sequence 256.
            let (work, _, _) = work_of(&generated, target_sm, |at| if at.dim == 0 { heads } else { seq });
            let macs = heads * seq * seq * u64::from(5 * dim);
            assert_eq!(work.macs, BTreeMap::from([(16, macs)]), "{target_sm:?}");
            let ctas = seq.div_ceil(u64::from(plan.block_kv)) * heads * u64::from(plan.cluster_ctas.max(1));
            let shape = crate::codegen::floor::LaunchShape { ctas, threads: generated.threads_per_block, smem_bytes: generated.smem_bytes };
            let floor = crate::codegen::floor::emitted_floor(target_sm, &work, shape).unwrap();
            assert_eq!(crate::codegen::floor::work_binds(&floor), Ok(()), "{target_sm:?}");
        }
    }

    /// TMA reads Hopper's tile of `dQ` (`bwd::reduces_dq`) out of its staging buffer until the elected lane waits for
    /// the reads, before the next tile overwrites the buffer (or the ring reloads its stage) and before the CTA ends.
    #[test]
    fn a_tile_of_dq_is_read_before_its_stage_is_loaded_again_or_the_cta_ends() {
        const IS_READ: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::BulkWait { read: true, .. });
        let (_, generated) = backward_of(TargetSm::Sm90a);
        assert_eq!(audit(&generated, TargetSm::Sm90a, |_| {}).map(|_| ()), Ok(()));
        let overwritten = audit(&generated, TargetSm::Sm90a, |s| drop_first(s, IS_READ)).expect_err("overwrote during a read");
        assert!(overwritten.contains("cp.reduce.async.bulk.tensor") || overwritten.contains("bulk copies"), "{overwritten}");
        let ended = audit(&generated, TargetSm::Sm90a, |s| drop_last(s, IS_READ)).expect_err("ended during a read");
        assert!(ended.contains("bulk copies"), "{ended}");
    }

    /// A copy of `per` floats a thread through its registers over `ctas` CTAs of 128 threads, the loads of each thread
    /// all before its stores (`together`) or each just before the store of what it brings.
    fn copied(ctas: u32, per: u32, together: bool) -> EmittedWork {
        let floats = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(1),
            dims: [
                DimConstraint::Fixed(u64::from(128 * per * ctas)),
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ],
            same_dtype_as_arg: None,
        };
        let mut abi = row_of_floats(ctas);
        (abi.arg_specs, abi.ret_specs) = (vec![floats], vec![floats]);
        let load = |i: u32| format!("ld.global.f32 %f{i}, [%rd3+{}];", 512 * i);
        let store = |i: u32| format!("st.global.f32 [%rd4+{}], %f{i};", 512 * i);
        let moves: Vec<String> = if together {
            (0..per).map(load).chain((0..per).map(store)).collect()
        } else {
            (0..per).flat_map(|i| [load(i), store(i)]).collect()
        };
        let body = format!(
            "ld.param.u64 %rd0, [in];
             ld.param.u64 %rd1, [out];
             mov.u32 %r0, %tid.x;
             mov.u32 %r1, %ctaid.x;
             mad.lo.u32 %r2, %r1, {}, %r0;
             mul.wide.u32 %rd2, %r2, 4;
             add.u64 %rd3, %rd0, %rd2;
             add.u64 %rd4, %rd1, %rd2;
             {}
             ret;",
            128 * per,
            moves.join("\n")
        );
        let param = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
        let kernel = PtxKernel {
            name: "copied".into(),
            params: vec![param("in"), param("out")],
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: Vec::new(),
            body: vec![body].into(),
        };
        let floats = BufferContract { dtype: BufferDType::F32, rank: 1, dims: [u64::from(128 * per * ctas), 0, 0, 0, 0] };
        emitted_work((&kernel, 0), &abi, TargetSm::Sm100a, (&[floats], &[floats]), &[]).expect("a launch")
    }

    /// A warp holds a plain load in flight until it reads what the load brings: loads issued before any of their
    /// results is read are in flight together, a load read at once is alone (Little's law's concurrency).
    #[test]
    fn loads_are_in_flight_until_their_warp_reads_them() {
        for together in [false, true] {
            let work = copied(2, 4, together);
            // Each warp's load of a float a lane is 4 sectors; 4 warps a CTA.
            assert_eq!(work.load_sectors, 2 * 4 * 16, "{together}");
            assert_eq!(work.load_sectors_in_flight, if together { 4 * 16 } else { 16 }, "{together}");
            assert_eq!((work.read_bytes, work.write_bytes), (2 * 4 * 512, 2 * 4 * 512), "{together}");
        }
    }

    /// The same copy, as many bytes over as many CTAs: bound by the L2 where each thread's loads go out together, by its
    /// loads in flight where each waits for the last, as row 20063's stager did.
    #[test]
    fn a_launch_that_waits_on_each_load_is_refused() {
        use crate::codegen::floor::{LaunchShape, emitted_floor, work_binds};
        let shape = LaunchShape { ctas: 296, threads: 128, smem_bytes: 8192 };
        let floor = |together: bool| emitted_floor(TargetSm::Sm100a, &copied(296, 8, together), shape).unwrap();
        assert_eq!(work_binds(&floor(true)), Ok(()));
        let refused = work_binds(&floor(false)).expect_err("its loads wait one at a time");
        assert!(refused.contains("in flight"), "{refused}");
    }

    fn turning_backward(target_sm: TargetSm, mask: AttentionMask) -> GeneratedKernel {
        emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "turns".into(),
            target_sm,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask,
            softcap: false,
            gqa_ratio: 1,
            swizzle: if target_sm == TargetSm::Sm80 { SwizzleMode::None } else { SwizzleMode::B128 },
            // A deterministic delta call's partials of `D` add in their turns (`bwd::takes_turns`).
            surface: AttentionSurface { deterministic: true, delta: true, delta_products: true, dq_only: true, ..AttentionSurface::default() },
            kv_splits: 1,
            packed_heads: 1,
        })
        .expect("a legal kernel")
    }

    /// The add that makes what a turn's release hands on, and the rank it adds 1 to.
    fn turn_add(stmts: &[PtxStmt]) -> (usize, crate::codegen::inst::Reg) {
        let release = all(stmts, |i| matches!(i, PtxInst::StoreReleaseU32 { .. }))[0];
        let Some(PtxInst::StoreReleaseU32 { src: Operand::Reg(next), .. }) = inst(&stmts[release]) else { unreachable!() };
        let add = (0..stmts.len())
            .find(|&i| matches!(inst(&stmts[i]), Some(PtxInst::Scalar { op: ScalarOp::AddU32, dst, .. }) if dst == next))
            .expect("the add of the rank and 1");
        let Some(PtxInst::Scalar { srcs, .. }) = inst(&stmts[add]) else { unreachable!() };
        let rank = srcs.iter().find_map(|src| match src {
            Operand::Reg(reg) => Some(reg.clone()),
            _ => None,
        });
        (add, rank.expect("the rank"))
    }

    #[test]
    fn turn_release_defects_are_rejected() {
        for target in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            let generated = turning_backward(target, AttentionMask::Causal);
            assert_eq!(audit(&generated, target, |_| {}).map(|_| ()), Ok(()), "{target:?}");
            let mutants: &[(&str, Edit)] = &[
                ("the rank moves on between the spin and the release", |s| {
                    let release = all(s, |i| matches!(i, PtxInst::StoreReleaseU32 { .. }))[0];
                    let (_, rank) = turn_add(s);
                    let inst = PtxInst::Scalar { op: ScalarOp::AddU32, dst: rank.clone(), srcs: vec![Operand::Reg(rank), Operand::Imm(Imm::Dec(1))] };
                    s.insert(release, PtxStmt::Op { guard: None, inst });
                }),
                ("a guard can skip the add the release hands on", |s| {
                    let (add, _) = turn_add(s);
                    let spin = all(s, |i| matches!(i, PtxInst::LoadAcquireU32 { .. }))[0] + 2;
                    let Some(PtxStmt::Op { guard: Some(guard), .. }) = s.get(spin).cloned() else { unreachable!() };
                    if let PtxStmt::Op { guard: skipped, .. } = &mut s[add] {
                        *skipped = Some(Guard { pred: guard.pred, negated: false });
                    }
                }),
            ];
            for (name, edit) in mutants {
                assert!(audit(&generated, target, *edit).is_err(), "{target:?}: `{name}` passes the audit");
            }
        }
    }

    /// A window wider than any sequence reaches every tile of keys, and each turn counts from the first: past `i32::MAX`
    /// and the widest a word holds.
    #[test]
    fn turns_count_from_the_first_tile_of_the_widest_windows() {
        for target in [TargetSm::Sm80, TargetSm::Sm90a, TargetSm::Sm100a] {
            for window_size in [0x8000_0080, u32::MAX] {
                let generated = turning_backward(target, AttentionMask::SlidingWindow { window_size });
                assert_eq!(audit(&generated, target, |_| {}).map(|_| ()), Ok(()), "{target:?} window {window_size:#x}");
            }
        }
    }

    #[test]
    fn hopper_ring_defects_are_rejected() {
        rejects(TargetSm::Sm90a, 1, TMA_RING);
        rejects(
            TargetSm::Sm90a,
            1,
            &[
                ("the consumer never frees a slot", |s| drop_last(s, IS_RELEASE)),
                ("the producer refills a slot without waiting for it", |s| {
                    drop_poll(s, <[usize]>::first);
                }),
                ("the consumer waits for another slot", |s| watch_next_slot(s)),
                ("the slot is freed before the products read it", |s| {
                    let at = all(s, IS_RELEASE)[0];
                    let release = s.remove(at);
                    let wait = all(s, |i| matches!(i, PtxInst::WgmmaWait { .. }))[0];
                    s.insert(wait, release);
                }),
                ("one product group is still in flight at release", |s| {
                    let at = all(s, |i| matches!(i, PtxInst::WgmmaWait { .. }))[0];
                    if let Some(PtxInst::WgmmaWait { pending }) = inst_mut(&mut s[at]) {
                        *pending = 1;
                    }
                }),
                ("accumulators are initialized without wgmma.fence", |s| {
                    drop_first(s, |i| matches!(i, PtxInst::WgmmaFence));
                }),
                ("warps that issue nothing poll the empty barrier", |s| {
                    // The branch that retires every producer lane but the issuer.
                    let lower = all(s, |i| matches!(i, PtxInst::SetMaxNReg { raise: false, .. }))[0];
                    let retire = (lower..s.len())
                        .find(|&i| {
                            matches!(&s[i], PtxStmt::Op { guard: Some(_), inst: PtxInst::Bra { .. } })
                        })
                        .expect("the branch retiring the other producer lanes");
                    let PtxStmt::Op { guard: Some(others), .. } = s.remove(retire) else {
                        unreachable!()
                    };
                    for stmt in s.iter_mut() {
                        if let PtxStmt::Op { guard, inst } = stmt
                            && (IS_EXPECT(inst) || IS_TMA(inst))
                        {
                            let issuer = Guard { negated: !others.negated, ..others.clone() };
                            *guard = Some(issuer);
                        }
                    }
                }),
            ],
        );
    }

    #[test]
    fn blackwell_tensor_memory_defects_are_rejected() {
        rejects(TargetSm::Sm100a, 1, TMA_RING);
        const IS_DEALLOC: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::Tcgen05Dealloc { .. });
        const IS_BEFORE: fn(&PtxInst) -> bool =
            |i| matches!(i, PtxInst::Tcgen05Fence { after_sync: false });
        rejects(
            TargetSm::Sm100a,
            1,
            &[
                ("tensor memory is never freed", |s| drop_first(s, IS_DEALLOC)),
                ("every warp frees tensor memory", |s| let_every_lane_in(s, IS_DEALLOC)),
                ("part of the allocation is freed", |s| {
                    let at = all(s, IS_DEALLOC)[0];
                    if let Some(PtxInst::Tcgen05Dealloc { columns, .. }) = inst_mut(&mut s[at]) {
                        *columns /= 2;
                    }
                }),
                ("tensor memory is freed under the other warps' loads", |s| drop_last(s, IS_BAR)),
                ("loads are not ordered before the teardown barrier", |s| {
                    for at in all(s, IS_BEFORE).into_iter().skip(1).rev() {
                        s.remove(at);
                    }
                }),
                ("the allocation permit is kept", |s| {
                    drop_first(s, |i| matches!(i, PtxInst::Tcgen05Relinquish { .. }));
                }),
                ("no load is waited for", |s| {
                    for at in all(s, |i| matches!(i, PtxInst::Tcgen05Wait { store: false })).into_iter().rev()
                    {
                        s.remove(at);
                    }
                }),
                ("the last load is still in flight at teardown", |s| {
                    drop_last(s, |i| matches!(i, PtxInst::Tcgen05Wait { store: false }));
                }),
                ("products are never committed", |s| {
                    drop_first(s, |i| matches!(i, PtxInst::Tcgen05Commit { .. }));
                }),
                ("loads do not follow the products' fence", |s| {
                    let fences = all(s, |i| matches!(i, PtxInst::Tcgen05Fence { after_sync: true }));
                    s.remove(fences[1]);
                }),
            ],
        );
    }

    #[test]
    fn aligned_cluster_barriers_require_one_site_per_warp() {
        let split = |cut| handwritten(1, format!(
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.f32 %f0, 0f00000000;
             setp.lt.u32 %p0, %r0, {cut};
             @!%p0 bra L_OTHER;
             barrier.cluster.arrive.release.aligned;
             barrier.cluster.wait.acquire.aligned;
             bra L_WRITE;
             L_OTHER: barrier.cluster.arrive.release.aligned;
             barrier.cluster.wait.acquire.aligned;
             L_WRITE: mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.f32 [%rd1], %f0;
             ret;"
        ));
        assert_eq!(split(64), Ok(()));
        assert!(split(63).is_err());
    }

    #[test]
    fn paired_cta_defects_are_rejected() {
        fn commit_to(stmts: &mut [PtxStmt], mask: u64) {
            let at = all(stmts, |i| matches!(i, PtxInst::Tcgen05Commit { .. }))[0];
            if let Some(PtxInst::Tcgen05Commit { peers, .. }) = inst_mut(&mut stmts[at]) {
                *peers = Some(Operand::Imm(Imm::Dec(mask)));
            }
        }
        const IS_CLUSTER_WAIT: fn(&PtxInst) -> bool = |i| matches!(i, PtxInst::ClusterWait);
        rejects(
            TargetSm::Sm100a,
            2,
            &[
                ("the peer's barriers are not published", |s| {
                    drop_first(s, |i| matches!(i, PtxInst::MbarInitFence));
                }),
                ("the commit names a CTA outside the cluster", |s| commit_to(s, 0b111)),
                ("the commit leaves out the peer", |s| commit_to(s, 0b01)),
                ("the peer's TMA load does not signal the leader's barrier", |s| {
                    drop_first(s, |i| matches!(i, PtxInst::MapaCluster { bits64: false, .. }));
                }),
                ("products do not wait for the cluster's loads", |s| {
                    let first_mma = all(s, |i| matches!(i, PtxInst::Tcgen05Mma { .. }))[0];
                    let full_wait = all(s, |i| {
                        matches!(i, PtxInst::MbarTryWait { scope: crate::codegen::inst::Scope::Cluster, .. })
                    })
                    .into_iter()
                    .rfind(|&i| i < first_mma)
                    .expect("expected cluster full-stage wait before first tcgen05.mma");
                    s.drain(full_wait..full_wait + 2);
                }),
                ("a cluster barrier waits with CTA acquire scope", |s| {
                    let at = all(s, |i| {
                        matches!(i, PtxInst::MbarTryWait { scope: crate::codegen::inst::Scope::Cluster, .. })
                    })[0];
                    if let Some(PtxInst::MbarTryWait { scope, .. }) = inst_mut(&mut s[at]) {
                        *scope = crate::codegen::inst::Scope::Cta;
                    }
                }),
                ("tensor memory is freed under the peer", |s| {
                    // Register-specialized producers retire through a different
                    // block. Remove the wait that orders the actual deallocation.
                    let dealloc = all(s, |i| matches!(i, PtxInst::Tcgen05Dealloc { .. }))[0];
                    let wait = all(&s[..dealloc], IS_CLUSTER_WAIT).pop().unwrap();
                    s.remove(wait);
                }),
                ("the pair allocates before both its CTAs run", |s| drop_first(s, IS_CLUSTER_WAIT)),
            ],
        );
    }

    #[test]
    fn mma_sync_tma_ring_defects_are_rejected() {
        rejects(TargetSm::Sm120a, 1, TMA_RING);
        rejects(
            TargetSm::Sm120a,
            1,
            &[("TMA refills a slot its readers never fenced", |s| drop_last(s, IS_PROXY_FENCE))],
        );
    }

    #[test]
    fn cp_async_ring_defects_are_rejected() {
        for target in [TargetSm::Sm80, TargetSm::Sm89] {
            rejects(
                target,
                1,
                &[
                    ("copies are read in flight", |s| {
                        let waits = all(s, |i| matches!(i, PtxInst::CpAsyncWait { .. }));
                        for at in waits.into_iter().rev() {
                            s.remove(at);
                        }
                    }),
                    ("other lanes read copies nobody published", |s| {
                        let bars = all(s, IS_BAR);
                        for at in bars.into_iter().rev() {
                            s.remove(at);
                        }
                    }),
                    ("a collective runs on some lanes only", |s| {
                        let at = all(s, |i| matches!(i, PtxInst::LdMatrix { .. }))[0];
                        let skipped = "%p_mutant";
                        let op = |guard, inst| PtxStmt::Op { guard, inst };
                        let first_lane = PtxInst::Scalar {
                            op: ScalarOp::SetpEqU32,
                            dst: skipped.into(),
                            srcs: vec![
                                Operand::Special(crate::codegen::inst::SpecialReg::LaneId),
                                Operand::Imm(Imm::Dec(0)),
                            ],
                        };
                        let guard = Guard { pred: skipped.into(), negated: false };
                        let skip = PtxInst::Bra { target: "L_MUTANT".into() };
                        s.insert(at + 1, PtxStmt::Label("L_MUTANT".into()));
                        s.insert(at, op(Some(guard), skip));
                        s.insert(at, op(None, first_lane));
                    }),
                ],
            );
        }
    }

    /// One 64x8 WGMMA over a tile the block fills itself, `fill` storing the 16 bytes at `%r3`.
    fn wgmma_over(fill: &str, publish: &str) -> Result<(), String> {
        handwritten(1, wgmma_body(fill, publish, "mov.u64 %rd5, %rd2;"))
    }

    /// The body of that block, which takes its second operand from the descriptor `second` puts in `%rd5`.
    fn wgmma_body(fill: &str, publish: &str, second: &str) -> String {
        let tile = format!(
            "mov.u32 %r2, 0;
             L_FILL: add.u32 %r3, %r1, %r2;
             {fill}
             add.u32 %r2, %r2, 16;
             setp.lt.u32 %p0, %r2, 64;
             @%p0 bra L_FILL;"
        );
        wgmma_tiles("", &tile, publish, second, 1)
    }

    fn wgmma_tiles(setup: &str, tile: &str, publish: &str, second: &str, turns: u32) -> String {
        let (lbo, sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
        let desc = encode_smem_matrix_desc(0, lbo, sbo, 0, SwizzleMode::B128);
        let repeat = if turns > 1 {
            format!("bar.sync 0; add.u32 %r7, %r7, 1; setp.lt.u32 %p7, %r7, {turns}; @%p7 bra L_TURN;")
        } else {
            String::new()
        };
        format!(
            "ld.param.u64 %rd0, [out];
             ld.param.u64 %rd1, [in];
             mov.u32 %r0, %tid.x;
             mul.lo.u32 %r1, %r0, 64;
             {setup}
             mov.u32 %r7, 0;
             L_TURN: {tile}
             {publish}
             mov.f32 %f0, 0f00000000; mov.f32 %f1, %f0; mov.f32 %f2, %f0; mov.f32 %f3, %f0;
             mov.u64 %rd2, {desc};
             {second}
             wgmma.fence.sync.aligned;
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {{%f0, %f1, %f2, %f3}}, %rd2, %rd5, 1, 1, 1, 0, 0;
             wgmma.commit_group.sync.aligned;
             wgmma.wait_group.sync.aligned 0;
             {repeat}
             mov.u32 %r4, %ctaid.x;
             mul.lo.u32 %r4, %r4, 128;
             add.u32 %r4, %r4, %r0;
             mul.wide.u32 %rd3, %r4, 4;
             add.u64 %rd3, %rd0, %rd3;
             st.global.f32 [%rd3], %f0;
             ret;"
        )
    }

    /// A row of `ctas` blocks of 128 threads that run `body`, which has each thread write its float of those at
    /// `[out]`, maybe from as many at `[in]`.
    fn handwritten(ctas: u32, body: String) -> Result<(), String> {
        handwritten_for(TargetSm::Sm90a, ctas, body)
    }

    fn handwritten_for(target: TargetSm, ctas: u32, body: String) -> Result<(), String> {
        audited(target, ctas, body).map(|_| ())
    }

    fn audited(target: TargetSm, ctas: u32, body: String) -> Result<Audited, String> {
        audit_of(target, &[("in", PtxType::U64), ("out", PtxType::U64)], &row_of_floats(ctas), body)
    }

    fn audit_of(
        target: TargetSm,
        params: &[(&str, PtxType)],
        abi: &FormalKernelAbi,
        body: String,
    ) -> Result<Audited, String> {
        let param = |(name, ty): &(&str, PtxType)| PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(*ty) };
        let kernel = PtxKernel {
            name: "handwritten".into(),
            params: params.iter().map(param).collect(),
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: Vec::new(),
            body: vec![body].into(),
        };
        audit_protocol(&kernel, abi, facts(target), 0)
    }

    fn row_of_floats(ctas: u32) -> FormalKernelAbi {
        let floats = FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            rank: Some(1),
            dims: [
                DimConstraint::Fixed(u64::from(128 * ctas)),
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
                DimConstraint::AnyPos,
            ],
            same_dtype_as_arg: None,
        };
        FormalKernelAbi {
            param_roles: vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0)],
            scalar_rules: vec![ScalarParamRule::Any; 2],
            tma_expectations: Vec::new(),
            arg_specs: vec![floats],
            ret_specs: vec![floats],
            scratch_specs: Vec::new(),
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: Vec::new(),
            required_block: [128, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(ctas), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
            smem_bytes: 8192,
            subbyte_fp4: false,
            starts: Default::default(),
            ptx_blake3: [0; 32],
        }
    }

    /// The final lane's clamp excludes lane 1 so it reads its own word. This
    /// is both an observable value and, used as an index, an out-of-bounds
    /// access the other lanes' clamps cannot justify.
    #[test]
    fn shuffled_indices_obey_the_receiving_lanes_clamp() {
        use crate::codegen::machine::launch::{ParamVal, read_u32s, s32_bytes, try_run_ptx_stmts};

        let body = |clamp: &str, source: &str| format!(
            "ld.param.u64 %rd0, [in];
             ld.param.u64 %rd1, [out];
             mov.u32 %r0, %tid.x;
             and.b32 %r1, %r0, 31;
             mov.u32 %r2, 31;
             mov.u32 %r5, 1;
             {clamp}
             shfl.sync.idx.b32 %r3, {source}, 1, %r2, 0xffffffff;
             mul.wide.u32 %rd2, %r3, 4;
             add.u64 %rd3, %rd0, %rd2;
             ld.global.u32 %r4, [%rd3];
             mul.wide.u32 %rd4, %r0, 4;
             add.u64 %rd5, %rd1, %rd4;
             st.global.u32 [%rd5], %r4;
             ret;"
        );
        let varying = body("xor.b32 %r2, %r1, 31;", "%r1");
        let result = try_run_ptx_stmts(
            &parse_ptx_body(&[&varying]).unwrap(), None, [1; 3], [1; 3], 32, 0,
            &[("in", ParamVal::Buf(0)), ("out", ParamVal::Buf(1))],
            vec![s32_bytes(&(0..32).collect::<Vec<_>>()), vec![0; 128]],
        ).unwrap();
        let mut expected = [1; 32];
        expected[31] = 31;
        assert_eq!(read_u32s(&result.buffers[1]), expected);

        let mut abi = row_of_floats(1);
        abi.arg_specs[0].dims[0] = DimConstraint::Fixed(2);
        let params = [("in", PtxType::U64), ("out", PtxType::U64)];
        let audit = |body| audit_of(TargetSm::Sm90a, &params, &abi, body);
        audit(body("", "%r1")).unwrap();
        audit(varying).expect_err("lane 31 reads past the pair");
        let unknown = "setp.eq.u32 %p0, %r1, 31; @%p0 ld.global.u32 %r2, [%rd0];";
        audit(body(unknown, "%r5")).expect_err("even a uniform source needs a known clamp in every lane");

        let half = |peer| body("mov.u32 %r3, 0; setp.lt.u32 %p0, %r1, 16;", "%r1")
            .replace("shfl.sync.idx.b32 %r3, %r1, 1, %r2, 0xffffffff;",
                     &format!("@%p0 shfl.sync.idx.b32 %r3, %r1, {peer}, %r2, 0xffff;"));
        audit(half(1)).unwrap();
        audit(half(16)).expect_err("a shuffle cannot read a nonparticipant");

        let exchange = |setup: &str, members: &str| {
            let code = format!(
                "ld.param.u64 %rd1, [out];
                 mov.u32 %r0, %laneid;
                 mov.u32 %r2, 0;
                 setp.lt.u32 %p0, %r0, 16;
                 {setup}
                 shfl.sync.bfly.b32 %r2, %r0, 1, 31, {members};
                 mul.wide.u32 %rd2, %r0, 4;
                 add.u64 %rd3, %rd1, %rd2;
                 st.global.u32 [%rd3], %r2;
                 L_END: ret;"
            );
            let result = try_run_ptx_stmts(
                &parse_ptx_body(&[&code]).unwrap(), None, [1; 3], [1; 3], 32, 0,
                &[("out", ParamVal::Buf(0))], vec![vec![0; 128]],
            ).unwrap();
            read_u32s(&result.buffers[0])
        };
        let nested = exchange("selp.u32 %r1, 0xffff, 0xffff0000, %p0;", "%r1");
        assert_eq!(nested, (0..32).map(|lane| lane ^ 1).collect::<Vec<_>>());
        let exited = exchange("@!%p0 bra L_END;", "0xffffffff");
        assert_eq!(exited[..16], nested[..16]);
        assert_eq!(exited[16..], [0; 16]);
    }

    /// An inner loop recomputes the row address from the enclosing loop's counter.
    /// Reentering it must see the next row even if a cached input is a vector of
    /// thread indices. A later row may overrun or change the membership of a
    /// shuffle. A missing barrier lets another warp see a producer too early.
    #[test]
    fn a_reentered_address_run_keeps_the_single_step_hazards() {
        let mut abi = row_of_floats(1);
        abi.arg_specs[0].dims[0] = DimConstraint::Fixed(256);
        let param = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
        for (rows, wait, mask, clean) in [
            (2, "bar.sync 0;", "0xffffffff", true),
            (3, "bar.sync 0;", "0xffffffff", false),
            (2, "", "0xffffffff", false),
            (2, "bar.sync 0;", "%r7", false),
        ] {
            let body = format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 L_ROW:
                 sub.u32 %r7, 0xffffffff, %r1;
                 mov.u32 %r2, 0;
                 L_TURN:
                 shfl.sync.bfly.b32 %r6, %r0, 1, 31, {mask};
                 mad.lo.u32 %r3, %r1, 128, %r6;
                 mul.wide.u32 %rd2, %r3, 4;
                 add.u64 %rd3, %rd0, %rd2;
                 ld.global.f32 %f1, [%rd3];
                 shl.b32 %r4, %r0, 2;
                 xor.b32 %r5, %r4, 128;
                 st.shared.f32 [%r4], %f1;
                 {wait}
                 ld.shared.f32 %f2, [%r5];
                 bar.sync 0;
                 add.u32 %r2, %r2, 1;
                 setp.lt.u32 %p0, %r2, 5;
                 @%p0 bra L_TURN;
                 add.u32 %r1, %r1, 1;
                 setp.lt.u32 %p1, %r1, {rows};
                 @%p1 bra L_ROW;
                 mul.wide.u32 %rd4, %r0, 4;
                 add.u64 %rd5, %rd1, %rd4;
                 st.global.f32 [%rd5], %f2;
                 ret;"
            );
            let kernel = PtxKernel {
                name: "reentered".into(), params: vec![param("in"), param("out")],
                directives: KernelDirectives::default(), extern_shared_sym: None,
                reg_decls: Vec::new(), body: vec![body].into(),
            };
            let mut program = Program::lower(kernel.body.stmts().unwrap()).unwrap();
            let run = |p: &Program<'_>| audit_program(&kernel, &abi, facts(TargetSm::Sm90a), 0, p)
                .map(|found| (found.starts, found.defects, found.alike_turns));
            let accelerated = run(&program);
            let reused = program.single_step();
            if !wait.is_empty() {
                assert!(reused);
            }
            let reference = run(&program);
            assert_eq!(reference.is_ok(), clean, "{reference:?}");
            assert_eq!(accelerated, reference);
        }
    }

    /// Bytes a loop moves from global to shared memory through registers could come by `cp.async` where each row of
    /// them starts at a multiple of its smallest copy (row 20063), which the launch's work counts; rows of an odd number
    /// of halves have only registers. A value computed from loaded ones is no copy of them.
    #[test]
    fn bytes_cp_async_could_copy_through_registers_are_counted() {
        let staged = |width: u32, carried: &str| {
            let halves = FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::Bf16),
                rank: Some(2),
                dims: [
                    DimConstraint::Fixed(2),
                    DimConstraint::Fixed(width.into()),
                    DimConstraint::AnyPos,
                    DimConstraint::AnyPos,
                    DimConstraint::AnyPos,
                ],
                same_dtype_as_arg: None,
            };
            let mut abi = row_of_floats(1);
            (abi.arg_specs, abi.ret_specs) = (vec![halves], vec![halves]);
            // Each turn, the threads move a row into shared memory and from there to the result.
            let body = format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [out];
                 mov.u32 %r0, %tid.x;
                 shl.b32 %r3, %r0, 1;
                 mov.u32 %r1, 0;
                 setp.ge.u32 %p0, %r0, {width};
                 L_TURN:
                 mad.lo.u32 %r2, %r1, {width}, %r0;
                 mul.wide.u32 %rd2, %r2, 2;
                 add.u64 %rd3, %rd0, %rd2;
                 add.u64 %rd4, %rd1, %rd2;
                 @!%p0 ld.global.u16 %h0, [%rd3];
                 {carried}
                 @!%p0 st.shared.u16 [%r3], %h0;
                 bar.sync 0;
                 @!%p0 ld.shared.u16 %h1, [%r3];
                 @!%p0 st.global.u16 [%rd4], %h1;
                 bar.sync 0;
                 add.u32 %r1, %r1, 1;
                 setp.lt.u32 %p1, %r1, 2;
                 @%p1 bra L_TURN;
                 ret;"
            );
            let param = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
            let kernel = PtxKernel {
                name: "staged".into(),
                params: vec![param("in"), param("out")],
                directives: KernelDirectives::default(),
                extern_shared_sym: None,
                reg_decls: Vec::new(),
                body: vec![body].into(),
            };
            let halves = BufferContract { dtype: BufferDType::Bf16, rank: 2, dims: [2, u64::from(width), 0, 0, 0] };
            let work = emitted_work((&kernel, 0), &abi, TargetSm::Sm90a, (&[halves], &[halves]), &[]).expect("a launch");
            work.staged_bytes
        };
        // Two turns of a row of 128 halves.
        assert_eq!(staged(128, ""), 2 * 128 * 2);
        assert_eq!(staged(127, ""), 0);
        assert_eq!(staged(128, "@!%p0 cvt.u32.u16 %r4, %h0; @!%p0 add.u32 %r4, %r4, 1; @!%p0 cvt.u16.u32 %h0, %r4;"), 0);
    }

    /// The turns of a loop that do what the turn before did, at places moved by as much, are taken at once, whether it
    /// tests for its end at its last statement or leaves from before it, and whether it stores, by the CTAs of a grid
    /// that follow one another's turns too; a load or store past its buffer's end in the last of them is refused all the
    /// same.
    #[test]
    fn the_alike_turns_of_a_loop_are_taken_at_once_and_its_last_turn_still_checked() {
        let turns = 512u64;
        // Each thread sums its column of `turns` rows, in a loop that tests for its end last.
        let last = format!(
            "mov.u32 %r1, 0;
             L_TURN:
             mad.lo.u32 %r2, %r1, 128, %r0;
             mul.wide.u32 %rd2, %r2, 4;
             add.u64 %rd3, %rd0, %rd2;
             ld.global.f32 %f1, [%rd3];
             add.f32 %f0, %f0, %f1;
             add.u32 %r1, %r1, 1;
             setp.lt.u32 %p0, %r1, {turns};
             @%p0 bra L_TURN;
             mul.wide.u32 %rd4, %r0, 4;
             add.u64 %rd5, %rd1, %rd4;
             st.global.f32 [%rd5], %f0;"
        );
        // Or in one that tests first and branches back unguarded, and then adds the sum of the other half-warp.
        let first = format!(
            "mov.u32 %r1, 0;
             L_TURN:
             setp.eq.u32 %p0, %r1, {turns};
             @%p0 bra L_DONE;
             mad.lo.u32 %r2, %r1, 128, %r0;
             mul.wide.u32 %rd2, %r2, 4;
             add.u64 %rd3, %rd0, %rd2;
             ld.global.f32 %f1, [%rd3];
             add.f32 %f0, %f0, %f1;
             add.u32 %r1, %r1, 1;
             bra L_TURN;
             L_DONE:
             mov.b32 %r5, %f0;
             shfl.sync.bfly.b32 %r6, %r5, 16, 31, 0xffffffff;
             mov.b32 %f2, %r6;
             add.f32 %f0, %f0, %f2;
             mul.wide.u32 %rd4, %r0, 4;
             add.u64 %rd5, %rd1, %rd4;
             st.global.f32 [%rd5], %f0;"
        );
        // Each thread copies its column, a row each turn: the result is written whole only if every turn's store is.
        let copy = format!(
            "mov.u32 %r1, 0;
             L_TURN:
             mad.lo.u32 %r2, %r1, 128, %r0;
             mul.wide.u32 %rd2, %r2, 4;
             add.u64 %rd3, %rd0, %rd2;
             add.u64 %rd4, %rd1, %rd2;
             ld.global.f32 %f1, [%rd3];
             st.global.f32 [%rd4], %f1;
             add.u32 %r1, %r1, 1;
             setp.lt.u32 %p0, %r1, {turns};
             @%p0 bra L_TURN;"
        );
        // Each CTA of a grid copies its block of columns: the result is written whole only if what each follower stores
        // in the turns taken at once is marked where it stores it.
        let ctas = 16u32;
        let grid = format!(
            "mov.u32 %r1, 0;
             mov.u32 %r7, %ctaid.x;
             mad.lo.u32 %r8, %r7, 128, %r0;
             L_TURN:
             mad.lo.u32 %r2, %r1, {width}, %r8;
             mul.wide.u32 %rd2, %r2, 4;
             add.u64 %rd3, %rd0, %rd2;
             add.u64 %rd4, %rd1, %rd2;
             ld.global.f32 %f1, [%rd3];
             st.global.f32 [%rd4], %f1;
             add.u32 %r1, %r1, 1;
             setp.lt.u32 %p0, %r1, {turns};
             @%p0 bra L_TURN;",
            width = 128 * ctas
        );
        let audit = |(rows, written, ctas): (u64, u64, u32), body: &str| {
            let floats = |count: u64| FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::F32),
                rank: Some(1),
                dims: [DimConstraint::Fixed(count), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
                same_dtype_as_arg: None,
            };
            let mut abi = row_of_floats(ctas);
            let columns = 128 * u64::from(ctas);
            (abi.arg_specs, abi.ret_specs) = (vec![floats(columns * rows)], vec![floats(columns * written)]);
            let body = format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [out];
                 mov.u32 %r0, %tid.x;
                 mov.f32 %f0, 0f00000000;
                 {body}
                 ret;"
            );
            audit_of(TargetSm::Sm90a, &[("in", PtxType::U64), ("out", PtxType::U64)], &abi, body)
        };
        // Two rows short puts the first place past the end inside the turns taken at once, whichever turn ends them.
        for (body, written, ctas) in [(&last, 1, 1), (&first, 1, 1), (&copy, turns, 1), (&grid, turns, ctas)] {
            let audited = audit((turns, written, ctas), body).expect("a kernel that reads its rows and writes its result");
            assert!(audited.alike_turns >= 4 * (turns - 8), "{} turns taken at once", audited.alike_turns);
            assert!(audit((turns - 2, written, ctas), body).is_err());
        }
        for (body, ctas) in [(&copy, 1), (&grid, ctas)] {
            assert!(audit((turns, turns - 2, ctas), body).is_err());
        }
    }

    /// A buffer has to start at a multiple of what a kernel moves at once, unless the kernel looks at its address first
    /// and asks for as much.
    #[test]
    fn a_kernel_that_looks_at_addresses_needs_no_more_than_its_elements() {
        let starts = |looks: &str, mask: u32| {
            let body = format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 {looks}
                 and.b32 %r1, %r1, {mask};
                 setp.ne.u32 %p0, %r1, 0;
                 @%p0 bra L_ONE;
                 setp.ge.u32 %p1, %r0, 32;
                 @%p1 bra L_END;
                 mul.wide.u32 %rd2, %r0, 16;
                 add.u64 %rd3, %rd0, %rd2;
                 add.u64 %rd4, %rd1, %rd2;
                 ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd3];
                 st.global.v4.f32 [%rd4], {{%f0, %f1, %f2, %f3}};
                 bra L_END;
                 L_ONE: mul.wide.u32 %rd2, %r0, 4;
                 add.u64 %rd3, %rd0, %rd2;
                 add.u64 %rd4, %rd1, %rd2;
                 ld.global.f32 %f0, [%rd3];
                 st.global.f32 [%rd4], %f0;
                 L_END: ret;"
            );
            let BufferStarts { args, rets, .. } = audited(TargetSm::Sm90a, 1, body).expect("a kernel without defects").starts;
            (args[0], rets[0])
        };
        let look = |at: &str| format!("cvt.u32.u64 %r2, {at}; or.b32 %r1, %r1, %r2;");
        let (reads, writes) = (look("%rd0"), look("%rd1"));
        let both = format!("{reads} {writes}");
        assert_eq!(starts("", 15), (16, 16));
        assert_eq!(starts(&both, 15), (4, 4));
        // It moves 16 bytes where both start 8 past a multiple of them.
        assert_eq!(starts(&both, 7), (16, 16));
        // Where it only looks at one, an odd place of that one hides what the other needs.
        assert_eq!(starts(&reads, 15), (4, 16));
        assert_eq!(starts(&writes, 15), (16, 4));
        // What it looks at holds the address on one path to there, though it holds no address on another, never taken.
        let either = format!(
            "setp.eq.u32 %p3, %r0, 1000;
             @%p3 bra L_NUMBER;
             mov.u64 %rd5, %rd0;
             bra L_EITHER;
             L_NUMBER: cvt.u64.u32 %rd5, %r0;
             L_EITHER: {}",
            look("%rd5")
        );
        assert_eq!(starts(&either, 15), (4, 16));
    }

    /// A kernel that reaches its elements by a product added to a buffer's address goes some way from that address, as
    /// by a sum, and needs no launch run again with its buffers started elsewhere; so does one that looks at a register
    /// only once it holds an address no longer.
    #[test]
    fn a_kernel_that_only_goes_some_way_from_addresses_does_not_look_at_them() {
        let audit = |reach: &str, after: &str| {
            let body = format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [out];
                 mov.u32 %r0, %tid.x;
                 setp.ge.u32 %p1, %r0, 32;
                 @%p1 bra L_END;
                 cvt.u64.u32 %rd2, %r0;
                 {reach}
                 ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd3];
                 st.global.v4.f32 [%rd4], {{%f0, %f1, %f2, %f3}};
                 {after}
                 L_END: ret;"
            );
            let audited = audited(TargetSm::Sm90a, 1, body).expect("a kernel without defects");
            (audited.starts.args[0], audited.starts.rets[0], audited.clusters)
        };
        let sums = "mul.lo.u64 %rd2, %rd2, 16; add.u64 %rd3, %rd0, %rd2; add.u64 %rd4, %rd1, %rd2;";
        let summed = audit(sums, "");
        assert_eq!((summed.0, summed.1), (16, 16));
        assert_eq!(audit("mad.lo.u64 %rd3, %rd2, 16, %rd0; mad.lo.u64 %rd4, %rd2, 16, %rd1;", ""), summed);
        assert_eq!(audit(sums, "cvt.u64.u32 %rd3, %r0; cvt.u32.u64 %r2, %rd3;"), summed);
    }

    /// What TMA reads starts where its tensor map needs it to.
    #[test]
    fn a_tensor_map_that_interleaves_32_bytes_needs_a_multiple_of_them() {
        let GeneratedKernel { module, mut formal_abi, .. } = gemm_of(TargetSm::Sm100a, 1, 16, SwizzleMode::B32);
        let starts = |abi: &FormalKernelAbi| {
            audit_protocol(&module.kernels[0], abi, facts(TargetSm::Sm100a), 0).expect("a synchronized kernel").starts.args
        };
        assert_eq!(starts(&formal_abi), [16, 16]);
        formal_abi.tma_expectations.iter_mut().for_each(|map| map.interleave = TmaInterleave::B32);
        assert_eq!(starts(&formal_abi), [32, 32]);
    }

    /// A kernel may look at an address and still not heed it, for small operands or for large ones.
    #[test]
    fn a_kernel_that_heeds_addresses_only_at_some_sizes_needs_them_aligned() {
        let mut abi = row_of_floats(1);
        abi.param_roles.push(FormalParamRole::ScalarU32);
        abi.scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
        abi.arg_specs[0].dims[0] = DimConstraint::AnyPos;
        abi.ret_specs[0].dims[0] = DimConstraint::EqArgDim { arg: 0, dim: 0 };
        abi.grid_rules[0] = GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 512, mul: 1 };
        // Each thread copies 4 floats, read at once if the operand starts at a multiple of 16 bytes or `anyway`.
        let starts = |anyway: &str| {
            let each: String = (0..4)
                .map(|i| {
                    format!(
                        "add.u32 %r4, %r2, {i};
                         setp.lt.u32 %p3, %r4, %r1;
                         and.pred %p4, %p3, %p5;
                         @%p4 ld.global.f32 %f{i}, [%rd6];
                         @%p3 st.global.f32 [%rd7], %f{i};
                         add.u64 %rd6, %rd6, 4;
                         add.u64 %rd7, %rd7, 4;"
                    )
                })
                .collect();
            let body = format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [out];
                 ld.param.u32 %r1, [n];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r2, %ctaid.x;
                 mad.lo.u32 %r2, %r2, 128, %r0;
                 mul.lo.u32 %r2, %r2, 4;
                 cvt.u32.u64 %r3, %rd0;
                 and.b32 %r3, %r3, 15;
                 setp.eq.u32 %p0, %r3, 0;
                 {anyway}
                 or.pred %p0, %p0, %p1;
                 add.u32 %r4, %r2, 4;
                 setp.le.u32 %p2, %r4, %r1;
                 and.pred %p0, %p0, %p2;
                 not.pred %p5, %p0;
                 mul.wide.u32 %rd2, %r2, 4;
                 add.u64 %rd6, %rd0, %rd2;
                 add.u64 %rd7, %rd1, %rd2;
                 @%p0 ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd6];
                 {each}
                 ret;"
            );
            let params = [("in", PtxType::U64), ("out", PtxType::U64), ("n", PtxType::U32)];
            audit_of(TargetSm::Sm90a, &params, &abi, body).expect("a kernel without defects").starts
        };
        let needs = |arg: u8| BufferStarts { args: vec![arg], rets: vec![4], scratches: Vec::new() };
        assert_eq!(starts("setp.eq.u32 %p1, %r1, 0;"), needs(4));
        assert_eq!(starts("setp.le.u32 %p1, %r1, 512;"), needs(16));
        assert_eq!(starts("setp.gt.u32 %p1, %r1, 512;"), needs(16));
    }

    /// A scratch of zeros a launch's clusters only add to (a split depth's sums) is an accumulator, checked as a result of
    /// zeros is however open its launch: clusters adding to the same bytes do not race. One cluster reading bytes another
    /// adds to does.
    #[test]
    fn clusters_adding_to_a_zeroed_scratch_do_not_race_and_one_reading_it_does() {
        use crate::codegen::abi::ScratchFactor;
        let mut abi = row_of_floats(2);
        // A float for each of the operand's (`grows_with_operands`).
        abi.scratch_specs = vec![FormalScratchSpec {
            min_align: 16,
            size_factors: [ScratchFactor::ArgDim { arg: 0, dim: 0 }, ScratchFactor::Fixed(4), ScratchFactor::One, ScratchFactor::One],
            needs_initialized: true,
            writes_output: true,
            unique_writes: false,
        }];
        abi.param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::Scratch(0), FormalParamRole::DeviceRet(0)];
        abi.scalar_rules = vec![ScalarParamRule::Any; 3];
        let mut open = abi.clone();
        open.grid_rules[0] = GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 128, mul: 1 };
        let params = [("in", PtxType::U64), ("scratch", PtxType::U64), ("out", PtxType::U64)];
        let body = |scratch: &str| {
            format!(
                "ld.param.u64 %rd0, [in];
                 ld.param.u64 %rd1, [scratch];
                 ld.param.u64 %rd2, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, %ctaid.x;
                 mad.lo.u32 %r2, %r1, 128, %r0;
                 mul.wide.u32 %rd3, %r2, 4;
                 add.u64 %rd4, %rd0, %rd3;
                 add.u64 %rd5, %rd2, %rd3;
                 ld.global.f32 %f0, [%rd4];
                 st.global.f32 [%rd5], %f0;
                 setp.ne.u32 %p0, %r0, 0;
                 @%p0 bra L_DONE;
                 setp.eq.u32 %p1, %r1, 0;
                 {scratch}
                 L_DONE: ret;"
            )
        };
        let added = body("red.global.add.f32 [%rd1], %f0;");
        for abi in [&abi, &open] {
            assert!(audit_of(TargetSm::Sm90a, &params, abi, added.clone()).is_ok());
        }
        let read = body("@%p1 red.global.add.f32 [%rd1], %f0;\n @!%p1 ld.global.f32 %f1, [%rd1];");
        let raced = audit_of(TargetSm::Sm90a, &params, &abi, read).expect_err("a read of bytes another cluster adds to");
        assert!(raced.contains("cross-cluster data race"), "{raced}");
    }

    #[test]
    fn reduction_scratch_above_full_cluster_limit_checks_bounds_and_fixed_sub_arg_dim() {
        use crate::codegen::abi::ScratchFactor;
        use crate::codegen::ir::{KernelDirectives, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
        let make_sub_abi = |dim_constraint: DimConstraint| {
            let mut abi = row_of_floats(2);
            abi.arg_specs[0].dims[0] = dim_constraint;
            abi.ret_specs[0].dims[0] = DimConstraint::AnyPos;
            abi.grid_rules[0] = GridDimRule::Fixed(65);
            abi.scratch_specs = vec![FormalScratchSpec::new(
                16,
                [
                    ScratchFactor::SubArgDim { arg: 0, dim: 0, sub: 1 },
                    ScratchFactor::Fixed(4),
                    ScratchFactor::One,
                    ScratchFactor::One,
                ],
                true,
                true,
            )];
            abi.param_roles = vec![
                FormalParamRole::DeviceArg(0),
                FormalParamRole::Scratch(0),
                FormalParamRole::DeviceRet(0),
            ];
            abi.scalar_rules = vec![ScalarParamRule::Any; 3];
            abi
        };
        let run_case = |dim_constraint: DimConstraint, scratch_op: &str| {
            let abi = make_sub_abi(dim_constraint);
            let kernel = PtxKernel {
                name: "red_oob_above_64".into(),
                params: vec![
                    PtxParam { name: "in".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                    PtxParam { name: "scratch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                    PtxParam { name: "out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                ],
                directives: KernelDirectives {
                    reqntid: Some([32, 1, 1]),
                    maxntid: None,
                    minnctapersm: Some(1),
                    reqnctapercluster: None,
                },
                extern_shared_sym: None,
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                ],
                body: vec![
                    "ld.param.u64 %rd0, [in];".to_string(),
                    "ld.param.u64 %rd1, [scratch];".to_string(),
                    "ld.param.u64 %rd2, [out];".to_string(),
                    "mov.f32 %f0, 0f3F800000;".to_string(),
                    scratch_op.to_string(),
                    "ret;".to_string(),
                ]
                .into(),
            };
            let args = [BufferContract { dtype: BufferDType::F32, rank: 1, dims: [2, 0, 0, 0, 0] }];
            let rets = [BufferContract { dtype: BufferDType::F32, rank: 1, dims: [2, 0, 0, 0, 0] }];
            (
                grows_with_operands(&abi.scratch_specs[0], &abi),
                verify_launch_scratch_coverage(&kernel, &abi, TargetSm::Sm90a, &args, &rets, &[]),
            )
        };

        // 1. Fixed(2) with SubArgDim(sub=1) does NOT grow; >64 clusters with OOB +4 must fail and +0 must pass.
        let (fixed_grows, fixed_oob) =
            run_case(DimConstraint::Fixed(2), "red.global.add.f32 [%rd1 + 4], %f0;");
        assert!(!fixed_grows, "SubArgDim over Fixed(2) must not count as operand growth");
        assert!(fixed_oob.is_err(), "OOB reduction at scratch+4 on 4-byte scratch (>64 clusters) must fail");
        let (_, fixed_ok) = run_case(DimConstraint::Fixed(2), "red.global.add.f32 [%rd1], %f0;");
        assert!(fixed_ok.is_ok(), "in-bounds commuting reduction at scratch+0 (>64 clusters) must pass: {fixed_ok:?}");

        // 2. Even with AnyPos (grows_with_operands == true), OOB reduction at scratch+4 on >64 clusters MUST fail.
        let (any_grows, any_oob) =
            run_case(DimConstraint::AnyPos, "red.global.add.f32 [%rd1 + 4], %f0;");
        assert!(any_grows, "SubArgDim over AnyPos grows with operands");
        assert!(any_oob.is_err(), "OOB reduction at scratch+4 must still fail when scratch grows");
        let (_, any_ok) = run_case(DimConstraint::AnyPos, "red.global.add.f32 [%rd1], %f0;");
        assert!(any_ok.is_ok(), "valid commuting reduction at scratch+0 must pass: {any_ok:?}");

        // 3. Unsampled interior-CTA OOB (`ctaid.x == 17 ? 4 : 0` via `selp`) MUST fail in BOTH
        //    `verify_launch_scratch_coverage` and `audit_protocol` (no sampling escape hatch!).
        //    Use `AtLeast(2)` so `audit_protocol`'s minimum shape satisfies `SubArgDim(sub=1) >= 1`
        //    and exercises `AbiWide` on real launches (verified by the in-bounds control below).
        let abi_selp = make_sub_abi(DimConstraint::AtLeast(2));
        let selp_kernel = PtxKernel {
            name: "red_selp_cta17_oob".into(),
            params: vec![
                PtxParam { name: "in".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "scratch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            ],
            directives: KernelDirectives {
                reqntid: Some([32, 1, 1]),
                maxntid: None,
                minnctapersm: Some(1),
                reqnctapercluster: None,
            },
            extern_shared_sym: None,
            reg_decls: vec![
                PtxRegDecl::named(PtxType::Pred, &["%p0"]),
                PtxRegDecl::named(PtxType::U32, &["%r0"]),
                PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2", "%rd3"]),
                PtxRegDecl::named(PtxType::F32, &["%f0"]),
            ],
            body: vec![
                "ld.param.u64 %rd0, [in];".to_string(),
                "ld.param.u64 %rd1, [scratch];".to_string(),
                "ld.param.u64 %rd2, [out];".to_string(),
                "mov.f32 %f0, 0f3F800000;".to_string(),
                "mov.u32 %r0, %ctaid.x;".to_string(),
                "setp.eq.u32 %p0, %r0, 17;".to_string(),
                "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                "add.u64 %rd1, %rd1, %rd3;".to_string(),
                "red.global.add.f32 [%rd1], %f0;".to_string(),
                "ret;".to_string(),
            ]
            .into(),
        };
        let args = [BufferContract { dtype: BufferDType::F32, rank: 1, dims: [2, 0, 0, 0, 0] }];
        let rets = [BufferContract { dtype: BufferDType::F32, rank: 1, dims: [2, 0, 0, 0, 0] }];
        assert!(
            verify_launch_scratch_coverage(&selp_kernel, &abi_selp, TargetSm::Sm90a, &args, &rets, &[]).is_err(),
            "unsampled CTA 17 OOB via selp MUST be rejected by verify_launch_scratch_coverage"
        );
        assert!(
            audit_protocol(&selp_kernel, &abi_selp, facts(TargetSm::Sm90a), 0).is_err(),
            "unsampled CTA 17 OOB via selp MUST be rejected by audit_protocol"
        );

        // 4. 32-bit negative-immediate compares (`setp.eq.u32`, `setp.le.u32`, plus derived
        //    `SubFromConst` and `AddConst` guards from negative immediates): `Imm::Neg(-1)` /
        //    `Imm::Neg(-2)` have raw 64-bit bits `u64::MAX` / `u64::MAX - 1`, which PTX operates on
        //    modulo 2^32. Guarding the OOB reduction by `%p1` must stay reachable (never pruned by
        //    truncated direct or inverse origin facts) and fail in both concrete and ABI-wide audits.
        for (name, guard_insts) in [
            (
                "red_selp_neg1_eq_oob",
                &["selp.u32 %r1, 0xffffffff, 0, %p0;", "setp.eq.u32 %p1, %r1, -1;"][..],
            ),
            (
                "red_selp_neg1_le_oob",
                &["selp.u32 %r1, 0xffffffff, 0, %p0;", "setp.le.u32 %p1, -1, %r1;"][..],
            ),
            (
                "red_selp_neg_sub_from_const_oob",
                &[
                    "mov.u32 %r1, -1;",
                    "sub.u32 %r1, %r1, -2;",
                    "setp.ge.u32 %p1, %r1, 1;",
                ][..],
            ),
            (
                "red_selp_neg_add_const_oob",
                &[
                    "mov.u32 %r1, 1;",
                    "add.u32 %r1, -2, %r1;",
                    "setp.le.u32 %p1, %r1, -1;",
                ][..],
            ),
        ] {
            let mut body = vec![
                "ld.param.u64 %rd0, [in];".to_string(),
                "ld.param.u64 %rd1, [scratch];".to_string(),
                "ld.param.u64 %rd2, [out];".to_string(),
                "mov.f32 %f0, 0f3F800000;".to_string(),
                "mov.u32 %r0, %ctaid.x;".to_string(),
                "setp.eq.u32 %p0, %r0, 17;".to_string(),
                "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                "add.u64 %rd1, %rd1, %rd3;".to_string(),
            ];
            body.extend(guard_insts.iter().map(|s| (*s).to_string()));
            body.push("@%p1 red.global.add.f32 [%rd1], %f0;".to_string());
            body.push("ret;".to_string());
            let neg1_kernel = PtxKernel {
                name: name.into(),
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p0", "%p1"]),
                    PtxRegDecl::named(PtxType::U32, &["%r0", "%r1"]),
                    PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2", "%rd3"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                ],
                body: body.into(),
                ..selp_kernel.clone()
            };
            assert!(
                verify_launch_scratch_coverage(&neg1_kernel, &abi_selp, TargetSm::Sm90a, &args, &rets, &[]).is_err(),
                "{name}: 32-bit negative-immediate guard over OOB reduction MUST remain reachable in concrete check"
            );
            assert!(
                audit_protocol(&neg1_kernel, &abi_selp, facts(TargetSm::Sm90a), 0).is_err(),
                "{name}: 32-bit negative-immediate guard over OOB reduction MUST remain reachable in audit_protocol"
            );
        }

        // 5. Unconstrained `ScalarU32 Any k` (`k == 17 ? 4 : 0`): `audit_protocol` sweeps only
        //    `k in {0, 1}`, so `AbiWide` MUST treat `ScalarParamRule::Any` as Top and reject OOB
        //    while accepting the same non-affine selection shifted right by 3 (`>> 3 == 0`) in both
        //    concrete and ABI-wide scopes.
        let mut abi_free_k = abi_selp.clone();
        abi_free_k.param_roles.push(FormalParamRole::ScalarU32);
        abi_free_k.scalar_rules.push(ScalarParamRule::Any);
        let mut free_k_params = selp_kernel.params.clone();
        free_k_params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        let free_k_kernel = PtxKernel {
            name: "red_free_scalar_k17_oob".into(),
            params: free_k_params.clone(),
            body: vec![
                "ld.param.u64 %rd0, [in];".to_string(),
                "ld.param.u64 %rd1, [scratch];".to_string(),
                "ld.param.u64 %rd2, [out];".to_string(),
                "ld.param.u32 %r0, [p_k];".to_string(),
                "mov.f32 %f0, 0f3F800000;".to_string(),
                "setp.eq.u32 %p0, %r0, 17;".to_string(),
                "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                "add.u64 %rd1, %rd1, %rd3;".to_string(),
                "red.global.add.f32 [%rd1], %f0;".to_string(),
                "ret;".to_string(),
            ]
            .into(),
            ..selp_kernel.clone()
        };
        assert!(
            audit_protocol(&free_k_kernel, &abi_free_k, facts(TargetSm::Sm90a), 0).is_err(),
            "unconstrained ScalarU32 Any k==17 OOB MUST be rejected under AbiWide audit_protocol"
        );
        let free_k_ok_kernel = PtxKernel {
            name: "red_free_scalar_k17_shr3_ok".into(),
            params: free_k_params,
            body: vec![
                "ld.param.u64 %rd0, [in];".to_string(),
                "ld.param.u64 %rd1, [scratch];".to_string(),
                "ld.param.u64 %rd2, [out];".to_string(),
                "ld.param.u32 %r0, [p_k];".to_string(),
                "mov.f32 %f0, 0f3F800000;".to_string(),
                "setp.eq.u32 %p0, %r0, 17;".to_string(),
                "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                "shr.u64 %rd3, %rd3, 3;".to_string(),
                "add.u64 %rd1, %rd1, %rd3;".to_string(),
                "red.global.add.f32 [%rd1], %f0;".to_string(),
                "ret;".to_string(),
            ]
            .into(),
            ..selp_kernel.clone()
        };
        assert!(
            verify_launch_scratch_coverage(
                &free_k_ok_kernel,
                &abi_free_k,
                TargetSm::Sm90a,
                &args,
                &rets,
                &[KernelParamBinding::ScalarU32(17)],
            )
            .is_ok(),
            "non-affine Any-k selection shifted to 0 must pass concrete scratch check"
        );
        assert!(
            audit_protocol(&free_k_ok_kernel, &abi_free_k, facts(TargetSm::Sm90a), 0).is_ok(),
            "non-affine Any-k selection shifted to 0 must pass AbiWide audit_protocol"
        );

        // 6. Narrow scalar (`ld.param.u8`) and vector (`ld.param.v4.u8`) loads of an `EqArgDim`
        //    parameter tied to `Fixed(256)` (and dynamic `AnyPos`): byte 0 is `0`, byte 1 is `1`,
        //    and vector loads must update every destination lane rather than leaving stale values.
        for (name, dim1_rule, load_insts) in [
            (
                "red_selp_param_u8_fixed256_oob",
                DimConstraint::Fixed(256),
                &["ld.param.u8 %r1, [p_n];", "setp.eq.u32 %p1, %r1, 0;"][..],
            ),
            (
                "red_selp_param_u8_anypos_oob",
                DimConstraint::AnyPos,
                &[
                    "ld.param.u32 %r2, [p_n];",
                    "mov.u32 %r3, 0;",
                    "setp.lt.u32 %p2, %r3, %r2;",
                    "@!%p2 bra L_U8_SKIP;",
                    "ld.param.u8 %r1, [p_n];",
                    "sub.u32 %r1, %r1, %r3;",
                    "setp.eq.u32 %p1, %r1, 0;",
                    "@%p1 red.global.add.f32 [%rd1], %f0;",
                    "L_U8_SKIP:",
                ][..],
            ),
            (
                "red_selp_param_v4_u8_fixed256_oob",
                DimConstraint::Fixed(256),
                &[
                    "mov.u32 %r1, 0;",
                    "ld.param.v4.u8 {%r2, %r1, %r3, %r4}, [p_n];",
                    "setp.eq.u32 %p1, %r1, 1;",
                ][..],
            ),
            (
                "red_selp_param_v4_u8_anypos_oob",
                DimConstraint::AnyPos,
                &[
                    "mov.u32 %r1, 0;",
                    "ld.param.v4.u8 {%r2, %r1, %r3, %r4}, [p_n];",
                    "setp.eq.u32 %p1, %r1, 1;",
                ][..],
            ),
        ] {
            let mut abi_u8 = abi_selp.clone();
            abi_u8.arg_specs[0].rank = Some(2);
            abi_u8.arg_specs[0].dims[1] = dim1_rule;
            abi_u8.param_roles.push(FormalParamRole::ScalarU32);
            abi_u8.scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
            let mut u8_params = selp_kernel.params.clone();
            u8_params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
            let mut body = vec![
                "ld.param.u64 %rd0, [in];".to_string(),
                "ld.param.u64 %rd1, [scratch];".to_string(),
                "ld.param.u64 %rd2, [out];".to_string(),
                "mov.f32 %f0, 0f3F800000;".to_string(),
                "mov.u32 %r0, %ctaid.x;".to_string(),
                "setp.eq.u32 %p0, %r0, 17;".to_string(),
                "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                "add.u64 %rd1, %rd1, %rd3;".to_string(),
            ];
            body.extend(load_insts.iter().map(|s| (*s).to_string()));
            if !load_insts.iter().any(|s| s.contains("red.global")) {
                body.push("@%p1 red.global.add.f32 [%rd1], %f0;".to_string());
            }
            body.push("ret;".to_string());
            let u8_kernel = PtxKernel {
                name: name.into(),
                params: u8_params,
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p0", "%p1", "%p2"]),
                    PtxRegDecl::named(PtxType::U32, &["%r0", "%r1", "%r2", "%r3", "%r4"]),
                    PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2", "%rd3"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                ],
                body: body.into(),
                ..selp_kernel.clone()
            };
            let args_2d =
                [BufferContract { dtype: BufferDType::F32, rank: 2, dims: [2, 256, 0, 0, 0] }];
            assert!(
                verify_launch_scratch_coverage(&u8_kernel, &abi_u8, TargetSm::Sm90a, &args_2d, &rets, &[]).is_err(),
                "{name}: narrow/vector ld.param guard over OOB reduction MUST remain reachable in concrete check"
            );
            assert!(
                audit_protocol(&u8_kernel, &abi_u8, facts(TargetSm::Sm90a), 0).is_err(),
                "{name}: narrow/vector ld.param guard over OOB reduction MUST remain reachable in audit_protocol"
            );
        }

        // 7. Rank-polymorphic (`rank: None`) arg specs ignore `spec.dims` at `eval_launch` (every axis
        //    is effectively `AnyPos`), so a dormant `LogicalFixed(64)` on dim 0 must NEVER price the
        //    scratch at 64 elements or pin `EqArgDim(0, 0)` to 64.
        {
            let mut abi_poly = abi_selp.clone();
            abi_poly.arg_specs[0].rank = None;
            abi_poly.arg_specs[0].dims[0] = DimConstraint::LogicalFixed(64);
            abi_poly.scratch_specs = vec![FormalScratchSpec {
                min_align: 16,
                size_factors: [
                    ScratchFactor::ArgDim { arg: 0, dim: 0 },
                    ScratchFactor::Fixed(4),
                    ScratchFactor::One,
                    ScratchFactor::One,
                ],
                needs_initialized: true,
                writes_output: true,
                unique_writes: false,
            }];
            abi_poly.param_roles.push(FormalParamRole::ScalarU32);
            abi_poly.scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
            let mut poly_params = selp_kernel.params.clone();
            poly_params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
            let poly_kernel = PtxKernel {
                name: "red_poly_dormant_logical_fixed_oob".into(),
                params: poly_params,
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p0", "%p1"]),
                    PtxRegDecl::named(PtxType::U32, &["%r0", "%r1"]),
                    PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2", "%rd3"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                ],
                body: vec![
                    "ld.param.u64 %rd0, [in];".to_string(),
                    "ld.param.u64 %rd1, [scratch];".to_string(),
                    "ld.param.u64 %rd2, [out];".to_string(),
                    "mov.f32 %f0, 0f3F800000;".to_string(),
                    "mov.u32 %r0, %ctaid.x;".to_string(),
                    "setp.eq.u32 %p0, %r0, 17;".to_string(),
                    "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                    "add.u64 %rd1, %rd1, %rd3;".to_string(),
                    "ld.param.u32 %r1, [p_n];".to_string(),
                    "setp.eq.u32 %p1, %r1, 1;".to_string(),
                    "@%p1 red.global.add.f32 [%rd1], %f0;".to_string(),
                    "ret;".to_string(),
                ]
                .into(),
                ..selp_kernel.clone()
            };
            let args_1 = [BufferContract { dtype: BufferDType::F32, rank: 1, dims: [1, 0, 0, 0, 0] }];
            assert!(
                verify_launch_scratch_coverage(&poly_kernel, &abi_poly, TargetSm::Sm90a, &args_1, &rets, &[]).is_err(),
                "rank=None dormant LogicalFixed(64) OOB at extent=1 MUST fail concrete check"
            );
            assert!(
                audit_protocol(&poly_kernel, &abi_poly, facts(TargetSm::Sm90a), 0).is_err(),
                "rank=None dormant LogicalFixed(64) OOB MUST fail audit_protocol"
            );
        }

        // 8. Refined `selp.u16` / `selp.u32` arms must normalize to instruction width before joining,
        //    so e.g. `selp.u16 %h1, 0x1ffff, 0, %p0` yields `0xffff` and never prunes the reachable OOB.
        {
            let selp_u16_kernel = PtxKernel {
                name: "red_selp_u16_trunc_oob".into(),
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p0", "%p1"]),
                    PtxRegDecl::named(PtxType::U16, &["%h1"]),
                    PtxRegDecl::named(PtxType::U32, &["%r0", "%r1"]),
                    PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2", "%rd3"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                ],
                body: vec![
                    "ld.param.u64 %rd0, [in];".to_string(),
                    "ld.param.u64 %rd1, [scratch];".to_string(),
                    "ld.param.u64 %rd2, [out];".to_string(),
                    "mov.f32 %f0, 0f3F800000;".to_string(),
                    "mov.u32 %r0, %ctaid.x;".to_string(),
                    "setp.eq.u32 %p0, %r0, 17;".to_string(),
                    "selp.b64 %rd3, 4, 0, %p0;".to_string(),
                    "add.u64 %rd1, %rd1, %rd3;".to_string(),
                    "selp.u16 %h1, 131071, 0, %p0;".to_string(),
                    "cvt.u32.u16 %r1, %h1;".to_string(),
                    "setp.eq.u32 %p1, %r1, 65535;".to_string(),
                    "@%p1 red.global.add.f32 [%rd1], %f0;".to_string(),
                    "ret;".to_string(),
                ]
                .into(),
                ..selp_kernel.clone()
            };
            assert!(
                verify_launch_scratch_coverage(&selp_u16_kernel, &abi_selp, TargetSm::Sm90a, &args, &rets, &[]).is_err(),
                "selp.u16 width-normalized branch over CTA-17 OOB MUST fail concrete check"
            );
            assert!(
                audit_protocol(&selp_u16_kernel, &abi_selp, facts(TargetSm::Sm90a), 0).is_err(),
                "selp.u16 width-normalized branch over CTA-17 OOB MUST fail audit_protocol"
            );
            // Positive control: `selp.u32 %r1, -1, 0, %p0` normalizes `-1` to `u32::MAX` (never
            // `u64::MAX`), so refining `%r1 < 1` proves the reduction at `scratch + %r1 * 4` safe.
            let selp_u32_ok_kernel = PtxKernel {
                name: "red_selp_u32_neg1_in_bounds".into(),
                reg_decls: vec![
                    PtxRegDecl::named(PtxType::Pred, &["%p0", "%p1"]),
                    PtxRegDecl::named(PtxType::U32, &["%r0", "%r1"]),
                    PtxRegDecl::named(PtxType::U64, &["%rd0", "%rd1", "%rd2", "%rd3"]),
                    PtxRegDecl::named(PtxType::F32, &["%f0"]),
                ],
                body: vec![
                    "ld.param.u64 %rd0, [in];".to_string(),
                    "ld.param.u64 %rd1, [scratch];".to_string(),
                    "ld.param.u64 %rd2, [out];".to_string(),
                    "mov.f32 %f0, 0f3F800000;".to_string(),
                    "mov.u32 %r0, %ctaid.x;".to_string(),
                    "setp.eq.u32 %p0, %r0, 17;".to_string(),
                    "selp.u32 %r1, -1, 0, %p0;".to_string(),
                    "setp.lt.u32 %p1, %r1, 1;".to_string(),
                    "mul.wide.u32 %rd3, %r1, 4;".to_string(),
                    "add.u64 %rd1, %rd1, %rd3;".to_string(),
                    "@%p1 red.global.add.f32 [%rd1], %f0;".to_string(),
                    "ret;".to_string(),
                ]
                .into(),
                ..selp_kernel.clone()
            };
            assert!(
                verify_launch_scratch_coverage(&selp_u32_ok_kernel, &abi_selp, TargetSm::Sm90a, &args, &rets, &[]).is_ok(),
                "selp.u32 -1/0 refined by < 1 MUST pass concrete check"
            );
            assert!(
                audit_protocol(&selp_u32_ok_kernel, &abi_selp, facts(TargetSm::Sm90a), 0).is_ok(),
                "selp.u32 -1/0 refined by < 1 MUST pass audit_protocol"
            );
        }
    }

    /// The CTAs of a grid that each write scratch of their own, which the audit showed none reads or writes another's
    /// of, run again at a moved start of what they look at only where they may differ: the first few and the last.
    #[test]
    fn ctas_shown_apart_in_scratch_run_again_at_moved_starts_only_where_they_differ() {
        use crate::codegen::abi::ScratchFactor;
        let ctas = 32u32;
        let mut abi = row_of_floats(ctas);
        abi.scratch_specs = vec![FormalScratchSpec {
            min_align: 16,
            size_factors: [ScratchFactor::GridDim(0), ScratchFactor::Fixed(512), ScratchFactor::One, ScratchFactor::One],
            needs_initialized: false,
            writes_output: true,
            unique_writes: false,
        }];
        abi.param_roles =
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::Scratch(0), FormalParamRole::DeviceRet(0)];
        abi.scalar_rules = vec![ScalarParamRule::Any; 3];
        // Each thread moves four floats, as a vector where its input starts at a multiple of 16 bytes.
        let body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            cvt.u32.u64 %r3, %rd0;
            and.b32 %r3, %r3, 15;
            setp.eq.u32 %p1, %r3, 0;
            @%p1 ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            @!%p1 ld.global.f32 %f0, [%rd0];
            @!%p1 ld.global.f32 %f1, [%rd0+4];
            @!%p1 ld.global.f32 %f2, [%rd0+8];
            @!%p1 ld.global.f32 %f3, [%rd0+12];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let params = [("in", PtxType::U64), ("scratch", PtxType::U64), ("out", PtxType::U64)];
        let audited = audit_of(TargetSm::Sm90a, &params, &abi, body.into()).expect("scratch of each CTA's own");
        assert_eq!(audited.starts, BufferStarts { args: vec![4], rets: vec![16], scratches: vec![16] });
        assert!(audited.clusters < 2 * ctas as usize, "{} clusters run, of a grid of {ctas}", audited.clusters);
    }

    #[test]
    fn scratch_buffer_starts_track_vector_alignment_and_roundtrip_abi_wire() {
        use crate::codegen::abi::ScratchFactor;
        let mut abi = row_of_floats(4);
        // 4 CTAs * 32 threads * 16 B = 2048 B exact span.
        abi.scratch_specs = vec![FormalScratchSpec::new(
            16,
            [ScratchFactor::GridDim(0), ScratchFactor::Fixed(512), ScratchFactor::One, ScratchFactor::One],
            false,
            true,
        )];
        abi.param_roles =
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::Scratch(0), FormalParamRole::DeviceRet(0)];
        abi.scalar_rules = vec![ScalarParamRule::Any; 3];
        let scratch_ptx = |oob_lbl: &str, add_in: bool, ops: &str| {
            let in_step = if add_in { "add.u64 %rd0, %rd0, %rd3;" } else { "" };
            format!(
                "ld.param.u64 %rd0, [in]; ld.param.u64 %rd1, [scratch]; ld.param.u64 %rd2, [out]; \
                 mov.u32 %r0, %tid.x; setp.ge.u32 %p0, %r0, 32; @%p0 bra {oob_lbl}; \
                 mov.u32 %r1, %ctaid.x; mul.lo.u32 %r1, %r1, 32; add.u32 %r1, %r1, %r0; \
                 mul.wide.u32 %rd3, %r1, 16; {in_step} add.u64 %rd1, %rd1, %rd3; add.u64 %rd2, %rd2, %rd3; \
                 {ops} L_DONE: ret;"
            )
        };
        let write_body_buf = scratch_ptx(
            "L_DONE",
            true,
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0]; \
             st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3}; \
             st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};",
        );
        let write_body = write_body_buf.as_str();
        let params = [("in", PtxType::U64), ("scratch", PtxType::U64), ("out", PtxType::U64)];
        let audited =
            audit_of(TargetSm::Sm90a, &params, &abi, write_body.into()).expect("exact scratch write audits");
        assert_eq!(audited.starts, BufferStarts { args: vec![16], rets: vec![16], scratches: vec![16] });
        abi.starts = audited.starts;
        abi.ptx_blake3 = [1; 32];
        let wire = encode_formal_abi(&abi).unwrap();
        assert_eq!(decode_formal_abi(&wire).unwrap(), abi);

        // Out-of-bounds write past declared span (1024 B < 2048 B written) must be refused.
        let mut short_abi = abi.clone();
        short_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 1024, false, true);
        assert!(audit_of(TargetSm::Sm90a, &params, &short_abi, write_body.into()).is_err());

        // Under-written producer scratch (4096 B declared, 2048 B written) must be refused.
        let mut oversized_abi = abi.clone();
        oversized_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 4096, false, true);
        let under = audit_of(TargetSm::Sm90a, &params, &oversized_abi, write_body.into())
            .expect_err("under-written producer scratch must fail coverage");
        assert!(under.contains("scratch 0"), "{under}");

        // Write to a read-only scratch (`writes_output: false`) must be refused.
        let mut ro_abi = abi.clone();
        ro_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 2048, true, false);
        assert!(audit_of(TargetSm::Sm90a, &params, &ro_abi, write_body.into()).is_err());

        // Reading uninitialized scratch (`needs_initialized: false`) BEFORE writing it must be
        // refused even when a subsequent store covers every byte of scratch (so write coverage
        // cannot mask an uninitialized read).
        let read_then_write_body = scratch_ptx(
            "L_DONE",
            false,
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1]; \
             st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3}; \
             st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};",
        );
        let mut uninit_rw_abi = abi.clone();
        uninit_rw_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 2048, false, true);
        let uninit_err = audit_of(TargetSm::Sm90a, &params, &uninit_rw_abi, read_then_write_body.clone())
            .expect_err("read-before-write on uninitialized scratch must fail even with full write coverage");
        assert!(uninit_err.contains("reads uninitialized"), "{uninit_err}");
        // Sequential overwrite by the same lane is legal on a generic uninitialized scratch
        // (`unique_writes: false`), but refused when the producer contracts write-once planes
        // (`unique_writes: true`), and a cross-lane intra-cluster overlap reports its exact byte.
        let dup_write_body = scratch_ptx(
            "L_DONE",
            true,
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0]; \
             st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3}; \
             st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3}; \
             st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};",
        );
        assert!(
            audit_of(TargetSm::Sm90a, &params, &uninit_rw_abi, dup_write_body.clone()).is_ok(),
            "sequential same-lane overwrite on generic !needs_initialized scratch must succeed"
        );
        let make_kernel = |body: &str| PtxKernel {
            name: "handwritten".into(),
            params: params
                .iter()
                .map(|&(name, ty)| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(ty) })
                .collect(),
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: Vec::new(),
            body: vec![body.to_owned()].into(),
        };
        let scratch_race_of = |a: &FormalKernelAbi, body: &str| {
            let k = make_kernel(body);
            let buf = BufferContract { dtype: BufferDType::F32, rank: 1, dims: [512, 1, 1, 1, 1] };
            let cert = a.eval_launch(TargetSm::Sm90a, &[buf], &[buf], &[], None).unwrap();
            let mut launch = build_launch(&k, a, TargetSm::Sm90a, &[buf], &[buf], &cert, None, 0).unwrap();
            launch.track_scratch_races = true;
            let prog = Program::lower(k.body.stmts().unwrap()).unwrap();
            let mut cov = Coverage::new(&prog, launch.smem_bytes);
            cov.begin(std::iter::once((&launch, vec![2])));
            let runs: Vec<_> =
                (0..launch.grid[0]).map(|x| Run { launch: &launch, index: 0, origin: [x, 0, 0] }).collect();
            assert!(Queue::run(&prog, &runs, 0, &mut cov).is_none());
            cov.end(0);
            cov.scratch_race(0)
        };
        let mut unique_abi = abi.clone();
        unique_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 2048, false, true).unique_writes();
        let unique_wire = encode_formal_abi(&unique_abi).unwrap();
        assert_eq!(decode_formal_abi(&unique_wire).unwrap(), unique_abi);
        assert!(
            audit_of(TargetSm::Sm90a, &params, &unique_abi, dup_write_body.clone()).is_err(),
            "duplicate write on unique_writes scratch must fail"
        );
        assert_eq!(
            scratch_race_of(&unique_abi, &dup_write_body),
            Some((2, ScratchRace::DuplicateWrite(0)))
        );
        let cross_lane_overlap_body = scratch_ptx(
            "L_W1",
            true,
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0]; \
             st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3}; \
             st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3}; \
             bra L_DONE; \
             L_W1: setp.ne.u32 %p1, %r0, 32; @%p1 bra L_DONE; \
             mov.u32 %r1, %ctaid.x; mul.lo.u32 %r1, %r1, 32; add.u32 %r1, %r1, 16; \
             mul.wide.u32 %rd3, %r1, 16; add.u64 %rd0, %rd0, %rd3; add.u64 %rd1, %rd1, %rd3; \
             ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0]; \
             st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};",
        );
        assert!(
            audit_of(TargetSm::Sm90a, &params, &unique_abi, cross_lane_overlap_body.clone()).is_err(),
            "cross-lane intra-cluster overlap on unique_writes scratch must fail"
        );
        assert_eq!(
            scratch_race_of(&unique_abi, &cross_lane_overlap_body),
            Some((2, ScratchRace::DuplicateWrite(256)))
        );
        // Open-ABI >64-cluster affine path enforces `unique_writes` without rejecting generic overwrites.
        let mut open_abi = abi.clone();
        open_abi.arg_specs[0].dims[0] = DimConstraint::MultipleOf(128);
        open_abi.ret_specs[0].dims[0] = DimConstraint::EqArgDim { arg: 0, dim: 0 };
        open_abi.grid_rules[0] = GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 128, mul: 1 };
        let open_buf = BufferContract { dtype: BufferDType::F32, rank: 1, dims: [128 * 128, 1, 1, 1, 1] };
        assert!(
            verify_launch_scratch_coverage(
                &make_kernel(&dup_write_body), &open_abi, TargetSm::Sm90a, &[open_buf], &[open_buf], &[],
            )
            .is_ok(),
            "open-ABI >64-cluster generic scratch allows sequential overwrite"
        );
        open_abi.scratch_specs[0].unique_writes = true;
        assert!(
            verify_launch_scratch_coverage(
                &make_kernel(write_body), &open_abi, TargetSm::Sm90a, &[open_buf], &[open_buf], &[],
            )
            .is_ok(),
            "open-ABI >64-cluster disjoint unique_writes scratch must pass affine verification"
        );
        assert!(
            verify_launch_scratch_coverage(
                &make_kernel(&dup_write_body), &open_abi, TargetSm::Sm90a, &[open_buf], &[open_buf], &[],
            )
            .is_err(),
            "open-ABI >64-cluster unique_writes scratch must reject duplicate write"
        );
        assert!(
            verify_launch_scratch_coverage(
                &make_kernel(&cross_lane_overlap_body), &open_abi, TargetSm::Sm90a, &[open_buf], &[open_buf], &[],
            )
            .is_err(),
            "open-ABI >64-cluster unique_writes scratch must reject cross-lane overlap"
        );
        let mut init_rw_abi = abi.clone();
        init_rw_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 2048, true, true);
        assert!(audit_of(TargetSm::Sm90a, &params, &init_rw_abi, read_then_write_body).is_ok());
        // Read-only consumer scratch (`needs_initialized: true, writes_output: false`) passes reads.
        let ro_read_body = scratch_ptx(
            "L_DONE",
            false,
            "ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1]; \
             st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};",
        );
        assert!(audit_of(TargetSm::Sm90a, &params, &ro_abi, ro_read_body).is_ok());

        // The output always covers every CTA's rows. Vary only the
        // scratch offsets. At CTA zero the three programs agree.
        let readback = |store_stride: u32, load_stride: u32, extra: &str| format!("
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mad.lo.u32 %r2, %r1, 32, %r0;
            mul.wide.u32 %rd3, %r2, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            mad.lo.u32 %r3, %r1, {store_stride}, %r0;
            mad.lo.u32 %r4, %r1, {load_stride}, %r0;
            mul.wide.u32 %rd4, %r3, 16;
            mul.wide.u32 %rd5, %r4, 16;
            add.u64 %rd4, %rd1, %rd4;
            add.u64 %rd5, %rd1, %rd5;
            ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd0];
            st.global.v4.f32 [%rd4], {{%f0, %f1, %f2, %f3}};
            {extra}
            ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5];
            st.global.v4.f32 [%rd2], {{%f0, %f1, %f2, %f3}};
            L_DONE: ret;");
        for scratch in [&uninit_rw_abi, &init_rw_abi] {
            assert!(audit_of(TargetSm::Sm90a, &params, scratch, readback(32, 32, "")).is_ok());
            // Only CTA zero reads its own write. Initialization cannot
            // be borrowed from it. A zeroed buffer still races.
            assert!(audit_of(TargetSm::Sm90a, &params, scratch, readback(32, 0, "")).is_err());
        }
        // Each CTA owns four words per lane. Every CTA writes the
        // first word, but only CTA zero writes the second. A later
        // load must not inherit that write from the leader.
        for offset in [0, 4] {
            let mixed = format!("st.global.f32 [%rd2], %f0;
                min.u32 %r5, %r1, 1;
                mul.wide.u32 %rd6, %r5, 4;
                add.u64 %rd6, %rd2, %rd6;
                st.global.f32 [%rd6 + 4], %f1;
                ld.global.f32 %f2, [%rd2 + {offset}];");
            let result = audit_of(TargetSm::Sm90a, &params, &init_rw_abi, readback(32, 32, &mixed));
            assert_eq!(result.is_ok(), offset == 0, "{:?}", result.err());
        }
        // A translation by zero leaves overlapping ordinary stores.
        assert!(audit_of(TargetSm::Sm90a, &params, &init_rw_abi, readback(0, 0, "")).is_err());
        // A token-dependent branch can guard a second, cluster-specific
        // write. CTA zero takes no such write, but the others overlap it.
        let nested = "setp.ne.u32 %p1, %r1, 0;
                      setp.gt.f32 %p2, %f0, 0f00000000;
                      @%p2 bra L_SKIP;
                      @%p1 st.global.f32 [%rd1], %f0;
                      L_SKIP:";
        assert!(audit_of(TargetSm::Sm90a, &params, &init_rw_abi, readback(32, 32, nested)).is_err());

        // A predicated write in a loop can leave a cluster-dependent
        // register intact. Its value still decides the trailing store.
        let carried = "mov.u32 %r5, 0;
                       setp.ne.u32 %p1, %r0, %r0;
                       L_REPEAT:
                       @%p1 mov.u32 %r1, 0;
                       add.u32 %r5, %r5, 1;
                       setp.lt.u32 %p2, %r5, 8;
                       @%p2 bra L_REPEAT;
                       setp.ne.u32 %p3, %r1, 0;
                       @%p3 st.global.f32 [%rd1], %f0;";
        assert!(audit_of(TargetSm::Sm90a, &params, &init_rw_abi, readback(32, 32, carried)).is_err());

        // The leader keeps writing the same word. Other clusters start
        // at a valid word but step outside the workspace later in the loop.
        let shifted = |index: &str, different: bool| {
            let compare = if different { "0" } else { "%r1" };
            let code = format!("mov.u32 %r5, 0;
                setp.ne.u32 %p1, %r1, {compare};
                setp.ne.u32 %p2, %r0, %r0;
                selp.u32 %r6, 30, 60, %p1;
                L_MORE:
                setp.ge.u32 %p3, %r5, 11;
                @%p3 bra L_STOP;
                {index}
                cvt.u64.u32 %rd6, %r7;
                add.u64 %rd6, %rd4, %rd6;
                st.global.f32 [%rd6], %f0;
                add.u32 %r5, %r5, 1;
                bra L_MORE;
                L_STOP:");
            audit_of(TargetSm::Sm90a, &params, &init_rw_abi, readback(32, 32, &code))
        };
        for index in ["sub.u32 %r8, %r6, %r5;
                       shl.b32 %r7, 4, %r8;",
                      "@%p2 mov.pred %p1, %p2;
                       selp.u32 %r8, %r5, 0, %p1;
                       shl.b32 %r7, %r8, 10;"] {
            assert!(shifted(index, false).is_ok());
            assert!(shifted(index, true).is_err());
        }

        // Integer-steered operand (S32 mask) and conditional stores must NOT waive producer scratch
        // coverage: a 4096 B producer that only writes 2048 B must still fail coverage.
        let steered_params = [
            ("in", PtxType::U64),
            ("mask", PtxType::U64),
            ("scratch", PtxType::U64),
            ("out", PtxType::U64),
        ];
        let mut steered_abi = oversized_abi.clone();
        steered_abi.param_roles = vec![
            FormalParamRole::DeviceArg(0),
            FormalParamRole::DeviceArg(1),
            FormalParamRole::Scratch(0),
            FormalParamRole::DeviceRet(0),
        ];
        steered_abi.scalar_rules = vec![ScalarParamRule::Any; 4];
        steered_abi.arg_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::S32),
            rank: Some(1),
            dims: [DimConstraint::Fixed(128), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
            same_dtype_as_arg: None,
        });
        let steered_cond_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd4, [mask];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let steered_err = audit_of(TargetSm::Sm90a, &steered_params, &steered_abi, steered_cond_body.into())
            .expect_err("steered integer operand + conditional store must not waive scratch coverage");
        assert!(steered_err.contains("nothing writes byte 2048 of scratch 0"), "{steered_err}");

        // Valid larger fixed grids (`Fixed(8)` via Tier 1 exhaustive and `Fixed(128)` via Tier 2
        // sound CTA-affine proof) must BOTH certify cleanly.
        let mut fixed8_abi = abi.clone();
        fixed8_abi.grid_rules = [GridDimRule::Fixed(8), GridDimRule::Fixed(1), GridDimRule::Fixed(1)];
        fixed8_abi.arg_specs[0].dims[0] = DimConstraint::Fixed(1024);
        fixed8_abi.ret_specs[0].dims[0] = DimConstraint::Fixed(1024);
        fixed8_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 4096, false, true);
        assert!(audit_of(TargetSm::Sm90a, &params, &fixed8_abi, write_body.into()).is_ok());

        let mut fixed128_abi = abi.clone();
        fixed128_abi.grid_rules = [GridDimRule::Fixed(128), GridDimRule::Fixed(1), GridDimRule::Fixed(1)];
        fixed128_abi.arg_specs[0].dims[0] = DimConstraint::Fixed(16384);
        fixed128_abi.ret_specs[0].dims[0] = DimConstraint::Fixed(16384);
        fixed128_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 65536, false, true);
        assert!(audit_of(TargetSm::Sm90a, &params, &fixed128_abi, write_body.into()).is_ok());

        // Dynamic-grid producer (`grid.x = EqArgDim(batch)`, `GridDim(0) * 512 B`) whose scratch
        // store is guarded by `ctaid.x < 4` (or `ctaid.x < 100`) must be REJECTED even though
        // small grids pass.
        let mut dyn_abi = abi.clone();
        dyn_abi.grid_rules = [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ];
        dyn_abi.arg_specs[0].rank = Some(2);
        dyn_abi.arg_specs[0].dims = [
            DimConstraint::AnyPos,
            DimConstraint::Fixed(128),
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ];
        dyn_abi.ret_specs[0].rank = Some(2);
        dyn_abi.ret_specs[0].dims = [
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            DimConstraint::Fixed(128),
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ];
        dyn_abi.scratch_specs[0] = FormalScratchSpec::new(
            16,
            [ScratchFactor::GridDim(0), ScratchFactor::Fixed(512), ScratchFactor::One, ScratchFactor::One],
            false,
            true,
        );
        // 64-bit dynamic-grid addressing (`mul.wide.u32`) is wrap-free for all legal u32 grids,
        // even alongside an unrelated data-predicated epilogue store on `out`.
        let write_body_u64 = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(audit_of(TargetSm::Sm90a, &params, &dyn_abi, write_body_u64.into()).is_ok());

        // 32-bit `mul.lo.u32(x, 32)` wraps at batch = 2^27, and `u32 offset = 512*x + 16*tid`
        // wraps at batch = 8_388_609 (4 GiB): both must be rejected by ABI-wide certification,
        // while concrete bound-launch verification accepts batch = 1024 and rejects batch = 8_388_609.
        assert!(
            audit_of(TargetSm::Sm90a, &params, &dyn_abi, write_body.into()).is_err(),
            "u32 mul.lo.u32(x, 32) wraps past 2^27 under unbounded dynamic grid"
        );
        let u32_off_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r2, %r1, 512;
            mul.lo.u32 %r3, %r0, 16;
            add.u32 %r2, %r2, %r3;
            cvt.u64.u32 %rd3, %r2;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &dyn_abi, u32_off_body.into()).is_err(),
            "u32 byte offset 512*x + 16*tid must fail ABI-wide dynamic certification"
        );
        let u32_off_kernel = PtxKernel {
            name: "u32_off".into(),
            params: params
                .iter()
                .map(|(n, ty)| PtxParam { name: (*n).into(), kind: PtxParamKind::Scalar(*ty) })
                .collect(),
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: Vec::new(),
            body: vec![u32_off_body.to_string()].into(),
        };
        let dyn_buf = |batch: u64| BufferContract {
            dtype: BufferDType::F32,
            rank: 2,
            dims: [batch, 128, 1, 1, 1],
        };
        assert!(
            verify_launch_scratch_coverage(
                &u32_off_kernel,
                &dyn_abi,
                TargetSm::Sm90a,
                &[dyn_buf(1024)],
                &[dyn_buf(1024)],
                &[],
            )
            .is_ok(),
            "concrete batch=1024 does not wrap u32 byte offset"
        );
        assert!(
            verify_launch_scratch_coverage(
                &u32_off_kernel,
                &dyn_abi,
                TargetSm::Sm90a,
                &[dyn_buf(8_388_609)],
                &[dyn_buf(8_388_609)],
                &[],
            )
            .is_err(),
            "concrete batch=8_388_609 wraps u32 512*x + 16*tid and must be rejected"
        );

        // Guarding the scratch write with `%nctaid.x < 128` must be rejected under ABI-wide audit.
        let nctaid_guard_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r4, %nctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            setp.lt.u32 %p1, %r4, 128;
            @%p1 st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &dyn_abi, nctaid_guard_body.into()).is_err(),
            "%nctaid.x < 128 guarded scratch store must be rejected"
        );

        // Guarding a scratch write on a `ScalarParamRule::Any` parameter (`p_k < 2`) must be
        // rejected even on a small fixed grid (4 CTAs), while an unrelated free scalar passes.
        let mut free_scalar_abi = abi.clone();
        free_scalar_abi.param_roles.push(FormalParamRole::ScalarU32);
        free_scalar_abi.scalar_rules.push(ScalarParamRule::Any);
        let free_scalar_params = [
            ("in", PtxType::U64),
            ("scratch", PtxType::U64),
            ("out", PtxType::U64),
            ("k", PtxType::U32),
        ];
        let scalar_guarded_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            ld.param.u32 %r4, [k];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            setp.lt.u32 %p1, %r4, 2;
            @%p1 st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &free_scalar_params, &free_scalar_abi, scalar_guarded_body.into())
                .is_err(),
            "ScalarParamRule::Any guarded scratch write must be rejected"
        );
        assert!(
            audit_of(TargetSm::Sm90a, &free_scalar_params, &free_scalar_abi, write_body_u64.into())
                .is_ok(),
            "unrelated ScalarParamRule::Any parameter must not block valid producer"
        );

        // Intermediate finite-width wrap counterexample on Fixed(128):
        // delta = u64(u32(x - 3)) - u64(u32(x - 4)) - 1 is 0 at x=0,1,2,127, but -2^32 at x=3.
        let wrap_trick_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            sub.u32 %r2, %r1, 3;
            sub.u32 %r3, %r1, 4;
            cvt.u64.u32 %rd5, %r2;
            cvt.u64.u32 %rd6, %r3;
            sub.u64 %rd5, %rd5, %rd6;
            sub.u64 %rd5, %rd5, 1;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd1, %rd1, %rd5;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, wrap_trick_body.into()).is_err(),
            "u64(u32(x-3)) - u64(u32(x-4)) - 1 wrap trick must be rejected"
        );

        // Non-common-stride counterexample on Fixed(128): 256 words (1024 B) per CTA,
        // threads 0..255 skip word 128 and thread 128 writes local words x+128, x+127, x+126, x+1
        // (all strictly in bounds [0, 256) and affine for every x in 0..128; full coverage at
        // sampled x=0,1,2,127, but word 128 missed at x=3).
        let mut mixed_stride_abi = fixed128_abi.clone();
        mixed_stride_abi.required_block = [256, 1, 1];
        mixed_stride_abi.arg_specs[0].dims[0] = DimConstraint::Fixed(32768);
        mixed_stride_abi.ret_specs[0].dims[0] = DimConstraint::Fixed(32768);
        mixed_stride_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 131_072, false, true);
        let mixed_stride_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 1024;
            mul.wide.u32 %rd4, %r0, 4;
            add.u64 %rd5, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd5;
            add.u64 %rd2, %rd2, %rd5;
            ld.global.f32 %f0, [%rd0];
            st.global.f32 [%rd2], %f0;
            setp.eq.u32 %p0, %r0, 128;
            @%p0 bra L_PATCH;
            add.u64 %rd6, %rd1, %rd5;
            st.global.f32 [%rd6], %f0;
            bra L_DONE;
            L_PATCH:
            add.u32 %r2, %r1, 128;
            mul.wide.u32 %rd7, %r2, 4;
            add.u64 %rd7, %rd7, %rd3;
            add.u64 %rd7, %rd1, %rd7;
            st.global.f32 [%rd7], %f0;
            add.u32 %r3, %r1, 127;
            mul.wide.u32 %rd7, %r3, 4;
            add.u64 %rd7, %rd7, %rd3;
            add.u64 %rd7, %rd1, %rd7;
            st.global.f32 [%rd7], %f0;
            add.u32 %r4, %r1, 126;
            mul.wide.u32 %rd7, %r4, 4;
            add.u64 %rd7, %rd7, %rd3;
            add.u64 %rd7, %rd1, %rd7;
            st.global.f32 [%rd7], %f0;
            add.u32 %r5, %r1, 1;
            mul.wide.u32 %rd7, %r5, 4;
            add.u64 %rd7, %rd7, %rd3;
            add.u64 %rd7, %rd1, %rd7;
            st.global.f32 [%rd7], %f0;
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &mixed_stride_abi, mixed_stride_body.into()).is_err(),
            "different-stride stores leaving hole at x=3 must be rejected"
        );

        // Unknown loop backedge counterexample on Fixed(128):
        // i=0; L: if i>0 bra L_DONE; i+=1; if ctaid.x==3 bra L; st.global [scratch]
        // Sampled x=0,1,2,127 all store, but CTA 3 loops and exits at L_DONE without writing.
        let backedge_skip_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            mov.u32 %r5, 0;
            L_SPIN:
            setp.gt.u32 %p1, %r5, 0;
            @%p1 bra L_DONE;
            add.u32 %r5, %r5, 1;
            setp.eq.u32 %p2, %r1, 3;
            @%p2 bra L_SPIN;
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, backedge_skip_body.into()).is_err(),
            "unknown loop backedge letting CTA 3 skip scratch store must be rejected"
        );

        // Complete valid tile PLUS an extra `@ctaid.x == 3` OOB scratch store must be rejected.
        let extra_oob_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd5, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            setp.eq.u32 %p1, %r1, 3;
            @%p1 st.global.f32 [%rd1 + 65536], %f0;
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, extra_oob_body.into()).is_err(),
            "extra @ctaid.x==3 OOB scratch store beside valid tile must be rejected"
        );

        // Complete valid tile PLUS an extra `@ctaid.x == 3` cross-CTA racing store to byte 0
        // must be rejected on BOTH large (`Fixed(128)`) and small closed (`Fixed(4)`) grids.
        let extra_race_body = extra_oob_body.replace("[%rd1 + 65536]", "[%rd1]");
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, extra_race_body.clone()).is_err(),
            "extra @ctaid.x==3 cross-CTA racing scratch store must be rejected on large grids"
        );
        let small_race_err = audit_of(TargetSm::Sm90a, &params, &abi, extra_race_body)
            .expect_err("extra @ctaid.x==3 cross-CTA racing scratch store must fail on 4-CTA grid");
        assert!(small_race_err.contains("cross-cluster data race"), "{small_race_err}");

        // Revisited loop backedge OOB on `Fixed(128)`: first pass writes valid full tile, then
        // advances `%rd5 += 65536` and CTA 3 loops a second time -> OOB on revisit must fail.
        let revisit_oob_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd5, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            mov.u32 %r5, 0;
            L_REV:
            st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
            add.u64 %rd5, %rd5, 65536;
            add.u32 %r5, %r5, 1;
            setp.eq.u32 %p1, %r1, 3;
            setp.lt.u32 %p2, %r5, 2;
            and.pred %p3, %p1, %p2;
            @%p3 bra L_REV;
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, revisit_oob_body.into()).is_err(),
            "loop revisit allowing CTA 3 to store OOB on turn 2 must be rejected"
        );

        // Unsampled CTA misaligned scratch store (`@ctaid.x == 3 st.global.v2.f32 [%rd5 + 4]`):
        // in bounds inside thread's tile, yet misaligned by 4 bytes -> must be rejected.
        let misaligned_cta3_body = extra_oob_body.replace(
            "@%p1 st.global.f32 [%rd1 + 65536], %f0;",
            "@%p1 st.global.v2.f32 [%rd5 + 4], {%f0, %f1};",
        );
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, misaligned_cta3_body).is_err(),
            "misaligned store on unsampled CTA 3 must be rejected"
        );

        // Read-write cross-cluster race on initialized writable scratch (`needs_initialized=true,
        // writes_output=true`): every CTA reads `scratch[0]` then writes its own 512B tile,
        // racing with CTA 0's write on BOTH `Fixed(128)` (affine) and `Fixed(4)` (exhaustive).
        let mut init_rw_fixed128_abi = fixed128_abi.clone();
        init_rw_fixed128_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 65536, true, true);
        let mut init_rw_small_abi = abi.clone();
        init_rw_small_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 2048, true, true);
        let rw_race_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd5, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            ld.global.f32 %f4, [%rd1];
            add.f32 %f0, %f0, %f4;
            st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &init_rw_fixed128_abi, rw_race_body.into()).is_err(),
            "cross-cluster read-write race on Fixed(128) initialized writable scratch must fail"
        );
        assert!(
            audit_of(TargetSm::Sm90a, &params, &init_rw_small_abi, rw_race_body.into()).is_err(),
            "cross-cluster read-write race on 4-CTA initialized writable scratch must fail"
        );

        // Fixed-size scratch (`65536 B`) and slow-growing `CeilDivArgDim(batch, 256) * 65536` or
        // unrelated dynamic `ArgDim(0, 1) * 65536` on clamped dynamic grid (`max = 256 > sweep 65`)
        // all overrun by batch=129..256 and must be rejected, while `CeilDivArgDim(batch, 128) * 65536`
        // holds for every batch >= 1 and must pass.
        let mut fixed_clamped256_abi = dyn_abi.clone();
        fixed_clamped256_abi.grid_rules[0] =
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 1, mul: 1, max: 256 };
        fixed_clamped256_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 65536, true, true);
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed_clamped256_abi, write_body_u64.into())
                .is_err(),
            "fixed 65536 B scratch under clamped grid max=256 overruns at batch=129 and must fail"
        );
        // Reductions into it overrun the same: a fixed size bounds no accumulator past the sweep.
        let reduce_body_u64 = write_body_u64
            .replace("st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};", "red.global.add.f32 [%rd1], %f0;");
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed_clamped256_abi, reduce_body_u64).is_err(),
            "reductions into a fixed 65536 B scratch under clamped grid max=256 overrun at batch=129 and must fail"
        );
        let mut ceil256_clamped256_abi = fixed_clamped256_abi.clone();
        ceil256_clamped256_abi.scratch_specs[0] = FormalScratchSpec {
            min_align: 16,
            size_factors: [
                ScratchFactor::CeilDivArgDim { arg: 0, dim: 0, div: 256 },
                ScratchFactor::Fixed(65536),
                ScratchFactor::One,
                ScratchFactor::One,
            ],
            needs_initialized: true,
            writes_output: true,
            unique_writes: false,
        };
        assert!(
            audit_of(TargetSm::Sm90a, &params, &ceil256_clamped256_abi, write_body_u64.into())
                .is_err(),
            "CeilDivArgDim(batch, 256) * 65536 overruns at batch=129 (66048 > 65536) and must fail"
        );
        let mut ceil128_clamped256_abi = ceil256_clamped256_abi.clone();
        ceil128_clamped256_abi.scratch_specs[0].size_factors[0] =
            ScratchFactor::CeilDivArgDim { arg: 0, dim: 0, div: 128 };
        assert!(
            audit_of(TargetSm::Sm90a, &params, &ceil128_clamped256_abi, write_body_u64.into())
                .is_ok(),
            "CeilDivArgDim(batch, 128) * 65536 always holds >= 512*grid.x bytes and must pass"
        );
        // Ordinary tiled launch: `grid.x = ceil(batch/128)` (unclamped and clamped, AnyPos batch)
        // with `scratch = CeilDivArgDim(batch, 128) * 512` (same ceiling count!) must pass cleanly.
        let mut tiled_ceil128_abi = dyn_abi.clone();
        tiled_ceil128_abi.grid_rules[0] =
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 128, mul: 1 };
        tiled_ceil128_abi.zeroed_ret_indices = vec![0];
        tiled_ceil128_abi.scratch_specs[0] = FormalScratchSpec {
            min_align: 16,
            size_factors: [
                ScratchFactor::CeilDivArgDim { arg: 0, dim: 0, div: 128 },
                ScratchFactor::Fixed(512),
                ScratchFactor::One,
                ScratchFactor::One,
            ],
            needs_initialized: false,
            writes_output: true,
            unique_writes: false,
        };
        assert!(
            audit_of(TargetSm::Sm90a, &params, &tiled_ceil128_abi, write_body_u64.into()).is_ok(),
            "tiled grid.x=ceil(batch/128) with CeilDivArgDim(batch,128)*512 scratch must pass"
        );
        let mut tiled_ceil128_clamped_abi = tiled_ceil128_abi.clone();
        tiled_ceil128_clamped_abi.grid_rules[0] =
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 128, mul: 1, max: 256 };
        tiled_ceil128_clamped_abi.scratch_specs[0].needs_initialized = true;
        assert!(
            audit_of(TargetSm::Sm90a, &params, &tiled_ceil128_clamped_abi, write_body_u64.into())
                .is_ok(),
            "clamped tiled grid.x=min(ceil(batch/128),256) with CeilDivArgDim(batch,128)*512 must pass"
        );
        let mut unrelated_dim_abi = fixed_clamped256_abi.clone();
        unrelated_dim_abi.arg_specs[0].rank = Some(3);
        unrelated_dim_abi.arg_specs[0].dims = [
            DimConstraint::AnyPos,
            DimConstraint::Fixed(128),
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ];
        unrelated_dim_abi.ret_specs[0].rank = Some(3);
        unrelated_dim_abi.ret_specs[0].dims = [
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            DimConstraint::Fixed(128),
            DimConstraint::EqArgDim { arg: 0, dim: 2 },
            DimConstraint::AnyPos,
            DimConstraint::AnyPos,
        ];
        unrelated_dim_abi.zeroed_ret_indices = vec![0];
        unrelated_dim_abi.scratch_specs[0].size_factors = [
            ScratchFactor::ArgDim { arg: 0, dim: 2 },
            ScratchFactor::Fixed(65536),
            ScratchFactor::One,
            ScratchFactor::One,
        ];
        assert!(
            audit_of(TargetSm::Sm90a, &params, &unrelated_dim_abi, write_body_u64.into()).is_err(),
            "unrelated dynamic ArgDim(0, 2) * 65536 does not grow with grid.x and must fail"
        );

        // Predicated double-ret fallthrough OOB on `Fixed(128)`: samples 0,1,2,127 return early
        // via `@(ctaid.x < 3) ret` or `@(ctaid.x > 3) ret`, while CTA 3 falls through both and
        // writes OOB -> CFG BFS must follow fallthrough past guarded `ret` and reject it.
        let guarded_ret_oob_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd5, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            setp.lt.u32 %p1, %r1, 3;
            @%p1 ret;
            setp.gt.u32 %p2, %r1, 3;
            @%p2 ret;
            st.global.f32 [%rd1 + 65536], %f0;
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &fixed128_abi, guarded_ret_oob_body.into()).is_err(),
            "fallthrough past guarded ret allowing CTA 3 OOB store must be rejected"
        );

        // Sparse scratch race tracking: a 512 MiB initialized writable scratch on a 4-CTA closed
        // grid must audit cleanly without dense bitmap allocation AND still catch a byte-0 race.
        let mut big_512m_abi = abi.clone();
        big_512m_abi.scratch_specs[0] =
            FormalScratchSpec::fixed(16, 512 * 1024 * 1024, true, true);
        assert!(
            audit_of(TargetSm::Sm90a, &params, &big_512m_abi, write_body_u64.into()).is_ok(),
            "512 MiB initialized writable scratch must audit cleanly with sparse spans"
        );
        let big_race_body = extra_oob_body.replace("[%rd1 + 65536]", "[%rd1]");
        assert!(
            audit_of(TargetSm::Sm90a, &params, &big_512m_abi, big_race_body).is_err(),
            "512 MiB initialized writable scratch must still reject cross-CTA write race"
        );

        // `cp.async` tail copies (`src_bytes = 0` zero-fill and `src_bytes = 4` final 4 valid
        // bytes at a 16-byte-aligned address) on a `Fixed(128)` initialized scratch must pass.
        let mut cp_async_abi = fixed128_abi.clone();
        cp_async_abi.smem_bytes = 256;
        cp_async_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 65536 - 12, true, false);
        let cp_async_tail_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 1;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            add.u64 %rd4, %rd1, %rd3;
            add.u64 %rd5, %rd4, 496;
            mov.u32 %r6, 0;
            mov.u32 %r7, 16;
            cp.async.cg.shared.global [%r6], [%rd5], 16, 4;
            cp.async.cg.shared.global [%r7], [%rd5 + 16], 16, 0;
            cp.async.commit_group;
            cp.async.wait_group 0;
            ld.shared.f32 %f4, [%r6];
            L_DONE:
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p1, %r0, 32;
            @%p1 bra L_END;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd6, %r0, 16;
            add.u64 %rd3, %rd3, %rd6;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_END: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &cp_async_abi, cp_async_tail_body.into()).is_ok(),
            "cp.async tail copy (src_bytes=4 at 65520 in 65524 B + src_bytes=0 zero-fill) must pass"
        );

        // Overlapping strides (each CTA writes 1024 B at stride 512 B into 66048 B -> adjacent
        // CTAs race on every 512 B boundary) must be rejected.
        let mut overlap_abi = fixed128_abi.clone();
        overlap_abi.scratch_specs[0] = FormalScratchSpec::fixed(16, 66048, false, true);
        let overlap_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 64;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd5, %rd3, %rd4;
            add.u64 %rd1, %rd1, %rd5;
            setp.ge.u32 %p1, %r0, 32;
            @%p1 bra L_EXTRA;
            add.u64 %rd0, %rd0, %rd5;
            add.u64 %rd2, %rd2, %rd5;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            bra L_DONE;
            L_EXTRA:
            mov.f32 %f0, 0f00000000;
            st.global.v4.f32 [%rd1], {%f0, %f0, %f0, %f0};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &overlap_abi, overlap_body.into()).is_err(),
            "overlapping cluster strides causing cross-CTA write-write race must be rejected"
        );

        for limit in [4u32, 100u32] {
            let guarded_body = format!(
                "
                ld.param.u64 %rd0, [in];
                ld.param.u64 %rd1, [scratch];
                ld.param.u64 %rd2, [out];
                mov.u32 %r0, %tid.x;
                setp.ge.u32 %p0, %r0, 32;
                @%p0 bra L_DONE;
                mov.u32 %r1, %ctaid.x;
                mul.wide.u32 %rd3, %r1, 512;
                mul.wide.u32 %rd4, %r0, 16;
                add.u64 %rd3, %rd3, %rd4;
                add.u64 %rd0, %rd0, %rd3;
                add.u64 %rd1, %rd1, %rd3;
                add.u64 %rd2, %rd2, %rd3;
                ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd0];
                st.global.v4.f32 [%rd2], {{%f0, %f1, %f2, %f3}};
                setp.lt.u32 %p1, %r1, {limit};
                @%p1 st.global.v4.f32 [%rd1], {{%f0, %f1, %f2, %f3}};
                L_DONE: ret;"
            );
            assert!(
                audit_of(TargetSm::Sm90a, &params, &dyn_abi, guarded_body).is_err(),
                "dynamic producer guarded by ctaid.x < {limit} must be rejected"
            );
        }

        // Clamped dynamic grid (`min(batch, 32)`) with initialized ret: every concrete sweep
        // launch has <= 32 clusters (`every == true`), yet ABI-wide checking must still run and
        // reject a scratch store guarded by `%nctaid.x != 16`, while accepting the unguarded one.
        let mut clamped_abi = dyn_abi.clone();
        clamped_abi.grid_rules[0] =
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 1, mul: 1, max: 32 };
        clamped_abi.zeroed_ret_indices = vec![0];
        let clamped_guard_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r4, %nctaid.x;
            mul.wide.u32 %rd3, %r1, 512;
            mul.wide.u32 %rd4, %r0, 16;
            add.u64 %rd3, %rd3, %rd4;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            setp.ne.u32 %p1, %r4, 16;
            @%p1 st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &clamped_abi, clamped_guard_body.into()).is_err(),
            "clamped dynamic grid guarded by nctaid.x != 16 must be rejected by ABI-wide check"
        );
        assert!(
            audit_of(TargetSm::Sm90a, &params, &clamped_abi, write_body_u64.into()).is_ok(),
            "unconditional clamped dynamic producer must be accepted"
        );

        // Dynamic Y grid (`CUDA_MAX_GRID_Y = 65_535`): `u32` byte offset `512*y + 16*tid` has
        // maximum < 32 MiB and never wraps, so ABI-wide certification must accept it.
        let mut dyn_y_abi = dyn_abi.clone();
        dyn_y_abi.grid_rules = [
            GridDimRule::Fixed(1),
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
        ];
        dyn_y_abi.scratch_specs[0].size_factors[0] = ScratchFactor::GridDim(1);
        let dyn_y_u32_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.y;
            mul.lo.u32 %r2, %r1, 512;
            mul.lo.u32 %r3, %r0, 16;
            add.u32 %r2, %r2, %r3;
            cvt.u64.u32 %rd3, %r2;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &dyn_y_abi, dyn_y_u32_body.into()).is_ok(),
            "dynamic Y u32 offset 512*y + 16*tid fits under CUDA_MAX_GRID_Y=65535 and must pass"
        );

        // Data-predicated store to a read-only scratch must be refused (even when result store is
        // unconditional).
        let cond_ro_write_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let cond_ro_err = audit_of(TargetSm::Sm90a, &params, &ro_abi, cond_ro_write_body.into())
            .expect_err("data-predicated write to read-only scratch must fail");
        assert!(cond_ro_err.contains("writes operand"), "{cond_ro_err}");

        // Data-predicated atomic before a full unconditional write on uninitialized scratch must
        // fail the read-before-write check.
        let cond_atom_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 atom.global.cas.b32 %r2, [%rd1], 0, 1;
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let cond_atom_err =
            audit_of(TargetSm::Sm90a, &params, &uninit_rw_abi, cond_atom_body.into())
                .expect_err("data-predicated atomic on uninitialized scratch before write must fail");
        assert!(cond_atom_err.contains("nothing zeroed"), "{cond_atom_err}");

        // Data-predicated OOB load (`@%p1 ld.global.f32 [%rd1 + 2048]`) and data-branched OOB store
        // (`@!%p1 bra L_SKIP; st.global.f32 [%rd1 + 2048], %f0; L_SKIP:`) must BOTH fail bounds.
        let cond_oob_load_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 ld.global.f32 %f4, [%rd1 + 2048];
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &ro_abi, cond_oob_load_body.into()).is_err(),
            "data-predicated OOB global load must fail bounds check"
        );
        let branch_oob_store_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            setp.gt.f32 %p1, %f0, 0f00000000;
            @!%p1 bra L_SKIP;
            st.global.f32 [%rd1 + 2048], %f0;
            L_SKIP:
            add.u64 %rd1, %rd1, %rd3;
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        assert!(
            audit_of(TargetSm::Sm90a, &params, &uninit_rw_abi, branch_oob_store_body.into()).is_err(),
            "data-branched OOB global store must fail bounds check"
        );

        // Small-grid unresolved scratch address: duplicating `%rd1`, conditionally adding 2048
        // under tensor predicate `%p1` (either predicated instruction or forward diamond), then
        // `@%p1 ld.global.f32` must be rejected instead of silently skipping bounds/init checks.
        let cond_ptr_pred_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            mov.u64 %rd9, %rd1;
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 add.u64 %rd9, %rd9, 2048;
            @%p1 ld.global.f32 %f4, [%rd9];
            add.u64 %rd1, %rd1, %rd3;
            st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let cond_ptr_pred_err =
            audit_of(TargetSm::Sm90a, &params, &uninit_rw_abi, cond_ptr_pred_body.into())
                .expect_err("data-modified scratch pointer load must be rejected on small grids");
        assert!(cond_ptr_pred_err.contains("unresolved scratch access"), "{cond_ptr_pred_err}");

        let cond_ptr_branch_body = cond_ptr_pred_body.replace(
            "@%p1 add.u64 %rd9, %rd9, 2048;",
            "@!%p1 bra L_NO_ADD;\n            add.u64 %rd9, %rd9, 2048;\n            L_NO_ADD:",
        );
        let cond_ptr_branch_err =
            audit_of(TargetSm::Sm90a, &params, &uninit_rw_abi, cond_ptr_branch_body)
                .expect_err("diamond-modified scratch pointer load must be rejected on small grids");
        assert!(
            cond_ptr_branch_err.contains("unresolved scratch access"),
            "{cond_ptr_branch_err}"
        );

        // Conditional vector IO must still record 16-byte alignment requirement in `starts`.
        let mut align_abi = abi.clone();
        align_abi.scratch_specs[0] = FormalScratchSpec::fixed(4, 2048, true, true);
        let cond_vec_align_body = "
            ld.param.u64 %rd0, [in];
            ld.param.u64 %rd1, [scratch];
            ld.param.u64 %rd2, [out];
            mov.u32 %r0, %tid.x;
            setp.ge.u32 %p0, %r0, 32;
            @%p0 bra L_DONE;
            mov.u32 %r1, %ctaid.x;
            mul.lo.u32 %r1, %r1, 32;
            add.u32 %r1, %r1, %r0;
            mul.wide.u32 %rd3, %r1, 16;
            add.u64 %rd0, %rd0, %rd3;
            add.u64 %rd1, %rd1, %rd3;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
            setp.gt.f32 %p1, %f0, 0f00000000;
            @%p1 st.global.v4.f32 [%rd1], {%f0, %f1, %f2, %f3};
            st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
            L_DONE: ret;";
        let cond_align_audited =
            audit_of(TargetSm::Sm90a, &params, &align_abi, cond_vec_align_body.into())
                .expect("conditional vector IO audits");
        assert_eq!(cond_align_audited.starts.scratches, vec![16]);
    }

    /// CTAs that take every 8th tile are run until one has had three, the first that uses a buffer again.
    #[test]
    fn a_third_tile_races_with_the_reader_of_the_first() {
        let mut abi = row_of_floats(8);
        abi.param_roles.push(FormalParamRole::ScalarU32);
        abi.scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
        abi.arg_specs[0].dims[0] = DimConstraint::AnyPos;
        abi.ret_specs[0].dims[0] = DimConstraint::EqArgDim { arg: 0, dim: 0 };
        // Lane 0 fills the tile's buffer, one of two, and lane 32 reads what the tile before left in the other.
        let kernel = |read: &str| {
            let body = format!(
                "ld.param.u64 %rd1, [out];
                 ld.param.u32 %r1, [n];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r2, %ctaid.x;
                 mov.u32 %r7, 0;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 32;
                 setp.lt.u32 %p5, %r0, 8;
                 L_TILE: mul.lo.u32 %r4, %r2, 8;
                 setp.ge.u32 %p2, %r4, %r1;
                 @%p2 bra L_END;
                 and.b32 %r5, %r7, 1;
                 shl.b32 %r5, %r5, 2;
                 @%p0 st.shared.u32 [%r5], %r7;
                 bar.sync 0;
                 bar.sync 0;
                 xor.b32 %r6, %r5, 4;
                 setp.gt.u32 %p3, %r7, 0;
                 and.pred %p3, %p3, %p1;
                 @%p3 ld.shared.u32 %r8, [%r6];
                 {read}
                 add.u32 %r9, %r4, %r0;
                 setp.lt.u32 %p4, %r9, %r1;
                 and.pred %p4, %p4, %p5;
                 mul.wide.u32 %rd2, %r9, 4;
                 add.u64 %rd2, %rd1, %rd2;
                 @%p4 st.global.f32 [%rd2], %f0;
                 add.u32 %r2, %r2, 8;
                 add.u32 %r7, %r7, 1;
                 bra L_TILE;
                 L_END: ret;"
            );
            let params = [("in", PtxType::U64), ("out", PtxType::U64), ("n", PtxType::U32)];
            audit_of(TargetSm::Sm90a, &params, &abi, body).map(|_| ())
        };
        assert_eq!(kernel("bar.sync 0;"), Ok(()));
        let race = kernel("").expect_err("nothing orders the read before the write of the tile after");
        assert!(race.contains("has not observed a write"), "{race}");
    }

    /// A narrow read after a barrier is not forgotten for a wide one before it, whatever is stored next to it.
    #[test]
    fn a_store_races_with_the_last_read_of_its_bytes() {
        let kernel = |before_store: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 32;
                 @%p0 st.shared.f32 [%r1], %f0;
                 @%p0 st.shared.f32 [%r1+4], %f0;
                 @%p0 ld.shared.f32 %f1, [%r1];
                 bar.sync 0;
                 @%p0 ld.shared.u16 %h0, [%r1];
                 @%p0 st.shared.u16 [%r1+2], %h0;
                 @%p0 ld.shared.f32 %f2, [%r1+4];
                 {before_store}
                 mov.u16 %h1, 0;
                 @%p1 st.shared.u16 [%r1], %h1;
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel("bar.sync 0;"), Ok(()));
        let race = kernel("").expect_err("the read is not ordered with the store");
        assert!(race.contains("a read"), "{race}");
    }

    /// A narrow read that tensor data places needs what it may read to have been written, and not all of the last word.
    #[test]
    fn a_narrow_read_somewhere_needs_only_the_bytes_it_may_read() {
        let kernel = |last: u32, read: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 ld.param.u64 %rd2, [in];
                 mov.u32 %r0, %tid.x;
                 setp.lt.u32 %p0, %r0, 5;
                 @%p0 st.shared.u8 [%r0], %r0;
                 bar.sync 0;
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd2, %rd2, %rd1;
                 add.u64 %rd1, %rd0, %rd1;
                 ld.global.b32 %r1, [%rd2];
                 min.u32 %r1, %r1, {last};
                 {read};
                 st.global.b32 [%rd1], %r2;
                 ret;"
            ))
        };
        assert_eq!(kernel(4, "ld.shared.u8 %r2, [%r1]"), Ok(()));
        let early = kernel(5, "ld.shared.u8 %r2, [%r1]").expect_err("nothing wrote the sixth byte");
        assert!(early.contains("before anything wrote it"), "{early}");
        // Where that leaves one place, it has to be one that such a read can be from.
        assert_eq!(kernel(0, "ld.shared.u16 %r2, [%r1+2]"), Ok(()));
        let odd = kernel(0, "ld.shared.u16 %r2, [%r1+1]").expect_err("two bytes from the second on are not aligned");
        assert!(odd.contains("shared byte 1 is not 2-byte aligned"), "{odd}");
    }

    /// What tensor data decides is not done again and again, but for an exchange with what an element was, until it is that.
    #[test]
    fn an_exchange_is_tried_again_only_with_what_is_there() {
        // Whether all threads do it, or some that data picks.
        let kernel = |guard: &str, first: &str, last: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 setp.eq.u32 %p1, %r0, 0;
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 mov.f32 %f0, 0f00000000;
                 st.global.f32 [%rd1], %f0;
                 ld.global.b32 %r1, [%rd1];
                 {guard}
                 L_AGAIN: add.u32 %r2, %r1, 1;
                 {first}
                 atom.global.cas.b32 %r3, [%rd1], %r1, %r2;
                 {last}
                 @%p0 bra L_AGAIN;
                 L_DONE: ret;"
            ))
        };
        let guards = ["", "setp.eq.u32 %p2, %r1, 5; @%p2 bra L_DONE;"];
        let (compared, moved) = ("setp.ne.u32 %p0, %r3, %r1;", "mov.b32 %r1, %r3;");
        for guard in guards {
            assert_eq!(kernel(guard, "", &format!("{compared} {moved}")), Ok(()));
        }
        let others = [
            // What is compared with is left as it was, is something else, or is written for others to see too.
            ("", compared.to_owned()),
            ("", format!("{compared} mov.b32 %r1, %r2;")),
            ("", format!("{compared} st.global.b32 [%rd1], %r3; {moved}")),
            // It is what was there, but not any more when it is needed.
            ("mov.b32 %r1, 1;", format!("{compared} {moved}")),
            ("", format!("mov.b32 %r3, 7; {compared} {moved}")),
            // It was there, but the next time it is somewhere else.
            ("", format!("add.u64 %rd1, %rd1, 4; {compared} {moved}")),
            // Only some threads see to it.
            ("", format!("@%p1 {compared} {moved}")),
            ("", format!("{compared} @%p1 {moved}")),
            ("@%p1 atom.global.cas.b32 %r4, [%rd1], %r1, %r1;", format!("{compared} {moved}")),
            // It is done again unless what is skipped then says otherwise, which nothing that was read is in.
            (
                "mov.b32 %r1, 1; setp.eq.u32 %p0, %r0, %r0;",
                "setp.ne.u32 %p3, %r3, %r1; @%p3 bra L_BACK; setp.ne.u32 %p0, %r0, %r0; L_BACK:".to_owned(),
            ),
        ];
        for ((first, last), guard) in others.iter().flat_map(|other| guards.map(|guard| (other, guard))) {
            let endless = kernel(guard, first, last).expect_err("a thread may never be done");
            assert!(endless.contains("a backward branch"), "{guard} {first} {last} {endless}");
        }
    }

    /// Where data picks who looks for something in memory, that ends by how many places there are, wherever it may be found.
    #[test]
    fn a_search_is_over_after_the_last_place() {
        let kernel = |step: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 shl.b32 %r1, %r0, 2;
                 st.shared.u32 [%r1], %r0;
                 bar.sync 0;
                 ld.param.u64 %rd2, [in];
                 ld.global.b32 %r2, [%rd2];
                 mov.u32 %r3, 0;
                 setp.eq.u32 %p2, %r2, 5;
                 @%p2 bra L_DONE;
                 L_NEXT: setp.ge.u32 %p0, %r3, 128;
                 @%p0 bra L_DONE;
                 min.u32 %r5, %r3, 124;
                 ld.shared.u32 %r4, [%r5];
                 setp.eq.u32 %p1, %r4, %r2;
                 @%p1 bra L_DONE;
                 {step}
                 bra L_NEXT;
                 L_DONE: st.global.u32 [%rd1], %r0;
                 ret;"
            ))
        };
        assert_eq!(kernel("add.u32 %r3, %r3, 4;"), Ok(()));
        let others = [
            // It looks at one place forever, or goes on only from some.
            "",
            "setp.gt.u32 %p3, %r4, 7; @%p3 add.u32 %r3, %r3, 4;",
            "setp.gt.u32 %p3, %r4, 7; @%p3 bra L_SAME; add.u32 %r3, %r3, 4; L_SAME:",
            "setp.gt.u32 %p3, %r4, 7; @%p3 bra L_NEXT; add.u32 %r3, %r3, 4;",
        ];
        for step in others {
            let endless = kernel(step).expect_err("a search may never be over");
            assert!(endless.contains("a backward branch"), "{step} {endless}");
        }
    }

    /// Clusters that differ in where they store are not taken for the same because lanes that do not store yet wait
    /// for the one that does, at an instruction that gives them all one address.
    #[test]
    fn a_waiting_lane_keeps_what_tells_its_cluster_apart() {
        let kernel = |first: u32| {
            handwritten(2, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, %ctaid.x;
                 mov.u32 %r2, 0;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 32;
                 setp.ne.u32 %p2, %r0, 0;
                 @%p0 mbarrier.init.shared::cta.b64 [%r2], 1;
                 bar.sync 0;
                 mul.lo.u32 %r3, %r1, 16;
                 add.u32 %r3, %r3, {first};
                 @%p1 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r2];
                 @%p2 bra L_JOIN;
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r2], 0;
                 @!%p3 bra L_POLL;
                 st.shared.u32 [%r3], %r2;
                 L_JOIN: shfl.sync.idx.b32 %r3, %r2, 0, 31, 0xffffffff;
                 mov.f32 %f0, 0f00000000;
                 mul.lo.u32 %r4, %r1, 128;
                 add.u32 %r4, %r4, %r0;
                 mul.wide.u32 %rd1, %r4, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel(8), Ok(()));
        // Of 8192 bytes, the last 8 for the first cluster, and what follows them for the second.
        let outside = kernel(8184).expect_err("the second cluster stores outside of shared memory");
        assert!(outside.contains("8200..8204"), "{outside}");
    }

    /// A thread that polls once and goes on whatever it finds reads what may not be there, although a warp that ran
    /// first would have put it there. The first warp of a group runs on from what the group does together.
    #[test]
    fn a_poll_that_may_fail_waits_for_nothing() {
        let kernel = |sem: &str, again: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 96;
                 setp.ne.u32 %p2, %r0, 0;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 bar.sync 0;
                 wgmma.fence.sync.aligned;
                 @%p1 st.shared.u32 [%r1+8], %r1;
                 @%p1 mbarrier.arrive.{sem}.cta.shared::cta.b64 _, [%r1];
                 @%p2 bra L_JOIN;
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r1], 0;
                 {again}
                 ld.shared.u32 %r2, [%r1+8];
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel("release", "@!%p3 bra L_POLL;"), Ok(()));
        assert!(kernel("release", "").is_err());
        let relaxed_race = kernel("relaxed", "@!%p3 bra L_POLL;")
            .expect_err("relaxed arrive must not release generic st.shared");
        assert!(relaxed_race.contains("a write"), "{relaxed_race}");
        // Transitive TMA barrier chain (`TMA -> bar A -> warp 1 waits A & arrives B -> warp 2
        // waits B & ld.shared`): TMA writes are tagged with `barrier_comp(A)`, so `.relaxed`
        // arrive on `bar B` must NOT export `barrier_comp(A)` visibility to `bar B`'s waiter.
        let tma_transitive = |sem: &str| {
            let mut abi = row_of_floats(1);
            let mat = FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::Bf16),
                rank: Some(2),
                dims: [
                    DimConstraint::Fixed(16),
                    DimConstraint::Fixed(16),
                    DimConstraint::AnyPos,
                    DimConstraint::AnyPos,
                    DimConstraint::AnyPos,
                ],
                same_dtype_as_arg: None,
            };
            abi.arg_specs = vec![mat];
            abi.param_roles = vec![FormalParamRole::TmaInput(0), FormalParamRole::DeviceRet(0)];
            abi.tma_expectations = vec![
                crate::codegen::abi::derive_expected_tma_spec(0, 2, 16, 16, MmaDType::Bf16, SwizzleMode::None)
                    .unwrap(),
            ];
            let kernel = tma_test_kernel(
                "tma_relaxed_chain",
                format!(
                    "ld.param.u64 %rd0, [out];
                     mov.u64 %rd2, tmap;
                     cvta.param.u64 %rd2, %rd2;
                     mov.u32 %r0, %tid.x;
                     mov.u32 %r1, 0;
                     mov.u32 %r3, 128;
                     mov.f32 %f0, 0f00000000;
                     setp.eq.u32 %p0, %r0, 0;
                     setp.eq.u32 %p1, %r0, 32;
                     setp.eq.u32 %p2, %r0, 64;
                     @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                     @%p0 mbarrier.init.shared::cta.b64 [%r1+8], 1;
                     fence.proxy.async.shared::cta;
                     bar.sync 0;
                     @!%p0 bra L_AFTER_TMA;
                     mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r1], 512;
                     cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd2, {{%r1, %r1}}], [%r1];
                     L_AFTER_TMA: @!%p1 bra L_AFTER_MID;
                     L_WAIT_A: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r1], 0;
                     @!%p3 bra L_WAIT_A;
                     mbarrier.arrive.{sem}.cta.shared::cta.b64 _, [%r1+8];
                     L_AFTER_MID: @!%p2 bra L_DONE;
                     L_WAIT_B: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r1+8], 0;
                     @!%p3 bra L_WAIT_B;
                     ld.shared.u32 %r2, [%r3];
                     L_DONE: mul.wide.u32 %rd1, %r0, 4;
                     add.u64 %rd1, %rd0, %rd1;
                     st.global.f32 [%rd1], %f0;
                     ret;"
                ),
            );
            audit_protocol(&kernel, &abi, facts(TargetSm::Sm90a), 0).map(|_| ())
        };
        assert_eq!(tma_transitive("release"), Ok(()));
        let trans_race = tma_transitive("relaxed")
            .expect_err("relaxed arrive must not transitively export TMA barrier_comp(A) visibility");
        assert!(trans_race.contains("a write"), "{trans_race}");
    }

    fn tma_test_kernel(name: &str, body: String) -> PtxKernel {
        PtxKernel {
            name: name.into(),
            params: vec![
                PtxParam { name: "tmap".into(), kind: PtxParamKind::TensorMap },
                PtxParam { name: "out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            ],
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: Vec::new(),
            body: vec![body].into(),
        }
    }

    /// The arrival that `cp.async` copies make when they are done ends a phase only as `.noinc`, which the count has to
    /// include. Otherwise it adds the arrival it makes, so others have to arrive after that, and it says nothing of what
    /// its thread stored by itself.
    #[test]
    fn copies_arrive_as_often_as_the_barrier_counts_them() {
        const COPY: &str = "cp.async.cg.shared.global [%r2], [%rd2], 16;";
        const NOINC: &str = "@!%p1 cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r1];";
        const ADDED: &str = "@!%p1 cp.async.mbarrier.arrive.shared::cta.b64 [%r1];";
        const ARRIVE: &str = "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];";
        // The first 32 threads fill 16 bytes each, and the others read them.
        let kernel = |count: u32, fill: &str, arrive: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 ld.param.u64 %rd1, [in];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 4096;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.ge.u32 %p1, %r0, 32;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], {count};
                 @%p0 mbarrier.init.shared::cta.b64 [%r1+8], {count};
                 bar.sync 0;
                 mul.lo.u32 %r2, %r0, 16;
                 mul.wide.u32 %rd2, %r0, 16;
                 add.u64 %rd2, %rd1, %rd2;
                 @!%p1 {fill}
                 {arrive}
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @!%p2 bra L_POLL;
                 and.b32 %r3, %r2, 511;
                 @%p1 ld.shared.f32 %f1, [%r3];
                 mul.wide.u32 %rd3, %r0, 4;
                 add.u64 %rd3, %rd0, %rd3;
                 st.global.f32 [%rd3], %f0;
                 ret;"
            ))
        };
        let both = |first: &str| format!("{first} {ARRIVE}");
        assert_eq!(kernel(32, COPY, NOINC), Ok(()));
        assert_eq!(kernel(160, COPY, &both(NOINC)), Ok(()));
        assert_eq!(kernel(128, COPY, &both(ADDED)), Ok(()));
        // An arrival comes after all copies of its thread, whatever committed them or arrived for them before.
        const COMMIT: &str = "@!%p1 cp.async.commit_group;";
        const ELSEWHERE: &str = "@!%p1 cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r1+8];";
        assert_eq!(kernel(32, COPY, &format!("{COMMIT} {NOINC}")), Ok(()));
        assert_eq!(kernel(32, COPY, &format!("{ELSEWHERE} {NOINC}")), Ok(()));
        // The group still takes in what was copied before an arrival.
        let waited = format!("{NOINC} {COMMIT} @!%p1 cp.async.wait_group 0; @!%p1 ld.shared.f32 %f1, [%r2];");
        assert_eq!(kernel(32, COPY, &waited), Ok(()));
        // A waited `cp.async` group is published by `.release` arrive, never by `.relaxed` arrive.
        let cp_wait = format!("{COMMIT} @!%p1 cp.async.wait_group 0;");
        assert_eq!(kernel(32, COPY, &format!("{cp_wait} @!%p1 {ARRIVE}")), Ok(()));
        let cp_relaxed = format!(
            "{cp_wait} @!%p1 mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%r1];"
        );
        let relaxed_cp_race = kernel(32, COPY, &cp_relaxed)
            .expect_err("relaxed arrive must not publish waited cp.async copies to another warp");
        assert!(relaxed_cp_race.contains("a write"), "{relaxed_cp_race}");
        let others = "setp.gt.u32 %p3, %r0, 30; @!%p3 cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r1];";
        let race = kernel(31, COPY, others).expect_err("no arrival is for what thread 31 copies");
        assert!(race.contains("a write"), "{race}");

        let stuck = kernel(32, COPY, ADDED).expect_err("no arrival is left over for the count");
        assert!(stuck.contains("lacks 32 of 32 arrivals"), "{stuck}");
        assert!(kernel(160, COPY, &both(ADDED)).is_err_and(|why| why.contains("lacks 32 of 160 arrivals")));
        assert!(kernel(128, COPY, &both(NOINC)).is_err_and(|why| why.contains("before a wait has seen phase 1 end")));
        // The 96 threads that copy nothing may arrive before the others have added theirs.
        let early = kernel(96, COPY, &format!("{ADDED} @%p1 {ARRIVE}")).expect_err("the phase may end first");
        assert!(early.contains("before a cp.async.mbarrier.arrive adds to it"), "{early}");
        // What is stored rather than copied.
        const STORE: &str = "st.shared.f32 [%r2], %f0;";
        let race = kernel(32, STORE, NOINC).expect_err("nothing orders the stores before the loads");
        assert!(race.contains("a write"), "{race}");
        assert_eq!(kernel(160, STORE, &both(NOINC)), Ok(()));
    }

    /// The audit of a block whose first thread writes two words of its shared memory, and of which each thread then has
    /// `pick` make an address of the tensor data in `%r2`, runs `access`, and `after` past a barrier.
    fn picked(pick: &str, access: &str, after: &str) -> Result<(), String> {
        handwritten(1, format!(
            "ld.param.u64 %rd0, [in];
             ld.param.u64 %rd1, [out];
             mov.u32 %r0, %tid.x;
             mov.u32 %r1, 0;
             mov.f32 %f0, 0f00000000;
             setp.eq.u32 %p0, %r0, 0;
             @%p0 st.shared.u32 [%r1], %r1;
             @%p0 st.shared.u32 [%r1+4], %r1;
             bar.sync 0;
             mul.wide.u32 %rd2, %r0, 4;
             add.u64 %rd3, %rd0, %rd2;
             ld.global.u32 %r2, [%rd3];
             {pick}
             {access}
             bar.sync 0;
             {after}
             add.u64 %rd4, %rd1, %rd2;
             st.global.f32 [%rd4], %f0;
             ret;"
        ))
    }

    /// Which of two counters a thread adds to is the data's to say, so what either holds then is not known, the last one's
    /// count no more than the first's: a store at an address made of it is refused.
    #[test]
    fn a_counter_the_data_picks_holds_no_known_count() {
        let kernel = |after: &str| picked("and.b32 %r2, %r2, 4;", "@%p0 atom.shared.add.u32 %r3, [%r2], 1;", after);
        assert_eq!(kernel("ld.shared.u32 %r4, [%r1+4];"), Ok(()));
        for counter in ["%r1", "%r1+4"] {
            let stored = format!("ld.shared.u32 %r4, [{counter}]; shl.b32 %r5, %r4, 2; bar.sync 0; @%p0 st.shared.u32 [%r5], %r1;");
            let unknown = kernel(&stored).expect_err("the data picks the counter");
            assert!(unknown.contains("a shared-memory address depends on"), "{counter}: {unknown}");
        }
    }

    /// Each address that data may pick has to be a whole word of the block's shared memory. A mask up to the last word of 32
    /// bits reaches past its end, as a multiple of 4 that nothing bounds does, an offset of -4 moves a range from 0 to before
    /// its start, and the least of a number and 4 may be 1.
    #[test]
    fn an_address_the_data_picks_is_a_word_of_shared_memory_wherever_it_falls() {
        let words = "and.b32 %r2, %r2, 4;";
        for access in ["@%p0 atom.shared.add.u32 %r3, [AT], 1;", "@%p0 st.shared.u32 [AT], %r1;", "ld.shared.u32 %r3, [AT];"] {
            let kernel = |pick: &str, at: &str| picked(pick, &access.replace("AT", at), "");
            for pick in [words, "and.b32 %r2, %r2, 1; shl.b32 %r2, %r2, 2;", "min.u32 %r2, %r2, 1; mad.lo.u32 %r2, %r2, 4, 0;"] {
                assert_eq!(kernel(pick, "%r2"), Ok(()), "{access} of {pick}");
            }
            for (pick, at, why) in [
                ("and.b32 %r2, %r2, 4294967292;", "%r2", "exceed the"),
                (words, "%r2+-4", "a shared-memory address depends on"),
                ("shl.b32 %r2, %r2, 2;", "%r2", "a shared-memory address depends on"),
                ("min.u32 %r2, %r2, 4;", "%r2", "not 4-byte aligned"),
                ("@%p0 and.b32 %r2, %r2, 4; min.u32 %r2, %r2, 4;", "%r2", "not 4-byte aligned"),
            ] {
                let refused = kernel(pick, at).expect_err(access);
                assert!(refused.contains(why), "{access} at {at} of {pick}: {refused}");
            }
        }
        // Whether data has a thread store does not change where.
        let guarded = picked("setp.eq.u32 %p1, %r2, 0;", "@%p1 st.shared.u32 [%r1+1], %r1;", "");
        assert!(guarded.is_err_and(|why| why.contains("shared byte 1 is not 4-byte aligned")));
    }

    /// An arrival that products bring about when they are done says nothing of what their thread stored by itself.
    #[test]
    fn a_commit_publishes_no_store() {
        let kernel = |count: u32, arrive: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.ne.u32 %p1, %r0, 96;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], {count};
                 fence.proxy.async.shared::cta;
                 bar.sync 0;
                 @%p0 st.shared.u32 [%r1+8], %r1;
                 @%p0 {arrive}
                 @%p1 bra L_JOIN;
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @!%p2 bra L_POLL;
                 ld.shared.u32 %r2, [%r1+8];
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        let release = "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];";
        assert_eq!(kernel(1, release), Ok(()));
        let commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];";
        let race = kernel(1, commit).expect_err("nothing orders the store before the load");
        assert!(race.contains("a write"), "{race}");
        let many = kernel(1 << 20, release).expect_err("more arrivals than an mbarrier counts");
        assert!(many.contains("counts at most"), "{many}");
    }

    #[test]
    fn tmem_store_requires_the_half_written_by_the_product() {
        use crate::codegen::ir::{encode_tcgen05_idesc, encode_tcgen05_smem_desc};
        let (lbo, sbo) = swizzle_lbo_sbo(SwizzleMode::B32);
        let desc = encode_tcgen05_smem_desc(0, lbo, sbo, 0, SwizzleMode::B32);
        let idesc = encode_tcgen05_idesc(MmaDType::Bf16, 64, 8);
        let copy = |written: u32, read: u32| handwritten_for(TargetSm::Sm100a, 1, format!(
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.u32 %r1, 2048;
             mov.u32 %r7, 2056;
             shl.b32 %r6, %r0, 4;
             st.shared.v4.b32 [%r6], {{%r0, %r0, %r0, %r0}};
             setp.lt.u32 %p0, %r0, 32;
             setp.eq.u32 %p1, %r0, 0;
             @%p1 mbarrier.init.shared::cta.b64 [%r7], 1;
             @!%p0 bra L_READY;
             tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 32;
             tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
             L_READY: fence.proxy.async.shared::cta;
             tcgen05.fence::before_thread_sync;
             bar.sync 0;
             tcgen05.fence::after_thread_sync;
             ld.shared.u32 %r2, [%r1];
             mov.b64 %rd2, {desc};
             mov.b32 %r8, {idesc};
             setp.ne.u32 %p2, %r0, %r0;
             add.u32 %r9, %r2, {destination};
             @%p1 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd2, %rd2, %r8, %p2;
             @%p1 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r7];
             L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r7], 0;
             @!%p3 bra L_POLL;
             tcgen05.fence::after_thread_sync;
             add.u32 %r10, %r2, {source};
             tcgen05.ld.sync.aligned.16x256b.x1.b32 {{%r3, %r4, %r5, %r6}}, [%r10];
             tcgen05.wait::ld.sync.aligned;
             tcgen05.st.sync.aligned.32x32b.x1.b32 [%r2 + 8], {{%r3}};
             tcgen05.wait::st.sync.aligned;
             tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%r4}}, [%r2 + 8];
             tcgen05.wait::ld.sync.aligned;
             mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.u32 [%rd1], %r4;
             tcgen05.fence::before_thread_sync;
             bar.sync 0;
             tcgen05.fence::after_thread_sync;
             @!%p0 bra L_DONE;
             tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r2, 32;
             L_DONE: ret;",
            destination = written << 16,
            source = read << 16,
        ));
        for half in [0, 16] {
            assert_eq!(copy(half, half), Ok(()));
            assert!(copy(half, 16 - half).is_err());
        }
    }

    /// `tcgen05.cp` scale-factor copies deduplicate 16-byte chunks through the decoded matrix
    /// descriptor (`512` B/CTA for SBO=128, `128` B/CTA for aliased SBO=0, × `cta_group`),
    /// TMA stores/reductions charge ONLY clipped in-bounds shared bytes (and `.red` is write-only),
    /// and multicast TMA loads charge `box_bytes * targets.count_ones()` even on OOB tiles,
    /// matching `NV.Async.{Tcgen05.Cp.op, Tma.{loadCopy, storeCopy}}` and `NV.Bounds.Count.add`.
    #[test]
    fn tcgen05_scale_copy_counts_512b_per_cta_in_work_and_floor() {
        use crate::codegen::floor::{LaunchShape, emitted_floor};
        use rime_cute::{SwizzleMode, encode_tcgen05_smem_desc};
        use rime_facts::bounds::{Demand, L1_SHARED_RESOURCE};

        let run_scale_copy = |group: u32, copies: usize, sbo: u32| -> (EmittedWork, u128) {
            let mut abi = row_of_floats(group);
            abi.required_cluster = [group, 1, 1];
            abi.grid_rules[0] = GridDimRule::Fixed(group);
            let cluster_sync = if group == 2 {
                "barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;"
            } else {
                ""
            };
            let rank_check = if group == 2 {
                "mov.u32 %r6, %cluster_ctarank; setp.eq.u32 %p4, %r6, 0; and.pred %p0, %p0, %p4;"
            } else {
                ""
            };
            let desc = encode_tcgen05_smem_desc(1024, 128, sbo, 0, SwizzleMode::None);
            let cp_lines = format!(
                "@%p0 tcgen05.cp.cta_group::{group}.32x128b.warpx4 [%r4], %rd2;\n"
            )
            .repeat(copies);
            let wait_scope = if group == 2 { "cluster" } else { "cta" };
            let commit_and_wait = if copies > 0 {
                format!(
                    "@%p0 tcgen05.commit.cta_group::{group}.mbarrier::arrive::one.shared::cluster.b64 [%r1];
                     @!%p0 bra L_AFTER_WAIT;
                     L_POLL: mbarrier.try_wait.parity.acquire.{wait_scope}.shared::cta.b64 %p3, [%r1], 0;
                     @!%p3 bra L_POLL;
                     L_AFTER_WAIT:"
                )
            } else {
                String::new()
            };
            let body = format!(
                "ld.param.u64 %rd0, [out]; mov.u32 %r0, %tid.x; mov.u32 %r1, 0; mov.u32 %r2, 8;
                 mov.u32 %r5, 0xffffffff; mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0; setp.lt.u32 %p2, %r0, 32;
                 shl.b32 %r3, %r0, 2; st.shared.u32 [%r3 + 1024], %r0;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 {cluster_sync}
                 @!%p2 bra L_ALLOC_DONE;
                 tcgen05.alloc.cta_group::{group}.sync.aligned.shared::cta.b32 [%r2], 32;
                 tcgen05.relinquish_alloc_permit.cta_group::{group}.sync.aligned;
                 L_ALLOC_DONE: fence.proxy.async.shared::cta; tcgen05.fence::before_thread_sync;
                 bar.sync 0; tcgen05.fence::after_thread_sync; {cluster_sync}
                 ld.shared.u32 %r4, [%r2]; mov.u64 %rd2, {desc}; {rank_check}
                 @!%p2 bra L_AFTER_CP;
                 {cp_lines}
                 {commit_and_wait}
                 L_AFTER_CP: {cluster_sync}
                 @!%p2 bra L_OUT;
                 tcgen05.fence::before_thread_sync; bar.warp.sync %r5; tcgen05.fence::after_thread_sync;
                 tcgen05.dealloc.cta_group::{group}.sync.aligned.b32 %r4, 32;
                 L_OUT: mov.u32 %r7, %ctaid.x; mad.lo.u32 %r7, %r7, 128, %r0;
                 mul.wide.u32 %rd1, %r7, 4; add.u64 %rd1, %rd0, %rd1; st.global.f32 [%rd1], %f0; ret;"
            );
            let kernel = PtxKernel {
                name: format!("tcgen05_cp_g{group}_n{copies}_sbo{sbo}"),
                params: vec![
                    PtxParam { name: "in".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                    PtxParam { name: "out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                ],
                directives: KernelDirectives::default(),
                extern_shared_sym: None,
                reg_decls: Vec::new(),
                body: vec![body].into(),
            };
            let floats = BufferContract {
                dtype: BufferDType::F32,
                rank: 1,
                dims: [u64::from(128 * group), 1, 1, 1, 1],
            };
            let work = emitted_work((&kernel, 0), &abi, TargetSm::Sm100a, (&[floats], &[floats]), &[])
                .unwrap_or_else(|e| panic!("group={group} copies={copies} sbo={sbo}: {e}"));
            let shape = LaunchShape { ctas: u64::from(group), threads: 128, smem_bytes: 8192 };
            let bound = emitted_floor(TargetSm::Sm100a, &work, shape).unwrap();
            let l1_demand = bound
                .terms
                .iter()
                .find_map(|t| match t.demand {
                    Demand::Rate(_, bytes) if t.resource == L1_SHARED_RESOURCE => Some(bytes),
                    _ => None,
                })
                .expect("emitted_floor L1/shared demand term");
            assert_eq!(l1_demand, u128::from(work.shared_bytes));
            (work, l1_demand)
        };

        for group in [1u32, 2u32] {
            let (base, base_l1) = run_scale_copy(group, 0, 128);
            for (sbo, per_cta) in [(128u32, 512u64), (0u32, 128u64)] {
                let (with2, with2_l1) = run_scale_copy(group, 2, sbo);
                let expected_delta = 2 * per_cta * u64::from(group);
                assert_eq!(
                    with2.shared_bytes - base.shared_bytes,
                    expected_delta,
                    "cta_group::{group} sbo={sbo}: 2 x tcgen05.cp must add {expected_delta} shared bytes"
                );
                assert_eq!(with2_l1 - base_l1, u128::from(expected_delta));
            }
        }

        // Partial & fully-OOB TMA store and write-only TMA reduce (`NV.Async.storeCopy` + `NV.Bounds.Ptx`).
        let run_tma_store_or_reduce = |is_reduce: bool, coord_y: i32| -> EmittedWork {
            let mut abi = FormalKernelAbi {
                arg_specs: Vec::new(),
                param_roles: vec![FormalParamRole::TmaOutput(0), FormalParamRole::DeviceRet(0)],
                zeroed_ret_indices: if is_reduce { vec![0] } else { Vec::new() },
                tma_expectations: vec![
                    crate::codegen::abi::derive_expected_tma_spec_with_dtype(
                        0, 2, 16, 16, crate::codegen::tma::TmaDataType::Float32, SwizzleMode::None,
                    )
                    .unwrap(),
                ],
                ..row_of_floats(1)
            };
            abi.ret_specs[0] = FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::F32),
                rank: Some(2),
                dims: [DimConstraint::Fixed(16), DimConstraint::Fixed(16), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
                same_dtype_as_arg: None,
            };
            let op = if is_reduce {
                "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group"
            } else {
                "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"
            };
            let kernel = tma_test_kernel(
                if is_reduce { "tma_reduce_clip" } else { "tma_store_clip" },
                format!(
                    "mov.u64 %rd_map, tmap; cvta.param.u64 %rd_map, %rd_map;
                     mov.u32 %r0, %tid.x; mov.u32 %r_x, 0; mov.u32 %r_y, {coord_y};
                     mov.u32 %r_src, 128; shl.b32 %r_off, %r0, 3; add.u32 %r_at, %r_src, %r_off;
                     mov.f32 %f0, 0f00000000;
                     st.shared.f32 [%r_at], %f0; st.shared.f32 [%r_at + 4], %f0;
                     fence.proxy.async.shared::cta; bar.sync 0;
                     setp.eq.u32 %p0, %r0, 0; @!%p0 bra L_END;
                     {op} [%rd_map, {{%r_x, %r_y}}], [%r_src];
                     cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;
                     L_END: bar.sync 0; ret;"
                ),
            );
            let mat = BufferContract { dtype: BufferDType::F32, rank: 2, dims: [16, 16, 1, 1, 1] };
            emitted_work((&kernel, 0), &abi, TargetSm::Sm90a, (&[], &[mat]), &[])
                .unwrap_or_else(|e| panic!("is_reduce={is_reduce} coord_y={coord_y}: {e}"))
        };
        // Full 16x16 f32 box = 1024 B; coord_y=8 clips to 8x16 = 512 B; coord_y=16 is fully OOB = 0 B.
        for is_reduce in [false, true] {
            let full = run_tma_store_or_reduce(is_reduce, 0);
            let half = run_tma_store_or_reduce(is_reduce, 8);
            let oob = run_tma_store_or_reduce(is_reduce, 16);
            assert_eq!(full.read_bytes, 0, "TMA store/reduce must be write-only");
            assert_eq!(full.write_bytes, 1024);
            assert_eq!(half.write_bytes, 512);
            assert_eq!(oob.write_bytes, 0);
            assert_eq!(full.shared_bytes - oob.shared_bytes, 1024);
            assert_eq!(half.shared_bytes - oob.shared_bytes, 512);
        }

        // 2-CTA multicast TMA load charges full `2 * box_bytes` even when OOB (`NV.Async.loadCopy`).
        let run_mcast_load = |coord_y: i32| -> EmittedWork {
            let mut abi = FormalKernelAbi {
                required_cluster: [2, 1, 1],
                param_roles: vec![FormalParamRole::TmaInput(0), FormalParamRole::DeviceRet(0)],
                tma_expectations: vec![
                    crate::codegen::abi::derive_expected_tma_spec(0, 2, 16, 16, MmaDType::Bf16, SwizzleMode::None)
                        .unwrap(),
                ],
                ..row_of_floats(2)
            };
            abi.arg_specs[0] = FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::Bf16),
                rank: Some(2),
                dims: [DimConstraint::Fixed(16), DimConstraint::Fixed(16), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
                same_dtype_as_arg: None,
            };
            let kernel = tma_test_kernel(
                "tma_mcast_load_oob",
                format!(
                    "ld.param.u64 %rd0, [out]; mov.u64 %rd_map, tmap; cvta.param.u64 %rd_map, %rd_map;
                     mov.u32 %r0, %tid.x; mov.u32 %r_cta, %ctaid.x; mov.u32 %r_bar, 0;
                     mov.u32 %r_dst, 128; mov.u32 %r_x, 0; mov.u32 %r_y, {coord_y};
                     mov.f32 %f0, 0f00000000; setp.eq.u32 %p0, %r0, 0;
                     @!%p0 bra L_INIT;
                     mbarrier.init.shared::cta.b64 [%r_bar], 1;
                     fence.proxy.async.shared::cta; fence.mbarrier_init.release.cluster;
                     L_INIT: barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;
                     @!%p0 bra L_WAIT;
                     mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], 512;
                     setp.eq.u32 %p_ldr, %r_cta, 0; @!%p_ldr bra L_WAIT;
                     mov.u16 %rh_mask, 3;
                     cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%r_dst], [%rd_map, {{%r_x, %r_y}}], [%r_bar], %rh_mask;
                     L_WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p1, [%r_bar], 0;
                     @!%p1 bra L_WAIT;
                     barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;
                     mad.lo.u32 %r_idx, %r_cta, 128, %r0; mul.wide.u32 %rd1, %r_idx, 4;
                     add.u64 %rd1, %rd0, %rd1; st.global.f32 [%rd1], %f0; ret;"
                ),
            );
            let mat = BufferContract { dtype: BufferDType::Bf16, rank: 2, dims: [16, 16, 1, 1, 1] };
            let out = BufferContract { dtype: BufferDType::F32, rank: 1, dims: [256, 1, 1, 1, 1] };
            emitted_work((&kernel, 0), &abi, TargetSm::Sm90a, (&[mat], &[out]), &[])
                .unwrap_or_else(|e| panic!("mcast coord_y={coord_y}: {e}"))
        };
        let mcast_full = run_mcast_load(0);
        let mcast_oob = run_mcast_load(16);
        assert_eq!(mcast_full.read_bytes, 512);
        assert_eq!(mcast_oob.read_bytes, 0);
        assert_eq!(mcast_full.shared_bytes, mcast_oob.shared_bytes, "OOB multicast TMA load still zero-fills both CTAs");
        assert!(mcast_full.shared_bytes >= 1024, "2-CTA multicast of 512 B box must charge >= 1024 shared bytes");
    }

    /// A commit arrives once the products that its own thread issued are done, and says nothing of another lane's.
    #[test]
    fn a_commit_is_for_the_products_of_its_own_lane() {
        let kernel = |issues: u32, commits: u32| {
            handwritten_for(TargetSm::Sm100a, 1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.u32 %r2, 8;
                 mov.u32 %r5, 0xffffffff;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, {issues};
                 setp.eq.u32 %p1, %r0, {commits};
                 setp.lt.u32 %p2, %r0, 32;
                 shl.b32 %r3, %r0, 2;
                 st.shared.u32 [%r3 + 1024], %r0;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 @!%p2 bra L_READY;
                 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 32;
                 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
                 L_READY: fence.proxy.async.shared::cta;
                 tcgen05.fence::before_thread_sync;
                 bar.sync 0;
                 tcgen05.fence::after_thread_sync;
                 ld.shared.u32 %r4, [%r2];
                 mov.u64 %rd2, 64;
                 @!%p2 bra L_DONE;
                 @%p0 tcgen05.cp.cta_group::1.32x128b.warpx4 [%r4], %rd2;
                 @%p1 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1];
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r1], 0;
                 @!%p3 bra L_POLL;
                 tcgen05.fence::before_thread_sync;
                 bar.warp.sync %r5;
                 tcgen05.fence::after_thread_sync;
                 tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r4, 32;
                 L_DONE: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        for lane in [0, 5] {
            assert_eq!(kernel(lane, lane), Ok(()));
        }
        for (issues, commits) in [(0, 1), (1, 0)] {
            let why = kernel(issues, commits).expect_err("the commit is not of the lane that copied");
            assert!(why.contains(&format!("lane {commits} commits")), "{why}");
        }
    }

    /// Before an arrival in the next phase, a wait has to have seen this one end, by the arriving thread or by one that
    /// it has synchronized with since.
    #[test]
    fn a_wait_sees_each_phase_end_before_the_next_arrival() {
        let kernel = |count: u32, arrive: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], {count};
                 bar.sync 0;
                 {arrive}
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        const ARRIVE: &str = "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];";
        const WAIT: &str = "L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r1], 0;
                            @!%p1 bra L_POLL;";
        assert_eq!(kernel(128, &format!("{ARRIVE} {WAIT} {ARRIVE}")), Ok(()));
        // One thread waits, and the others know of that.
        let one_waits = format!("{ARRIVE} setp.ne.u32 %p2, %r0, 0; @%p2 bra L_ON; {WAIT} L_ON: bar.sync 0; {ARRIVE}");
        assert_eq!(kernel(128, &one_waits), Ok(()));
        for unseen in [
            kernel(128, &format!("{ARRIVE} {ARRIVE}")),
            kernel(128, &format!("{ARRIVE} bar.sync 0; {ARRIVE}")),
            kernel(1, &format!("@%p0 {ARRIVE} @%p0 {ARRIVE}")),
        ] {
            let why = unseen.expect_err("nobody has seen the first phase end");
            assert!(why.contains("before a wait has seen phase 1 end"), "{why}");
        }
    }

    /// Bytes that come after one lane polled may come before another lane of its warp does, and then end the phase that
    /// one is still to see.
    #[test]
    fn bytes_come_after_the_polls_of_their_own_thread() {
        let kernel = |late: u32| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, {late};
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 fence.proxy.async.shared::cta;
                 bar.sync 0;
                 @%p0 mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r1], 16;
                 @%p1 mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r1], 0;
                 @%p0 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1+16], [%r1];
                 @%p0 mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p4, [%r1], 1;
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel(0), Ok(()));
        let missed = kernel(1).expect_err("thread 1 may poll after the phase ended");
        assert!(missed.contains("before a waiter of phase 1 polls it"), "{missed}");
    }

    /// Lanes that read in turn fence in turn, and each its own reads.
    #[test]
    fn a_lane_with_nothing_to_fence_holds_no_other_back() {
        let kernel = |fence: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.u32 %r2, 16;
                 mov.u32 %r3, 0xffffffff;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.gt.u32 %p1, %r0, 31;
                 @%p0 mbarrier.init.shared::cta.b64 [%r2], 1;
                 @%p0 st.shared.u32 [%r1], %r0;
                 fence.proxy.async.shared::cta;
                 bar.sync 0;
                 @%p1 bra L_JOIN;
                 @!%p0 bra L_OTHERS;
                 ld.shared.u32 %r4, [%r1];
                 fence.proxy.async.shared::cta;
                 bra L_READ;
                 L_OTHERS: ld.shared.u32 %r4, [%r1];
                 {fence}
                 L_READ: bar.warp.sync %r3;
                 @!%p0 bra L_JOIN;
                 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1], [%r2];
                 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r2], 16;
                 L_BYTES: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r2], 0;
                 @!%p2 bra L_BYTES;
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel("fence.proxy.async.shared::cta;"), Ok(()));
        let race = kernel("").expect_err("31 lanes read without a fence");
        assert!(race.contains("fence.proxy.async"), "{race}");
    }

    /// Whoever waits for bytes knows what came before they were asked for, and not what came after.
    #[test]
    fn bytes_tell_nothing_of_what_followed_their_request() {
        const REQUEST: &str = "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r3], [%r2];";
        const POLL: &str = "L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0; @!%p2 bra L_POLL;";
        let kernel = |first: &str, then: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.u32 %r2, 8;
                 mov.u32 %r3, 16;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 32;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 @%p0 mbarrier.init.shared::cta.b64 [%r2], 1;
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 @%p0 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r2], 16;
                 fence.proxy.async.shared::cta;
                 bar.sync 0;
                 @!%p0 bra L_OTHER;
                 {first}
                 {then}
                 bra L_JOIN;
                 L_OTHER: @!%p1 bra L_JOIN;
                 L_BYTES: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r2], 0;
                 @!%p2 bra L_BYTES;
                 L_FIRST: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @!%p2 bra L_FIRST;
                 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel(POLL, REQUEST), Ok(()));
        let missed = kernel(REQUEST, POLL).expect_err("thread 0 may poll after thread 32 ended the next phase");
        assert!(missed.contains("before a waiter of phase 1 polls it"), "{missed}");
    }

    /// Whoever waits for one lane learns of no wait of the other lanes.
    #[test]
    fn a_lane_tells_nothing_of_what_others_wait_for() {
        let kernel = |before: &str, between: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.u32 %r2, 8;
                 mov.u32 %r3, 0xffffffff;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 32;
                 setp.gt.u32 %p3, %r0, 31;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 @%p0 mbarrier.init.shared::cta.b64 [%r2], 1;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1+16], 1;
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1+16];
                 bar.sync 0;
                 @%p3 bra L_OTHER;
                 {before}
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @!%p2 bra L_POLL;
                 L_POLLED: {between}
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r2];
                 bra L_JOIN;
                 L_OTHER: @!%p1 bra L_JOIN;
                 L_SECOND: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r2], 0;
                 @!%p2 bra L_SECOND;
                 L_FIRST: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @!%p2 bra L_FIRST;
                 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel("", "bar.warp.sync %r3;"), Ok(()));
        // The others wait for something else, so what thread 0 tells of itself is all there is to know.
        let elsewhere = "@%p0 bra L_POLL;
                         L_ELSE: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1+16], 0;
                         @!%p2 bra L_ELSE;
                         bra L_POLLED;";
        assert_eq!(kernel(elsewhere, ""), Ok(()));
        let missed = kernel("", "").expect_err("31 lanes may poll after thread 32 ended the next phase");
        assert!(missed.contains("before a waiter of phase 1 polls it"), "{missed}");
    }

    /// What a lane fenced is no news to another lane, or to whoever waits for that one, until the warp meets.
    #[test]
    fn a_fence_counts_for_others_once_the_warp_met() {
        let kernel = |between: &str, arrives: u32, asks: u32| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.u32 %r2, 8;
                 mov.u32 %r3, 16;
                 mov.u32 %r4, 0xffffffff;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.eq.u32 %p1, %r0, 1;
                 setp.eq.u32 %p2, %r0, {asks};
                 setp.eq.u32 %p4, %r0, {arrives};
                 setp.eq.u32 %p5, %r0, 2;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 @%p0 mbarrier.init.shared::cta.b64 [%r2], 1;
                 fence.proxy.async.shared::cta;
                 bar.sync 0;
                 @%p1 st.shared.u32 [%r3], %r0;
                 @%p5 st.shared.u32 [%r3+16], %r0;
                 {between}
                 @%p4 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 @!%p2 bra L_JOIN;
                 L_FIRST: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r1], 0;
                 @!%p3 bra L_FIRST;
                 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r3], [%r2];
                 mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r2], 16;
                 L_BYTES: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r2], 0;
                 @!%p3 bra L_BYTES;
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        let fence = "@%p1 fence.proxy.async.shared::cta;";
        assert_eq!(kernel(&format!("{fence} bar.warp.sync %r4;"), 0, 32), Ok(()));
        // Thread 1 can tell of its own fence, in its own warp too.
        assert_eq!(kernel(fence, 1, 32), Ok(()));
        assert_eq!(kernel(fence, 1, 0), Ok(()));
        let late = format!("bar.warp.sync %r4; {fence}");
        for (between, arrives, asks) in [(fence, 0, 32), (&late, 0, 32), (fence, 2, 32), (fence, 2, 0)] {
            let race = kernel(between, arrives, asks).expect_err("nobody was told that thread 1 fenced");
            assert!(race.contains("`@%p1 st.shared.u32 [%r3], %r0;`"), "{race}");
        }
    }

    /// A lane that arrives does not speak for another lane of its warp that waits for the phase before.
    #[test]
    fn a_lane_that_arrives_may_leave_others_waiting() {
        let kernel = |between: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.u32 %r1, 0;
                 mov.u32 %r2, 0xffffffff;
                 mov.f32 %f0, 0f00000000;
                 setp.eq.u32 %p0, %r0, 0;
                 setp.gt.u32 %p1, %r0, 31;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1], 1;
                 @%p0 mbarrier.init.shared::cta.b64 [%r1+8], 31;
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 bar.sync 0;
                 @%p1 bra L_JOIN;
                 L_POLL: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1], 0;
                 @!%p2 bra L_POLL;
                 {between}
                 @%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1];
                 L_JOIN: mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 st.global.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel("bar.warp.sync %r2;"), Ok(()));
        let told = "@!%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1+8];
                    @!%p0 bra L_JOIN;
                    L_TOLD: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r1+8], 0;
                    @!%p2 bra L_TOLD;";
        assert_eq!(kernel(told), Ok(()));
        // That the others arrive somewhere is of no help while thread 0 does not wait for it.
        for between in ["", "@!%p0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r1+8];"] {
            let missed = kernel(between).expect_err("the other 31 may poll after the next phase ended");
            assert!(missed.contains("before a waiter of phase 1 polls it"), "{missed}");
        }
    }

    /// The warps of a group agree on what they multiply in every cluster, not only in the first. In the second, each
    /// of these adds to its descriptor.
    #[test]
    fn every_warp_of_a_group_is_compared_between_clusters() {
        let kernel = |step: &str| {
            let second = format!(
                "mov.u32 %r5, %ctaid.x;
                 {step}
                 mul.lo.u32 %r6, %r6, %r5;
                 cvt.u64.u32 %rd6, %r6;
                 add.u64 %rd5, %rd2, %rd6;
                 bar.sync 0;"
            );
            let fill = "mov.f32 %f9, 0f00000000; st.shared.v4.f32 [%r3], {%f9, %f9, %f9, %f9};";
            handwritten(2, wgmma_body(fill, "fence.proxy.async.shared::cta; bar.sync 0;", &second))
        };
        assert_eq!(kernel("mov.u32 %r6, 4;"), Ok(()));
        assert!(kernel("shr.u32 %r6, %r0, 5;").is_err());
    }

    /// A sum into a result that nothing zeroed starts from what the cluster wrote there, all of it.
    #[test]
    fn a_reduction_starts_from_a_whole_float() {
        let kernel = |before: &str| {
            handwritten(1, format!(
                "ld.param.u64 %rd0, [out];
                 mov.u32 %r0, %tid.x;
                 mov.f32 %f0, 0f3f800000;
                 mov.f32 %f1, 0f00000000;
                 mov.u16 %h0, 0;
                 mul.wide.u32 %rd1, %r0, 4;
                 add.u64 %rd1, %rd0, %rd1;
                 {before}
                 red.global.add.f32 [%rd1], %f0;
                 ret;"
            ))
        };
        assert_eq!(kernel("st.global.f32 [%rd1], %f1;"), Ok(()));
        assert_eq!(kernel("st.global.u16 [%rd1], %h0; st.global.u16 [%rd1+2], %h0;"), Ok(()));
        for before in ["", "st.global.u16 [%rd1], %h0;", "st.global.u16 [%rd1+2], %h0;"] {
            assert!(kernel(before).is_err_and(|why| why.contains("nothing zeroed")), "{before}");
        }
    }

    #[test]
    fn generic_writes_reach_tensor_cores_only_through_a_proxy_fence() {
        let store = "mov.f32 %f9, 0f00000000; st.shared.v4.f32 [%r3], {%f9, %f9, %f9, %f9};";
        let copy = "cp.async.cg.shared.global [%r3], [%rd1], 16;";
        let (fence, bar) = ("fence.proxy.async.shared::cta;", "bar.sync 0;");
        let finish = "cp.async.commit_group; cp.async.wait_group 0;";
        assert_eq!(wgmma_over(store, &format!("{fence}{bar}")), Ok(()));
        // The issuing warps fence only their own stores, and only after the barrier.
        assert!(wgmma_over(store, &format!("{bar}{fence}")).is_err());
        assert!(wgmma_over(store, bar).is_err());
        assert!(wgmma_over(store, fence).is_err());
        assert_eq!(wgmma_over(copy, &format!("{finish}{fence}{bar}")), Ok(()));
        assert!(wgmma_over(copy, &format!("{finish}{bar}")).is_err());
        assert!(wgmma_over(copy, &format!("{fence}{bar}")).is_err());
        // The fence came before the copies it should publish had finished.
        assert!(wgmma_over(copy, &format!("{fence}{finish}{bar}")).is_err());
        // One elected lane fences for everyone.
        let elected = format!("setp.ne.u32 %p1, %r0, 0; @%p1 bra L_SKIP; {fence} L_SKIP: {bar}");
        assert!(wgmma_over(store, &elected).is_err());
    }

    /// The overlap rules `edit` makes the kernel break that it kept before.
    fn newly_broken(
        generated: &GeneratedKernel,
        target: TargetSm,
        change: impl Fn(&mut Vec<PtxStmt>, &mut FormalKernelAbi),
    ) -> Vec<OverlapRule> {
        let rules = |edited: bool| -> Vec<OverlapRule> {
            let mut kernel = generated.module.kernels[0].clone();
            let mut abi = generated.formal_abi.clone();
            let mut stmts = kernel.body.stmts().expect("typed body").to_vec();
            if edited {
                change(&mut stmts, &mut abi);
            }
            kernel.body = stmts.into();
            let audited = audit_protocol(&kernel, &abi, facts(target), generated.turns).expect("a synchronized kernel");
            audited.defects.into_iter().map(|defect| defect.rule).collect()
        };
        let before = rules(false);
        rules(true).into_iter().filter(|rule| !before.contains(rule)).collect()
    }

    fn insert(stmts: &mut Vec<PtxStmt>, at: usize, text: &str) {
        let parsed = parse_ptx_body(&[text]).expect("a legal insertion");
        stmts.splice(at..at, parsed);
    }

    fn label(stmts: &[PtxStmt], name: &str) -> usize {
        let wanted = PtxStmt::Label(name.into());
        stmts.iter().position(|stmt| *stmt == wanted).expect("the label")
    }

    #[test]
    fn a_ring_that_waits_for_each_load_is_serial() {
        for target in [TargetSm::Sm80, TargetSm::Sm89] {
            let broken = newly_broken(&gemm(target, 1), target, |stmts, _| {
                for stmt in stmts.iter_mut() {
                    if let Some(PtxInst::CpAsyncWait { pending }) = inst_mut(stmt) {
                        *pending = 0;
                    }
                }
            });
            assert!(broken.contains(&OverlapRule::LoadsInFlight), "{target:?}: {broken:?}");
        }

        // A pair held over from outside the loop cannot supply overlap
        // for the other two words, which arrive one at a time every turn.
        for (together, hoisted, pad_from) in [
            (true, false, None), (false, false, None), (false, true, None),
            (false, false, Some(0)), (false, false, Some(1)),
        ] {
            let setup = if hoisted {
                "ld.global.v2.f32 {%f4,%f5}, [%rd1];
                 ld.global.v2.f32 {%f6,%f7}, [%rd1+8];
                 cvt.rn.bf16x2.f32 %r8, %f5, %f4;
                 cvt.rn.bf16x2.f32 %r9, %f7, %f6;"
            } else { "" };
            let mut tile = String::new();
            for offset in [0, 16, 32, 48] {
                let first = "ld.global.v4.f32 {%f4,%f5,%f6,%f7}, [%rd1];";
                let next = "ld.global.v4.f32 {%f8,%f9,%f10,%f11}, [%rd1+16];";
                let pack = "cvt.rn.bf16x2.f32 %r8, %f5, %f4;
                            cvt.rn.bf16x2.f32 %r9, %f7, %f6;";
                if hoisted {
                    tile += "ld.global.v2.f32 {%f8,%f9}, [%rd1+16];
                             cvt.rn.bf16x2.f32 %r10, %f9, %f8;
                             ld.global.v2.f32 {%f10,%f11}, [%rd1+24];";
                } else {
                    let (a, b) = if together { (next, pack) } else { (pack, next) };
                    tile += &format!("{first} {a} {b} cvt.rn.bf16x2.f32 %r10, %f9, %f8;");
                }
                tile += "cvt.rn.bf16x2.f32 %r11, %f11, %f10;";
                if let Some(turn) = pad_from {
                    tile += "mov.u32 %r6, %laneid; setp.eq.u32 %p6, %r6, 0;";
                    tile += &format!("setp.ge.u32 %p5, %r7, {turn}; and.pred %p6, %p6, %p5;");
                    for reg in 8..12 {
                        tile += &format!("@%p6 mov.b32 %r{reg}, 0;");
                    }
                }
                tile += &format!("st.shared.v4.b32 [%r1+{offset}], {{%r8,%r9,%r10,%r11}};\n");
            }
            let code = wgmma_tiles(setup, &tile, "fence.proxy.async.shared::cta; bar.sync 0;", "mov.u64 %rd5, %rd2;", 2);
            let result = audited(TargetSm::Sm90a, 1, code).unwrap();
            let serial = result.defects.iter().any(|d| d.rule == OverlapRule::LoadsInFlight);
            assert_eq!(serial, !together);
            assert!(!result.defects.iter().any(|d| d.rule == OverlapRule::LiveBuffers));
        }
    }

    fn split_ring_gemm(target_sm: TargetSm) -> GeneratedKernel {
        use crate::codegen::gemm::{BatchedGemmSpec, GemmEpilogue, GemmOutputDType, emit_batched_gemm_ptx};
        emit_batched_gemm_ptx(BatchedGemmSpec {
            target_sm,
            dtype: MmaDType::Bf16,
            output_dtype: GemmOutputDType::F32,
            epilogue: GemmEpilogue::Plain,
            batch: 1,
            b_batch: 0,
            m: 128,
            n: 64,
            k: 128,
            a_km: false,
            b_kn: false,
            accumulate: false,
            uses_pdl: false,
            accurate: false,
            deterministic: false,
        })
        .expect("legal split-ring Blackwell GEMM")
    }

    #[test]
    fn a_recurrent_sum_is_not_a_serial_tile_copy() {
        // Read and pack the same vectors. Only moves and conversions
        // transport the input payload. The sum stores its evolving state.
        let mut cases = vec![
            ("mov.f32 %f6, %f4; mov.f32 %f7, %f5;", true),
            ("add.f32 %f6, %f6, %f4; add.f32 %f7, %f7, %f5;", false),
            ("mov.f32 %f6, %f4; ex2.approx.f32 %f7, %f5;", true),
        ];
        let pair = "ex2.approx.f32 %f7, %f5; cvt.rn.bf16x2.f32 %r12, %f7, %f4;";
        let raw = format!("{pair} shl.b32 %r6, %r12, 16; mov.b32 %f6, %r6; mov.f32 %f7, %f6;");
        let computed = format!("{pair} and.b32 %r6, %r12, 0xffff0000; mov.b32 %f6, %r6; mov.f32 %f7, %f6;");
        let low = format!("{pair} mov.b32 {{%h1,%h2}}, %r12; cvt.f32.bf16 %f6, %h1; mov.f32 %f7, %f6;");
        let high = format!("{pair} mov.b32 {{%h1,%h2}}, %r12; cvt.f32.bf16 %f6, %h2; mov.f32 %f7, %f6;");
        cases.extend([(&raw[..], true), (&computed[..], false), (&low[..], true), (&high[..], false)]);
        for (operation, copies) in cases {
            let mut tile = String::new();
            for offset in [0, 16, 32, 48] {
                for part in 0..4 {
                    tile += &format!("ld.global.v2.f32 {{%f4,%f5}}, [%rd1+{}];", 8 * part);
                    tile += operation;
                    tile += &format!("cvt.rn.bf16x2.f32 %r{}, %f7, %f6;", 8 + part);
                }
                tile += &format!("st.shared.v4.b32 [%r1+{offset}], {{%r8,%r9,%r10,%r11}};\n");
            }
            let code = wgmma_tiles(
                "mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;", &tile,
                "fence.proxy.async.shared::cta; bar.sync 0;", "mov.u64 %rd5, %rd2;", 2,
            );
            let result = audited(TargetSm::Sm90a, 1, code).unwrap();
            let serial = result.defects.iter().any(|d| d.rule == OverlapRule::LoadsInFlight);
            assert_eq!(serial, copies, "{operation}");
        }

        let mut wide = String::new();
        for offset in (0..64).step_by(8) {
            wide += &format!(
                "ld.global.u64 %rd6, [%rd1]; mov.u64 %rd7, %rd6;
                 shl.b64 %rd8, %rd7, 32; and.b64 %rd9, %rd8, 0xffffffff00000000;
                 shr.u64 %rd10, %rd9, 32; st.shared.u64 [%r1+{offset}], %rd10;"
            );
        }
        let code = wgmma_tiles("", &wide, "fence.proxy.async.shared::cta; bar.sync 0;", "mov.u64 %rd5, %rd2;", 2);
        let result = audited(TargetSm::Sm90a, 1, code).unwrap();
        assert!(result.defects.iter().any(|d| d.rule == OverlapRule::LoadsInFlight));
    }

    #[test]
    fn a_product_may_not_wait_for_products_it_does_not_need() {
        let broken = newly_broken(&split_ring_gemm(TargetSm::Sm100a), TargetSm::Sm100a, |stmts, _| {
            // Wait for each product right after issuing it.
            let commit = all(stmts, |i| matches!(i, PtxInst::Tcgen05Commit { .. }))[0];
            insert(
                stmts,
                commit + 1,
                "@%p_ring_last bra L_MUTANT_NEXT;
                 L_MUTANT_WAIT:
                 mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_mma_bar], %r_par;
                 @!%p_wait bra L_MUTANT_WAIT;
                 L_MUTANT_NEXT:",
            );
        });
        assert_eq!(broken, [OverlapRule::NeededWaits]);
    }

    /// Copies, scores and values of key tiles in flight together (`emit_attention_ptx`).
    fn prefill_attention(target_sm: TargetSm) -> GeneratedKernel {
        let is_blackwell = target_sm == TargetSm::Sm100a;
        let spec = AttentionCodegenSpec {
            symbol: format!("rime_protocol_attn_{target_sm:?}").to_lowercase(),
            target_sm,
            direction: AttentionDirection::Forward,
            dtype: MmaDType::Bf16,
            block_q: if is_blackwell { 128 } else { 64 },
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: if is_blackwell { 3 } else { 2 },
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: if is_blackwell { SwizzleMode::B128 } else { SwizzleMode::None },
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        };
        emit_attention_ptx(&spec).expect("a legal attention kernel")
    }

    #[test]
    fn dependent_products_of_different_tiles_overlap() {
        let ampere = prefill_attention(TargetSm::Sm80);
        assert!(ampere.known_defects.is_empty());
        let broken = newly_broken(&ampere, TargetSm::Sm80, |stmts, _| {
            for stmt in stmts.iter_mut() {
                if let Some(PtxInst::CpAsyncWait { pending }) = inst_mut(stmt) {
                    *pending = 0;
                }
            }
        });
        assert!(broken.contains(&OverlapRule::LoadsInFlight), "{broken:?}");

        let target = TargetSm::Sm100a;
        let clean = prefill_attention(target);
        assert!(clean.known_defects.is_empty());
        let broken = newly_broken(&clean, target, |stmts, _| {
            // Wait for the values of a tile (`o_full`) before the scores of the next are multiplied.
            let mma_loop = label(stmts, "L_MMA_LOOP");
            let values = (mma_loop..stmts.len())
                .find(|&i| matches!(inst(&stmts[i]), Some(PtxInst::Tcgen05Commit { .. })))
                .expect("PV commit in MMA loop");
            insert(
                stmts,
                values + 1,
                "L_MUTANT_WAIT:
                 mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_b;
                 @!%p_wait bra L_MUTANT_WAIT;",
            );
        });
        assert_eq!(broken, [OverlapRule::NeededWaits]);
    }

    #[test]
    fn buffers_nothing_uses_are_reported() {
        let hopper = gemm(TargetSm::Sm90a, 1);
        let stage = 128 * 64 * 2 + 64 * 64 * 2;
        let broken = newly_broken(&hopper, TargetSm::Sm90a, |_, abi| abi.smem_bytes += stage);
        assert_eq!(broken, [OverlapRule::LiveBuffers]);
        let broken = newly_broken(&gemm(TargetSm::Sm100a, 1), TargetSm::Sm100a, |stmts, _| {
            for stmt in stmts.iter_mut() {
                if let Some(
                    PtxInst::Tcgen05Alloc { columns, .. } | PtxInst::Tcgen05Dealloc { columns, .. },
                ) = inst_mut(stmt)
                {
                    *columns *= 2;
                }
            }
        });
        assert_eq!(broken, [OverlapRule::LiveBuffers]);
    }

    #[test]
    fn stores_that_hold_tensor_memory_are_reported() {
        let broken = newly_broken(&split_ring_gemm(TargetSm::Sm100a), TargetSm::Sm100a, |stmts, _| {
            // Free tensor memory at the very end instead of after the last load from it.
            let freed = label(stmts, "L_TMEM_FREED");
            let fence = |i: &usize| {
                matches!(inst(&stmts[*i]), Some(PtxInst::Tcgen05Fence { after_sync: false }))
            };
            let start = (0..freed).rev().find(fence).expect("the fence before the release");
            let free: Vec<PtxStmt> = stmts.drain(start..=freed).collect();
            let end = stmts.len() - 1;
            stmts.splice(end..end, free);
        });
        assert_eq!(broken, [OverlapRule::ReleaseBeforeStore]);
    }

    #[test]
    fn unknown_statements_never_reach_a_kernel() {
        for stmt in [
            "membar.cta;",
            "mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 %p0, [%r0], 0;",
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r0], [%rd0, {0, 0}], [%r1];",
            "add.u32 %r0, %r1;",
            "ld.shared.v4.f32 {%f0, %f1}, [%r0];",
            "bar.sync 0",
        ] {
            assert!(parse_ptx_body(&[stmt]).is_err(), "{stmt}");
        }
    }

    #[test]
    fn tma_store_rejects_readonly_input_map_and_rank_mismatch() {
        let facts = facts(TargetSm::Sm90a);
        let spec = crate::codegen::gemm::Stage4GemmSpec {
            target_sm: TargetSm::Sm90a,
            req: crate::codegen::gemm::GemmPlanRequest {
                kind: crate::codegen::gemm::GemmKernelKind::Dense,
                dtype: MmaDType::Bf16,
                output_dtype: crate::codegen::gemm::GemmOutputDType::Bf16,
                epilogue: crate::codegen::gemm::GemmEpilogue::Plain,
                scale_mode: crate::codegen::gemm::GemmScaleMode::None,
                gather_mode: crate::codegen::gemm::GemmGatherMode::None,
                m: 128,
                n: 128,
                k: 64,
                groups: 1,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 64,
                requested_stages: 0,
                requested_splits: 0,
            },
            b_kn: false,
            b_parts: 1,
            epilogue_scales: crate::codegen::gemm::GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let kernel = crate::codegen::gemm::emit_stage4_gemm_ptx_with_facts(spec, facts).unwrap();

        // 1. Retargeting a TMA store to read-only input `tmap_a` MUST fail audit.
        let base_stmts = kernel.module.kernels[0].body.stmts().expect("typed body");
        let input_map = base_stmts
            .iter()
            .find_map(|stmt| match inst(stmt) {
                Some(PtxInst::TmaLoad { map, .. }) => Some(map.clone()),
                _ => None,
            })
            .expect("expected TmaLoad in Hopper dense kernel");
        let mut stmts_in = base_stmts.to_vec();
        let mut patched = false;
        for stmt in &mut stmts_in {
            if let Some(PtxInst::TmaStore { map, .. }) = inst_mut(stmt) {
                *map = input_map.clone();
                patched = true;
            }
        }
        assert!(patched, "expected TmaStore in Hopper dense TMA-epilogue kernel");
        let mut k_in = kernel.module.kernels[0].clone();
        k_in.body = stmts_in.into();
        let err_in = audit_protocol(&k_in, &kernel.formal_abi, facts, kernel.turns)
            .expect_err("TMA store targeting ReadOnlyInput tmap_a must be rejected");
        assert!(err_in.contains("read-only input"), "unexpected error: {err_in}");

        // 2. Mismatched coordinate rank (3 coords on 2D TmaOutput) MUST fail audit.
        let mut stmts_rank = base_stmts.to_vec();
        for stmt in &mut stmts_rank {
            if let Some(PtxInst::TmaStore { coords, .. }) = inst_mut(stmt) {
                let extra = coords[0].clone();
                coords.push(extra);
            }
        }
        let mut k_rank = kernel.module.kernels[0].clone();
        k_rank.body = stmts_rank.into();
        let err_rank = audit_protocol(&k_rank, &kernel.formal_abi, facts, kernel.turns)
            .expect_err("TMA store with mismatched coordinate rank must be rejected");
        assert!(err_rank.contains("coordinate rank"), "unexpected error: {err_rank}");
    }

    #[test]
    fn tma_reduce_requires_writable_initialized_f32_output_map() {
        use crate::codegen::attention::{
            AttentionCodegenSpec, AttentionDirection, AttentionMask, AttentionSurface, emit_attention_ptx,
        };
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let kernel = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "tma_reduce_check".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Causal,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface::default(),
            kv_splits: 1,
            packed_heads: 1,
        })
        .expect("Hopper attention backward emits");
        let ptx_kernel = &kernel.module.kernels[0];
        let dq_idx = kernel
            .formal_abi
            .param_roles
            .iter()
            .position(|role| matches!(role, FormalParamRole::TmaOutput(0)))
            .expect("tmap_dq output binding");
        // 1. Swapping tmap_dq to a read-only TmaInput (arg 7 = donated F32 dQ) must fail audit_protocol.
        let mut wrong_dir = kernel.formal_abi.clone();
        let donated_arg = wrong_dir.allowed_aliases.iter().find(|a| a.ret_index == 0).unwrap().arg_index;
        wrong_dir.param_roles[dq_idx] = FormalParamRole::TmaInput(donated_arg);
        assert!(
            audit_protocol(ptx_kernel, &wrong_dir, facts, kernel.turns).is_err(),
            "read-only TmaInput must be refused for TMA reduce"
        );
        // 2. Dropping the alias / zeroing so output 0 is uninitialized must fail audit_protocol.
        let mut uninit = kernel.formal_abi.clone();
        uninit.allowed_aliases.clear();
        uninit.zeroed_ret_indices.clear();
        assert!(
            audit_protocol(ptx_kernel, &uninit, facts, kernel.turns).is_err(),
            "uninitialized TmaOutput must be refused for TMA reduce"
        );
        // 3. Changing tmap_dq's expected TMA data_type from Float32 to Uint32 must fail audit_protocol.
        let mut wrong_dtype = kernel.formal_abi.clone();
        let dq_exp = wrong_dtype
            .tma_expectations
            .iter_mut()
            .find(|exp| usize::from(exp.param_index) == dq_idx)
            .expect("tmap_dq expectation");
        dq_exp.data_type = crate::codegen::tma::TmaDataType::Uint32;
        assert!(
            audit_protocol(ptx_kernel, &wrong_dtype, facts, kernel.turns).is_err(),
            "non-Float32 TmaOutput must be refused for FP32 TMA reduce"
        );
    }

    #[test]
    fn gathered_band_scratch_rejects_wrong_width_and_divisor() {
        use crate::codegen::abi::dtype_bit;
        use crate::codegen::attention::{
            AttentionCodegenSpec, AttentionDirection, AttentionLayout, AttentionMask, AttentionSurface, Bias,
            emit_attention_ptx,
        };
        use crate::codegen::tma::BufferDType;

        let kernel = emit_attention_ptx(&AttentionCodegenSpec {
            symbol: "band_scratch_guard".into(),
            target_sm: TargetSm::Sm90a,
            direction: AttentionDirection::BackwardDkvDq,
            dtype: MmaDType::Bf16,
            block_q: 64,
            block_kv: 64,
            head_dim: 64,
            value_dim: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            mask: AttentionMask::Full,
            softcap: false,
            gqa_ratio: 1,
            swizzle: SwizzleMode::B128,
            surface: AttentionSurface {
                layout: AttentionLayout::Bshd,
                heads: 4,
                bias: Some(Bias::Band { width: 48, rows: false, heads: true, queries: false, origin_rows: false, bf16: false }),
                bias_grads: true,
                deterministic: true,
                ..AttentionSurface::default()
            },
            kv_splits: 1,
            packed_heads: 1,
        })
        .expect("deterministic query-shared band backward emits");
        let abi = &kernel.formal_abi;
        let scratch = &abi.scratch_specs[0];
        assert!(grows_with_operands(scratch, abi), "valid gathered band scratch must qualify");

        // 1. Wrong Fixed width matching an unrelated non-F32 dim (head_dim = 64 -> 256 B) must be rejected.
        let mut bad_width = *scratch;
        bad_width.size_factors[0] = ScratchFactor::Fixed(4 * 64);
        assert!(!grows_with_operands(&bad_width, abi), "unrelated Fixed(4 * head_dim) must not qualify");

        // 2. Wrong CeilDivArgDim divisor mismatching grid_rules[0] (div = 32 vs block_kv = 64) must be rejected.
        let mut bad_div = *scratch;
        bad_div.size_factors[3] = ScratchFactor::CeilDivArgDim { arg: 1, dim: 1, div: 32 };
        assert!(!grows_with_operands(&bad_div, abi), "mismatched CeilDivArgDim divisor must not qualify");

        // 3. Non-F32 band operand or non-query-shared (dims[2] != Fixed(1)) must be rejected.
        let band_arg = abi
            .arg_specs
            .iter()
            .position(|a| {
                a.dtype_mask == dtype_bit(BufferDType::F32)
                    && a.rank == Some(4)
                    && a.dims[2] == DimConstraint::Fixed(1)
                    && a.dims[3] == DimConstraint::Fixed(48)
            })
            .expect("band operand");
        let mut non_f32 = abi.clone();
        non_f32.arg_specs[band_arg].dtype_mask = dtype_bit(BufferDType::Bf16);
        assert!(!grows_with_operands(scratch, &non_f32), "non-F32 band operand must not qualify");

        let mut per_query = abi.clone();
        per_query.arg_specs[band_arg].dims[2] = DimConstraint::AnyPos;
        assert!(!grows_with_operands(scratch, &per_query), "per-query band operand must not qualify");

        // 4. Dropping Hq (`size_factors[2] = One`) on rank-4 BSHD or replacing Q's batch with the band's singleton axis must be rejected.
        let mut dropped_hq = *scratch;
        dropped_hq.size_factors[2] = ScratchFactor::One;
        assert!(!grows_with_operands(&dropped_hq, abi), "dropping Hq on rank-4 BSHD must not qualify");

        let mut singleton_batch = *scratch;
        singleton_batch.size_factors[1] = ScratchFactor::ArgDim { arg: band_arg as u8, dim: 0 };
        assert!(!grows_with_operands(&singleton_batch, abi), "band singleton batch axis must not replace Q[0]");
    }

    #[test]
    fn predicated_tma_copy_is_refused() {
        let broken = handwritten(
            1,
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.u32 %r1, 0;
             mov.f32 %f0, 0f00000000;
             setp.eq.u32 %p0, %r0, 0;
             @%p0 cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd0, {0, 0}], [%r1];
             mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.f32 [%rd1], %f0;
             ret;"
                .into(),
        )
        .expect_err("per-instruction predicated TMA copy must be refused");
        assert!(broken.contains("per-instruction predicate"), "{broken}");
    }

    #[test]
    fn elect_sync_requires_converged_warp() {
        let ok = handwritten(
            1,
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.u32 %r1, 0;
             mov.f32 %f0, 0f00000000;
             setp.lt.u32 %p0, %r0, 32;
             @!%p0 bra L_SKIP;
             elect.sync _|%p0, 0xffffffff;
             @!%p0 bra L_SKIP;
             st.shared.u32 [%r1], %r0;
             L_SKIP: bar.sync 0;
             mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.f32 [%rd1], %f0;
             ret;"
                .into(),
        );
        assert_eq!(ok, Ok(()));
        let diverged = handwritten(
            1,
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.f32 %f0, 0f00000000;
             setp.eq.u32 %p0, %r0, 0;
             @!%p0 bra L_SKIP;
             elect.sync _|%p0, 0xffffffff;
             L_SKIP: mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.f32 [%rd1], %f0;
             ret;"
                .into(),
        );
        assert!(diverged.is_err(), "diverged warp reaching elect.sync must fail");
        let varying_mask = handwritten(
            1,
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.f32 %f0, 0f00000000;
             setp.eq.u32 %p0, %r0, 0;
             selp.u32 %r1, 0xffffffff, 0, %p0;
             elect.sync _|%p0, %r1;
             mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.f32 [%rd1], %f0;
             ret;"
                .into(),
        );
        assert!(
            varying_mask.is_err(),
            "elect.sync with lane-varying member mask must fail"
        );
        // PTX ISA §9.7.15.15: `elect.sync` itself waits until all threads in `membermask` execute
        // it, so a half-warp branch rejoining at an unpredicated full-mask `elect.sync` is legal.
        let half_warp_rejoin = handwritten(
            1,
            "ld.param.u64 %rd0, [out];
             mov.u32 %r0, %tid.x;
             mov.u32 %r1, 0;
             mov.f32 %f0, 0f00000000;
             setp.lt.u32 %p0, %r0, 16;
             @!%p0 bra L_JOIN;
             shl.b32 %r2, %r0, 2;
             st.shared.u32 [%r2], %r0;
             L_JOIN: setp.lt.u32 %p0, %r0, 32;
             @!%p0 bra L_SKIP;
             elect.sync _|%p0, 0xffffffff;
             @!%p0 bra L_SKIP;
             st.shared.u32 [%r1 + 256], %r0;
             L_SKIP: bar.sync 0;
             mul.wide.u32 %rd1, %r0, 4;
             add.u64 %rd1, %rd0, %rd1;
             st.global.f32 [%rd1], %f0;
             ret;"
                .into(),
        );
        assert_eq!(half_warp_rejoin, Ok(()));
        // Control: Hopper backward (`backward_of(Sm90a)`) passes `audit_protocol` cleanly with unpredicated
        // `TmaReduceAdd`, `BulkCommit`, and `BulkWait` inside the elected `%p_done` block.
        // Adding the already-true elected predicate `@%p_done` to any of those three instructions alone leaves
        // runtime semantics unchanged, so rejection isolates `Program::lower`'s predicate ban.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();
        let (_, bwd) = backward_of(TargetSm::Sm90a);
        let control = &bwd.module.kernels[0];
        assert!(
            audit_protocol(control, &bwd.formal_abi, facts, bwd.turns).is_ok(),
            "Hopper backward control must pass audit_protocol"
        );
        let base_stmts = control.body.stmts().unwrap();
        for (label, matches_op) in [
            ("TmaReduceAdd", (|i: &PtxInst| matches!(i, PtxInst::TmaReduceAdd { .. })) as fn(&PtxInst) -> bool),
            ("BulkCommit", |i| matches!(i, PtxInst::BulkCommit)),
            ("BulkWait", |i| matches!(i, PtxInst::BulkWait { .. })),
        ] {
            let mut stmts = base_stmts.to_vec();
            let pos = stmts
                .iter()
                .position(|s| matches!(s, PtxStmt::Op { guard: None, inst } if matches_op(inst)))
                .unwrap_or_else(|| panic!("expected unpredicated {label} in Hopper backward"));
            if let PtxStmt::Op { guard, .. } = &mut stmts[pos] {
                *guard = Some(crate::codegen::inst::Guard {
                    pred: crate::codegen::inst::Reg::from("%p_done"),
                    negated: false,
                });
            }
            let mut mutated = control.clone();
            mutated.body = crate::codegen::inst::PtxBody::from(stmts);
            let err = audit_protocol(&mutated, &bwd.formal_abi, facts, bwd.turns)
                .unwrap_err();
            assert!(
                err.contains("per-instruction predicate"),
                "per-instruction predicated {label} must be refused by Program::lower: {err}"
            );
        }
    }

    #[test]
    fn cluster_mbarrier_wait_scope_is_tracked_per_phase_and_tma_peers_splits_followers() {
        let cluster_abi = FormalKernelAbi { required_cluster: [2, 1, 1], ..row_of_floats(2) };
        let run_cluster = |body: String| {
            audit_of(
                TargetSm::Sm90a,
                &[("in", PtxType::U64), ("out", PtxType::U64)],
                &cluster_abi,
                format!(
                    "ld.param.u64 %rd0, [out];
                     mov.u32 %r0, %tid.x;
                     mov.u32 %r_cta, %ctaid.x;
                     mov.u32 %r_bar, 0;
                     cvt.u64.u32 %rd_bar, %r_bar;
                     xor.b32 %r_peer, %r_cta, 1;
                     mov.f32 %f0, 0f00000000;
                     setp.eq.u32 %p0, %r0, 0;
                     {body}
                     barrier.cluster.arrive.release.aligned;
                     barrier.cluster.wait.acquire.aligned;
                     mad.lo.u32 %r_idx, %r_cta, 128, %r0;
                     mul.wide.u32 %rd1, %r_idx, 4;
                     add.u64 %rd1, %rd0, %rd1;
                     st.global.f32 [%rd1], %f0;
                     ret;"
                ),
            )
            .map(|_| ())
        };
        let two_phase = |p0_arr: &str, p0_scope: &str, p1_arr: &str, p1_scope: &str| {
            run_cluster(format!(
                "@!%p0 bra L_INIT;
                 mbarrier.init.shared::cta.b64 [%r_bar], 1;
                 fence.mbarrier_init.release.cluster;
                 L_INIT: barrier.cluster.arrive.release.aligned;
                 barrier.cluster.wait.acquire.aligned;
                 @!%p0 bra L_W0;
                 {p0_arr}
                 L_W0: mbarrier.try_wait.parity.acquire.{p0_scope}.shared::cta.b64 %p1, [%r_bar], 0;
                 @!%p1 bra L_W0;
                 barrier.cluster.arrive.release.aligned;
                 barrier.cluster.wait.acquire.aligned;
                 @!%p0 bra L_W1;
                 {p1_arr}
                 L_W1: mbarrier.try_wait.parity.acquire.{p1_scope}.shared::cta.b64 %p1, [%r_bar], 1;
                 @!%p1 bra L_W1;"
            ))
        };
        let local_cta = "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];";
        let local_cluster = "mapa.shared::cluster.u64 %rd_pbar, %rd_bar, %r_cta;\n\
                             mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];";
        let remote_cluster = "mapa.shared::cluster.u64 %rd_pbar, %rd_bar, %r_peer;\n\
                              mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];";

        // 1. Phase 0 local (.acquire.cta) -> Phase 1 remote (.acquire.cluster OK, .acquire.cta ERR).
        assert_eq!(two_phase(local_cta, "cta", remote_cluster, "cluster"), Ok(()));
        let bad_p1 = two_phase(local_cta, "cta", remote_cluster, "cta").unwrap_err();
        assert!(bad_p1.contains(".acquire.cluster"), "remote phase 1 waited .cta must fail: {bad_p1}");

        // 2. Phase 0 remote (.acquire.cluster) -> Phase 1 local arrival with stronger .release.cluster
        //    onto own CTA (`cta == c`) waited .acquire.cta must pass (no cross-phase or local-release leak).
        assert_eq!(two_phase(remote_cluster, "cluster", local_cluster, "cta"), Ok(()));

        // 3. Late Phase-0 .acquire.cta wait by warp 1 AFTER Phase 1 already received an incomplete
        //    remote arrival (`count = 2` on `bar2`), followed by Phase 1 completion & wait.
        let late_phase0 = |p1_scope: &str| {
            run_cluster(format!(
                "mov.u32 %r_bar2, 8;
                 mov.u32 %r_bar3, 16;
                 cvt.u64.u32 %rd_bar2, %r_bar2;
                 cvt.u64.u32 %rd_bar3, %r_bar3;
                 @!%p0 bra L_INIT;
                 mbarrier.init.shared::cta.b64 [%r_bar], 1;
                 mbarrier.init.shared::cta.b64 [%r_bar2], 2;
                 mbarrier.init.shared::cta.b64 [%r_bar3], 1;
                 fence.mbarrier_init.release.cluster;
                 L_INIT: barrier.cluster.arrive.release.aligned;
                 barrier.cluster.wait.acquire.aligned;
                 setp.lt.u32 %p_a0, %r0, 2;
                 @!%p_a0 bra L_A0;
                 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar2];
                 L_A0: setp.lt.u32 %p_w0, %r0, 32;
                 @!%p_w0 bra L_W1_GATE;
                 L_W0_B2: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r_bar2], 0;
                 @!%p1 bra L_W0_B2;
                 @!%p0 bra L_JOIN;
                 mapa.shared::cluster.u64 %rd_pbar, %rd_bar, %r_peer;
                 mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];
                 L_B0: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p1, [%r_bar], 0;
                 @!%p1 bra L_B0;
                 mapa.shared::cluster.u64 %rd_pbar, %rd_bar2, %r_peer;
                 mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];
                 mapa.shared::cluster.u64 %rd_pbar, %rd_bar3, %r_peer;
                 mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];
                 bra L_JOIN;
                 L_W1_GATE: setp.lt.u32 %p_w1, %r0, 64;
                 @!%p_w1 bra L_JOIN;
                 L_B3: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p1, [%r_bar3], 0;
                 @!%p1 bra L_B3;
                 L_W1_B2: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r_bar2], 0;
                 @!%p1 bra L_W1_B2;
                 L_JOIN: bar.sync 0;
                 @!%p0 bra L_P1_W;
                 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar2];
                 L_P1_W: mbarrier.try_wait.parity.acquire.{p1_scope}.shared::cta.b64 %p1, [%r_bar2], 1;
                 @!%p1 bra L_P1_W;"
            ))
        };
        assert_eq!(late_phase0("cluster"), Ok(()));
        let late_bad = late_phase0("cta").unwrap_err();
        assert!(late_bad.contains(".acquire.cluster"), "completed remote phase 1 waited .cta must fail: {late_bad}");

        // 4. `deciding(TmaLoad)` must include `peers` so a `%ctaid`-derived multicast mask that is
        //    valid on cluster 0 (`0b11`) but drops a peer (`0b01`) or targets an invalid rank
        //    (`0b100`) on follower cluster 1 splits followers and fails audit_protocol.
        let tma_peers_case = |cluster1_mask: u32| {
            let mut abi = FormalKernelAbi {
                required_cluster: [2, 1, 1],
                param_roles: vec![FormalParamRole::TmaInput(0), FormalParamRole::DeviceRet(0)],
                tma_expectations: vec![
                    crate::codegen::abi::derive_expected_tma_spec(0, 2, 16, 16, MmaDType::Bf16, SwizzleMode::None)
                        .unwrap(),
                ],
                ..row_of_floats(4)
            };
            abi.arg_specs[0] = FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::Bf16),
                rank: Some(2),
                dims: [DimConstraint::Fixed(16), DimConstraint::Fixed(16), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
                same_dtype_as_arg: None,
            };
            let kernel = tma_test_kernel(
                "tma_peers_followers",
                format!(
                    "ld.param.u64 %rd0, [out];
                     mov.u64 %rd_map, tmap;
                     cvta.param.u64 %rd_map, %rd_map;
                     mov.u32 %r0, %tid.x;
                     mov.u32 %r_cta, %ctaid.x;
                     mov.u32 %r_bar, 0;
                     mov.u32 %r_dst, 128;
                     mov.f32 %f0, 0f00000000;
                     setp.eq.u32 %p0, %r0, 0;
                     @!%p0 bra L_INIT;
                     mbarrier.init.shared::cta.b64 [%r_bar], 1;
                     fence.proxy.async.shared::cta;
                     fence.mbarrier_init.release.cluster;
                     L_INIT: barrier.cluster.arrive.release.aligned;
                     barrier.cluster.wait.acquire.aligned;
                     @!%p0 bra L_WAIT;
                     mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], 512;
                     and.b32 %r_rank, %r_cta, 1;
                     setp.eq.u32 %p_ldr, %r_rank, 0;
                     @!%p_ldr bra L_WAIT;
                     setp.lt.u32 %p_c0, %r_cta, 2;
                     selp.u16 %rh_mask, 3, {cluster1_mask}, %p_c0;
                     cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%r_dst], [%rd_map, {{%r_bar, %r_bar}}], [%r_bar], %rh_mask;
                     L_WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p1, [%r_bar], 0;
                     @!%p1 bra L_WAIT;
                     barrier.cluster.arrive.release.aligned;
                     barrier.cluster.wait.acquire.aligned;
                     mad.lo.u32 %r_idx, %r_cta, 128, %r0;
                     mul.wide.u32 %rd1, %r_idx, 4;
                     add.u64 %rd1, %rd0, %rd1;
                     st.global.f32 [%rd1], %f0;
                     ret;"
                ),
            );
            audit_protocol(&kernel, &abi, facts(TargetSm::Sm90a), 0).map(|_| ())
        };
        assert_eq!(tma_peers_case(3), Ok(()));
        assert!(tma_peers_case(1).is_err(), "follower cluster omitting peer CTA in TmaLoad peers must fail");
        assert!(tma_peers_case(4).is_err(), "follower cluster targeting out-of-cluster CTA in TmaLoad peers must fail");
    }

    #[test]
    fn sm103a_chunk_tma_and_single_stage_protocol_audit_matrix() {
        use crate::codegen::ir::MmaDType;
        use crate::codegen::recurrence::chunk_fwd::{
            emit_recurrence_chunk_fwd_h_ptx, emit_recurrence_chunk_fwd_o_ptx,
            emit_recurrence_chunk_fwd_wu_ptx, emit_recurrence_chunk_wu_bwd_ptx,
        };
        use crate::codegen::recurrence::{
            ChunkRecurrenceBwdSpec, DecayKind, RecurrenceKernelKind, RecurrencePlanRequest,
            emit_recurrence_chunk_bwd_dq_dh_ptx,
        };
        use crate::codegen::reduction::ReductionIoDType;

        let mk = |kind, decay, delta_rule, (batch, seq_len, hv, hk), (dk, dv), uses_pdl| {
            let req = RecurrencePlanRequest {
                kind,
                dtype: MmaDType::Bf16,
                decay,
                delta_rule,
                batch,
                seq_len,
                num_heads: hv,
                key_dim: dk,
                value_dim: dv,
                conv_width: 0,
                has_skip: false,
                has_state_in: false,
                has_state_out: false,
                has_silu: false,
                has_bias: false,
                accurate: false,
                uses_pdl,
                requested_chunk_size: 0,
                requested_value_block: 0,
            };
            ChunkRecurrenceBwdSpec {
                requested_key_heads: hk,
                ..ChunkRecurrenceBwdSpec::plain(TargetSm::Sm103a, ReductionIoDType::Bf16, req)
            }
        };

        // 1–2. Dense `lm-hybrid 4x1024` GDN (`PerHead`, `delta=true`, `uses_pdl={false,true}`),
        //      both cumulative and `step_exponents=true`, including `ChunkBwdDqDh` single-stage
        //      `score_tape=true` promotion + 4D TMA across all 5 TMA chunked kernels.
        for (pdl, step_exponents) in [(false, false), (true, false), (true, true)] {
            let mut wu = mk(RecurrenceKernelKind::ChunkIntra, DecayKind::PerHead, true, (4, 1024, 16, 8), (128, 128), pdl);
            wu.step_exponents = step_exponents;
            assert!(!emit_recurrence_chunk_fwd_wu_ptx(wu).unwrap().formal_abi.tma_expectations.is_empty());
            let mut wub = wu;
            wub.step_decay = step_exponents;
            assert!(!emit_recurrence_chunk_wu_bwd_ptx(wub).unwrap().formal_abi.tma_expectations.is_empty());
            let mut h = mk(RecurrenceKernelKind::ChunkState, DecayKind::PerHead, true, (4, 1024, 16, 8), (128, 128), pdl);
            h.req.has_state_in = true;
            h.req.has_state_out = true;
            h.step_exponents = step_exponents;
            assert!(!emit_recurrence_chunk_fwd_h_ptx(h).unwrap().formal_abi.tma_expectations.is_empty());
            for score_tape in [false, true] {
                let mut o = mk(RecurrenceKernelKind::ChunkOutput, DecayKind::PerHead, true, (4, 1024, 16, 8), (128, 128), pdl);
                o.score_tape = score_tape;
                o.step_exponents = step_exponents;
                assert!(!emit_recurrence_chunk_fwd_o_ptx(o).unwrap().formal_abi.tma_expectations.is_empty());
                let mut dq = mk(RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerHead, true, (4, 1024, 16, 8), (128, 128), pdl);
                dq.req.has_state_out = true;
                dq.score_tape = score_tape;
                dq.step_exponents = step_exponents;
                assert!(!emit_recurrence_chunk_bwd_dq_dh_ptx(dq).unwrap().formal_abi.tma_expectations.is_empty());
            }
        }

        // 3. Dense `Sm103a` `PerKeyDim` `terminal_g=true` at `Dk=64` (half-warp `dk/4=16` load before `elect.sync`) & `Dk=128`.
        for dk in [64u32, 128] {
            let mut h_tg = mk(RecurrenceKernelKind::ChunkState, DecayKind::PerKeyDim, true, (2, 256, 8, 8), (dk, 128), true);
            h_tg.key_tape = true;
            h_tg.req.has_state_in = true;
            h_tg.req.has_state_out = true;
            assert!(!emit_recurrence_chunk_fwd_h_ptx(h_tg).unwrap().formal_abi.tma_expectations.is_empty());
            let mut dq_tg = mk(RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerKeyDim, true, (2, 256, 8, 8), (dk, 128), true);
            dq_tg.score_tape = true;
            dq_tg.key_tape = true;
            dq_tg.query_tape = true;
            dq_tg.req.has_state_out = true;
            assert!(!emit_recurrence_chunk_bwd_dq_dh_ptx(dq_tg).unwrap().formal_abi.tma_expectations.is_empty());
        }

        // 4. Dense `Sm103a` single-stage `Copies::Sync` (`mixed_whole`, `Bf16` IO + `Tf32` MMA).
        let mut h_sync = mk(RecurrenceKernelKind::ChunkState, DecayKind::PerHead, false, (2, 256, 8, 8), (128, 128), false);
        h_sync.req.dtype = MmaDType::Tf32;
        h_sync.gated = true;
        h_sync.req.has_state_in = true;
        h_sync.req.has_state_out = true;
        assert!(emit_recurrence_chunk_fwd_h_ptx(h_sync).unwrap().formal_abi.tma_expectations.is_empty());
        let mut dq_sync = mk(RecurrenceKernelKind::ChunkBwdDqDh, DecayKind::PerHead, false, (2, 256, 8, 8), (128, 128), false);
        dq_sync.req.dtype = MmaDType::Tf32;
        dq_sync.score_tape = true;
        dq_sync.req.has_state_out = true;
        assert!(emit_recurrence_chunk_bwd_dq_dh_ptx(dq_sync).unwrap().formal_abi.tma_expectations.is_empty());
    }
}
