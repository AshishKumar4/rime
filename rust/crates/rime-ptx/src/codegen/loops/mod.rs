//! Kernels that compute tensors one element at a time, however many operations each element takes.
//!
//! Elementwise operations, broadcasts, transposes, reshapes, slices, concatenations, updates of a part and reductions
//! all fit one form. A [`Loops`] has [`Part`]s, each a loop over an index space whose steps can be taken in any order.
//! A step works out some numbers ([`Node`]s) from elements it loads at [`Index`]es, and stores them. A part may also
//! fold numbers along dimensions of its own ([`Fold`]). Where an element goes may be what data says, so that several
//! steps' go to one place: then they are combined there, by the target's atomic instructions ([`Store::by`]).
//!
//! # How they run
//!
//! Every thread takes steps of its own and none waits for another, so there is nothing to synchronize. Where the
//! elements along the innermost dimension lie side by side, one thread takes as many steps as fill vectors of 16
//! bytes, and loads and stores them whole. What is left over at the end, and all of it where a buffer is not aligned
//! to 16 bytes, is done an element at a time.
//!
//! A fold runs in one thread from start to end, or, where it says how two of what it comes to are one
//! ([`Fold::joined`]), in the 32 threads of a warp, each folding every 32nd turn along one of its dimensions; they
//! then join what they came to through each other's registers, and the first stores it. Whoever makes a [`Loops`] of
//! a fold longer than that splits it: into one that folds pieces, and one that folds what those come to.
//!
//! To put elements in order is no such loop, but what says which of two comes first is a step of one ([`Sort`]).

mod histogram;
mod order;
pub use order::{OrderPass, StableOrder};
mod index;
mod math;
mod param;
mod sort;
mod tiled;
mod transpose;
mod write;

use rime_facts::TargetSm;
use rime_schedule::dynamic_work::{DYNAMIC_WORK_HEADER_BYTES, DynamicWorkBinding};

pub use index::Index;
pub use param::{parameterize_loops, parameterize_loops_with_extra_inputs, parameterize_phases};
pub use sort::{Pass, Sort, passes, passes_for};
pub use tiled::{LoopsTiledLowerer, loops_to_tiled_program, tiled_program_to_loops};

/// Dynamic-work CTA gating for a [`Loops`] kernel (`ctaid.x >= limit => ret;` at entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DynamicWorkGate {
    /// Gate `ctaid.x` against a 4-byte-aligned word inside the 4 KiB [`DynamicWorkHeader`]
    /// (`p_dyn_hdr`, `U8[4096]`) shared with the runtime and tiled kernels.
    ///
    /// [`DynamicWorkHeader`]: rime_schedule::dynamic_work::DynamicWorkHeader
    Header(DynamicWorkBinding),
    /// Gate `ctaid.x` against a trailing `U32[1]` word (`p_dyn_limit`), such as a runtime view
    /// into `DynamicWorkHeader::stage_tiles_table[slot]` for derived per-stage tile counts.
    Word,
    /// Gate `ctaid.x` against a trailing `U32[1]` active logical extent (`p_dyn_extent`), deriving
    /// the stage's exact active CTA count on device via [`LinearDim0Gate`] (`O(1)` host work
    /// independent of stage count).
    Linear(LinearDim0Gate),
}

/// Optional dynamic-work CTA gating and Programmatic Dependent Launch (`PDL`) roles for
/// [`emit_planned_with_launch`] and [`LoopsTiledLowerer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoopsLaunch {
    pub dynamic_work: Option<DynamicWorkGate>,
    /// Every output has a bounded logical prefix. Consumers mask or
    /// exclude all inactive elements before observing a result.
    pub logical_prefix: bool,
    pub uses_pdl: bool,
}

/// Exact runtime active-CTA layout for a single-part non-folding row-major [`Loops`] kernel whose
/// outermost dimension (`part.dims[0]`) is bounded-dynamic (`0 <= actual_0 <= bound_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LinearDim0Gate {
    pub bound_0: u64,
    pub units_per_row: u64,
    pub dim0_lanes: u64,
    pub threads_per_group: u64,
    pub block_threads: u64,
    pub max_grid: u32,
}

impl LinearDim0Gate {
    /// Active CTAs required to cover all elements in rows `0..actual_0.min(bound_0)`.
    pub const fn active_ctas(&self, actual_0: u64) -> u32 {
        let rows = if actual_0 > self.bound_0 { self.bound_0 } else { actual_0 };
        if rows == 0 {
            return 0;
        }
        let active_units = rows.saturating_mul(self.units_per_row);
        let active_groups = active_units.div_ceil(self.dim0_lanes);
        let active_threads = active_groups.saturating_mul(self.threads_per_group);
        let ctas = active_threads.div_ceil(self.block_threads);
        if ctas > self.max_grid as u64 { self.max_grid } else { ctas as u32 }
    }
}

/// Computes the exact [`LinearDim0Gate`] when `loops` is a single non-folding row-major part
/// eligible for `DynamicWorkGate::Word` CTA gating along an outermost logical dimension of bound
/// `bound_0` (`total % bound_0 == 0`).
pub fn linear_dim0_gate_layout(loops: &Loops, parallel: Parallelism, bound_0: u64) -> Option<LinearDim0Gate> {
    if bound_0 == 0
        || loops.parts.len() != 1
        || loops.outputs.is_empty()
        || !loops.in_place.is_empty()
        || !fits_buffer_abi(loops.inputs.len() + 1, loops.outputs.len(), loops.scalars.len())
    {
        return None;
    }
    let part = &loops.parts[0];
    if part.fold.is_some() || part.dims.is_empty() || part.stores.is_empty() {
        return None;
    }
    let total = part.dims.iter().try_fold(1u64, |a, &b| a.checked_mul(b))?;
    if total == 0 || !total.is_multiple_of(bound_0) {
        return None;
    }
    let axes: Vec<Index> = (0..part.dims.len()).map(Index::dim).collect();
    let row_major = Index::ravel(&axes, &part.dims).over(&part.dims);
    let row_major_stores = part.stores.iter().all(|store| {
        store.when.is_none()
            && store.by.is_none()
            && loops.outputs.get(store.output).is_some_and(|out| out.count == total)
            && store.at.over(&part.dims) == row_major
    });
    if !row_major_stores {
        return None;
    }
    let mut sim = loops.clone();
    sim.parts.iter_mut().for_each(Part::simplify);
    let shares = write::distribution(&sim, parallel, true);
    let (_, steps) = write::laid_out(&shares).ok()?;
    let [sh] = shares.as_slice() else {
        return None;
    };
    if sh.group != 1 || sh.tiled.is_some() || sh.histogram.is_some() || sh.threads == 0 {
        return None;
    }
    let block_threads = threads(steps);
    let max_grid = u32::try_from(steps.div_ceil(block_threads)).ok().filter(|&g| g <= CUDA_MAX_GRID_X)?;
    (max_grid as u64).checked_mul(block_threads)?;
    if bound_0 == 1 {
        return Some(LinearDim0Gate {
            bound_0: 1,
            units_per_row: 1,
            dim0_lanes: 1,
            threads_per_group: steps,
            block_threads,
            max_grid,
        });
    }
    let sim_dim0 = *sim.parts[0].dims.first()?;
    if sim_dim0 == 0 || !sim_dim0.is_multiple_of(bound_0) {
        return None;
    }
    let units_per_row = sim_dim0 / bound_0;
    let dim0_lanes = if sh.axis == Some(0) { sh.lanes.max(1) } else { 1 };
    sim_dim0.checked_add(dim0_lanes - 1)?;
    let dim0_groups = sim_dim0.div_ceil(dim0_lanes);
    if dim0_groups == 0 || !sh.threads.is_multiple_of(dim0_groups) {
        return None;
    }
    let threads_per_group = sh.threads / dim0_groups;
    units_per_row.checked_mul(threads_per_group)?;
    Some(LinearDim0Gate {
        bound_0,
        units_per_row,
        dim0_lanes,
        threads_per_group,
        block_threads,
        max_grid,
    })
}

use crate::codegen::abi::{
    AliasRule, CUDA_MAX_GRID_X, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule,
    dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel_turning};
use crate::codegen::inst::{PtxBody, RedOp};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind, PtxType,
};
use crate::codegen::legalize::{IsaLegalityError, IsaRequest, NvidiaTargetFacts, legalize_nvidia_request_with_facts};
use crate::codegen::ratchet::Emitter;
use crate::codegen::tma::{BufferContract, BufferDType, target_reduces_vectors};

/// Threads of a block for a loop of `steps`: whole warps, and eight at most. What is past the last step does nothing.
const fn threads(steps: u64) -> u64 {
    if steps > BLOCK - 32 { BLOCK } else { steps.next_multiple_of(32) }
}

/// The most threads a block of a loops kernel has, and so a phase of [`Phases`].
pub const BLOCK: u64 = 256;

/// Maximum inputs or maximum outputs per kernel (`FormalParamRole::DeviceArg(u8)` / `DeviceRet(u8)`).
pub const MOST_BUFFERS: usize = u8::MAX as usize;

/// Maximum combined `.param` slots (inputs + outputs + scalars) per kernel (matches `MAX_KERNEL_PARAMS`
/// and CUDA's universal 4,096B parameter space: up to 255 inputs + 255 outputs = 510 buffers).
pub const MOST_PARAMS: usize = crate::codegen::abi::MAX_KERNEL_PARAMS;

/// Whether `(inputs, outputs, scalars)` fits within the kernel ABI (`<= 255` inputs, `<= 255`
/// outputs, and `<= MOST_PARAMS` total `.param` slots).
pub const fn fits_buffer_abi(inputs: usize, outputs: usize, scalars: usize) -> bool {
    inputs <= MOST_BUFFERS
        && outputs <= MOST_BUFFERS
        && inputs.saturating_add(outputs).saturating_add(scalars) <= MOST_PARAMS
}

/// The type of a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Pred,
    S8,
    S16,
    S32,
    S64,
    U8,
    U16,
    U32,
    U64,
    /// A finite E2M1 code in the low nibble of a PJRT byte. Packed pairs enter through bitcast_convert.
    E2m1,
    F16,
    Bf16,
    F32,
    F64,
}

impl Ty {
    /// Bytes an element of a tensor takes.
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Pred | Self::S8 | Self::U8 | Self::E2m1 => 1,
            Self::S16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::S32 | Self::U32 | Self::F32 => 4,
            Self::S64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::E2m1 | Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, Self::S8 | Self::S16 | Self::S32 | Self::S64)
    }

    /// What a buffer of it is declared as. The type says only how large elements are and how they are aligned: a
    /// loop's integers never decide which steps it takes, as those of other kernels do.
    const fn storage(self) -> BufferDType {
        match self.bytes() {
            1 => BufferDType::U8,
            2 => BufferDType::U16,
            4 => BufferDType::F32,
            _ => BufferDType::F64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Abs,
    Cbrt,
    Ceil,
    Cosine,
    Exp,
    /// `2^x`.
    Exp2,
    ExpMinusOne,
    Floor,
    IsFinite,
    LeadingZeros,
    Log,
    /// The logarithm to base 2.
    Log2,
    LogPlusOne,
    Logistic,
    Negate,
    Not,
    Popcnt,
    RoundAwayFromZero,
    RoundEven,
    Rsqrt,
    Sign,
    Sine,
    Sqrt,
    Tan,
    Tanh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    And,
    Atan2,
    Divide,
    Maximum,
    Minimum,
    Multiply,
    Or,
    Power,
    Remainder,
    ShiftLeft,
    ShiftRightArithmetic,
    ShiftRightLogical,
    Subtract,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compare {
    Eq,
    Ne,
    Ge,
    Gt,
    Le,
    Lt,
}

/// A number that a step works out, from those of nodes before it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    /// The number whose bits, as an element of this type, are these.
    Const(Ty, u64),
    /// Runtime scalar parameter `scalars[idx]`, uniform across all threads of the launch.
    Param(usize),
    /// Where the step is, as an `S64`.
    Count(Index),
    /// An integer, moved to between 0 and `most`, for [`Index::start`].
    Start { of: usize, most: u64 },
    Load { input: usize, at: Index },
    /// What a fold has come to: in [`Fold::next`] so far, and in a [`Store`] in the end.
    Held(usize),
    /// What another thread's share of a fold has come to, in [`Fold::joined`].
    Beside(usize),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
    Compare(Compare, usize, usize),
    /// The second where the first is true, else the third.
    Select(usize, usize, usize),
    /// The product of the first two and the third, rounded once.
    Fma(usize, usize, usize),
    Convert(Ty, usize),
    /// The same bits as another type of the same size.
    Bitcast(Ty, usize),
}

/// A loop over all of `dims`, whose counters are the first dimensions of its indices. Those of its fold follow.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Part {
    pub dims: Vec<u64>,
    pub nodes: Vec<Node>,
    pub fold: Option<Fold>,
    pub stores: Vec<Store>,
}

/// Numbers that each step of a part goes over `dims` to work out.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fold {
    pub dims: Vec<u64>,
    /// What it starts from. Any number of pieces of it may.
    pub inits: Vec<usize>,
    /// What each is after one more.
    pub next: Vec<usize>,
    /// What each is of what two threads have folded of it, of [`Node::Held`] and [`Node::Beside`], or nothing. Where
    /// there is this, the threads of a warp share each step's fold.
    pub joined: Vec<usize>,
    /// Dimensions each step goes over once its fold is over, whose counters follow the fold's: a store that names them
    /// stores at each of their steps, as the threads that share the fold share those. None of the fold's turns does.
    pub then: Vec<u64>,
    /// Cumulative accumulator end indices partitioning `0..inits.len()` into sequential reduction
    /// stages over `dims` (empty = single stage `0..inits.len()`, e.g. `[1, 2]` for 2-pass Softmax
    /// `max -> sum_exp` or LayerNorm `mean -> var`). Stage `s` updates accumulators `start..end`
    /// and may read completed `Node::Held(h)` from strictly earlier stages `h < start`.
    pub stages: Vec<usize>,
}

impl Fold {
    /// One that a thread folds all of by itself.
    pub const fn alone(dims: Vec<u64>, inits: Vec<usize>, next: Vec<usize>) -> Self {
        Self { dims, inits, next, joined: Vec::new(), then: Vec::new(), stages: Vec::new() }
    }

    pub(super) fn stage_count(&self) -> usize {
        if self.stages.is_empty() { 1 } else { self.stages.len() }
    }

    pub(super) fn stage_ranges(&self) -> Result<Vec<std::ops::Range<usize>>, LoopsError> {
        let total = self.inits.len();
        let ends = if self.stages.is_empty() { std::slice::from_ref(&total) } else { &self.stages };
        let mut ranges = Vec::with_capacity(ends.len());
        let mut start = 0usize;
        for &end in ends {
            if end <= start || end > total {
                return malformed("a fold has malformed stage boundaries");
            }
            ranges.push(start..end);
            start = end;
        }
        if start != total {
            return malformed("a fold's stages do not cover all of its accumulators");
        }
        Ok(ranges)
    }
}

/// An element that a step puts into an output.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Store {
    pub output: usize,
    pub at: Index,
    pub of: usize,
    /// It is only put there where this is true.
    pub when: Option<usize>,
    /// What it is combined with what is there by, whatever other steps put there at the same time. Where there is none
    /// it takes its place, and of several steps' that go to one place any may be there in the end.
    pub by: Option<Binary>,
    /// Distinct active updates are known to touch disjoint elements. The combiner can
    /// read the original element and store its result without an atomic operation.
    pub unique: bool,
}

impl Store {
    pub const fn can_combine(op: Binary, ty: Ty, unique: bool) -> bool {
        Self::can_combine_for(op, ty, unique, false)
    }

    pub const fn can_combine_for(op: Binary, ty: Ty, unique: bool, half_adds: bool) -> bool {
        if unique { has_binary(op, ty) } else { has_reduction_for(op, ty, half_adds) }
    }

    /// An element that always takes the place of what is there.
    pub const fn new(output: usize, at: Index, of: usize) -> Self {
        Self { output, at, of, when: None, by: None, unique: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub ty: Ty,
    /// Elements, one after the other.
    pub count: u64,
}

/// What a kernel computes. Together its parts store every element of each output once, but for one that is in place: of
/// that they may leave out some, and put several into one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Loops {
    pub inputs: Vec<Buffer>,
    pub outputs: Vec<Buffer>,
    pub parts: Vec<Part>,
    /// Each output that is an input's own memory, and that input. It keeps the elements that nothing stores, and
    /// only the step that stores one can load it.
    pub in_place: Vec<(usize, usize)>,
    /// Runtime scalar parameters passed after buffer pointers, indexed by [`Node::Param`].
    pub scalars: Vec<Ty>,
}

/// Why there is no kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopsError {
    Target(IsaLegalityError),
    /// More buffers, or more elements in one, than a kernel's ABI can count, or more steps than one launch.
    TooLarge,
    /// The loops themselves make no sense.
    Malformed(String),
}

fn malformed<T>(what: impl Into<String>) -> Result<T, LoopsError> {
    Err(LoopsError::Malformed(what.into()))
}

/// Whether `op` can be computed of numbers of type `ty`.
pub const fn has_unary(op: Unary, ty: Ty) -> bool {
    match op {
        Unary::Abs | Unary::Negate | Unary::Sign => !matches!(ty, Ty::Pred),
        Unary::Not => !ty.is_float(),
        Unary::LeadingZeros | Unary::Popcnt => !ty.is_float() && !matches!(ty, Ty::Pred),
        Unary::Ceil
        | Unary::Floor
        | Unary::IsFinite
        | Unary::RoundAwayFromZero
        | Unary::RoundEven
        | Unary::Rsqrt
        | Unary::Sqrt => ty.is_float(),
        _ => ty.is_float(),
    }
}

/// Whether `op` can be computed of numbers of type `ty`.
pub const fn has_binary(op: Binary, ty: Ty) -> bool {
    match op {
        Binary::Add | Binary::Multiply | Binary::Maximum | Binary::Minimum => true,
        Binary::Subtract | Binary::Divide | Binary::Remainder | Binary::Power => !matches!(ty, Ty::Pred),
        Binary::And | Binary::Or | Binary::Xor => !ty.is_float(),
        Binary::ShiftLeft | Binary::ShiftRightArithmetic | Binary::ShiftRightLogical => {
            !ty.is_float() && !matches!(ty, Ty::Pred)
        }
        Binary::Atan2 => ty.is_float(),
    }
}

/// The instruction that combines an element of type `ty` in memory with another by `op` while others do too.
#[cfg(test)]
const fn reduction(op: Binary, ty: Ty) -> Option<RedOp> {
    reduction_for(op, ty, false)
}

const fn reduction_for(op: Binary, ty: Ty, half_adds: bool) -> Option<RedOp> {
    Some(match (op, ty) {
        (Binary::Add, Ty::Bf16) if half_adds => RedOp::AddBf16,
        (Binary::Add, Ty::F16) if half_adds => RedOp::AddF16,
        (Binary::Add, Ty::F32) => RedOp::AddF32,
        (Binary::Add, Ty::F64) => RedOp::AddF64,
        (Binary::Add, Ty::S32 | Ty::U32) => RedOp::AddU32,
        (Binary::Add, Ty::S64 | Ty::U64) => RedOp::AddU64,
        (Binary::And, Ty::S32 | Ty::U32) => RedOp::AndB32,
        (Binary::And, Ty::S64 | Ty::U64) => RedOp::AndB64,
        (Binary::Maximum, Ty::S32) => RedOp::MaxS32,
        (Binary::Maximum, Ty::S64) => RedOp::MaxS64,
        (Binary::Maximum, Ty::U32) => RedOp::MaxU32,
        (Binary::Maximum, Ty::U64) => RedOp::MaxU64,
        (Binary::Minimum, Ty::S32) => RedOp::MinS32,
        (Binary::Minimum, Ty::S64) => RedOp::MinS64,
        (Binary::Minimum, Ty::U32) => RedOp::MinU32,
        (Binary::Minimum, Ty::U64) => RedOp::MinU64,
        (Binary::Or, Ty::S32 | Ty::U32) => RedOp::OrB32,
        (Binary::Or, Ty::S64 | Ty::U64) => RedOp::OrB64,
        (Binary::Xor, Ty::S32 | Ty::U32) => RedOp::XorB32,
        (Binary::Xor, Ty::S64 | Ty::U64) => RedOp::XorB64,
        _ => return None,
    })
}

/// Whether a [`Store`] can combine elements of type `ty` by `op`. A sum of floats takes those too small to be normal for
/// zero, as the target's instruction does.
pub const fn has_reduction(op: Binary, ty: Ty) -> bool {
    has_reduction_for(op, ty, false)
}

pub const fn has_reduction_for(op: Binary, ty: Ty, half_adds: bool) -> bool {
    // There is no instruction for a product, but one that says whether an element is still what it was made of.
    reduction_for(op, ty, half_adds).is_some() || matches!(op, Binary::Multiply) && ty.bytes() >= 4
}

/// What counts a counter of a part: see [`Part::zone`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Zone {
    Own,
    Fold,
    Then,
}

impl Part {
    /// Evaluate equal pointwise or fold reads once, before any store, when several results
    /// share a grid and fold contract (including multi-stage multi-accumulator reductions via
    /// stage-interleaved `Held`/`Beside` remapping). Node indices, including starts embedded in
    /// addresses, belong to the part that originally computed them.
    fn together(parts: &[&Self]) -> Self {
        let first_fold_warp = parts[0].fold.as_ref().map(|f| f.joined.is_empty());
        let mut held_maps: Vec<Vec<usize>> = parts
            .iter()
            .map(|p| vec![0; p.fold.as_ref().map_or(0, |f| f.inits.len())])
            .collect();
        let fold = parts[0].fold.as_ref().map(|first| {
            let num_stages = first.stage_count();
            let all_ranges: Vec<Vec<std::ops::Range<usize>>> = parts
                .iter()
                .map(|p| p.fold.as_ref().expect("matching fold").stage_ranges().expect("valid stages"))
                .collect();
            let mut merged_stages = Vec::with_capacity(num_stages);
            let mut total = 0usize;
            for s in 0..num_stages {
                for (p, ranges) in all_ranges.iter().enumerate() {
                    for h in ranges[s].clone() {
                        held_maps[p][h] = total;
                        total += 1;
                    }
                }
                merged_stages.push(total);
            }
            if num_stages <= 1 {
                merged_stages.clear();
            }
            Fold {
                dims: first.dims.clone(),
                inits: vec![0; total],
                next: vec![0; total],
                joined: if first.joined.is_empty() { Vec::new() } else { vec![0; total] },
                then: first.then.clone(),
                stages: merged_stages,
            }
        });
        let mut joined = Self { dims: parts[0].dims.clone(), fold, ..Self::default() };
        let mut known = std::collections::HashMap::new();
        for (p, part) in parts.iter().enumerate() {
            let held_map = &held_maps[p];
            let mut ids = Vec::with_capacity(part.nodes.len());
            for node in &part.nodes {
                let mut next = node.clone();
                let id = |i: usize| ids[i];
                match &mut next {
                    Node::Const(..) | Node::Param(_) => {}
                    Node::Held(h) | Node::Beside(h) => *h = held_map[*h],
                    Node::Count(at) | Node::Load { at, .. } => *at = at.with_starts(&id),
                    Node::Start { of: a, .. } | Node::Unary(_, a) | Node::Convert(_, a) | Node::Bitcast(_, a) => *a = id(*a),
                    Node::Binary(_, a, b) | Node::Compare(_, a, b) => (*a, *b) = (id(*a), id(*b)),
                    Node::Select(a, b, c) | Node::Fma(a, b, c) => (*a, *b, *c) = (id(*a), id(*b), id(*c)),
                }
                let nth = known.entry(next.clone()).or_insert_with(|| {
                    joined.nodes.push(next);
                    joined.nodes.len() - 1
                });
                ids.push(*nth);
            }
            let id = |i: usize| ids[i];
            if let (Some(dst_fold), Some(src_fold)) = (&mut joined.fold, &part.fold) {
                debug_assert_eq!(dst_fold.dims, src_fold.dims);
                debug_assert_eq!(dst_fold.then, src_fold.then);
                debug_assert_eq!(first_fold_warp, Some(src_fold.joined.is_empty()));
                debug_assert_eq!(src_fold.next.len(), src_fold.inits.len());
                debug_assert!(src_fold.joined.is_empty() || src_fold.joined.len() == src_fold.inits.len());
                for (h, &i) in src_fold.inits.iter().enumerate() {
                    dst_fold.inits[held_map[h]] = id(i);
                }
                for (h, &i) in src_fold.next.iter().enumerate() {
                    dst_fold.next[held_map[h]] = id(i);
                }
                for (h, &i) in src_fold.joined.iter().enumerate() {
                    dst_fold.joined[held_map[h]] = id(i);
                }
            }
            joined.stores.extend(part.stores.iter().map(|store| Store {
                at: store.at.with_starts(&id), of: id(store.of), when: store.when.map(id), ..store.clone()
            }));
        }
        joined
    }

    /// The extent of each counter: those of its own dimensions, then those of its fold.
    fn extents(&self) -> Vec<u64> {
        let fold = self.fold.iter().flat_map(|fold| fold.dims.iter().chain(&fold.then));
        self.dims.iter().chain(fold).copied().collect()
    }

    /// Which of its kinds of counter counter `dim` is: its own steps', its fold's, or those after its fold.
    fn zone(&self, dim: usize) -> Zone {
        let folded = self.fold.as_ref().map_or(0, |fold| fold.dims.len());
        if dim < self.dims.len() {
            Zone::Own
        } else if dim < self.dims.len() + folded {
            Zone::Fold
        } else {
            Zone::Then
        }
    }

    fn indices(&mut self) -> impl Iterator<Item = &mut Index> {
        let nodes = self.nodes.iter_mut().filter_map(|node| match node {
            Node::Count(at) | Node::Load { at, .. } => Some(at),
            _ => None,
        });
        nodes.chain(self.stores.iter_mut().map(|store| &mut store.at))
    }

    /// The type of each node.
    fn types(&self, inputs: &[Buffer], scalars: &[Ty]) -> Result<Vec<Ty>, LoopsError> {
        let mut types: Vec<Ty> = Vec::with_capacity(self.nodes.len());
        for (nth, node) in self.nodes.iter().enumerate() {
            // A start is an index, and a number to nothing else.
            let of = |node: usize| match (types.get(node), &self.nodes[node.min(nth)]) {
                (Some(_), Node::Start { .. }) => malformed("a node takes a start for a number"),
                (Some(ty), _) => Ok(*ty),
                (None, _) => malformed("a node uses a later one"),
            };
            let ty = match *node {
                Node::Const(ty, _) => ty,
                Node::Param(idx) => match scalars.get(idx) {
                    Some(ty) => *ty,
                    None => return malformed("a node reads no scalar parameter"),
                },
                Node::Count(_) => Ty::S64,
                Node::Start { of: start, .. } if !of(start)?.is_float() && of(start)? != Ty::Pred => Ty::U64,
                Node::Load { input, .. } => match inputs.get(input) {
                    Some(buffer) => buffer.ty,
                    None => return malformed("a node loads from no input"),
                },
                Node::Held(held) | Node::Beside(held) => match self.fold.as_ref().and_then(|fold| fold.inits.get(held)) {
                    Some(init) if *init < nth => of(*init)?,
                    _ => return malformed("a node uses what no fold holds"),
                },
                Node::Unary(Unary::IsFinite, a) if has_unary(Unary::IsFinite, of(a)?) => Ty::Pred,
                Node::Unary(op, a) if has_unary(op, of(a)?) => of(a)?,
                Node::Binary(op, a, b) if of(a)? == of(b)? && has_binary(op, of(a)?) => of(a)?,
                Node::Compare(_, a, b) if of(a)? == of(b)? => Ty::Pred,
                Node::Select(p, a, b) if of(p)? == Ty::Pred && of(a)? == of(b)? => of(a)?,
                Node::Fma(a, b, c) if of(a)?.is_float() && of(a)? == of(b)? && of(b)? == of(c)? => of(a)?,
                Node::Convert(ty, a) => {
                    of(a)?;
                    ty
                }
                Node::Bitcast(ty, a) if ty.bytes() == of(a)?.bytes() => ty,
                _ => return malformed(format!("node {nth}, {node:?}, is of types it cannot be of")),
            };
            types.push(ty);
        }
        Ok(types)
    }

    /// Checks that every index is inside its buffer, and that a store is of its output's type.
    fn check(&self, loops: &Loops) -> Result<(), LoopsError> {
        self.check_for(loops, true)
    }

    fn check_for(&self, loops: &Loops, half_adds: bool) -> Result<(), LoopsError> {
        let (types, extents) = (self.types(&loops.inputs, &loops.scalars)?, self.extents());
        if extents.contains(&0) {
            return malformed("a part takes no steps");
        }
        // By the counters there are, and starts among the first `before` nodes.
        let inside = |at: &Index, extents: &[u64], count: u64, before: usize| {
            let known = |dim: usize| dim < extents.len();
            let named = !at.depends(&|atom| match atom {
                index::Atom::Dim(dim) => !known(*dim),
                index::Atom::Start(node, most) => {
                    let start = self.nodes[..before].get(*node);
                    start.is_none_or(|node| !matches!(node, Node::Start { most: own, .. } if own <= most))
                }
                _ => false,
            });
            named && at.divides_no_debts(extents) && {
                let (low, high) = at.bounds(extents);
                low >= 0 && high < i128::from(count)
            }
        };
        for (nth, node) in self.nodes.iter().enumerate() {
            match node {
                Node::Load { input, at } if !inside(at, &extents, loops.inputs[*input].count, nth) => {
                    return malformed(format!("node {nth} loads outside input {input}"));
                }
                Node::Count(at) if !inside(at, &extents, i64::MAX as u64, nth) => {
                    return malformed(format!("node {nth} counts below zero"));
                }
                _ => {}
            }
        }
        let is_start = |node: &usize| matches!(self.nodes.get(*node), Some(Node::Start { .. }));
        let ends = |store: &Store| store.at.starts().into_iter().chain([store.of]).chain(store.when).collect::<Vec<_>>();
        let mut used: Vec<usize> = self.stores.iter().flat_map(ends).collect();
        if let Some(fold) = &self.fold {
            let Fold { inits, next, joined, .. } = fold;
            used.extend(inits.iter().chain(next));
            if inits.iter().chain(next).any(is_start) {
                return malformed("a fold takes a start for a number");
            }
            let of = |nodes: &[usize]| nodes.iter().map(|node| types.get(*node).copied()).collect::<Option<Vec<_>>>();
            if inits.is_empty() || of(inits).is_none() || of(inits) != of(next) {
                return malformed("a fold comes to other types than it starts from");
            }
            if !joined.is_empty() && of(joined) != of(inits) {
                return malformed("two threads' shares of a fold join to other types than it starts from");
            }
            let stages = fold.stage_ranges()?;
            let joining = self.reached(joined);
            let alone = |nth: usize| matches!(self.nodes[nth], Node::Load { .. } | Node::Count(_) | Node::Start { .. });
            if (0..self.nodes.len()).any(|nth| joining[nth] && alone(nth)) {
                return malformed("two threads' shares of a fold join through what only one of them can find");
            }
            let needs = write::needs(self, None);
            let fold_counter_dep = self.turned_by(&|dim| self.zone(dim) == Zone::Fold);
            let mut max_held: Vec<Option<usize>> = Vec::with_capacity(self.nodes.len());
            let mut beside_span: Vec<Option<(usize, usize)>> = Vec::with_capacity(self.nodes.len());
            for node in &self.nodes {
                let mut mh = match *node {
                    Node::Held(h) => Some(h),
                    _ => None,
                };
                let mut bs = match *node {
                    Node::Beside(h) => Some((h, h)),
                    _ => None,
                };
                for op in write::operands(node) {
                    if let Some(h) = max_held[op] {
                        mh = Some(mh.map_or(h, |cur| cur.max(h)));
                    }
                    if let Some((lo, hi)) = beside_span[op] {
                        bs = Some(bs.map_or((lo, hi), |(c_lo, c_hi)| (c_lo.min(lo), c_hi.max(hi))));
                    }
                }
                max_held.push(mh);
                beside_span.push(bs);
            }
            for stage in &stages {
                if inits[stage.clone()]
                    .iter()
                    .any(|&init| fold_counter_dep[init] || max_held[init].is_some_and(|h| h >= stage.start))
                {
                    return malformed("a fold starts from what it works out itself");
                }
                if next[stage.clone()]
                    .iter()
                    .any(|&n| max_held[n].is_some_and(|h| h >= stage.end))
                {
                    return malformed("a fold stage reads a later stage accumulator");
                }
                if !joined.is_empty()
                    && joined[stage.clone()].iter().any(|&j| {
                        fold_counter_dep[j]
                            || max_held[j].is_some_and(|h| h >= stage.end)
                            || beside_span[j].is_some_and(|(lo, hi)| lo < stage.start || hi >= stage.end)
                    })
                {
                    return malformed("a fold stage joins accumulators outside its stage");
                }
            }
            if inits.iter().chain(next).chain(joined).any(|node| needs[*node].then) {
                return malformed("a fold turns with what comes after it");
            }
        }
        let reached = self.reached(&used);
        if (0..self.nodes.len()).any(|nth| reached[nth] && matches!(self.nodes[nth], Node::Beside(_))) {
            return malformed("only the joining of two threads' shares of a fold takes another's");
        }
        let fold_counter_dep = self.turned_by(&|dim| self.zone(dim) == Zone::Fold);
        let then_counter_dep = self.turned_by(&|dim| self.zone(dim) == Zone::Then);
        let held_or_beside_dep = self.depends_on_held_or_beside();
        let fold_stores = self.fold_store_flags_with(&fold_counter_dep);
        for (nth, Store { output, at, of, when, by, unique }) in self.stores.iter().enumerate() {
            let store_ends = ends(&self.stores[nth]);
            if fold_stores[nth] {
                let at_uses_then = at.depends(&|atom| match atom {
                    index::Atom::Dim(d) => self.zone(*d) == Zone::Then,
                    index::Atom::Start(n, _) => then_counter_dep.get(*n).copied().unwrap_or(true),
                    _ => false,
                });
                let at_uses_held = at.depends(&|atom| match atom {
                    index::Atom::Start(n, _) => held_or_beside_dep.get(*n).copied().unwrap_or(true),
                    _ => false,
                });
                let ends_bad = store_ends.iter().any(|&node| {
                    then_counter_dep.get(node).copied().unwrap_or(true)
                        || held_or_beside_dep.get(node).copied().unwrap_or(true)
                });
                if self.fold.is_none()
                    || by.is_some()
                    || when.is_some()
                    || at_uses_then
                    || at_uses_held
                    || ends_bad
                    || !self.is_fold_apart(at)
                {
                    return malformed("a part stores what is only known inside its fold");
                }
            } else if store_ends.iter().any(|&node| fold_counter_dep.get(node).copied().unwrap_or(true)) {
                return malformed("a part stores what is only known inside its fold");
            }
            let Some(buffer) = loops.outputs.get(*output) else {
                return malformed("a part stores to no output");
            };
            if is_start(of) || types.get(*of) != Some(&buffer.ty) {
                return malformed(format!("a part stores {of} as another type than output {output} has"));
            }
            if !inside(at, &extents, buffer.count, self.nodes.len()) {
                return malformed(format!("a part stores {of} outside output {output}"));
            }
            if when.is_some_and(|when| types.get(when) != Some(&Ty::Pred)) {
                return malformed(format!("a part stores {of} where what is no truth is true"));
            }
            if by.is_some_and(|by| !Store::can_combine_for(by, buffer.ty, *unique, half_adds)) {
                return malformed(format!("a part combines elements of output {output} by {by:?}, which has no instruction"));
            }
            if (when.is_some() || by.is_some()) && loops.in_place.iter().all(|(own, _)| own != output)
                && !loops.accumulates(*output)
            {
                return malformed(format!("a part leaves elements of output {output} as nothing made them"));
            }
        }
        Ok(())
    }

    /// Whether each node depends transitively on `Node::Held(_)` or `Node::Beside(_)`.
    fn depends_on_held_or_beside(&self) -> Vec<bool> {
        let mut dep = vec![false; self.nodes.len()];
        for (nth, node) in self.nodes.iter().enumerate() {
            dep[nth] = matches!(node, Node::Held(_) | Node::Beside(_))
                || write::operands(node).into_iter().any(|op| dep[op]);
        }
        dep
    }

    fn fold_store_flags_with(&self, fold_counter_dep: &[bool]) -> Vec<bool> {
        if self.fold.is_none() {
            return vec![false; self.stores.len()];
        }
        self.stores
            .iter()
            .map(|store| {
                let at_uses_fold = store.at.depends(&|atom| match atom {
                    index::Atom::Dim(d) => self.zone(*d) == Zone::Fold,
                    index::Atom::Start(n, _) => fold_counter_dep.get(*n).copied().unwrap_or(false),
                    _ => false,
                });
                let of_uses_fold = fold_counter_dep.get(store.of).copied().unwrap_or(false);
                let when_uses_fold = store.when.is_some_and(|w| fold_counter_dep.get(w).copied().unwrap_or(false));
                at_uses_fold || of_uses_fold || when_uses_fold
            })
            .collect()
    }

    /// Whether each store of `self` executes inside stage 0 of the part's fold (`Zone::Fold`).
    pub(super) fn fold_store_flags(&self) -> Vec<bool> {
        if self.fold.is_none() {
            return vec![false; self.stores.len()];
        }
        let fold_counter_dep = self.turned_by(&|dim| self.zone(dim) == Zone::Fold);
        self.fold_store_flags_with(&fold_counter_dep)
    }

    /// Whether each node may be another when a counter that `is` moves.
    fn turned_by(&self, is: &impl Fn(usize) -> bool) -> Vec<bool> {
        let counts = |at: &Index| at.depends(&|atom| matches!(atom, index::Atom::Dim(dim) if is(*dim)));
        let mut turned: Vec<bool> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let own = match node {
                Node::Count(at) | Node::Load { at, .. } => counts(at),
                // What a fold comes to is another for each step of the part.
                Node::Held(_) | Node::Beside(_) => (0..self.dims.len()).any(is),
                _ => false,
            };
            turned.push(own || write::operands(node).iter().any(|operand| turned[*operand]));
        }
        turned
    }

    /// Whether each node is one of `roots` or is worked out for one.
    fn reached(&self, roots: &[usize]) -> Vec<bool> {
        let mut reached = vec![false; self.nodes.len()];
        let mut left = roots.to_vec();
        while let Some(node) = left.pop() {
            if node < reached.len() && !std::mem::replace(&mut reached[node], true) {
                left.extend(write::operands(&self.nodes[node]));
            }
        }
        reached
    }

    /// Whether `at` is another place in every step of counters satisfying `stepping`.
    fn is_apart_in(&self, at: &Index, stepping: impl Fn(usize) -> bool) -> bool {
        let turned = self.turned_by(&stepping);
        let extents = self.extents();
        let mut moves = Vec::with_capacity(at.terms.len());
        for (atom, by) in &at.terms {
            match atom {
                index::Atom::Dim(dim) if stepping(*dim) => moves.push((by.unsigned_abs(), extents[*dim])),
                index::Atom::Start(node, _) if turned.get(*node) == Some(&false) => {}
                _ => return false,
            }
        }
        // Each counter moves it further than all those that move it less do together.
        moves.retain(|(_, extent)| *extent > 1);
        moves.sort_unstable();
        let mut reach = 0u128;
        let steps = (0..extents.len()).filter(|dim| stepping(*dim) && extents[*dim] > 1).count();
        moves.len() == steps
            && moves.into_iter().all(|(by, extent)| {
                let before = reach;
                reach += u128::from(by) * u128::from(extent - 1);
                u128::from(by) > before
            })
    }

    /// Whether `at` is another place in every step, and at each turn after its fold.
    fn is_apart(&self, at: &Index) -> bool {
        self.is_apart_in(at, |dim| self.zone(dim) != Zone::Fold)
    }

    /// Whether `at` is another place in every `(Own, Fold)` iteration inside stage 0 of a fold.
    fn is_fold_apart(&self, at: &Index) -> bool {
        self.is_apart_in(at, |dim| self.zone(dim) != Zone::Then)
    }

    /// Takes away dimensions of one step, and makes one of neighbours that every index counts through as one.
    fn simplify(&mut self) {
        let old = self.extents();
        // Each of the old counters, by the new one it is, or a part of.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (dim, extent) in old.iter().enumerate().filter(|(_, extent)| **extent > 1) {
            let own = groups.last().and_then(|group| group.last()).copied();
            let joins = own.is_some_and(|outer| {
                self.zone(outer) == self.zone(dim) && self.indices().all(|at| at.is_one(outer, dim, *extent))
            });
            match groups.last_mut() {
                Some(group) if joins => group.push(dim),
                _ => groups.push(vec![dim]),
            }
        }
        let extents: Vec<u64> = groups.iter().map(|group| group.iter().map(|dim| old[*dim]).product()).collect();
        // Where counters count as one, the innermost of them has the factor of the new one, and the others go along.
        let to = |dim: usize| match groups.iter().position(|group| group.last() == Some(&dim)) {
            Some(new) => Index::dim(new),
            None => Index::default(),
        };
        let zones: Vec<Zone> = groups.iter().map(|group| self.zone(group[0])).collect();
        self.indices().for_each(|at| *at = at.with_dims(&to, &extents));
        let of = |zone: Zone| -> Vec<u64> { zones.iter().zip(&extents).filter(|(at, _)| **at == zone).map(|(_, e)| *e).collect() };
        self.dims = of(Zone::Own);
        if let Some(fold) = &mut self.fold {
            (fold.dims, fold.then) = (of(Zone::Fold), of(Zone::Then));
        }
    }
}

impl Loops {
    /// These loops and `other` as one kernel, the parts of `other` after these, which run apart from them: input `i` of
    /// `other` is input `inputs[i]`, one of these or the next after them, in order. Its outputs follow these.
    #[must_use]
    pub fn beside(mut self, other: Self, inputs: &[usize]) -> Self {
        for (nth, at) in inputs.iter().enumerate() {
            if *at == self.inputs.len() {
                self.inputs.push(other.inputs[nth]);
            }
        }
        let first = self.outputs.len();
        let scalar_base = self.scalars.len();
        for mut part in other.parts {
            for node in &mut part.nodes {
                match node {
                    Node::Load { input, .. } => *input = inputs[*input],
                    Node::Param(idx) => *idx += scalar_base,
                    _ => {}
                }
            }
            part.stores.iter_mut().for_each(|store| store.output += first);
            self.parts.push(part);
        }
        self.outputs.extend(other.outputs);
        self.in_place.extend(other.in_place.into_iter().map(|(output, input)| (output + first, inputs[input])));
        self.scalars.extend(other.scalars);
        self.share_same_grid_parts();
        self
    }

    /// Source and destination of a part that only moves bytes (a bare `Load` or same-width
    /// `Bitcast(Load)`). Shared by zero-copy bank assembly (`fuse::assembled`) and
    /// `share_same_grid_parts` so assembled copies are never absorbed into sibling compute parts.
    pub fn copy_indices<'a>(&self, part: &'a Part) -> Option<(usize, &'a Index, &'a Index)> {
        let [Store { output, at, of, when: None, by: None, .. }] = &part.stores[..] else {
            return None;
        };
        let from = match &part.nodes[*of] {
            Node::Bitcast(_, of) => &part.nodes[*of],
            node => node,
        };
        let Node::Load { input, at: from } = from else {
            return None;
        };
        let same_width = self.inputs[*input].ty.bytes() == self.outputs[*output].ty.bytes();
        (same_width && part.fold.is_none()).then_some((*input, from, at))
    }

    fn part_shareable(&self, part: &Part) -> bool {
        if part.stores.is_empty() || self.copy_indices(part).is_some() {
            return false;
        }
        if let Some(fold) = &part.fold
            && (fold.dims.is_empty() || !fold.then.is_empty())
        {
            return false;
        }
        let extents = part.extents();
        let counters: Vec<Index> = (0..part.dims.len()).map(Index::dim).collect();
        let linear = Index::ravel(&counters, &part.dims).over(&extents);
        let fold_stores = part.fold_store_flags();
        let linear_fold = part.fold.as_ref().map(|_| {
            let fold_counters: Vec<Index> = (0..extents.len()).map(Index::dim).collect();
            Index::ravel(&fold_counters, &extents).over(&extents)
        });
        // Unconditional 1:1 linear stores (`by: None, when: None`) write distinct elements per step
        // regardless of the scatter-only `unique` flag (which `Open::put` leaves `false`).
        part.stores.iter().enumerate().all(|(nth, s)| {
            s.by.is_none()
                && s.when.is_none()
                && (s.at.over(&extents) == linear
                    || (fold_stores[nth]
                        && linear_fold.as_ref().is_some_and(|lf| s.at.over(&extents) == *lf)))
        })
    }

    fn parts_compatible(a: &Part, b: &Part) -> bool {
        if a.dims != b.dims {
            return false;
        }
        match (&a.fold, &b.fold) {
            (None, None) => true,
            (Some(fa), Some(fb)) => {
                fa.dims == fb.dims
                    && fa.then == fb.then
                    && fa.joined.is_empty() == fb.joined.is_empty()
                    && fa.stage_count() == fb.stage_count()
                    && fa.stage_ranges().is_ok()
                    && fb.stage_ranges().is_ok()
            }
            _ => false,
        }
    }

    fn tensor_loads(&self, part: &Part) -> Vec<(usize, Index)> {
        let extents = part.extents();
        let own = part.dims.len();
        let require_fold_dim = part.fold.is_some();
        part.nodes
            .iter()
            .filter_map(|node| {
                let Node::Load { input, at } = node else { return None };
                if self.inputs[*input].count <= 1
                    || at.depends(&|atom| matches!(atom, index::Atom::Start(..)))
                {
                    return None;
                }
                let norm = at.over(&extents);
                if require_fold_dim
                    && !norm.depends(&|atom| matches!(atom, index::Atom::Dim(d) if *d >= own))
                {
                    return None;
                }
                Some((*input, norm))
            })
            .collect()
    }

    fn parts_share_tensor_load(&self, a: &Part, b: &Part) -> bool {
        let a_loads: std::collections::HashSet<(usize, Index)> = self.tensor_loads(a).into_iter().collect();
        !a_loads.is_empty() && self.tensor_loads(b).iter().any(|load| a_loads.contains(load))
    }

    fn simplified_vector_profile(&self, part: &Part) -> (u64, u64, u64) {
        let mut simplified = part.clone();
        simplified.simplify();
        write::part_vector_profile(&simplified, &self.inputs, &self.outputs)
    }

    /// Merges same-grid dense-linear parts (both non-folding and matching-contract folding parts
    /// with empty `then`) that share at least one non-scalar tensor load (fold-varying for folds)
    /// via [`Part::together`], eliminating duplicate HBM reads, redundant warps, and shared
    /// subexpressions (e.g. `sigmoid(gate)` across SwiGLU bwd, `sum(x)`+`sum(x^2)` in LayerNorm,
    /// `sum(dy)`+`sum(dy * x)` in norm bwd) without degrading post-simplification vectorization
    /// or warp utilization.
    fn share_same_grid_parts(&mut self) {
        let mut i = 0;
        while i < self.parts.len() {
            if !self.part_shareable(&self.parts[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < self.parts.len() {
                if Self::parts_compatible(&self.parts[i], &self.parts[j])
                    && self.part_shareable(&self.parts[j])
                    && self.parts_share_tensor_load(&self.parts[i], &self.parts[j])
                    && self.parts[i].check(self).is_ok()
                    && self.parts[j].check(self).is_ok()
                {
                    let combined = Part::together(&[&self.parts[i], &self.parts[j]]);
                    let pa = self.simplified_vector_profile(&self.parts[i]);
                    let pb = self.simplified_vector_profile(&self.parts[j]);
                    let pc = self.simplified_vector_profile(&combined);
                    let kept_vec = pc.0 >= pa.0.max(pb.0)
                        && pc.1 >= pa.1.max(pb.1)
                        && pc.2 >= pa.2.max(pb.2);
                    let alias_ok = if !kept_vec {
                        false
                    } else if self.in_place.is_empty() {
                        true
                    } else {
                        let cand: Vec<Part> = self
                            .parts
                            .iter()
                            .enumerate()
                            .filter(|&(k, _)| k != j)
                            .map(|(k, p)| if k == i { combined.clone() } else { p.clone() })
                            .collect();
                        self.in_place.iter().all(|&(o, inp)| self.can_update_in(o, inp, &cand))
                    };
                    if alias_ok {
                        self.parts[i] = combined;
                        self.parts.remove(j);
                        j = i + 1;
                        continue;
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// A fresh destination of additive stores has no input backing.
    /// Its own shape determines the fill, even if the update domain is
    /// larger (e.g. several routed slots for each token).
    pub fn accumulates(&self, output: usize) -> bool {
        !self.in_place.iter().any(|&(to, _)| to == output) && self.only_adds(output)
    }

    fn only_adds(&self, output: usize) -> bool {
        let mut writes = self.parts.iter().flat_map(|p| &p.stores).filter(|s| s.output == output).peekable();
        writes.peek().is_some() && writes.all(|s| s.by == Some(Binary::Add))
    }

    /// Converts an in-place sum over a proven zero input into a fresh
    /// destination with a launch initializer. A seed that is also loaded
    /// as data must keep its own parameter.
    pub fn consume_zero_seed(&mut self, seed: usize) -> bool {
        let Some(&(output, _)) = self.in_place.iter().find(|&&(_, input)| input == seed) else {
            return false;
        };
        if !self.only_adds(output) || self.parts.iter().flat_map(|p| &p.nodes)
            .any(|n| matches!(n, Node::Load { input, .. } if *input == seed))
        {
            return false;
        }
        self.inputs.remove(seed);
        self.in_place.retain(|&(_, input)| input != seed);
        let adjust = |input: &mut usize| *input -= usize::from(*input > seed);
        for (_, input) in &mut self.in_place { adjust(input); }
        for node in self.parts.iter_mut().flat_map(|p| &mut p.nodes) {
            if let Node::Load { input, .. } = node { adjust(input); }
        }
        true
    }

    /// Try to give one more result its input's storage. If several parts read the same
    /// elements, as when an optimizer updates parameters and both moments, a single
    /// step can read the old values once and produce all the replacements.
    pub fn try_update(&mut self, output: usize, input: usize) -> bool {
        if self.in_place.iter().any(|&(to, from)| to == output || from == input) || self.accumulates(output) {
            return false;
        }
        if !self.can_update(output, input) {
            let touches = |part: &Part| {
                part.stores.iter().any(|s| s.output == output)
                    || part.nodes.iter().any(|node| matches!(node, Node::Load { input: i, .. } if *i == input))
            };
            let used: Vec<_> = self.parts.iter().filter(|part| touches(part)).collect();
            if used.len() < 2 || used.iter().any(|part| part.fold.is_some() || part.dims != used[0].dims) {
                return false;
            }
            let combined = Part::together(&used);
            if !self.can_update_in(output, input, std::slice::from_ref(&combined)) {
                return false;
            }
            self.parts.retain(|part| !touches(part));
            self.parts.push(combined);
        }
        self.in_place.push((output, input));
        true
    }

    /// Whether `output` can be `input`'s own memory: no step loads from it what another may already have stored. A step
    /// loads all it does from there before it stores anything. Elements are as large in both, or a place in one would be
    /// another in the other.
    pub fn can_update(&self, output: usize, input: usize) -> bool {
        self.can_update_in(output, input, &self.parts)
    }

    fn can_update_in(&self, output: usize, input: usize, parts: &[Part]) -> bool {
        let size = |buffer: &Buffer| (buffer.ty.bytes(), buffer.count);
        let (to, from) = (self.outputs.get(output).map(size), self.inputs.get(input).map(size));
        if to.is_none() || to != from {
            return false;
        }
        let extents: Vec<Vec<u64>> = parts.iter().map(Part::extents).collect();
        parts.iter().enumerate().all(|(nth, part)| {
            let ext = &extents[nth];
            let fold_stores = part.fold_store_flags();
            let mut places = part
                .stores
                .iter()
                .enumerate()
                .filter(|(_, store)| store.output == output)
                .map(|(s_idx, store)| (fold_stores[s_idx], store.at.over(ext)));
            let place = places.next().filter(|(is_fold, place)| {
                let fold_alias_ok = !*is_fold
                    || (part.fold.as_ref().is_none_or(|f| f.stage_count() <= 1 && f.then.is_empty())
                        && {
                            let post_roots: Vec<usize> = part
                                .stores
                                .iter()
                                .enumerate()
                                .filter(|&(s_idx, _)| !fold_stores[s_idx])
                                .flat_map(|(_, s)| s.at.starts().into_iter().chain([s.of]).chain(s.when))
                                .collect();
                            let post_reached = part.reached(&post_roots);
                            !part.nodes.iter().enumerate().any(|(n_idx, node)| {
                                post_reached[n_idx] && matches!(node, Node::Load { input: from, .. } if *from == input)
                            })
                        });
                fold_alias_ok
                    && places.all(|(other_fold, other)| other_fold == *is_fold && other == *place)
                    && if *is_fold {
                        part.is_fold_apart(place)
                    } else {
                        part.is_apart(place)
                    }
                    && parts.iter().enumerate().all(|(other_nth, other_part)| {
                        other_nth == nth
                            || other_part
                                .stores
                                .iter()
                                .filter(|store| store.output == output)
                                .all(|store| place.disjoint(ext, &store.at.over(&extents[other_nth]), &extents[other_nth]))
                    })
            });
            let own = |at: &Index| place.as_ref().is_some_and(|(_, store)| at.over(ext) == *store);
            part.nodes.iter().all(|node| !matches!(node, Node::Load { input: from, at } if *from == input && !own(at)))
        })
    }
}

/// Least number of whole block waves per SM needed to cover the DRAM
/// bandwidth-delay product with `flight` bytes outstanding per thread.
/// The device rate is in bytes per SM clock across the whole device.
pub const fn stream_waves(latency: u32, units: u32, cycles: u32, sms: u32, flight: u8) -> u64 {
    use crate::codegen::legalize::div_ceil_u64;
    let window = div_ceil_u64(latency as u64 * units as u64, cycles as u64);
    div_ceil_u64(window, sms as u64 * BLOCK * flight as u64)
}

#[derive(Clone, Copy, Debug)]
struct Stream {
    l2: u64,
    latency: u32,
    units: u32,
    cycles: u32,
    sms: u32,
}

/// An aligned transaction and the least whole waves that sustain its
/// issue window. Threads are counted across all pieces of the fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StreamGrid {
    pub lanes: u64,
    pub threads: u64,
    pub requests: u64,
}

/// Shared by split planning, the count used in fusion, and the emitted launch.
#[derive(Clone, Copy, Debug)]
pub struct Parallelism {
    pub resident: u64,
    multiprocessors: u32,
    stream: Option<Stream>,
    sums: bool,
    max_smem_bytes: u32,
    smem_per_sm: u32,
    reserved_smem_per_cta: u32,
    max_threads_per_block: u32,
    resident_blocks: u32,
    thread_registers: u32,
    block_registers: u32,
}

impl Parallelism {
    pub fn of(facts: &NvidiaTargetFacts) -> Result<Self, IsaLegalityError> {
        Self::for_device(facts, rime_facts::quote::sku_of(facts.target_sm), None)
    }

    pub const fn multiprocessors(self) -> u32 {
        self.multiprocessors
    }

    pub const fn reduces_vectors(self) -> bool {
        self.sums
    }

    pub(super) const fn max_smem_bytes(self) -> u32 {
        self.max_smem_bytes
    }

    pub(super) const fn smem_per_sm(self) -> u32 {
        self.smem_per_sm
    }

    pub(super) const fn reserved_smem_per_cta(self) -> u32 {
        self.reserved_smem_per_cta
    }

    pub(super) const fn max_threads_per_block(self) -> u32 {
        self.max_threads_per_block
    }

    pub(super) const fn resident_blocks(self) -> u32 {
        self.resident_blocks
    }

    pub(super) const fn thread_registers(self) -> u32 {
        self.thread_registers
    }

    pub(super) const fn block_registers(self) -> u32 {
        self.block_registers
    }

    /// The SKU and cache reported by a particular device. A named board
    /// need not have the memory system of the architecture's default.
    pub fn for_device(
        facts: &NvidiaTargetFacts, sku: Option<&str>, l2_bytes: Option<u64>,
    ) -> Result<Self, IsaLegalityError> {
        use rime_facts::{bounds::SkuBounds, catalog::pinned_facts_for};
        let sms = facts.multiprocessors;
        let resident = u64::from(sms) * u64::from(facts.resident_threads);
        let sums = target_reduces_vectors(facts.target_sm);
        let measured = sku.and_then(pinned_facts_for);
        let stream = match measured.and_then(|part| {
            let l2 = l2_bytes.or_else(|| u64::try_from(part.l2_bytes?).ok())?;
            Some((part, part.dram_latency?, l2))
        }) {
            Some((part, latency, l2)) => {
                let defect = IsaLegalityError::CatalogFactUnavailable;
                let bounds = SkuBounds::from_facts(part).map_err(|_| defect)?;
                let rate = bounds.dram.ok_or(defect)?.capacity.rate;
                let units = u32::try_from(rate.units).map_err(|_| defect)?;
                let cycles = u32::try_from(rate.cycles).map_err(|_| defect)?;
                Some(Stream { l2, latency, units, cycles, sms })
            }
            _ => None,
        };
        Ok(Self {
            resident,
            multiprocessors: sms,
            stream,
            sums,
            max_smem_bytes: facts.max_smem_bytes,
            smem_per_sm: facts.smem_per_sm,
            reserved_smem_per_cta: facts.reserved_smem_per_cta,
            max_threads_per_block: facts.max_threads_per_block,
            resident_blocks: facts.resident_blocks,
            thread_registers: facts.thread_registers,
            block_registers: facts.block_registers,
        })
    }

    /// A cold column fold needs independent resident warps. Issuing all
    /// prefetched iterations together is possible, but a dependency on a
    /// loaded value can stall the warp before it issues the next request.
    /// First minimize reliance on that overlap. Then choose the narrowest
    /// aligned word transaction that fits, to expose more runnable warps
    /// without requiring more partial sums than a wider transaction.
    pub fn stream_grid(self, matrix: Buffer, columns: u64) -> Option<StreamGrid> {
        let Stream { l2, latency, units, cycles, sms } = self.stream?;
        let element = matrix.ty.bytes();
        if columns == 0 || matrix.count.checked_mul(element)? <= l2 { return None; }
        for requests in 1..=write::AHEAD {
            for bytes in [4, 8, write::VECTOR] {
                let lanes = bytes / element;
                if lanes == 0 || !columns.is_multiple_of(lanes) { continue; }
                let waves = stream_waves(latency, units, cycles, sms, (bytes * requests) as u8);
                let threads = waves * u64::from(sms) * BLOCK;
                if threads <= self.resident { return Some(StreamGrid { lanes, threads, requests }); }
            }
        }
        None
    }

    /// (Repetitions, depth) runs of the minimum split count. Distribute
    /// complete prefetch groups evenly and attach any leftover turns to
    /// one short piece. Even that piece issues a complete group.
    pub fn stream_pieces(self, matrix: Buffer, depth: u64, steps: u64, columns: u64) -> Option<[(u64, u64); 3]> {
        if depth.checked_mul(steps)? != matrix.count { return None; }
        let StreamGrid { lanes, threads, .. } = self.stream_grid(matrix, columns)?;
        let pieces = threads.div_ceil(steps / lanes);
        let (groups, tail) = (depth / write::AHEAD, depth % write::AHEAD);
        if groups < pieces { return None; }
        let (short, long) = (groups / pieces * write::AHEAD, groups % pieces);
        let last = u64::from(tail != 0);
        Some([(long, short + write::AHEAD), (pieces - long - last, short), (last, short + tail)])
    }
}

/// The kernel for `loops` on the catalog part of `target`.
pub fn emit(loops: &Loops, target: TargetSm) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    emit_with_facts(loops, NvidiaTargetFacts::for_sm(target).map_err(LoopsError::Target)?)
}

/// The kernel for a device with its actual multiprocessor count.
pub fn emit_with_facts(loops: &Loops, facts: NvidiaTargetFacts) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    emit_planned(loops, facts, Parallelism::of(&facts).map_err(LoopsError::Target)?)
}

/// Emit with the same parallelism used to distribute and price the folds.
pub fn emit_planned(
    loops: &Loops, facts: NvidiaTargetFacts, parallel: Parallelism,
) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    emit_planned_with_launch(loops, facts, parallel, LoopsLaunch::default())
}

/// Emit `loops` with optional [`DynamicWorkGate`] CTA gating (`p_dyn_hdr` / `p_dyn_limit`) and
/// Hopper/Blackwell Programmatic Dependent Launch (`PDL`) roles.
pub fn emit_planned_with_launch(
    loops: &Loops,
    facts: NvidiaTargetFacts,
    parallel: Parallelism,
    launch: LoopsLaunch,
) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    emit_grid(loops, facts, parallel, launch, None)
}

fn emit_grid(
    loops: &Loops, facts: NvidiaTargetFacts, parallel: Parallelism,
    launch: LoopsLaunch, tile: Option<tiled::TileX>,
) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    check_for(loops, parallel.sums)?;
    if let Some(DynamicWorkGate::Header(binding)) = launch.dynamic_work
        && !binding.is_valid()
    {
        return Err(LoopsError::Malformed(format!(
            "invalid DynamicWorkBinding tile_limit_offset {} (must be 4B-aligned within {} bytes)",
            binding.tile_limit_offset, DYNAMIC_WORK_HEADER_BYTES
        ))
        .into());
    }
    let extra_params = usize::from(launch.dynamic_work.is_some());
    if !fits_buffer_abi(loops.inputs.len() + extra_params, loops.outputs.len(), loops.scalars.len()) {
        return Err(LoopsError::TooLarge.into());
    }
    if loops.parts.is_empty() || loops.outputs.is_empty() {
        return Err(LoopsError::Malformed("there is nothing to compute".into()).into());
    }
    let mut loops = loops.clone();
    // A source tile refers to the original axes. Flattening an axis
    // across its tile boundary would change which lanes may participate.
    if tile.is_none() {
        loops.parts.iter_mut().for_each(Part::simplify);
    }
    let written = write::write_with_launch(&loops, &facts, parallel, launch, tile)?;
    let threads = threads(written.steps);
    let shared_bytes = written.shared_bytes;
    let buffers = Buffers {
        inputs: &loops.inputs,
        outputs: &loops.outputs,
        in_place: &loops.in_place,
        initial: &(0..loops.outputs.len()).filter(|&i| loops.accumulates(i)).collect::<Vec<_>>(),
        scalars: &loops.scalars,
    };
    certified(Emitter::Loops, written, &buffers, (threads, shared_bytes), facts, launch)
}

/// Whether each part of `loops` is as it says, and each output it updates in place can be the memory of its input, one
/// of each.
fn check(loops: &Loops) -> Result<(), LoopsError> {
    check_for(loops, true)
}

fn check_for(loops: &Loops, half_adds: bool) -> Result<(), LoopsError> {
    for part in &loops.parts {
        part.check_for(loops, half_adds)?;
    }
    if let Some((output, input)) = loops.in_place.iter().find(|(output, input)| !loops.can_update(*output, *input)) {
        return Err(LoopsError::Malformed(format!("output {output} cannot be the memory of input {input}")));
    }
    let shared = |nth: usize, (output, input): &(usize, usize)| {
        loops.in_place[..nth].iter().any(|(other, from)| other == output || from == input)
    };
    if loops.in_place.iter().enumerate().any(|(nth, pair)| shared(nth, pair)) {
        return Err(LoopsError::Malformed("two outputs are one input's memory, or one is two inputs'".into()));
    }
    Ok(())
}

/// Loops that run one after another in one block of threads, each phase once all before it is done: what an earlier
/// phase stores, a later one may load (`bound`), or update in place, which it then stores in that memory. A chain of
/// small loops, each of which needs all of the one before it, as an expert router's counts and their sums are, is then
/// one launch where it would be one each; and so is a copy and the update of it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Phases {
    pub phases: Vec<Loops>,
    /// For each phase, each of its inputs that is the memory of an earlier phase's output: that phase and output. The
    /// others are the kernel's inputs, in the order of the phases and theirs.
    pub bound: Vec<Vec<Option<(usize, usize)>>>,
}

impl Phases {
    /// What the kernel is given, and what it stores, each in the order of the phases and theirs. An output that updates
    /// in place what a phase before it stored is in that one's memory, and none of its own.
    pub fn buffers(&self) -> [Vec<Buffer>; 2] {
        let given = self.phases.iter().zip(&self.bound).flat_map(|(loops, bound)| {
            loops.inputs.iter().zip(bound).filter(|(_, bound)| bound.is_none()).map(|(input, _)| *input)
        });
        let stored = self.owned().into_iter().map(|(phase, output)| self.phases[phase].outputs[output]);
        [given.collect(), stored.collect()]
    }

    /// The phase, and its own place, of each output that has memory of its own, in the order of the kernel's.
    fn owned(&self) -> Vec<(usize, usize)> {
        let over = |phase: usize, output: usize| {
            let (loops, bound) = (&self.phases[phase], &self.bound[phase]);
            loops.in_place.iter().any(|(own, input)| *own == output && bound.get(*input).is_some_and(Option::is_some))
        };
        let outputs = self.phases.iter().enumerate().flat_map(|(phase, loops)| (0..loops.outputs.len()).map(move |output| (phase, output)));
        outputs.filter(|(phase, output)| !over(*phase, *output)).collect()
    }

    /// Where each phase stores each of its outputs, by the kernel's place of that memory: its own, or that of what it
    /// updates in place.
    pub fn slots(&self) -> Vec<Vec<usize>> {
        let owned = self.owned();
        let mut slots: Vec<Vec<usize>> = Vec::with_capacity(self.phases.len());
        for (phase, (loops, bound)) in self.phases.iter().zip(&self.bound).enumerate() {
            let own = (0..loops.outputs.len()).map(|output| {
                let over = loops.in_place.iter().find(|(own, _)| *own == output).and_then(|(_, input)| bound[*input]);
                match over {
                    Some((earlier, stored)) => slots[earlier][stored],
                    None => owned.iter().position(|place| *place == (phase, output)).expect("memory of its own"),
                }
            });
            slots.push(own.collect());
        }
        slots
    }

    /// Each output that a phase stores in the memory of an input it updates and the kernel is given, by their places
    /// among the kernel's [`buffers`](Self::buffers).
    pub fn in_place(&self) -> Vec<(usize, usize)> {
        let slots = self.slots();
        let (mut given, mut pairs) = (0, Vec::new());
        for (phase, (loops, bound)) in self.phases.iter().zip(&self.bound).enumerate() {
            for (output, input) in loops.in_place.iter().filter(|(_, input)| bound[*input].is_none()) {
                pairs.push((slots[phase][*output], given + bound[..*input].iter().filter(|bound| bound.is_none()).count()));
            }
            given += bound.iter().filter(|bound| bound.is_none()).count();
        }
        pairs
    }

    /// The phase, and its own place, of the kernel's given input `given`.
    pub fn given(&self, given: usize) -> Option<(usize, usize)> {
        let mut places = self.bound.iter().enumerate().flat_map(|(phase, bound)| {
            bound.iter().enumerate().filter(|(_, bound)| bound.is_none()).map(move |(input, _)| (phase, input))
        });
        places.nth(given)
    }

    /// All runtime scalar parameters across phases, in phase order.
    pub fn scalars(&self) -> Vec<Ty> {
        self.phases.iter().flat_map(|phase| phase.scalars.iter().copied()).collect()
    }

    /// The phase, and its own place, of the kernel's output `stored`, of the phase whose memory it is.
    pub fn stored(&self, stored: usize) -> Option<(usize, usize)> {
        self.owned().get(stored).copied()
    }
}

impl Loops {
    fn steps_in(&self, device: Parallelism, allow_cta: bool) -> Result<u64, LoopsError> {
        let mut loops = self.clone();
        loops.parts.iter_mut().for_each(Part::simplify);
        write::steps_in(&loops, device, allow_cta)
    }

    /// The steps that a standalone launch of it takes on `device`.
    pub fn steps(&self, device: Parallelism) -> Result<u64, LoopsError> {
        self.steps_in(device, true)
    }

    /// The steps that one phase of [`Phases`] takes on `device`, using `write_phases`'s exact
    /// simplification and single-block (`allow_cta = false`) distribution.
    pub fn phase_steps(&self, device: Parallelism) -> Result<u64, LoopsError> {
        self.steps_in(device, false)
    }

    /// The operations its threads take one after another, at least: a step of each element of each part, and a turn of
    /// each of its folds, as a product's multiply and add is.
    pub fn turns(&self) -> f64 {
        let product = |dims: &[u64]| dims.iter().map(|dim| *dim as f64).product::<f64>();
        let each = self.parts.iter().map(|part| {
            let fold = part.fold.as_ref().map_or(1.0, |fold| {
                (fold.stage_count() as f64) * product(&fold.dims) + product(&fold.then)
            });
            product(&part.dims) * fold
        });
        each.sum()
    }
}

/// The kernel for `phases` on `target`, of one block, whose threads take each phase's steps in turn.
pub fn emit_phases(phases: &Phases, target: TargetSm) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    emit_phases_with_facts(phases, NvidiaTargetFacts::for_sm(target).map_err(LoopsError::Target)?)
}

/// As [`emit_phases`], on the part described by `facts`.
pub fn emit_phases_with_facts(phases: &Phases, facts: NvidiaTargetFacts) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    emit_phases_planned(phases, facts, Parallelism::of(&facts).map_err(LoopsError::Target)?)
}

/// As [`emit_planned`], for phases of one block.
pub fn emit_phases_planned(
    phases: &Phases, facts: NvidiaTargetFacts, parallel: Parallelism,
) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    let malformed = |why: &str| Err(LoopsError::Malformed(why.into()).into());
    if phases.phases.len() < 2 || phases.bound.len() != phases.phases.len() {
        return malformed("phases are of more than one loops, each with what of its inputs is bound");
    }
    let mut simple = phases.clone();
    for (nth, (loops, bound)) in simple.phases.iter_mut().zip(&phases.bound).enumerate() {
        if loops.parts.is_empty() || loops.outputs.is_empty() {
            return malformed("a phase stores something");
        }
        if bound.len() != loops.inputs.len() {
            return malformed("each input of a phase is bound or not");
        }
        // What a phase updates of what one before it stored, no phase after it reads as it was.
        let mut updated = loops.in_place.iter().filter_map(|(_, input)| bound[*input]);
        if updated.any(|stored| phases.bound[nth + 1..].iter().flatten().any(|later| *later == Some(stored))) {
            return malformed("no phase reads what one before it updated, as it was");
        }
        for (input, bound) in loops.inputs.iter().zip(bound) {
            let Some((phase, output)) = *bound else { continue };
            let earlier = phases.phases[..nth].get(phase).and_then(|loops| loops.outputs.get(output));
            if earlier != Some(input) {
                return malformed("a bound input is an earlier phase's output of its type and size");
            }
        }
        check_for(loops, parallel.sums)?;
        loops.parts.iter_mut().for_each(Part::simplify);
    }
    let [inputs, outputs] = simple.buffers();
    let scalars = simple.scalars();
    if !fits_buffer_abi(inputs.len(), outputs.len(), scalars.len()) {
        return Err(LoopsError::TooLarge.into());
    }
    let written = write::write_phases(&simple, &facts, parallel)?;
    // One block, so that a barrier is all a phase waits at.
    let threads = threads(written.steps);
    if written.steps > threads {
        return Err(LoopsError::TooLarge.into());
    }
    let buffers = Buffers {
        inputs: &inputs,
        outputs: &outputs,
        in_place: &simple.in_place(),
        initial: &simple.owned().iter().enumerate().filter_map(|(i, &(phase, out))| {
            simple.phases[phase].accumulates(out).then_some(i)
        }).collect::<Vec<_>>(),
        scalars: &scalars,
    };
    certified(Emitter::Loops, written, &buffers, (threads, 0), facts, LoopsLaunch::default())
}

/// The kernel for `sort` on a device of `facts`. One of [`passes`] for the same has one, if a kernel can have that many
/// elements.
pub fn emit_sort(sort: &Sort, facts: &NvidiaTargetFacts) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    let [inputs, outputs] = sort.buffers()?;
    if !fits_buffer_abi(inputs.len(), outputs.len(), 0) {
        return Err(LoopsError::TooLarge.into());
    }
    let sort::Sorting { written, threads, shared_bytes } = sort::write(sort, facts)?;
    let buffers = Buffers { inputs: &inputs, outputs: &outputs, in_place: &[], initial: &[], scalars: &[] };
    certified(Emitter::Sort, written, &buffers, (threads, shared_bytes), *facts, LoopsLaunch::default())
}

/// What a kernel is given, and each output that is an input's own memory.
struct Buffers<'b> {
    inputs: &'b [Buffer],
    outputs: &'b [Buffer],
    in_place: &'b [(usize, usize)],
    initial: &'b [usize],
    scalars: &'b [Ty],
}

fn vector_spec(dtype: BufferDType, count: u64) -> FormalBufferSpec {
    FormalBufferSpec {
        dtype_mask: dtype_bit(dtype),
        rank: Some(1),
        dims: std::array::from_fn(|dim| if dim == 0 { DimConstraint::Fixed(count) } else { DimConstraint::AnyPos }),
        same_dtype_as_arg: None,
    }
}

/// The kernel of `written`, whose blocks have so many threads and so many bytes of shared memory, once its audits accept
/// it.
fn certified(
    emitter: Emitter,
    written: write::Written,
    Buffers { inputs, outputs, in_place, initial, scalars }: &Buffers<'_>,
    (threads, shared_bytes): (u64, u64),
    facts: NvidiaTargetFacts,
    launch: LoopsLaunch,
) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    let grid = u32::try_from(written.steps.div_ceil(threads)).ok().filter(|grid| *grid <= CUDA_MAX_GRID_X);
    let grid = grid.ok_or(LoopsError::TooLarge)?;
    let smem_bytes = u32::try_from(shared_bytes).map_err(|_| LoopsError::TooLarge)?;

    let buffer_specs = |buffers: &[Buffer]| buffers.iter().map(|b| vector_spec(b.ty.storage(), b.count)).collect::<Vec<_>>();
    let (mut arg_specs, ret_specs) = (buffer_specs(inputs), buffer_specs(outputs));
    let place = |nth: usize| u8::try_from(nth).map_err(|_| LoopsError::TooLarge);
    let extra = usize::from(launch.dynamic_work.is_some());
    let mut param_roles = Vec::with_capacity(inputs.len() + outputs.len() + scalars.len() + extra);
    for nth in 0..inputs.len() {
        param_roles.push(FormalParamRole::DeviceArg(place(nth)?));
    }
    for nth in 0..outputs.len() {
        param_roles.push(FormalParamRole::DeviceRet(place(nth)?));
    }
    for ty in *scalars {
        param_roles.push(if ty.bytes() == 8 { FormalParamRole::ScalarU64 } else { FormalParamRole::ScalarU32 });
    }
    if let Some(gate) = launch.dynamic_work {
        let dyn_arg = place(arg_specs.len())?;
        let dyn_spec = match gate {
            DynamicWorkGate::Header(_) => FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::U8),
                rank: Some(1),
                dims: std::array::from_fn(|dim| {
                    if dim == 0 {
                        DimConstraint::Fixed(DYNAMIC_WORK_HEADER_BYTES as u64)
                    } else {
                        DimConstraint::AnyPos
                    }
                }),
                same_dtype_as_arg: None,
            },
            DynamicWorkGate::Word | DynamicWorkGate::Linear(_) => FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::U32),
                rank: Some(1),
                dims: std::array::from_fn(|dim| if dim == 0 { DimConstraint::Fixed(1) } else { DimConstraint::AnyPos }),
                same_dtype_as_arg: None,
            },
        };
        arg_specs.push(dyn_spec);
        param_roles.push(FormalParamRole::DeviceArg(dyn_arg));
    }
    let alias = |(output, input): &(usize, usize)| -> Result<AliasRule, LoopsError> {
        Ok(AliasRule { arg_index: place(*input)?, ret_index: place(*output)?, required: true })
    };
    let allowed_aliases: Vec<AliasRule> = in_place.iter().map(alias).collect::<Result<_, _>>()?;
    // A raw gated launch promises zero padding. A logically bounded launch
    // promises only the prefix written by active CTAs.
    let zeroed_ret_indices = if launch.dynamic_work.is_some() && !launch.logical_prefix {
        let rets = place(ret_specs.len())?;
        (0..rets)
            .filter(|ret| !allowed_aliases.iter().any(|rule| rule.ret_index == *ret))
            .collect()
    } else {
        initial.iter().copied().map(place).collect::<Result<_, _>>()?
    };
    let abi = FormalKernelAbi {
        scalar_rules: vec![ScalarParamRule::Any; param_roles.len()],
        param_roles,
        tma_expectations: Vec::new(),
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices,
        required_block: [threads as u32, 1, 1],
        required_cluster: [1; 3],
        grid_rules: [GridDimRule::Fixed(grid), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        starts: Default::default(),
        ptx_blake3: [0; 32],
    };
    let plan = loop_isa(facts, &abi, launch.uses_pdl)?;
    emit_checked(emitter, facts, written, abi, plan)
}

fn loop_isa(
    facts: NvidiaTargetFacts, abi: &FormalKernelAbi, uses_pdl: bool,
) -> Result<crate::codegen::legalize::LegalizedIsaPlan, LoopsError> {
    let request = IsaRequest {
        target_sm: facts.target_sm,
        // It says nothing where there are no products.
        mma_dtype: MmaDType::Bf16,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: abi.smem_bytes,
        tmem_columns: 0,
        threads_per_block: abi.required_block[0],
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl,
    };
    legalize_nvidia_request_with_facts(request, facts).map_err(LoopsError::Target)
}

fn emit_checked(
    emitter: Emitter, facts: NvidiaTargetFacts, written: write::Written, abi: FormalKernelAbi,
    plan: crate::codegen::legalize::LegalizedIsaPlan,
) -> Result<GeneratedKernel, EmitError<LoopsError>> {
    let threads = u64::from(abi.required_block[0]);
    let smem_bytes = abi.smem_bytes;
    // Programs have many of these, and in a profile each is told by its name.
    let statements = written.body.map_err(EmitError::Internal)?;
    let mut hash = blake3::Hasher::new();
    let mut line = String::new();
    for stmt in &statements {
        use std::fmt::Write;
        line.clear();
        writeln!(&mut line, "{stmt}").unwrap();
        hash.update(line.as_bytes());
    }
    let digest = hash.finalize().to_hex();
    let kind = if emitter == Emitter::Sort { "sort" } else { "loops" };
    let turns = written.turns;
    let mut body = PtxBody::from(statements);
    // The grid fits u32 and the parts occur in thread order. Several
    // short folds can therefore share a single probe.
    body.samples.fold_blocks = written.fold_edges.into_iter().map(|thread| (thread / threads) as u32).collect();
    body.samples.fold_blocks.dedup();
    let params = written
        .params
        .into_iter()
        .zip(&abi.param_roles)
        .map(|(name, role)| {
            let ty = match role {
                FormalParamRole::ScalarU32 => PtxType::U32,
                _ => PtxType::U64,
            };
            PtxParam { name, kind: PtxParamKind::Scalar(ty) }
        })
        .collect();
    let kernel = PtxKernel {
        name: format!("rime_{kind}_{}", &digest[..16]),
        params,
        directives: KernelDirectives { reqntid: Some([threads as u32, 1, 1]), ..KernelDirectives::default() },
        extern_shared_sym: (smem_bytes > 0).then(|| sort::SHARED.into()),
        reg_decls: written.registers,
        body,
    };
    certify_kernel_turning(emitter, facts, plan, 0, kernel, abi, turns)
}

impl Buffer {
    /// What a launch is given for it.
    pub fn contract(&self) -> BufferContract {
        let dims = std::array::from_fn(|dim| if dim == 0 { self.count } else { 0 });
        BufferContract { dtype: self.ty.storage(), rank: 1, dims }
    }
}

#[cfg(test)]
mod tests;
