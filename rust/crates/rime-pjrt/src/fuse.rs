//! Turns operations that Rime has no kernel for into loops over elements, as few as there need to be.
//!
//! An operation is computed where its result is used, inside the loop of whoever uses it, if that computes no element
//! more often than a loop of its own would. Then nothing in between is ever in memory. A loop starts from what has to
//! be: a result, what a kernel or another loop reads, and what more than one loop would compute.
//!
//! This goes from the last operation to the first. Each loop asks for elements of values by their index, and an
//! operation that joins it asks for the elements of its operands that those come from. By the time an operation is
//! looked at, everything that uses it has asked.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use rime_ptx::codegen::abi::CUDA_MAX_GRID_X;
use rime_ptx::codegen::loops::{Parallelism, fits_buffer_abi};
use rime_xla::loops::{
    self, BLOCK, Buffer, Fold, Index, Loops, MOST_BUFFERS, Part, Phases, Sort, Store, Ty, has_binary,
    has_unary,
};

use crate::frames::{Doing, Frame, Turns, Work};
use crate::kernel::{Kernel, KernelCost, on_tensor_cores};
use crate::number::Element;
use crate::program::{
    Binary, Compare, Dot, Gather, Literal, Node, Op, Program, RematState, Scatter, Shape, Space, Unary, Value,
    is_worth_nothing, nothing,
};

/// Turns of a per-thread fold that cost about as much as launching one more kernel.
const FOLD: u64 = 1024;

/// Turns per thread of a warp-shared fold (`lanes == WARP`, so `WARP_FOLD * WARP == 4096` elements
/// per warp) above which an under-occupied fold splits to fill idle SMs (e.g. `[16, 32768]` vocab
/// reductions on a 132-SM GPU instead of leaving 98% of SMs idle).
const WARP_FOLD: u64 = 128;

/// Threads of a warp, which can share a fold.
const WARP: u64 = 32;

/// Shared cooperative fold eligibility and unsplit turn limit for `(count, steps, shared_extent)`
/// on `parallel`, used by `Pass::fold_plan`/`Pass::shared`, `Fuser::fuse_fold_into_consumers`,
/// and `frames::device_rewrite_targets`.
///
/// A single warp (`32` threads) handles up to `alone.max(WARP_FOLD) * WARP` elements per row.
/// Once `steps` fills at least one `BLOCK`-thread CTA per SM (`steps >= parallel.multiprocessors()`)
/// and the longest `Part::simplify`-coalesced fold axis `shared_extent` is wide enough that
/// `loops/write.rs::plan_block_fold` actually emits a CTA-wide block fold across every dtype
/// (`>= BLOCK * 16 == 4096`), CTA-wide block-cooperative folds (`BLOCK = 256` threads = 8 warps)
/// scale unsplit capacity 8× without starving SMs.
pub(crate) fn warp_fold_unsplit_limit(
    parallel: Parallelism,
    count: u64,
    steps: u64,
    shared_extent: u64,
) -> Option<u64> {
    let fits_grid = steps
        .checked_mul(WARP)
        .is_some_and(|threads| threads.div_ceil(BLOCK) <= u64::from(CUDA_MAX_GRID_X));
    if count < WARP || !fits_grid {
        return None;
    }
    let alone = count.saturating_mul(steps).div_ceil(parallel.resident);
    let block_eligible = shared_extent >= BLOCK * 16
        && steps <= u64::from(CUDA_MAX_GRID_X)
        && steps >= u64::from(parallel.multiprocessors().max(1));
    let group = if block_eligible { BLOCK } else { WARP };
    Some(alone.max(WARP_FOLD) * group)
}

/// Byte identity is shared by fusion, placement and liveness. A view has a different shape
/// and starts at a possibly different address, but waits for the same producer.
#[derive(Default)]
pub(crate) struct Views {
    /// Values that have the same bytes as others, and are not computed.
    pub(crate) same: HashMap<Value, Value>,
    /// Values that are bytes of others from the byte after their value, and are not computed: of `viewable`, or of a
    /// version of one that a run makes in place.
    pub(crate) within: HashMap<Value, (Value, u64)>,
}

pub(crate) struct Fuser<'p> {
    pub(crate) program: &'p mut Program,
    pub(crate) parallel: Parallelism,
    pub(crate) views: Views,
    pub(crate) constants: HashMap<Value, i128>,
    /// Values in the device's memory all a run long, so that what is side by side in them may be read there: the
    /// arguments in the device's memory.
    pub(crate) viewable: &'p HashSet<Value>,
    /// What each value that is made in the place of another is made in the place of: an update's result, of what it
    /// updates.
    pub(crate) updated: HashMap<Value, Value>,
    /// Operations that no loop computes.
    pub(crate) refused: BTreeSet<String>,
    /// Values in the host's memory (`spaces`).
    pub(crate) hosted: &'p HashSet<Value>,
    /// Scan results whose stores replace every row before the first read.
    pub(crate) fresh: &'p mut HashMap<Value, Value>,
    /// Winning `TileLoop` partition map (`value -> winning_group_id`) from `fusion::partition_unified`
    /// so `Pass` and `fuse_fold_into_consumers` never let foreign consumers steal or split a winning cluster.
    pub(crate) winning_group_of: &'p HashMap<Value, usize>,
}

/// Shared donation-alias derivation for `Op::While` loop bodies, used identically by
/// `fusion::partition_unified` (proposal) and `Fuser::frame_in` (lowering).
pub(crate) fn loop_aliases_of(program: &Program, args: &[Value], results: &[Value]) -> Vec<(Value, Value)> {
    args.iter()
        .zip(results)
        .filter(|&(&arg, &res)| program.values[arg].bytes() == program.values[res].bytes())
        .map(|(&arg, &res)| (res, arg))
        .collect()
}

/// An element of a value, by its index.
type At = (Value, Vec<Index>);

/// The element of each input of a fold, by the counters of the loop it is in and its own.
type Place<'a> = dyn Fn(&[Index], &[Index]) -> Vec<Vec<Index>> + 'a;

/// Loops that become one kernel.
#[derive(Clone)]
struct Group {
    parts: Vec<Open>,
    results: Vec<Value>,
    /// What its result is an update of.
    updates: Option<Value>,
    /// The values its parts ask for, but for those they compute.
    asks: BTreeSet<Value>,
    /// FLOP accounting for `Op::Dot`s folded into this loop group.
    folded: KernelCost,
}

/// A loop that others may still join.
#[derive(Clone, Default)]
struct Open {
    dims: Vec<u64>,
    fold: Option<OpenFold>,
    /// How it computes elements. What is not here, it loads.
    known: HashMap<At, Made>,
    /// The starts its indices name.
    starts: Vec<(Start, u64)>,
    stores: Vec<Put>,
}

/// What a part folds: over dimensions of these extents, from what it starts from, to what each is after one more, and
/// what two threads' shares of it make, where a warp's threads share it ([`loops::Fold::joined`]); and the dimensions
/// each step goes over after it ([`loops::Fold::then`]).
#[derive(Clone)]
struct OpenFold {
    dims: Vec<u64>,
    inits: Vec<At>,
    next: Vec<At>,
    joined: Vec<At>,
    then: Vec<u64>,
    stages: Vec<usize>,
}

/// An element that goes into a result.
#[derive(Clone)]
struct Put {
    /// The number of the result, and where in it.
    result: usize,
    at: Index,
    of: At,
    /// The starts that have to be inside as they are, or it goes nowhere.
    inside: Vec<usize>,
    /// What it is combined with what is there by, if it does not take its place.
    by: Option<loops::Binary>,
    unique: bool,
}

/// How an element is computed.
#[derive(Clone)]
enum Made {
    /// It is another.
    Same(At),
    /// By an operation on others.
    Op(Op, Vec<At>),
    Count(Index),
    /// What fold number this holds.
    Held(usize),
    /// What another thread's share of the fold holds of that number.
    Beside(usize),
    /// The first where all of these are inside, else the second.
    Inside(Vec<Inside>, At, At),
}

/// A step of a padded dimension, which is inside where `at - low` is a multiple of `by` below `size` of them.
#[derive(Clone)]
struct Inside {
    at: Index,
    low: i64,
    by: u64,
    size: u64,
}

/// Where a slice starts, before it is moved to be inside.
#[derive(Clone)]
enum Start {
    Element(At),
    Padded(Inside),
}

/// A reduction as a fold: over the dimensions `dims` of its inputs, of extents `input`, for each of those `kept`.
struct Reduction {
    folding: Folding,
    kept: Vec<usize>,
    dims: Vec<usize>,
    input: Vec<u64>,
    /// How many inputs it has, which is how many results.
    inputs: usize,
}

/// Single-output `Op::Reduce` provenance for checking actual `fold_plan` eligibility on
/// elementwise fold epilogues (`rsqrt(sum(x^2)/N + eps)`).
#[derive(Clone)]
struct ReduceSource {
    result: Value,
    input: Value,
    init: Value,
    kept: Vec<usize>,
    dims: Vec<usize>,
    over: Vec<u64>,
    input_rank: usize,
    /// Intermediate values from `result` up to (not including) the current node that must all
    /// inline without materializing.
    path: Vec<Value>,
    /// Non-path operand values read by intermediates along `path`.
    extra_operands: Vec<Value>,
}

impl Reduction {
    /// The extents of the inputs' dimensions `dims`.
    fn size(&self, dims: &[usize]) -> Vec<u64> {
        dims.iter().map(|dim| self.input[*dim]).collect()
    }

    fn place_one(rank: usize, kept: &[usize], dims: &[usize], at: &[Index], turn: &[Index]) -> Vec<Index> {
        let mut own = vec![Index::default(); rank];
        kept.iter().zip(at).chain(dims.iter().zip(turn)).for_each(|(dim, at)| own[*dim].clone_from(at));
        own
    }

    /// Where the element of each input is, by the counters of its loop, `at`, and of its fold, `turn`.
    fn place(&self, at: &[Index], turn: &[Index]) -> Vec<Vec<Index>> {
        vec![Self::place_one(self.input.len(), &self.kept, &self.dims, at, turn); self.inputs]
    }
}

/// What a node that folds is: its body, what it folds and from what, the extents it folds over, and where the element
/// of each input is, by the counters of its loop and of its fold. A product starts from a zero that `zero` makes.
struct Folds {
    folding: Folding,
    inputs: Vec<Value>,
    inits: Vec<Value>,
    over: Vec<u64>,
    place: Box<Place<'static>>,
    zero: Option<Node>,
}

/// A split run repeats the same length for consecutive partial sums.
/// The last run may include the leftover elements of a prefetch group.
struct SplitFold {
    across: bool,
    runs: [(u64, u64); 3],
}

struct FoldPlan {
    shared: bool,
    limit: u64,
    split: Option<SplitFold>,
}

struct FoldWithinPart {
    rows: usize,
    own: Vec<u64>,
    then: Vec<u64>,
    steps: u64,
    shared: bool,
}

/// Neutralized partial fold state for parallel (warp-shared or multi-stage split) reductions with
/// non-neutral `Add`/`Multiply`/`Xor` initializers.
struct NeutralizedFold {
    inits: Vec<Value>,
    out: Vec<Value>,
    nodes: Vec<Node>,
    asked_inits: Vec<Value>,
}

/// A fold's body, all of it on scalars.
#[derive(Clone)]
struct Folding {
    held: Vec<Value>,
    /// One more element of each input.
    each: Vec<Value>,
    nodes: Vec<Node>,
    next: Vec<Value>,
    /// What is stored in the end.
    out: Vec<Value>,
}

const fn ty(element: Element) -> Option<Ty> {
    Some(match element {
        Element::Pred => Ty::Pred,
        Element::S8 => Ty::S8,
        Element::S16 => Ty::S16,
        Element::S32 => Ty::S32,
        Element::S64 => Ty::S64,
        Element::U8 => Ty::U8,
        Element::U16 => Ty::U16,
        Element::U32 => Ty::U32,
        Element::U64 => Ty::U64,
        Element::F4E2M1FN => Ty::E2m1,
        Element::F16 => Ty::F16,
        Element::Bf16 => Ty::Bf16,
        Element::F32 => Ty::F32,
        Element::F64 => Ty::F64,
        _ => return None,
    })
}

/// What elements that are only moved are held as: a type of their size.
pub(crate) const fn stored(element: Element) -> Option<Ty> {
    match (ty(element), element.bytes()) {
        (Some(ty), _) => Some(ty),
        (None, 1) => Some(Ty::U8),
        (None, 8) => Some(Ty::U64),
        _ => None,
    }
}

/// Whether `node` computes a supported scalar or tensor loop operation over `values` and `bodies`.
fn node_fits(values: &[Shape], bodies: &[crate::program::Body], node: &Node, half_adds: bool) -> bool {
    let of = |nth: usize| node.operands.get(nth).and_then(|value| ty(values[*value].element));
    let moves = matches!(
        node.op,
        Op::Select
            | Op::Pad { .. }
            | Op::Concatenate { .. }
            | Op::DynamicUpdateSlice
            | Op::Gather(_)
            | Op::Scatter(Scatter { by: None, .. })
            | Op::Merge { .. }
            | Op::Barrier
    )
        || is_free(&node.op) && !matches!(node.op, Op::Convert | Op::Iota { .. });
    let known = if moves { stored } else { ty };
    let mut vals = node.operands.iter().chain(&node.results);
    vals.all(|value| known(values[*value].element).is_some())
        && match &node.op {
            Op::Unary(op) => unary(*op).zip(of(0)).is_some_and(|(op, ty)| has_unary(op, ty)),
            Op::Binary(op) => binary(*op).zip(of(0)).is_some_and(|(op, ty)| has_binary(op, ty)),
            Op::Reduce { body, .. } => {
                bodies[*body].nodes.iter().all(|node| node_fits(values, bodies, node, half_adds))
            }
            Op::Merge { body, .. } => {
                let b = &bodies[*body];
                scalar_comparator_fits(values, bodies, &b.args, &b.nodes, &b.results)
            }
            // Starts are not only moved.
            Op::DynamicSlice | Op::Gather(_) => (1..node.operands.len()).all(|nth| of(nth).is_some()),
            Op::DynamicUpdateSlice => (2..node.operands.len()).all(|nth| of(nth).is_some()),
            Op::Scatter(Scatter { by, unique, .. }) => {
                let has = |by: Binary| {
                    binary(by)
                        .zip(of(0))
                        .is_some_and(|(by, ty)| Store::can_combine_for(by, ty, *unique, half_adds))
                };
                of(1).is_some() && by.is_none_or(has)
            }
            Op::While { .. }
            | Op::Case { .. }
            | Op::Constrain(_)
            | Op::PropagationBarrier { .. }
            | Op::Exchange(_)
            | Op::Manual { .. }
            | Op::PartitionId
            | Op::ReplicaId
            | Op::DynamicDim { .. }
            | Op::After
            | Op::Send { .. }
            | Op::Recv { .. }
            | Op::CustomCall(_)
            // Others stand for these here (`composed::for_kernels`).
            | Op::Order(_)
            | Op::Sort { .. }
            | Op::Unknown(_) => false,
            _ => true,
        }
}

/// Admission predicate shared between `Fuser::fits` (`Op::Merge`) and `sort_comparator`:
/// comparator arguments and result are 0-D scalars, and every intermediate is a supported
/// single-element (`count == 1`) op or singleton view (`Reshape`/`Broadcast`/`Transpose`/`Slice`/
/// `Reverse`/`Place`). Multi-element intermediates are refused cleanly.
fn scalar_comparator_fits(
    values: &[Shape],
    bodies: &[crate::program::Body],
    args: &[Value],
    nodes: &[Node],
    results: &[Value],
) -> bool {
    let is_scalar = |n: &Node| {
        n.captures.is_empty()
            && n.operands.iter().chain(&n.results).all(|&v| values[v].count() == 1)
            && !matches!(
                n.op,
                Op::Iota { .. }
                    | Op::Reduce { .. }
                    | Op::Merge { .. }
                    | Op::Dot(_)
                    | Op::Grouped(_)
                    | Op::Scatter(_)
                    | Op::DynamicUpdateSlice
                    | Op::DynamicSlice
                    | Op::Gather(_)
                    | Op::Pad { .. }
                    | Op::Concatenate { .. }
                    | Op::Composite(_)
            )
            && node_fits(values, bodies, n, false)
    };
    results.len() == 1
        && args
            .iter()
            .chain(results)
            .all(|&v| values[v].dims.is_empty() && stored(values[v].element).is_some())
        && nodes.iter().all(is_scalar)
}

fn scalars_into(values: &[Shape], part: &mut Open, nodes: &[Node]) {
    for node in nodes {
        if matches!(node.op, Op::Barrier) {
            for (&operand, &result) in node.operands.iter().zip(&node.results) {
                part.known.insert((result, Vec::new()), Made::Same((operand, Vec::new())));
            }
            continue;
        }
        // Normalize one-element shape/view wrappers (e.g. `[] -> [1]` reshape/broadcast/slice)
        // to the same scalar lookup key `Vec::new()` before lowering.
        if let (&[src], &[dst]) = (&node.operands[..], &node.results[..])
            && matches!(
                node.op,
                Op::Reshape
                    | Op::Broadcast { .. }
                    | Op::Transpose { .. }
                    | Op::Slice { .. }
                    | Op::Reverse { .. }
                    | Op::Place(_)
            )
            && values[src].count() == 1
            && values[dst].count() == 1
            && values[src].element == values[dst].element
        {
            part.known.insert((dst, Vec::new()), Made::Same((src, Vec::new())));
            continue;
        }
        let operands: Vec<Shape> = node.operands.iter().map(|&v| values[v].clone()).collect();
        part.compute(node, Vec::new(), &operands, &values[node.results[0]]);
    }
}

/// Lowers a scalar comparator body (such as `Op::Sort`/`Op::Merge`'s `less` body) into its 1-part
/// `loops::Loops` form, shared between `composed::sort` pass planning and `Fuser::sort` emission.
pub(crate) fn sort_comparator(
    values: &[Shape],
    bodies: &[crate::program::Body],
    constants: &HashMap<Value, i128>,
    args: &[Value],
    nodes: &[Node],
    results: &[Value],
) -> Option<Loops> {
    if !scalar_comparator_fits(values, bodies, args, nodes, results) {
        return None;
    }
    let to_buf = |&v: &Value| stored(values[v].element).map(|ty| Buffer { ty, count: values[v].count() as u64 });
    let inputs: Vec<Buffer> = args.iter().map(to_buf).collect::<Option<_>>()?;
    let outputs: Vec<Buffer> = results.iter().map(to_buf).collect::<Option<_>>()?;
    let mut part = Open::over(&[]);
    scalars_into(values, &mut part, nodes);
    part.put(0, Index::default(), (results[0], Vec::new()));
    let mut writer = Writer { values, constants, inputs: args.to_vec() };
    let parts = vec![writer.part(part)];
    Some(Loops { inputs, outputs, parts, in_place: Vec::new(), scalars: Vec::new() })
}

const fn unary(op: Unary) -> Option<loops::Unary> {
    Some(match op {
        Unary::Abs => loops::Unary::Abs,
        Unary::Cbrt => loops::Unary::Cbrt,
        Unary::Ceil => loops::Unary::Ceil,
        Unary::Cosine => loops::Unary::Cosine,
        Unary::Exp => loops::Unary::Exp,
        Unary::ExpMinusOne => loops::Unary::ExpMinusOne,
        Unary::Exp2 => loops::Unary::Exp2,
        Unary::Log2 => loops::Unary::Log2,
        Unary::Floor => loops::Unary::Floor,
        Unary::IsFinite => loops::Unary::IsFinite,
        Unary::LeadingZeros => loops::Unary::LeadingZeros,
        Unary::Log => loops::Unary::Log,
        Unary::LogPlusOne => loops::Unary::LogPlusOne,
        Unary::Logistic => loops::Unary::Logistic,
        Unary::Negate => loops::Unary::Negate,
        Unary::Not => loops::Unary::Not,
        Unary::Popcnt => loops::Unary::Popcnt,
        Unary::RoundAwayFromZero => loops::Unary::RoundAwayFromZero,
        Unary::RoundEven => loops::Unary::RoundEven,
        Unary::Rsqrt => loops::Unary::Rsqrt,
        Unary::Sign => loops::Unary::Sign,
        Unary::Sine => loops::Unary::Sine,
        Unary::Sqrt => loops::Unary::Sqrt,
        Unary::Tan => loops::Unary::Tan,
        Unary::Tanh => loops::Unary::Tanh,
        Unary::Imag | Unary::Real => return None,
    })
}

const fn binary(op: Binary) -> Option<loops::Binary> {
    Some(match op {
        Binary::Add => loops::Binary::Add,
        Binary::And => loops::Binary::And,
        Binary::Atan2 => loops::Binary::Atan2,
        Binary::Divide => loops::Binary::Divide,
        Binary::Maximum => loops::Binary::Maximum,
        Binary::Minimum => loops::Binary::Minimum,
        Binary::Multiply => loops::Binary::Multiply,
        Binary::Or => loops::Binary::Or,
        Binary::Power => loops::Binary::Power,
        Binary::Remainder => loops::Binary::Remainder,
        Binary::ShiftLeft => loops::Binary::ShiftLeft,
        Binary::ShiftRightArithmetic => loops::Binary::ShiftRightArithmetic,
        Binary::ShiftRightLogical => loops::Binary::ShiftRightLogical,
        Binary::Subtract => loops::Binary::Subtract,
        Binary::Xor => loops::Binary::Xor,
        Binary::Complex => return None,
    })
}

const fn compare(op: Compare) -> loops::Compare {
    match op {
        Compare::Eq => loops::Compare::Eq,
        Compare::Ne => loops::Compare::Ne,
        Compare::Ge => loops::Compare::Ge,
        Compare::Gt => loops::Compare::Gt,
        Compare::Le => loops::Compare::Le,
        Compare::Lt => loops::Compare::Lt,
    }
}

/// Whether `op` takes an element from elsewhere, or none, and so costs nothing to compute twice.
const fn is_free(op: &Op) -> bool {
    matches!(
        op,
        Op::Constant(_)
            | Op::Iota { .. }
            | Op::Broadcast { .. }
            | Op::Reshape
            | Op::Transpose { .. }
            | Op::Slice { .. }
            | Op::Reverse { .. }
            | Op::DynamicSlice
            | Op::Convert
            | Op::Bitcast
            | Op::Place(_)
    )
}

/// Whether `op`, making elements of `element`, executes a special-function or short
/// transcendental instruction (`Divide`, `Exp`, `Exp2`, `Log`, `Log2`, `Logistic`, `Tanh`,
/// `Sqrt`, `Rsqrt`, `Sine`, `Cosine` on 16/32-bit floats) whose evaluation fuses only across
/// bijective consumers or hoistable unsplit fold epilogues, never amplifying over broadcasts.
const fn is_sfu(op: &Op, element: Element) -> bool {
    matches!(
        (op, element),
        (
            Op::Binary(Binary::Divide)
                | Op::Unary(
                    Unary::Exp
                        | Unary::Exp2
                        | Unary::Log
                        | Unary::Log2
                        | Unary::Logistic
                        | Unary::Tanh
                        | Unary::Sqrt
                        | Unary::Rsqrt
                        | Unary::Sine
                        | Unary::Cosine
                ),
            Element::F32 | Element::F16 | Element::Bf16,
        )
    )
}

/// Whether `op` computes an element in a few non-SFU ALU instructions (strictly disjoint from
/// [`is_sfu`]).
const fn is_cheap(op: &Op) -> bool {
    match op {
        Op::Binary(op) => !matches!(op, Binary::Divide | Binary::Remainder | Binary::Power | Binary::Atan2),
        Op::Unary(op) => matches!(
            op,
            Unary::Abs
                | Unary::Ceil
                | Unary::Floor
                | Unary::IsFinite
                | Unary::LeadingZeros
                | Unary::Negate
                | Unary::Not
                | Unary::Popcnt
                | Unary::RoundAwayFromZero
                | Unary::RoundEven
                | Unary::Sign
        ),
        // A pad picks an element or what it pads with, as a select does.
        Op::Compare(_) | Op::Order(_) | Op::Select | Op::Clamp | Op::Fma | Op::Pad { .. } => true,
        _ => false,
    }
}

/// Whether `op` computes each output element strictly at the identical element coordinates of its
/// operands (never reversing, transposing, slicing, shifting, or gathering across positions).
const fn preserves_element_index(op: &Op) -> bool {
    matches!(
        op,
        Op::Constant(_)
            | Op::Iota { .. }
            | Op::Convert
            | Op::Bitcast
            | Op::Unary(_)
            | Op::Binary(_)
            | Op::Compare(_)
            | Op::Order(_)
            | Op::Select
            | Op::Clamp
            | Op::Fma
    )
}

/// Whether `op` is only ever where a loop starts.
const fn is_root(op: &Op) -> bool {
    matches!(op, Op::Reduce { .. } | Op::Dot(_) | Op::Concatenate { .. } | Op::DynamicUpdateSlice | Op::Scatter(_))
}

/// Each dimension's own counter.
fn counters(rank: usize) -> Vec<Index> {
    (0..rank).map(Index::dim).collect()
}

impl Open {
    fn over(dims: &[u64]) -> Self {
        Self { dims: dims.to_vec(), ..Self::default() }
    }

    fn put(&mut self, result: usize, at: Index, of: At) {
        self.stores.push(Put { result, at, of, inside: Vec::new(), by: None, unique: false });
    }

    /// Longest `Part::simplify`-coalesced fold axis extent of this open part, matching
    /// `Pass::fold_plan` and `loops/write.rs::plan_block_fold`.
    fn fold_shared_extent(&self, shapes: &[Shape]) -> u64 {
        let Some(ofold) = &self.fold else {
            return 0;
        };
        if ofold.dims.len() == 1 {
            return ofold.dims[0];
        }
        let mut addrs: Vec<Index> = Vec::new();
        let mut seen: HashSet<&At> = HashSet::new();
        let mut stack: Vec<&At> = ofold.next.iter().collect();
        for (start, _) in &self.starts {
            match start {
                Start::Element(at) => stack.push(at),
                Start::Padded(inside) => addrs.push(inside.at.clone()),
            }
        }
        while let Some(at) = stack.pop() {
            if !seen.insert(at) {
                continue;
            }
            match self.known.get(at) {
                Some(Made::Same(inner)) => stack.push(inner),
                Some(Made::Op(_, args)) => stack.extend(args.iter()),
                Some(Made::Inside(insides, yes, no)) => {
                    addrs.extend(insides.iter().map(|inside| inside.at.clone()));
                    stack.push(yes);
                    stack.push(no);
                }
                Some(Made::Count(idx)) => addrs.push(idx.clone()),
                Some(Made::Held(_) | Made::Beside(_)) => {}
                None => addrs.push(Index::ravel(&at.1, &shapes[at.0].dims)),
            }
        }
        Index::shared_fold_extent(self.dims.len(), &ofold.dims, &addrs).map_or(0, |(_, w)| w)
    }

    fn extents(&self) -> Vec<u64> {
        let fold = self.fold.iter().flat_map(|fold| fold.dims.iter().chain(&fold.then));
        self.dims.iter().chain(fold).copied().collect()
    }

    /// The turns of all of its threads: of each step's fold, and of what it goes over after it.
    fn steps(&self) -> u64 {
        let own: u64 = self.dims.iter().product();
        let turns = self.fold.as_ref().map_or(1, |fold| {
            let after: u64 = if fold.then.is_empty() { 0 } else { fold.then.iter().product() };
            fold.dims.iter().product::<u64>().saturating_add(after)
        });
        own.saturating_mul(turns)
    }

    /// The counters that `at` moves with, through the starts it names too.
    fn moved_by(&self, at: &[Index]) -> BTreeSet<usize> {
        let (mut dims, mut seen) = (BTreeSet::new(), BTreeSet::new());
        let mut left = at.to_vec();
        while let Some(index) = left.pop() {
            dims.extend(index.counters());
            for start in index.starts().into_iter().filter(|start| seen.insert(*start)) {
                match &self.starts[start].0 {
                    Start::Element((_, at)) => left.extend(at.iter().cloned()),
                    Start::Padded(inside) => left.push(inside.at.clone()),
                }
            }
        }
        dims
    }

    fn map_indices(&mut self, index: &impl Fn(&Index) -> Index) {
        let place = |(value, at): &At| (*value, at.iter().map(index).collect::<Vec<_>>());
        let inside = |Inside { at, low, by, size }: &Inside| Inside { at: index(at), low: *low, by: *by, size: *size };
        let made = |made: Made| match made {
            Made::Same(at) => Made::Same(place(&at)),
            Made::Op(op, of) => Made::Op(op, of.iter().map(place).collect()),
            Made::Count(at) => Made::Count(index(&at)),
            Made::Inside(insides, then, otherwise) => {
                Made::Inside(insides.iter().map(inside).collect(), place(&then), place(&otherwise))
            }
            held @ (Made::Held(_) | Made::Beside(_)) => held,
        };
        let mut remapped = HashMap::with_capacity(self.known.len());
        for (at, how) in std::mem::take(&mut self.known) {
            remapped.entry(place(&at)).or_insert_with(|| made(how));
        }
        self.known = remapped;
        for (start, _) in &mut self.starts {
            *start = match start {
                Start::Element(at) => Start::Element(place(at)),
                Start::Padded(padded) => Start::Padded(inside(padded)),
            };
        }
        for put in &mut self.stores {
            (put.at, put.of) = (index(&put.at), place(&put.of));
        }
        if let Some(fold) = &mut self.fold {
            fold.inits = fold.inits.iter().map(&place).collect();
            fold.next = fold.next.iter().map(&place).collect();
            fold.joined = fold.joined.iter().map(&place).collect();
        }
    }

    /// Itself with each counter the one `to` says.
    fn renumber(&mut self, to: &impl Fn(usize) -> usize) {
        self.map_indices(&|at| at.with_counters(to));
    }

    /// Shifts every `Made::Held`/`Made::Beside` accumulator index in `self.known` by `offset`.
    fn shift_held(&mut self, offset: usize) {
        if offset == 0 {
            return;
        }
        for made in self.known.values_mut() {
            match made {
                Made::Held(h) | Made::Beside(h) => *h += offset,
                _ => {}
            }
        }
    }

    /// Rewrites every value ID listed in `map` across `known`, `starts`, `stores`, and `fold`
    /// (used to freshen colliding body-private scalar IDs when chaining two fold parts).
    fn remap_values(&mut self, map: &HashMap<Value, Value>) {
        if map.is_empty() {
            return;
        }
        let place = |(value, at): &At| (*map.get(value).unwrap_or(value), at.clone());
        let made = |made: Made| match made {
            Made::Same(at) => Made::Same(place(&at)),
            Made::Op(op, of) => Made::Op(op, of.iter().map(place).collect()),
            Made::Inside(insides, then, otherwise) => Made::Inside(insides, place(&then), place(&otherwise)),
            other @ (Made::Count(_) | Made::Held(_) | Made::Beside(_)) => other,
        };
        let mut remapped = HashMap::with_capacity(self.known.len());
        for (at, how) in std::mem::take(&mut self.known) {
            remapped.insert(place(&at), made(how));
        }
        self.known = remapped;
        for (start, _) in &mut self.starts {
            if let Start::Element(at) = start {
                *at = place(at);
            }
        }
        for put in &mut self.stores {
            put.of = place(&put.of);
        }
        if let Some(fold) = &mut self.fold {
            fold.inits = fold.inits.iter().map(place).collect();
            fold.next = fold.next.iter().map(place).collect();
            fold.joined = fold.joined.iter().map(place).collect();
        }
    }

    /// Shifts every `Start` table index in this part (including any fold and store predicates) by `shift`.
    fn shift_starts(&mut self, shift: usize) {
        if shift == 0 {
            return;
        }
        let shift_idx = |at: &Index| at.with_starts(&|s| s + shift);
        self.map_indices(&shift_idx);
        for put in &mut self.stores {
            for start in &mut put.inside {
                *start += shift;
            }
        }
    }

    /// Whether `self` is a single-store pure linear copy reading `expected` (through any chain of
    /// `Made::Same` redirects) with no guards, atomics, or fold.
    fn is_pure_linear_copy_of(&self, expected: &At, of: &Shape) -> bool {
        if self.stores.len() != 1 || self.fold.is_some() || !Pass::is_bijective_grid(self, &expected.1, of) {
            return false;
        }
        let put = &self.stores[0];
        let linear = Index::ravel(&counters(self.dims.len()), &self.dims).over(&self.dims);
        if !put.inside.is_empty() || put.by.is_some() || put.at.over(&self.dims) != linear {
            return false;
        }
        let mut cur = &put.of;
        while let Some(Made::Same(next)) = self.known.get(cur) {
            cur = next;
        }
        cur.0 == expected.0
            && cur.1.len() == expected.1.len()
            && cur
                .1
                .iter()
                .zip(&expected.1)
                .all(|(a, b)| a.over(&self.dims) == b.over(&self.dims))
    }

    /// Checks that a non-folding `Open` part only references values in `targets` at indices
    /// equivalent (over `self.dims`) to `expected` using only the first `use_rows` counters,
    /// collecting every distinct `(value, at)` key referenced so a merged fold part can bind each
    /// exact lookup key.
    fn collect_target_refs(
        &self,
        targets: &HashSet<Value>,
        expected: &[Index],
        use_rows: usize,
    ) -> Option<Vec<At>> {
        if self.known.keys().any(|(val, _)| targets.contains(val)) {
            return None;
        }
        let rows = expected.len();
        let mut refs: Vec<At> = Vec::new();
        let mut visit = |(val, at): &At| -> bool {
            if !targets.contains(val) {
                return true;
            }
            if at.len() != rows
                || !at.iter().zip(expected).all(|(a, e)| {
                    a.starts().is_empty()
                        && a.counters().into_iter().all(|d| d < use_rows)
                        && a.over(&self.dims) == *e
                })
            {
                return false;
            }
            let key = (*val, at.clone());
            if !refs.contains(&key) {
                refs.push(key);
            }
            true
        };
        for made in self.known.values() {
            let ok = match made {
                Made::Same(at) => visit(at),
                Made::Op(_, args) => args.iter().all(&mut visit),
                Made::Inside(_, yes, no) => visit(yes) && visit(no),
                Made::Count(_) | Made::Held(_) | Made::Beside(_) => true,
            };
            if !ok {
                return None;
            }
        }
        for (start, _) in &self.starts {
            if let Start::Element(at) = start && !visit(at) {
                return None;
            }
        }
        for put in &self.stores {
            if !visit(&put.of) {
                return None;
            }
        }
        if let Some(fold) = &self.fold
            && !fold.inits.iter().chain(&fold.next).chain(&fold.joined).all(&mut visit)
        {
            return None;
        }
        Some(refs)
    }

    /// Whether any `At` in `roots` transitively references a value in `targets` through
    /// `self.known` or `self.starts`.
    fn reaches_any(&self, roots: &[At], targets: &HashSet<Value>) -> bool {
        let mut seen: HashSet<At> = HashSet::new();
        let mut seen_starts: HashSet<usize> = HashSet::new();
        let mut stack: Vec<At> = roots.to_vec();
        let push_starts = |idx: &Index, stack: &mut Vec<At>, seen_starts: &mut HashSet<usize>| {
            let mut s_stack = idx.starts();
            while let Some(s) = s_stack.pop() {
                if !seen_starts.insert(s) {
                    continue;
                }
                match &self.starts[s].0 {
                    Start::Element(at) => stack.push(at.clone()),
                    Start::Padded(inside) => s_stack.extend(inside.at.starts()),
                }
            }
        };
        while let Some(at) = stack.pop() {
            if targets.contains(&at.0) {
                return true;
            }
            if !seen.insert(at.clone()) {
                continue;
            }
            for ix in &at.1 {
                push_starts(ix, &mut stack, &mut seen_starts);
            }
            match self.known.get(&at) {
                Some(Made::Same(from)) => stack.push(from.clone()),
                Some(Made::Op(_, args)) => stack.extend(args.iter().cloned()),
                Some(Made::Count(idx)) => push_starts(idx, &mut stack, &mut seen_starts),
                Some(Made::Inside(insides, yes, no)) => {
                    for inside in insides {
                        push_starts(&inside.at, &mut stack, &mut seen_starts);
                    }
                    stack.push(yes.clone());
                    stack.push(no.clone());
                }
                Some(Made::Held(_) | Made::Beside(_)) | None => {}
            }
        }
        false
    }

    /// Sub-part restricting own counter `axis` (`axis < self.dims.len()`) of `Open` to `[shift, shift + size)`.
    fn split_along(&self, axis: usize, shift: u64, size: u64) -> Self {
        let mut sub = self.clone();
        sub.dims[axis] = size;
        let extents = sub.extents();
        let shifted = Index::dim(axis).plus(&Index::constant(shift as i64));
        sub.map_indices(&|at| {
            at.with_dims(&|d| if d == axis { shifted.clone() } else { Index::dim(d) }, &extents)
        });
        sub
    }

    /// Where a slice of `size` starts in a dimension of `whole`.
    fn start(&mut self, of: Start, most: u64) -> Index {
        self.starts.push((of, most));
        Index::start(self.starts.len() - 1, most)
    }

    /// Computes the element of a result of `node` at `at`, of operands of the shapes `of`, and says which elements of
    /// those it takes.
    fn compute(&mut self, node: &Node, at: Vec<Index>, of: &[Shape], to: &Shape) -> Vec<At> {
        let extents = self.extents();
        let operand = |nth: usize, at: Vec<Index>| (node.operands[nth], at);
        let moved = |at: Vec<Index>| {
            let from = operand(0, at);
            (Made::Same(from.clone()), vec![from])
        };
        let (made, asks) = match &node.op {
            Op::Iota { dim } => (Made::Count(at[*dim].clone()), Vec::new()),
            Op::Broadcast { dims } => {
                let from = dims.iter().zip(&of[0].dims);
                moved(from.map(|(dim, size)| if *size == 1 { Index::default() } else { at[*dim].clone() }).collect())
            }
            Op::Reshape => moved(Index::ravel(&at, &to.dims).unravel(&of[0].dims, &extents)),
            Op::Place(_) => moved(at.clone()),
            Op::Transpose { dims } => {
                let mut from = at.clone();
                dims.iter().zip(&at).for_each(|(dim, at)| from[*dim].clone_from(at));
                moved(from)
            }
            Op::Slice { start, stride } => {
                let from = at.iter().zip(start).zip(stride);
                moved(from.map(|((at, start), by)| at.clone().times(*by as i64).plus(&Index::constant(*start as i64))).collect())
            }
            Op::Reverse { dims } => {
                let from = at.iter().enumerate().map(|(dim, at)| {
                    let last = Index::constant(to.dims[dim] as i64 - 1);
                    if dims.contains(&dim) { last.plus(&at.clone().times(-1)) } else { at.clone() }
                });
                moved(from.collect())
            }
            Op::DynamicSlice => {
                let mut asks = Vec::new();
                let mut from = Vec::with_capacity(at.len());
                for (dim, at) in at.iter().enumerate() {
                    let (start, most) = (operand(dim + 1, Vec::new()), of[0].dims[dim] - to.dims[dim]);
                    if most > 0 {
                        asks.push(start.clone());
                    }
                    from.push(self.start(Start::Element(start), most).plus(at));
                }
                let from = operand(0, from);
                asks.push(from.clone());
                (Made::Same(from), asks)
            }
            Op::Gather(Gather { from: parts, starts }) => {
                let own = |dim: Option<usize>| dim.map(|dim| at[dim].clone());
                let mut asks = Vec::new();
                let mut from = Vec::with_capacity(parts.len());
                for (part, size) in parts.iter().zip(&of[0].dims) {
                    let mut place = own(part.at).unwrap_or_default();
                    if let Some(nth) = part.start {
                        let number = Index::constant(nth as i64);
                        let start = starts.iter().map(|dim| own(*dim).unwrap_or_else(|| number.clone())).collect();
                        let (start, most) = (operand(1, start), size - part.size);
                        if most > 0 {
                            asks.push(start.clone());
                        }
                        place = self.start(Start::Element(start), most).plus(&place);
                    }
                    from.push(place);
                }
                let from = operand(0, from);
                asks.push(from.clone());
                (Made::Same(from), asks)
            }
            Op::Pad { .. } if of[0].count() == 0 => {
                let with = operand(1, Vec::new());
                (Made::Same(with.clone()), vec![with])
            }
            // Two operands side by side: resolve directly to one operand whenever the counter
            // bounds stay inside its slice (avoiding `Start::Padded` and scalar loads), otherwise
            // select between the two clamped halves.
            Op::Concatenate { dim } => {
                let nonempty: Vec<usize> = (0..of.len()).filter(|nth| of[*nth].count() > 0).collect();
                let (lo, hi) = at[*dim].bounds(&extents);
                let mut first = 0u64;
                let mut direct = None;
                for &nth in &nonempty {
                    let size = of[nth].dims[*dim];
                    if lo >= i128::from(first) && hi < i128::from(first + size) {
                        let mut own = at.clone();
                        own[*dim] = own[*dim].clone().plus(&Index::constant(-(first as i64))).over(&extents);
                        direct = Some(operand(nth, own));
                        break;
                    }
                    first += size;
                }
                if let Some(from) = direct {
                    (Made::Same(from.clone()), vec![from])
                } else {
                    let mut first = 0;
                    let mut placed = Vec::with_capacity(nonempty.len());
                    for nth in nonempty {
                        let size = of[nth].dims[*dim];
                        let here = Inside { at: at[*dim].clone(), low: first as i64, by: 1, size };
                        let mut own = at.clone();
                        own[*dim] = self.start(Start::Padded(here.clone()), size - 1);
                        placed.push((here, operand(nth, own)));
                        first += size;
                    }
                    let [(inside, from), (_, with)] = <[_; 2]>::try_from(placed).unwrap_or_else(|_| unreachable!("two operands"));
                    (Made::Inside(vec![inside], from.clone(), with.clone()), vec![from, with])
                }
            }
            Op::Pad { low, interior } => {
                let mut inside = Vec::new();
                let mut from = Vec::with_capacity(at.len());
                let mut all_outside = false;
                for (dim, at) in at.iter().enumerate() {
                    let (low, by, size) = (low[dim], interior[dim] + 1, of[0].dims[dim]);
                    let (lo, hi) = at.bounds(&extents);
                    let end = i128::from(low) + i128::from((size - 1) * by + 1);
                    if hi < i128::from(low) || lo >= end {
                        all_outside = true;
                        break;
                    }
                    // Where every step stays inside the unpadded slice, skip `Start::Padded`.
                    if by == 1 && lo >= i128::from(low) && hi < i128::from(low) + i128::from(size) {
                        from.push(at.clone().plus(&Index::constant(-low)));
                        continue;
                    }
                    let here = Inside { at: at.clone(), low, by, size };
                    from.push(self.start(Start::Padded(here.clone()), size - 1));
                    inside.push(here);
                }
                if all_outside {
                    let with = operand(1, Vec::new());
                    (Made::Same(with.clone()), vec![with])
                } else if inside.is_empty() {
                    let from = operand(0, from);
                    (Made::Same(from.clone()), vec![from])
                } else {
                    let (from, with) = (operand(0, from), operand(1, Vec::new()));
                    (Made::Inside(inside, from.clone(), with.clone()), vec![from, with])
                }
            }
            // One element of each operand, or the only one it has.
            op => {
                let own = |(nth, of): (usize, &Shape)| operand(nth, if of.dims.is_empty() { Vec::new() } else { at.clone() });
                let from: Vec<At> = of.iter().enumerate().map(own).collect();
                (Made::Op(op.clone(), from.clone()), from)
            }
        };
        self.known.insert((node.results[0], at), made);
        asks
    }
}

impl Fuser<'_> {
    fn shape(&self, value: Value) -> &Shape {
        &self.program.values[value]
    }

    fn value(&mut self, element: Element, dims: Vec<u64>) -> Value {
        self.program.values.push(Shape { element, dims });
        self.program.values.len() - 1
    }

    /// `work` with each loops that waits for the loops or phases just before it, where both are of a block's steps or
    /// fewer on a device of `device` threads, as a phase after them: a chain of small loops is then one launch. What a
    /// phase updates in place of what a phase before it stored, and nothing after it reads, nor the frame's `results`,
    /// it updates in that memory; and what one updates that is to stay as it was, a constant or what is read after it,
    /// it copies in a phase first. What the frame is given (`args`), the caller may hand over to be updated.
    fn after(
        &mut self,
        work: Vec<Work>,
        (args, results): (&[Value], &[Value]),
        device: Parallelism,
        splat_consts: &HashMap<Value, u64>,
    ) -> Vec<Work> {
        let small = |work: &Work| match &work.doing {
            Doing::Loops(loops) => loops.phase_steps(device).is_ok_and(|steps| steps <= BLOCK),
            Doing::Phases(_) => true,
            _ => false,
        };
        // What a work is as a phase: itself where it is small, or loops with their folds taken alone (`alone`) where
        // they update nothing in place, which is what is small only is copied for.
        let phase = |work: &Work| match &work.doing {
            _ if small(work) => Some(None),
            Doing::Loops(loops) if loops.in_place.is_empty() => alone(loops, device).map(Some),
            _ => None,
        };
        let views = std::mem::take(&mut self.views);
        let is = |value| views.is(value);
        // The last work that reads each value; what the frame hands on, all of them.
        let mut last: HashMap<Value, usize> = HashMap::new();
        for (nth, work) in work.iter().enumerate() {
            last.extend(work.reads.iter().map(|value| (is(*value), nth)));
        }
        last.extend(results.iter().map(|value| (is(*value), usize::MAX)));
        // What reads a view reads the bytes it is of, which are there until then.
        for (view, (of, _)) in &views.within {
            if let Some(&read) = last.get(&is(*view)) {
                let of = last.entry(is(*of)).or_insert(read);
                *of = read.max(*of);
            }
        }
        let constants: HashSet<Value> = (work.iter())
            .filter_map(|work| match &work.doing {
                Doing::Node(Node { op: Op::Constant(_), results, .. }) => Some(results[0]),
                _ => None,
            })
            .collect();
        let args: HashSet<Value> = args.iter().map(|value| is(*value)).collect();
        let within_bases: HashSet<Value> = views.within.values().map(|(of, _)| is(*of)).collect();
        let mut updated_from: HashMap<Value, Value> = HashMap::new();
        for item in &work {
            for (out, input) in item.updates() {
                updated_from.insert(is(item.writes[out]), is(item.reads[input]));
            }
        }
        let reaches_within = |mut value: Value| {
            while let Some(&from) = updated_from.get(&is(value)) {
                if views.within.contains_key(&from) {
                    return true;
                }
                value = from;
            }
            false
        };
        // Keep whole-slice assemblies of viewed stacks standalone (whether `before` or `next`) so
        // `Placer::update_parts` can route layer updates directly into the donated stack and omit
        // the copy, while leaving unrelated small concats free to chain into phases.
        let elidable_assembly = |item: &Work| -> bool {
            if within_bases.is_empty() {
                return false;
            }
            let Doing::Loops(loops) = &item.doing else {
                return false;
            };
            (0..item.writes.len()).any(|out| {
                let prior = loops.in_place.iter().find_map(|&(o, i)| (o == out).then_some(i));
                let Some(parts) = assembled(loops, out, prior) else {
                    return false;
                };
                match prior {
                    Some(p) => within_bases.contains(&is(item.reads[p])),
                    None => parts.iter().all(|&(input, _)| reaches_within(item.reads[input])),
                }
            })
        };
        let mut chained: Vec<Work> = Vec::with_capacity(work.len());
        // Whether `next` reads, under another name, the bytes of what `before` stores: a phase is bound to what it reads
        // by its name, and a kernel that read what it stores, as what it was given, would read it before it is there.
        let renamed = |before: &Work, next: &Work| {
            let other = |value: &Value| !before.writes.contains(value);
            next.reads.iter().filter(|value| other(value)).any(|value| before.writes.contains(&views.viewed(*value).0))
        };
        let as_phase = |work: Work, alone: Option<Loops>| match alone {
            Some(loops) => Work { doing: Doing::Loops(Box::new(loops)), ..work },
            None => work,
        };
        let is_assembled = |item: &Work| -> bool {
            let Doing::Loops(loops) = &item.doing else {
                return false;
            };
            (0..item.writes.len()).any(|out| {
                let prior = loops.in_place.iter().find_map(|&(o, i)| (o == out).then_some(i));
                assembled(loops, out, prior).is_some()
            })
        };
        for (nth, mut next) in work.into_iter().enumerate() {
            let over = |value: Value| last.get(&is(value)).is_none_or(|last| *last <= nth);
            let can_join = |program: &Program, before: &Work, next: &Work| -> Option<(Option<Loops>, Option<Loops>)> {
                let waits = next.reads.iter().any(|value| before.writes.contains(value));
                // Each of its inputs that no phase before it stores is given to the kernel, and each that it updates
                // is given or no more after it.
                let given: Vec<usize> = (0..next.reads.len())
                    .filter(|at| !before.writes.contains(&next.reads[*at]))
                    .collect();
                let fits = fits_buffer_abi(
                    before.reads.len() + given.len(),
                    before.writes.len() + next.writes.len(),
                    0,
                );
                let updates = next.updates().into_iter().all(|(_, input)| {
                    let value = next.reads[input];
                    if given.contains(&input) {
                        !before.reads.iter().any(|read| views.overlaps(program, *read, value))
                    } else {
                        over(value) && next.reads.iter().filter(|read| **read == value).count() == 1
                    }
                });
                let keeps_before = !before.updates().iter().any(|(_, input)| {
                    let value = before.reads[*input];
                    given.iter().any(|&at| views.overlaps(program, next.reads[at], value))
                });
                let own = !renamed(before, next) && keeps_before;
                if !(waits
                    && fits
                    && updates
                    && own
                    && matches!(next.doing, Doing::Loops(_))
                    && !elidable_assembly(before)
                    && !elidable_assembly(next))
                {
                    return None;
                }
                Some((phase(before)?, phase(next)?))
            };
            if small(&next) {
                for (_, input) in next.updates() {
                    let kept = next.reads[input];
                    let stays = constants.contains(&kept) || (!over(kept) && !args.contains(&is(kept)));
                    if !stays {
                        continue;
                    }
                    let copy = splat_consts
                        .get(&kept)
                        .copied()
                        .filter(|_| !self.hosted.contains(&kept))
                        .and_then(|bits| self.splat_of(kept, bits))
                        .unwrap_or_else(|| self.copy_of(kept));
                    next.reads[input] = copy.writes[0];
                    // A phase after any small ones that fit it, which store what it copies or not.
                    let fits = chained.last().is_some_and(|before| {
                        small(before)
                            && small(&copy)
                            && fits_buffer_abi(
                                before.reads.len() + copy.reads.len(),
                                before.writes.len() + copy.writes.len(),
                                0,
                            )
                            && !renamed(before, &copy)
                    });
                    match chained.pop() {
                        Some(before) if fits => chained.push(phase_after(before, copy, self.fresh)),
                        before => {
                            chained.extend(before);
                            chained.push(copy);
                        }
                    }
                }
            }
            // Inline trailing small `Doing::Zero` fills directly into a single-block `Phases`
            // launch when `next` updates them in place (including multi-zero batches hoisted by
            // `beside`, e.g. MoE inverse-perm `Scatter(zeros, ...)`), eliminating standalone
            // `cuMemset` launches while preserving `Assembly::elide` and `Placer::direct_parts`
            // on fresh/assembled DUS banks.
            if small(&next)
                && matches!(next.doing, Doing::Loops(_))
                && !elidable_assembly(&next)
                && !is_assembled(&next)
                && !next.writes.iter().any(|w| self.fresh.contains_key(w))
            {
                let mut zero_count = 0usize;
                let mut zero_writes: Vec<Value> = Vec::new();
                let mut fill_outputs: Vec<Buffer> = Vec::new();
                let mut fill_parts: Vec<Part> = Vec::new();
                let mut best_fill: Option<(usize, Work)> = None;
                for item in chained.iter().rev() {
                    let Doing::Zero = item.doing else { break };
                    let &[z] = &item.writes[..] else { break };
                    if self.hosted.contains(&z)
                        || self.fresh.contains_key(&z)
                        || within_bases.contains(&is(z))
                        || !over(z)
                        || next.reads.iter().filter(|read| **read == z).count() != 1
                        || !next.updates().iter().any(|&(_, input)| next.reads[input] == z)
                    {
                        break;
                    }
                    let Some(one) = self.splat_loops(z, 0) else { break };
                    let out_idx = fill_outputs.len();
                    let mut part = one.parts.into_iter().next().expect("splat part");
                    part.stores[0].output = out_idx;
                    fill_outputs.push(one.outputs[0]);
                    fill_parts.push(part);
                    zero_writes.push(z);
                    zero_count += 1;
                    let candidate_loops = Loops {
                        inputs: Vec::new(),
                        outputs: fill_outputs.clone(),
                        parts: fill_parts.clone(),
                        in_place: Vec::new(),
                        scalars: Vec::new(),
                    };
                    if !candidate_loops.phase_steps(device).is_ok_and(|steps| steps <= BLOCK) {
                        break;
                    }
                    best_fill = Some((
                        zero_count,
                        Work::new(Vec::new(), zero_writes.clone(), Doing::Loops(Box::new(candidate_loops))),
                    ));
                }
                if let Some((count, fill)) = best_fill {
                    let prev_merged = if chained.len() > count {
                        let prev = &chained[chained.len() - count - 1];
                        if next.reads.iter().any(|v| prev.writes.contains(v))
                            && !elidable_assembly(prev)
                            && let Some(prev_alone) = phase(prev)
                        {
                            let mut dummy_fresh = HashMap::new();
                            let combined =
                                phase_after(as_phase(prev.clone(), prev_alone), fill.clone(), &mut dummy_fresh);
                            can_join(self.program, &combined, &next).map(|(_, next_alone)| (combined, next_alone))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((combined, next_alone)) = prev_merged {
                        chained.truncate(chained.len() - count - 1);
                        chained.push(phase_after(combined, as_phase(next, next_alone), self.fresh));
                        continue;
                    }
                    if let Some((_, next_alone)) = can_join(self.program, &fill, &next) {
                        chained.truncate(chained.len() - count);
                        chained.push(phase_after(fill, as_phase(next, next_alone), self.fresh));
                        continue;
                    }
                }
            }
            let Some((before_alone, next_alone)) =
                chained.last().and_then(|before| can_join(self.program, before, &next))
            else {
                chained.push(next);
                continue;
            };
            let before = chained.pop().expect("the work that the next joins");
            chained.push(phase_after(as_phase(before, before_alone), as_phase(next, next_alone), self.fresh));
        }
        self.views = views;
        chained
    }

    /// Zero-read loop that fills a buffer of `value`'s shape with a single constant `bits`.
    fn splat_loops(&self, value: Value, bits: u64) -> Option<Loops> {
        let shape = self.shape(value);
        let ty = stored(shape.element)?;
        let count = shape.count() as u64;
        if count == 0 {
            return None;
        }
        let buffer = Buffer { ty, count };
        let part = Part {
            dims: vec![count],
            nodes: vec![loops::Node::Const(ty, bits)],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 0)],
        };
        Some(Loops {
            inputs: Vec::new(),
            outputs: vec![buffer],
            parts: vec![part],
            in_place: Vec::new(),
            scalars: Vec::new(),
        })
    }

    /// Zero-read loops that fill a fresh buffer of `value`'s shape with constant `bits`.
    fn splat_of(&mut self, value: Value, bits: u64) -> Option<Work> {
        let loops = self.splat_loops(value, bits)?;
        let shape = self.shape(value).clone();
        let copy = self.value(shape.element, shape.dims);
        Some(Work::new(Vec::new(), vec![copy], Doing::Loops(Box::new(loops))))
    }

    /// Loops that copy `value` to a value of its own, which may then be updated in place.
    fn copy_of(&mut self, value: Value) -> Work {
        let shape = self.shape(value).clone();
        let copy = self.value(shape.element, shape.dims.clone());
        let ty = stored(shape.element).expect("what loops update is of a type they store");
        let buffer = Buffer { ty, count: shape.count() as u64 };
        let part = Part {
            dims: vec![buffer.count],
            nodes: vec![loops::Node::Load { input: 0, at: Index::dim(0) }],
            fold: None,
            stores: vec![Store::new(0, Index::dim(0), 0)],
        };
        let loops = Loops { inputs: vec![buffer], outputs: vec![buffer], parts: vec![part], in_place: Vec::new(), scalars: Vec::new() };
        Work::new(vec![value], vec![copy], Doing::Loops(Box::new(loops)))
    }

    /// Whether a loop can compute `node`.
    fn fits(&self, node: &Node) -> bool {
        node_fits(&self.program.values, &self.program.bodies, node, self.parallel.reduces_vectors())
    }

    /// Shared initial zeros cannot occupy several mutable destinations.
    /// Give each update its own fill, so placement can initialize the
    /// destination directly. The source stays a literal for other uses,
    /// including computations fused into a consumer's loop.
    fn initial_zeros(&mut self, frame: &mut Frame) {
        let mut zeros = HashMap::new();
        for work in &frame.work {
            if let Doing::Node(Node { op: Op::Constant(literal), results, .. }) = &work.doing
                && literal.splat && literal.bytes.iter().all(|&byte| byte == 0)
            {
                zeros.insert(results[0], 0usize);
            }
        }
        if zeros.is_empty() { return; }
        for value in frame.work.iter().flat_map(|work| &work.reads).chain(&frame.results) {
            if let Some(count) = zeros.get_mut(value) { *count += 1; }
        }
        // Keep a removable fill separate even for a single stack. A
        // partial store always retains its in-place kernel contract.
        let mut separate = HashSet::new();
        for work in &frame.work {
            match &work.doing {
                Doing::Loop { .. } => {
                    for (&input, result) in work.reads.iter().zip(&work.writes) {
                        if self.fresh.contains_key(result) { separate.insert(input); }
                    }
                }
                Doing::Node(Node { op: Op::DynamicUpdateSlice, .. }) => {
                    if let (Some(&input), Some(result)) = (work.reads.first(), work.writes.first())
                        && self.fresh.contains_key(result)
                    {
                        separate.insert(input);
                    }
                }
                Doing::Exchange(what) if what.kind == crate::exchange::Kind::RaggedAllToAll => {
                    if let Some(&input) = work.reads.get(1) {
                        separate.insert(input);
                    }
                }
                _ => {}
            }
        }
        zeros.retain(|value, count| *count > 1 || separate.contains(value));
        if zeros.is_empty() { return; }
        let mut work = Vec::with_capacity(frame.work.len());
        for mut next in frame.work.drain(..) {
            let mut update_inputs: Vec<usize> = next.updates().into_iter().map(|(_, input)| input).collect();
            if matches!(&next.doing, Doing::Node(Node { op: Op::DynamicUpdateSlice | Op::Scatter(_), .. }))
                && !next.reads.is_empty()
            {
                update_inputs.push(0);
            }
            for input in update_inputs {
                let value = next.reads[input];
                if zeros.contains_key(&value) {
                    let Shape { element, dims } = self.shape(value).clone();
                    let initial = self.value(element, dims);
                    next.reads[input] = initial;
                    if let Doing::Node(node) = &mut next.doing {
                        node.operands[input] = initial;
                    }
                    work.push(Work::new(vec![], vec![initial], Doing::Zero));
                }
            }
            work.push(next);
        }
        frame.work = work;
    }

    /// Makes loops of what is left of `frame`'s operations, and of the frames in it.
    /// `aliases` names `(result_value, donated_input_value)` pairs so donated siblings co-pack
    /// and alias writers stay ordered after independent readers of their donated inputs.
    pub(crate) fn frame(&mut self, frame: Frame, aliases: &[(Value, Value)]) -> Frame {
        let mut splats = scalar_splats(self.program);
        let mut splat_consts = HashMap::new();
        self.frame_in(frame, aliases, &mut splats, &mut splat_consts)
    }

    fn frame_in(
        &mut self,
        mut frame: Frame,
        aliases: &[(Value, Value)],
        splats: &mut HashMap<Value, Vec<u8>>,
        splat_consts: &mut HashMap<Value, u64>,
    ) -> Frame {
        self.initial_zeros(&mut frame);
        let Frame { args, work, results } = frame;
        // Record loop-storable splat constants before `Pass` lowers them to fill loops (and before
        // recursing into child frames that may capture them), so `after()` can emit zero-read splat
        // fills when an in-place update cannot overwrite a shared or escaped splat seed.
        for item in &work {
            if let Doing::Node(Node { op: Op::Constant(literal), results, .. }) = &item.doing
                && let [value] = &results[..]
                && literal.splat
            {
                if self.shape(*value).dims.is_empty() {
                    splats.insert(*value, literal.bytes.clone());
                }
                if let Some((_, bits)) = literal_bits(self.shape(*value).element, literal) {
                    splat_consts.insert(*value, bits);
                }
            }
        }
        let work = work.into_iter().map(|mut work| {
            work.doing = match work.doing {
                Doing::Loop { turns, body } => {
                    let turns = match turns {
                        Turns::While(condition) => Turns::While(self.frame_in(condition, &[], splats, splat_consts)),
                        count @ Turns::Count(_) => count,
                    };
                    let loop_aliases = loop_aliases_of(self.program, &body.args, &body.results);
                    Doing::Loop { turns, body: self.frame_in(body, &loop_aliases, splats, splat_consts) }
                }
                Doing::Choose { kind, frames } => {
                    Doing::Choose {
                        kind,
                        frames: frames
                            .into_iter()
                            .map(|frame| self.frame_in(frame, &[], splats, splat_consts))
                            .collect(),
                    }
                }
                Doing::Node(node) if matches!(node.op, Op::Merge { .. }) && self.fits(&node) => {
                    let Op::Merge { body, pass } = node.op else { unreachable!() };
                    match self.sort(&node, body, pass) {
                        Some(sort) => Doing::Sort(Box::new(sort)),
                        None => Doing::Node(node),
                    }
                }
                doing => doing,
            };
            work
        });
        let work: Vec<Work> = work.collect();
        let (items, mut groups) = self.fuse_work_to_groups(&args, work, &results, aliases, splats);
        let mut frame_defined: HashSet<Value> = HashSet::new();
        let mut mutated_in_frame: HashSet<Value> = HashSet::new();
        let mut reads_by_value: HashMap<Value, Vec<usize>> = HashMap::new();
        let mut fence_prefix: Vec<usize> = Vec::with_capacity(items.len() + 1);
        fence_prefix.push(0);
        for (idx, item) in items.iter().enumerate() {
            let mut fences = *fence_prefix.last().unwrap();
            match item {
                Ok(own) => {
                    if own.is_fence() {
                        fences += 1;
                    }
                    if !matches!(
                        own.doing,
                        Doing::Node(Node { op: Op::Constant(_) | Op::PartitionId | Op::ReplicaId | Op::DynamicDim { .. }, .. })
                    ) {
                        for &w in &own.writes {
                            frame_defined.insert(self.views.viewed(w).0);
                        }
                    }
                    for (_, input) in own.updates() {
                        mutated_in_frame.insert(self.views.viewed(own.reads[input]).0);
                    }
                    for &r in &own.reads {
                        reads_by_value.entry(self.views.viewed(r).0).or_default().push(idx);
                    }
                }
                Err(group_idx) => {
                    if let Some(g) = groups[*group_idx].as_ref() {
                        for &w in &g.results {
                            frame_defined.insert(self.views.viewed(w).0);
                        }
                        if let Some(into) = g.updates {
                            let root = self.views.viewed(into).0;
                            mutated_in_frame.insert(root);
                            reads_by_value.entry(root).or_default().push(idx);
                        }
                        for &r in &g.asks {
                            reads_by_value.entry(self.views.viewed(r).0).or_default().push(idx);
                        }
                    }
                }
            }
            fence_prefix.push(fences);
        }
        // Propagate in-frame mutations backward through potential zero-copy `views.same` groups
        // (1-input equal-byte reshapes/bitcasts) so an earlier slice cannot alias a tensor whose
        // later alias is mutated in place.
        for item in items.iter().rev() {
            if let Err(group_idx) = item
                && let Some(g) = groups[*group_idx].as_ref()
                && g.updates.is_none()
                && g.results.len() == 1
                && g.asks.len() == 1
            {
                let res = self.views.viewed(g.results[0]).0;
                let src = self.views.viewed(*g.asks.iter().next().unwrap()).0;
                if mutated_in_frame.contains(&res)
                    && self.shape(res).bytes() == self.shape(src).bytes()
                {
                    mutated_in_frame.insert(src);
                }
            }
        }
        for &r in &results {
            reads_by_value.entry(self.views.viewed(r).0).or_default().push(usize::MAX);
        }
        let mut work = Vec::with_capacity(items.len());
        for (idx, item) in items.into_iter().enumerate() {
            match item {
                Ok(own) => work.push(own),
                Err(group) => {
                    let Some(g) = groups[group].take() else {
                        continue;
                    };
                    work.extend(self.finish(
                        g,
                        idx,
                        &frame_defined,
                        &mut mutated_in_frame,
                        &mut reads_by_value,
                        &fence_prefix,
                    ));
                }
            }
        }
        let device = self.parallel;
        let alias_of: HashMap<Value, Value> = aliases
            .iter()
            .map(|&(res, old)| (self.views.is(res), self.views.is(old)))
            .filter(|&(res, old)| res != old)
            .collect();
        let work = copack_alias_siblings(work, &alias_of, &self.views, self.program);
        let work = defer_alias_writers(work, &alias_of, &self.views, self.program);
        let work = beside(work, &results, &alias_of, &self.views, self.hosted, self.program);
        Frame { work: self.after(work, (&args, &results), device, splat_consts), args, results }
    }

    /// Runs the reverse producer-consumer `Pass` and `fuse_fold_into_consumers` over `work`,
    /// shared between [`Self::frame_in`] and [`propose_tile_loops`] so MILP candidate proposal
    /// sees the exact same Stage 6 fusion legality and `FoldCache`/multi-stage fold grouping.
    fn fuse_work_to_groups(
        &mut self,
        args: &[Value],
        work: Vec<Work>,
        results: &[Value],
        aliases: &[(Value, Value)],
        splats: &mut HashMap<Value, Vec<u8>>,
    ) -> (Vec<Result<Work, usize>>, Vec<Option<Group>>) {
        let frame_args: HashSet<Value> = args.iter().map(|&v| self.views.viewed(v).0).collect();
        let frame_results: HashSet<Value> = results.iter().copied().collect();
        let alias_of: HashMap<Value, Value> = aliases
            .iter()
            .map(|&(res, old)| (self.views.is(res), self.views.is(old)))
            .filter(|&(res, old)| res != old)
            .collect();
        let updated_in_frame: HashSet<Value> = aliases.iter().map(|&(_, old)| self.views.is(old)).collect();
        let earliest_elsewhere_rev: HashMap<Value, usize> =
            results.iter().map(|&v| (self.views.is(v), 0usize)).collect();
        let mut pass = Pass {
            frame_args,
            frame_results,
            alias_of,
            needed: results.iter().copied().collect(),
            earliest_elsewhere_rev,
            earliest_update_rev: HashMap::new(),
            asked: HashMap::new(),
            groups: Vec::new(),
            group_winning_id: Vec::new(),
            group_rev_pos: Vec::new(),
            group_fence_epoch: Vec::new(),
            group_emitted_epoch: Vec::new(),
            fences_seen: 0,
            emitted_work: 0,
            latest_use_rev: results.iter().map(|&v| (v, 0usize)).collect(),
            updated_in_frame,
            rev_pos: 0,
            makes: HashMap::new(),
            fold_source: HashMap::new(),
            pre_needed: HashSet::new(),
            use_counts: HashMap::new(),
            view_parent: HashMap::new(),
            splats,
            fuser: self,
        };
        let mut makes: Vec<(Value, Making)> = Vec::new();
        let mut pre_needed: HashSet<Value> = results.iter().copied().collect();
        let mut use_counts: HashMap<Value, usize> = HashMap::new();
        let mut view_parent: HashMap<Value, Value> = HashMap::new();
        for &r in results {
            *use_counts.entry(r).or_default() += 1;
        }
        for item in &work {
            match &item.doing {
                Doing::Node(node) if !pass.is_tensor(node) && !matches!(node.op, Op::Barrier) => {
                    for &op_v in &node.operands {
                        *use_counts.entry(op_v).or_default() += 1;
                    }
                    if matches!(node.op, Op::Place(Space::Device)) {
                        pre_needed.extend(&node.results);
                    }
                    if let (
                        Op::Reshape | Op::Bitcast | Op::BitcastBytes | Op::Slice { .. },
                        [source],
                        [result],
                    ) = (&node.op, &node.operands[..], &node.results[..])
                    {
                        view_parent.insert(*result, *source);
                        if matches!(node.op, Op::BitcastBytes)
                            || pass.shape(*source).element == Element::C128
                            || pass.shape(*result).element == Element::C128
                            || (matches!(node.op, Op::Reshape)
                                && pass.shape(*source).element != pass.shape(*result).element)
                        {
                            pre_needed.insert(*source);
                        }
                    }
                    let reindexes = !preserves_element_index(&node.op);
                    let light = is_free(&node.op) || pass.side_by_side(node) || is_cheap(&node.op);
                    for &value in &node.results {
                        let making = if light {
                            Making::Light { operands: node.operands.clone(), reindexes }
                        } else if is_root(&node.op) {
                            Making::Stored
                        } else {
                            Making::Heavy { operands: node.operands.clone(), reindexes }
                        };
                        makes.push((value, making));
                    }
                }
                Doing::Node(node) => {
                    for &op_v in &node.operands {
                        *use_counts.entry(op_v).or_default() += 1;
                    }
                    if matches!(node.op, Op::Barrier) {
                        pre_needed.extend(&item.reads);
                        for (&source, &result) in item.reads.iter().zip(&item.writes) {
                            view_parent.insert(result, source);
                        }
                    }
                    for &value in &node.results {
                        makes.push((value, Making::Stored));
                    }
                }
                _ => {
                    for &r in &item.reads {
                        *use_counts.entry(r).or_default() += 1;
                        pre_needed.insert(r);
                    }
                }
            }
        }
        let mut fold_source: HashMap<Value, ReduceSource> = HashMap::new();
        for item in &work {
            let Doing::Node(node) = &item.doing else {
                continue;
            };
            if pass.is_tensor(node) || matches!(node.op, Op::Barrier) {
                continue;
            }
            if let (Op::Reduce { dims, .. }, &[input, init], &[result]) =
                (&node.op, &node.operands[..], &node.results[..])
            {
                let in_dims = &pass.shape(input).dims;
                let kept: Vec<usize> = (0..in_dims.len()).filter(|d| !dims.contains(d)).collect();
                let over: Vec<u64> = dims.iter().map(|&d| in_dims[d]).collect();
                if over.iter().copied().product::<u64>() > 0 {
                    fold_source.insert(
                        result,
                        ReduceSource {
                            result,
                            input,
                            init,
                            kept,
                            dims: dims.clone(),
                            over,
                            input_rank: in_dims.len(),
                            path: vec![result],
                            extra_operands: Vec::new(),
                        },
                    );
                }
            } else if let &[result] = &node.results[..]
                && preserves_element_index(&node.op)
                && {
                    let sh = pass.shape(result);
                    is_cheap(&node.op)
                        || is_sfu(&node.op, sh.element)
                        || matches!(node.op, Op::Convert | Op::Bitcast)
                }
            {
                let res_count = pass.shape(result).count();
                let mut parent: Option<(Value, &ReduceSource)> = None;
                let mut ok = true;
                for &op_v in &node.operands {
                    let op_count = pass.shape(op_v).count();
                    if op_count > res_count {
                        ok = false;
                        break;
                    }
                    if let Some(s) = fold_source.get(&op_v) {
                        if op_count != res_count
                            || pre_needed.contains(&op_v)
                            || use_counts.get(&op_v).copied().unwrap_or(0) != 1
                            || parent.is_some_and(|(_, prev)| prev.result != s.result)
                        {
                            ok = false;
                            break;
                        }
                        parent = Some((op_v, s));
                    }
                }
                if ok && let Some((parent_val, s)) = parent {
                    let mut next = s.clone();
                    if parent_val != next.result {
                        next.path.push(parent_val);
                    }
                    for &op_v in &node.operands {
                        if op_v != parent_val
                            && !next.path.contains(&op_v)
                            && !next.extra_operands.contains(&op_v)
                        {
                            next.extra_operands.push(op_v);
                        }
                    }
                    fold_source.insert(result, next);
                }
            }
        }
        pass.makes.extend(makes);
        pass.fold_source = fold_source;
        pass.pre_needed = pre_needed;
        pass.use_counts = use_counts;
        pass.view_parent = view_parent;
        let mut addressing = HashMap::new();
        for work in &work {
            if let Doing::Node(node) = &work.doing
                && node.op.is_move() && pass.fuser.hosted.contains(&node.results[0])
            {
                addressing.insert(node.results[0], node.operands.clone());
            }
        }
        let mut found: Vec<Result<Work, usize>> = Vec::with_capacity(work.len());
        for (rev_idx, mut work) in work.into_iter().rev().enumerate() {
            let rev_pos = rev_idx + 1;
            pass.rev_pos = rev_pos;
            match work.doing {
                Doing::Node(Node { op: Op::Barrier, .. }) => {
                    let mut dependencies = BTreeSet::new();
                    for (&source, result) in work.reads.iter().zip(work.writes.drain(..)) {
                        pass.fuser.views.same.insert(result, source);
                        if pass.frame_results.contains(&result) {
                            pass.frame_results.insert(source);
                        }
                        if let Some(old) = pass.alias_of.get(&result).copied() {
                            pass.alias_of.insert(source, old);
                        }
                        if let Some(&lu) = pass.latest_use_rev.get(&result) {
                            pass.note_read(source, lu);
                        }
                        if pass.updated_in_frame.contains(&result) {
                            pass.updated_in_frame.insert(pass.fuser.views.is(source));
                        }
                        if let Some(&u) = pass.earliest_update_rev.get(&result) {
                            pass.note_update(source, u);
                        }
                        let mut root = source;
                        if !pass.needed.contains(&result) && addressing.contains_key(&source) {
                            for (group, part, at) in pass.asked.remove(&result).unwrap_or_default() {
                                pass.groups[group].asks.remove(&result);
                                let from = (source, at.clone());
                                pass.groups[group].parts[part].known.insert((result, at), Made::Same(from.clone()));
                                pass.ask((group, part), from);
                            }
                            while let Some(inputs) = addressing.get(&root) {
                                dependencies.extend(inputs.iter().skip(1).copied());
                                root = inputs[0];
                            }
                        }
                        dependencies.insert(root);
                    }
                    work.reads = dependencies.into_iter().collect();
                    pass.record_work(work, &mut found);
                }
                Doing::Node(ref node) if !pass.is_tensor(node) => {
                    let first = pass.groups.len();
                    pass.node(node);
                    found.extend((first..pass.groups.len()).map(Err));
                }
                _ => {
                    for (_, input) in work.updates() {
                        pass.note_update(work.reads[input], rev_pos);
                    }
                    for &w in &work.writes {
                        if let Some(old) = pass.alias_of.get(&pass.fuser.views.is(w)).copied() {
                            pass.note_update(old, rev_pos);
                        }
                    }
                    pass.record_work(work, &mut found);
                }
            }
        }
        let mut groups: Vec<Option<Group>> = pass.groups.into_iter().map(Some).collect();
        let items: Vec<Result<Work, usize>> = found.into_iter().rev().collect();
        self.fuse_fold_into_consumers(&items, results, &mut groups);
        (items, groups)
    }
}

/// Control, collective, transfer, and external-call ops that form scheduling fences in Stage 6.
fn is_fence_op(op: &Op) -> bool {
    matches!(
        op,
        Op::While { .. }
            | Op::Case { .. }
            | Op::Exchange(_)
            | Op::Send { .. }
            | Op::Recv { .. }
            | Op::CustomCall(_)
            | Op::Call { .. }
            | Op::Manual { .. }
            | Op::After
    )
}

/// Whether `body_nodes[nth]` is a static, 256B-aligned contiguous slice `Op::DynamicUpdateSlice`
/// on device memory whose slice producer is a non-escaping, single-use, non-given redirectable
/// producer (`Placer::direct_parts`, `compile.rs:1638-1715`), eliminating the DUS copy at zero
/// launch/traffic cost.
fn is_static_aligned_full_slice_dus(
    values: &[Shape],
    body_nodes: &[Node],
    nth: usize,
    constants: &HashMap<Value, i128>,
    hosted: &HashSet<Value>,
    body_results: &HashSet<Value>,
    val_graph: (&HashMap<Value, usize>, &HashMap<Value, Vec<usize>>),
) -> bool {
    let (val_to_node, val_consumers) = val_graph;
    let node = &body_nodes[nth];
    let (Op::DynamicUpdateSlice, [old, upd, starts @ ..], [res]) =
        (&node.op, &node.operands[..], &node.results[..])
    else {
        return false;
    };
    if hosted.contains(old) || hosted.contains(upd) || hosted.contains(res) {
        return false;
    }
    // Peel sole-use, non-escaping pure byte-preserving views (`Reshape` / same-width `Bitcast`)
    // to locate the actual producing node that `direct_parts` would redirect into `within(bank, off)`.
    let mut cur = *upd;
    let producer_nth = loop {
        if body_results.contains(&cur) || hosted.contains(&cur) {
            return false;
        }
        if val_consumers.get(&cur).is_none_or(|users| users.len() != 1) {
            return false;
        }
        let Some(&prod_nth) = val_to_node.get(&cur) else {
            // Body parameter (given tensor) or outer capture: `direct_parts` cannot redirect `is_given`.
            return false;
        };
        let prod = &body_nodes[prod_nth];
        if let Some(src) = crate::apart::renamed(prod, values) {
            cur = src;
            continue;
        }
        break prod_nth;
    };
    let prod_node = &body_nodes[producer_nth];
    // Reject in-place updaters, dense constants, control/fence/host ops, and multi-write aliases
    // that `direct_parts` (`compile.rs:1695-1713`) refuses to redirect.
    if is_fence_op(&prod_node.op)
        || matches!(
            prod_node.op,
            Op::DynamicUpdateSlice
                | Op::Scatter(_)
                | Op::Constant(_)
                | Op::PartitionId
                | Op::ReplicaId
                | Op::DynamicDim { .. }
                | Op::Barrier
                | Op::Place(_)
                | Op::Constrain(_)
                | Op::PropagationBarrier { .. }
                | Op::Unknown(_)
        )
    {
        return false;
    }
    let bank_shape = &values[*old];
    let upd_shape = &values[*upd];
    if bank_shape.dims.len() != upd_shape.dims.len() || bank_shape.dims.len() != starts.len() {
        return false;
    }
    let upd_bytes = upd_shape.bytes() as u64;
    let bank_bytes = bank_shape.bytes() as u64;
    if upd_bytes == 0 || upd_bytes > bank_bytes {
        return false;
    }
    let mut seen_wide = false;
    let mut linear_off = 0u64;
    for ((&b, &u), start) in bank_shape.dims.iter().zip(&upd_shape.dims).zip(starts) {
        if u > b {
            return false;
        }
        let Some(&at) = constants.get(start) else {
            return false;
        };
        let Ok(s) = u64::try_from(at.clamp(0, i128::from(b - u))) else {
            return false;
        };
        if seen_wide {
            if u != b || s != 0 {
                return false;
            }
        } else if u > 1 {
            seen_wide = true;
        }
        linear_off = linear_off.saturating_mul(b).saturating_add(s);
    }
    let Some(byte_off) = linear_off.checked_mul(bank_shape.element.bytes() as u64) else {
        return false;
    };
    byte_off.is_multiple_of(rime_graph::ALIGN)
        && byte_off.checked_add(upd_bytes).is_some_and(|end| end <= bank_bytes)
}

/// One connected Stage 6 tile-loop cluster proposed by [`propose_tile_loops`] before templates are
/// committed, ready to compete against Stage 4/5 templates in `rime_fusion::partition_milp`.
#[derive(Clone, Debug)]
pub(crate) struct ProposedTileLoop {
    /// Sorted body node indices privately absorbed into this fused tile-loop launch.
    pub(crate) nodes: Vec<usize>,
}

/// Dry-runs Stage 6 producer-consumer loop fusion (`initial_zeros` + `Pass` + `fuse_fold_into_consumers`,
/// before unrelated `beside()` packing) on raw `program.bodies[body]` without mutating `program` or
/// cloning dense constant literals, returning connected tile-loop clusters (`>= 2` nodes) so templates
/// and tile-loops compete jointly in `rime_fusion::rewrite_graph_with_tile_loops` before either commits.
pub(crate) fn propose_tile_loops(
    program: &mut Program,
    body: usize,
    parallel: Parallelism,
    viewable: &HashSet<Value>,
    hosted: &HashSet<Value>,
    aliases: &[(Value, Value)],
    fresh_stacks: &HashMap<Value, Value>,
) -> Vec<ProposedTileLoop> {
    let body_nodes_len = program.bodies[body].nodes.len();
    if body_nodes_len < 2 {
        return Vec::new();
    }
    let args = program.bodies[body].args.clone();
    let results = program.bodies[body].results.clone();
    let constants = crate::flat::constants(program);
    let mut splats: HashMap<Value, Vec<u8>> = HashMap::new();
    let opaque = Arc::new(Kernel::empty(""));
    let mut work = Vec::with_capacity(body_nodes_len);

    // Precompute value -> producing body node index and total consumers inside `body`.
    let mut val_to_node: HashMap<Value, usize> = HashMap::with_capacity(body_nodes_len);
    let mut val_consumers: HashMap<Value, Vec<usize>> = HashMap::new();
    let body_results: HashSet<Value> = results.iter().copied().collect();
    for (nth, node) in program.bodies[body].nodes.iter().enumerate() {
        for &r in &node.results {
            val_to_node.insert(r, nth);
        }
        for &v in node.operands.iter().chain(&node.captures) {
            val_consumers.entry(v).or_default().push(nth);
        }
    }

    // Build dry-run frame without cloning dense non-splat `Op::Constant` payloads, sharing exact
    // fusibility, alias, and `initial_zeros` fresh-stack semantics with `Fuser::frame_in`.
    let orig_values_len = program.values.len();
    for nth in 0..body_nodes_len {
        let node = &program.bodies[body].nodes[nth];
        let reads: Vec<Value> = node.operands.iter().chain(&node.captures).copied().collect();
        let writes = node.results.clone();
        // Dense (non-splat) constants are always `is_tensor` (opaque to loop fusion); skip cloning their bytes.
        if let Op::Constant(literal) = &node.op
            && !literal.splat
        {
            work.push(Work::new(reads, writes, Doing::Kernel(Arc::clone(&opaque))));
            continue;
        }
        if let (Op::Constant(literal), &[value]) = (&node.op, &node.results[..])
            && literal.splat
            && program.values[value].dims.is_empty()
        {
            splats.insert(value, literal.bytes.clone());
        }
        let fence_op = is_fence_op(&node.op);
        let is_tensor_core_dot = matches!(
            (&node.op, &node.operands[..], &node.results[..]),
            (Op::Dot(dot), &[a, b], &[to])
                if on_tensor_cores(dot, &program.values[a], &program.values[b], &program.values[to])
        );
        let is_opaque_op = is_tensor_core_dot
            || program.is_no_fusion(node)
            || matches!(
                node.op,
                Op::Grouped(_)
                    | Op::Composite(_)
                    | Op::Constrain(_)
                    | Op::PropagationBarrier { .. }
                    | Op::Unknown(_)
            )
            || (!matches!(node.op, Op::Barrier)
                && !node_fits(&program.values, &program.bodies, node, parallel.reduces_vectors()));
        let doing = if fence_op {
            Doing::Transfer { channel: 0, to_host: false }
        } else if is_opaque_op {
            Doing::Kernel(Arc::clone(&opaque))
        } else {
            Doing::Node(node.clone())
        };
        work.push(Work::new(reads, writes, doing));
    }

    let empty_winners = HashMap::new();
    let mut fresh = fresh_stacks.clone();
    let mut fuser = Fuser {
        program,
        parallel,
        views: Views::default(),
        constants,
        viewable,
        updated: HashMap::new(),
        refused: BTreeSet::new(),
        hosted,
        fresh: &mut fresh,
        winning_group_of: &empty_winners,
    };
    let mut frame = Frame { args, work, results };
    fuser.initial_zeros(&mut frame);
    let (_, groups) = fuser.fuse_work_to_groups(&frame.args, frame.work, &frame.results, aliases, &mut splats);
    let constants = fuser.constants;
    // Restore `program.values` and `program.origins` to exact pre-proposal state.
    for v in orig_values_len..fuser.program.values.len() {
        fuser.program.origins.remove(&v);
    }
    fuser.program.values.truncate(orig_values_len);

    let mut proposals = Vec::new();
    for group in groups.into_iter().flatten() {
        // Gather all original body node indices computed inside `group`.
        let mut raw_nodes: BTreeSet<usize> = BTreeSet::new();
        let mut root_nodes: BTreeSet<usize> = BTreeSet::new();
        for &r in &group.results {
            if r < orig_values_len && let Some(&nth) = val_to_node.get(&r) {
                raw_nodes.insert(nth);
                root_nodes.insert(nth);
            }
        }
        for part in &group.parts {
            for &(v, _) in part.known.keys() {
                if v < orig_values_len && let Some(&nth) = val_to_node.get(&v) {
                    raw_nodes.insert(nth);
                }
            }
        }
        // Static aligned full-slice `Op::DynamicUpdateSlice` nodes are eliminated at zero launch
        // and traffic cost by `Placer::direct_parts` (`within` view redirection), so exclude them
        // from MILP `TileLoop` covers (promoting their slice producer to root) so they never
        // fabricate phantom launch/byte savings against multi-output hardware templates.
        let excluded_dus: Vec<usize> = raw_nodes
            .iter()
            .copied()
            .filter(|&nth| {
                is_static_aligned_full_slice_dus(
                    &program.values,
                    &program.bodies[body].nodes,
                    nth,
                    &constants,
                    hosted,
                    &body_results,
                    (&val_to_node, &val_consumers),
                )
            })
            .collect();
        for nth in excluded_dus {
            raw_nodes.remove(&nth);
            root_nodes.remove(&nth);
            if let Some(&upd) = program.bodies[body].nodes[nth].operands.get(1)
                && let Some(&prod_nth) = val_to_node.get(&upd)
                && raw_nodes.contains(&prod_nth)
            {
                root_nodes.insert(prod_nth);
            }
        }
        if raw_nodes.len() < 2 {
            continue;
        }
        // Keep only nodes privately owned by this cluster at a strict fixed point: a non-root node
        // stays in `covered` iff none of its results escape `body` AND every consumer of its
        // results also stays in `covered`. Removing a shared intermediate (e.g. a cloned
        // `Broadcast`, `Reshape`, or `Convert`) transitively removes its private ancestors (e.g.
        // `Constant` or `Iota`) so sibling groups never collide on shared constants or form
        // non-convex self-cycles `const -> shared_bcast (outside) -> root`.
        let mut covered: BTreeSet<usize> = raw_nodes;
        let mut prune_queue: VecDeque<usize> = VecDeque::new();
        let mut queued: HashSet<usize> = HashSet::new();
        for &nth in &covered {
            if root_nodes.contains(&nth) {
                continue;
            }
            let node = &program.bodies[body].nodes[nth];
            let is_private = node.results.iter().all(|v| {
                !body_results.contains(v)
                    && val_consumers
                        .get(v)
                        .is_none_or(|users| users.iter().all(|u| covered.contains(u)))
            });
            if !is_private && queued.insert(nth) {
                prune_queue.push_back(nth);
            }
        }
        while let Some(nth) = prune_queue.pop_front() {
            if !covered.remove(&nth) {
                continue;
            }
            let node = &program.bodies[body].nodes[nth];
            for &op_v in node.operands.iter().chain(&node.captures) {
                if let Some(&pred_nth) = val_to_node.get(&op_v)
                    && covered.contains(&pred_nth)
                    && !root_nodes.contains(&pred_nth)
                    && queued.insert(pred_nth)
                {
                    prune_queue.push_back(pred_nth);
                }
            }
        }
        if covered.len() < 2 {
            continue;
        }
        let has_escaping_write = covered.iter().any(|&nth| {
            program.bodies[body].nodes[nth].results.iter().any(|res_v| {
                body_results.contains(res_v)
                    || val_consumers
                        .get(res_v)
                        .is_some_and(|users| users.iter().any(|u| !covered.contains(u)))
            })
        });
        if !has_escaping_write {
            continue;
        }
        proposals.push(ProposedTileLoop { nodes: covered.into_iter().collect() });
    }
    proposals
}

impl Fuser<'_> {

    fn shapes(&self, values: &[Value]) -> Vec<Shape> {
        values.iter().map(|value| self.shape(*value).clone()).collect()
    }

    fn buffers(&self, values: &[Value]) -> Vec<Buffer> {
        let shapes = values.iter().map(|value| self.shape(*value));
        shapes.filter_map(|shape| stored(shape.element).map(|ty| Buffer { ty, count: shape.count() as u64 })).collect()
    }

    /// Has `part` compute `nodes`, all of them on scalars.
    fn scalars(&self, part: &mut Open, nodes: &[Node]) {
        scalars_into(&self.program.values, part, nodes);
    }

    /// The pass that `node` is, which merges runs of its operands as `body` has it.
    fn sort(&self, node: &Node, body: usize, pass: loops::Pass) -> Option<Sort> {
        let body = &self.program.bodies[body];
        // It has two elements of each tensor, whether it looks at them or not.
        let before = sort_comparator(
            &self.program.values,
            &self.program.bodies,
            &self.constants,
            &body.args,
            &body.nodes,
            &body.results,
        )?;
        let shape = self.shape(node.operands[0]);
        let length = shape.dims.last().copied().unwrap_or(1);
        let of = self.buffers(&node.operands).into_iter().map(|buffer| buffer.ty).collect();
        Some(Sort { of, lines: shape.count() as u64 / length, length, pass, before })
    }

    /// Fuses a standalone warp-shared fold group whose row-level results are needed in memory
    /// (such as saved `msq` in training RMSNorm, `(mean, var)` in LayerNorm, or `lse` in Softmax)
    /// into its first matching `[own..., then...]` elementwise consumer group. `loops::write`
    /// emits the row-level stores once on lane 0 (`emit_stores_once`) and replays shared fold
    /// inputs from `FoldCache` across `then`, eliminating a launch and a full HBM reread without
    /// extending any input tensor lifetime.
    fn fuse_fold_into_consumers(
        &mut self,
        items: &[Result<Work, usize>],
        frame_results: &[Value],
        groups: &mut [Option<Group>],
    ) {
        for fold_pos in 0..items.len() {
            let Err(g_fold) = items[fold_pos] else {
                continue;
            };
            let Some(fold_grp) = groups[g_fold].as_ref() else {
                continue;
            };
            if fold_grp.parts.len() != 1
                || fold_grp.updates.is_some()
                || fold_grp.results.is_empty()
                || fold_grp.results.iter().any(|v| self.hosted.contains(v))
            {
                continue;
            }
            let fold_part = &fold_grp.parts[0];
            let Some(ofold) = &fold_part.fold else {
                continue;
            };
            if ofold.joined.is_empty()
                || ofold.dims.is_empty()
                || !ofold.then.is_empty()
                || !fold_part
                    .stores
                    .iter()
                    .all(|p| p.inside.is_empty() && p.by.is_none() && !p.unique)
            {
                continue;
            }
            let rows = fold_part.dims.len();
            let own_at = counters(rows);
            let fold_steps: u64 = fold_part.dims.iter().product();
            let fold_count: u64 = ofold.dims.iter().product();
            let fold_shared = fold_part.fold_shared_extent(&self.program.values);
            let Some(limit) = warp_fold_unsplit_limit(self.parallel, fold_count, fold_steps, fold_shared)
                .filter(|&l| fold_count <= l)
            else {
                continue;
            };
            let identity_at = Index::ravel(&own_at, &fold_part.dims).over(&fold_part.dims);
            let mut eligible_results: HashSet<Value> = HashSet::new();
            let mut seen_store_results: HashSet<usize> = HashSet::new();
            for put in &fold_part.stores {
                let r = fold_grp.results[put.result];
                if !seen_store_results.insert(put.result) {
                    eligible_results.remove(&r);
                    continue;
                }
                if self.shape(r).dims == fold_part.dims
                    && put.at.counters().into_iter().all(|d| d < rows)
                    && put.at.over(&fold_part.dims) == identity_at
                    && (put.of != (r, own_at.clone()) || fold_part.known.contains_key(&put.of))
                {
                    eligible_results.insert(r);
                }
            }
            if eligible_results.is_empty() {
                continue;
            }
            let fold_result_set: HashSet<Value> = fold_grp.results.iter().copied().collect();
            let fold_result_roots: HashSet<Value> =
                fold_grp.results.iter().map(|&v| self.views.viewed(v).0).collect();
            let fold_ask_roots: HashSet<Value> =
                fold_grp.asks.iter().map(|&v| self.views.viewed(v).0).collect();

            let mut intervening = false;
            let mut target = None;
            for (rel_pos, item) in items[(fold_pos + 1)..].iter().enumerate() {
                let pos = fold_pos + 1 + rel_pos;
                match item {
                    Ok(w) => {
                        if w.is_fence()
                            || w.reads.iter().any(|&r| fold_result_roots.contains(&self.views.viewed(r).0))
                            || w.updates()
                                .into_iter()
                                .any(|(_, i)| fold_ask_roots.contains(&self.views.viewed(w.reads[i]).0))
                            || w.writes.iter().any(|&v| fold_ask_roots.contains(&self.views.viewed(v).0))
                        {
                            break;
                        }
                        intervening = true;
                    }
                    Err(g_use) => {
                        let Some(use_grp) = groups[*g_use].as_ref() else {
                            continue;
                        };
                        if use_grp.updates.is_some_and(|u| fold_ask_roots.contains(&self.views.viewed(u).0)) {
                            break;
                        }
                        let reads_fold = use_grp
                            .asks
                            .iter()
                            .any(|&v| fold_result_roots.contains(&self.views.viewed(v).0));
                        if !reads_fold {
                            intervening = true;
                            continue;
                        }
                        // First consumer of `fold_grp`'s results: either fuse here or stop.
                        let fold_win = fold_grp.results.iter().find_map(|v| self.winning_group_of.get(v).copied());
                        let use_win = use_grp.results.iter().find_map(|v| self.winning_group_of.get(v).copied());
                        if (fold_win.is_some() || use_win.is_some()) && fold_win != use_win {
                            break;
                        }
                        if use_grp.parts.len() != 1 {
                            break;
                        }
                        let use_part = &use_grp.parts[0];
                        let all_direct = use_grp
                            .asks
                            .iter()
                            .filter(|&&v| fold_result_roots.contains(&self.views.viewed(v).0))
                            .all(|v| eligible_results.contains(v));
                        let base_ok = use_grp.updates.is_none()
                            && !use_grp.results.iter().any(|v| self.hosted.contains(v))
                            && all_direct;
                        if base_ok {
                            let no_lifetime_growth = !intervening
                                || fold_grp.asks.iter().all(|&v| {
                                    let root = self.views.viewed(v).0;
                                    self.shape(v).count() <= 1
                                        || use_grp.asks.iter().any(|&u| self.views.viewed(u).0 == root)
                                });
                            let merged_asks: HashSet<Value> = use_grp
                                .asks
                                .iter()
                                .copied()
                                .filter(|v| !fold_result_set.contains(v))
                                .chain(fold_grp.asks.iter().copied())
                                .collect();
                            let fits_buffers = fits_buffer_abi(
                                merged_asks.len(),
                                use_grp.results.len() + fold_grp.results.len(),
                                0,
                            );
                            if no_lifetime_growth && fits_buffers {
                                let map_row_indices = |use_rows: usize| -> (Vec<Index>, Vec<Index>) {
                                    let use_row_dims = &use_part.dims[..use_rows];
                                    let mapped: Vec<Index> = if use_row_dims == fold_part.dims.as_slice() {
                                        counters(rows)
                                    } else {
                                        let row_linear = Index::ravel(&counters(use_rows), use_row_dims);
                                        row_linear.unravel(&fold_part.dims, use_row_dims)
                                    };
                                    let expected: Vec<Index> =
                                        mapped.iter().map(|ix| ix.over(&use_part.dims)).collect();
                                    (mapped, expected)
                                };
                                if let Some(use_fold) = &use_part.fold {
                                    // Chained multi-stage warp-shared fold (`Softmax` `max -> sum_exp -> div`,
                                    // `LayerNorm` `mean -> var -> norm`, standalone `mean -> var`): fuse
                                    // `fold_grp` as an earlier stage of `use_grp` when both share identical
                                    // warp-shared `dims` and matching row counts.
                                    let use_rows = use_part.dims.len();
                                    let use_row_steps: u64 = use_part.dims.iter().product();
                                    let use_then_steps: u64 = use_fold.then.iter().product();
                                    if !use_fold.joined.is_empty()
                                        && use_fold.dims == ofold.dims
                                        && use_row_steps == fold_steps
                                        && use_then_steps <= limit
                                    {
                                        let (mapped_fold_rows, expected_at) = map_row_indices(use_rows);
                                        if let Some(refs) =
                                            use_part.collect_target_refs(&fold_result_set, &expected_at, use_rows)
                                            && !refs.is_empty()
                                        {
                                            target = Some((pos, *g_use, use_rows, mapped_fold_rows, refs, true));
                                        }
                                    }
                                } else {
                                    // Choose a row-factorized prefix `use_part.dims[..use_rows]` whose
                                    // product equals `fold_steps` (supporting reshaped `[B, S]` <-> `[B*S]`,
                                    // 1-D `[]` -> `[D]` folds, and same-row-grid `use_rows == dims.len()`
                                    // row epilogues such as saved `msq -> rsqrt(msq)`), preferring exact
                                    // `then == ofold.dims` so `FoldCache` fires cleanly.
                                    let mut prefix_prod = 1u64;
                                    let mut candidates: Vec<usize> = Vec::new();
                                    for (use_rows, &d) in use_part.dims.iter().enumerate() {
                                        if prefix_prod == fold_steps {
                                            candidates.push(use_rows);
                                        }
                                        prefix_prod = prefix_prod.saturating_mul(d);
                                    }
                                    if prefix_prod == fold_steps {
                                        candidates.push(use_part.dims.len());
                                    }
                                    candidates.sort_by_key(|&ur| {
                                        let exact_rows = use_part.dims[..ur] == fold_part.dims[..];
                                        let exact_then = use_part.dims[ur..] == ofold.dims[..];
                                        (!exact_then, !exact_rows, std::cmp::Reverse(ur))
                                    });
                                    for use_rows in candidates {
                                        let after: u64 = use_part.dims[use_rows..].iter().product();
                                        let row_epilogue = use_rows == use_part.dims.len();
                                        if after > limit || (!row_epilogue && after <= 1) {
                                            continue;
                                        }
                                        if row_epilogue
                                            && !use_part
                                                .stores
                                                .iter()
                                                .all(|p| p.inside.is_empty() && p.by.is_none() && !p.unique)
                                        {
                                            continue;
                                        }
                                        let (mapped_fold_rows, expected_at) = map_row_indices(use_rows);
                                        if row_epilogue
                                            && use_grp.results.len() == 1
                                            && eligible_results.iter().any(|&r| {
                                                use_part.is_pure_linear_copy_of(&(r, expected_at.clone()), self.shape(r))
                                            })
                                        {
                                            continue;
                                        }
                                        if let Some(refs) =
                                            use_part.collect_target_refs(&fold_result_set, &expected_at, use_rows)
                                            && !refs.is_empty()
                                        {
                                            target = Some((pos, *g_use, use_rows, mapped_fold_rows, refs, false));
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
            }

            if let Some((use_pos, g_use, use_rows, mapped_fold_rows, refs, chain_fold)) = target {
                // Prepare a transformed preview of `fold_part` and freshen any colliding
                // body-private scalar IDs (e.g. when two `Op::Reduce` ops share one `@add` body)
                // before mutating either group.
                let mut fold_part_pre = groups[g_fold].as_ref().expect("fold group").parts[0].clone();
                let (use_dims_pre, use_starts_len) = {
                    let use_part = &groups[g_use].as_ref().expect("use group").parts[0];
                    (use_part.dims.clone(), use_part.starts.len())
                };
                let over_dims = fold_part_pre.fold.as_ref().expect("fold present").dims.clone();
                let over_len = over_dims.len();
                let new_row_dims = use_dims_pre[..use_rows].to_vec();
                if new_row_dims != fold_part_pre.dims {
                    let mut new_fold_extents = new_row_dims.clone();
                    new_fold_extents.extend_from_slice(&over_dims);
                    fold_part_pre.map_indices(&|at| {
                        at.with_dims(
                            &|d| {
                                if d < rows {
                                    mapped_fold_rows[d].clone()
                                } else {
                                    Index::dim(d - rows + use_rows)
                                }
                            },
                            &new_fold_extents,
                        )
                    });
                }
                fold_part_pre.shift_starts(use_starts_len);
                if chain_fold {
                    let collide: Vec<Value> = {
                        let fold_grp_ref = groups[g_fold].as_ref().expect("fold group");
                        let use_part_ref = &groups[g_use].as_ref().expect("use group").parts[0];
                        let use_known_vals: HashSet<Value> =
                            use_part_ref.known.keys().map(|(v, _)| *v).collect();
                        fold_part_pre
                            .known
                            .keys()
                            .map(|(v, _)| *v)
                            .filter(|v| {
                                use_known_vals.contains(v)
                                    && !fold_grp_ref.asks.contains(v)
                                    && !fold_grp_ref.results.contains(v)
                            })
                            .collect::<BTreeSet<_>>()
                            .into_iter()
                            .collect()
                    };
                    if !collide.is_empty() {
                        let mut remap = HashMap::with_capacity(collide.len());
                        for v in collide {
                            let shape = self.shape(v).clone();
                            remap.insert(v, self.value(shape.element, shape.dims));
                        }
                        fold_part_pre.remap_values(&remap);
                    }
                    let use_part_ref = &groups[g_use].as_ref().expect("use group").parts[0];
                    if fold_part_pre.known.keys().any(|k| use_part_ref.known.contains_key(k)) {
                        continue;
                    }
                }
                let mut live_after: HashSet<Value> = frame_results
                    .iter()
                    .map(|&v| self.views.viewed(v).0)
                    .filter(|r| fold_result_roots.contains(r))
                    .collect();
                for later in &items[(use_pos + 1)..] {
                    match later {
                        Ok(w) => {
                            for &r in &w.reads {
                                let root = self.views.viewed(r).0;
                                if fold_result_roots.contains(&root) {
                                    live_after.insert(root);
                                }
                            }
                        }
                        Err(g_later) => {
                            if let Some(later_grp) = groups[*g_later].as_ref() {
                                for &r in later_grp.asks.iter().chain(later_grp.updates.iter()) {
                                    let root = self.views.viewed(r).0;
                                    if fold_result_roots.contains(&root) {
                                        live_after.insert(root);
                                    }
                                }
                            }
                        }
                    }
                }
                let fold_grp = groups[g_fold].take().expect("fold group present");
                let mut fold_part = fold_part_pre;
                let use_grp = groups[g_use].as_mut().expect("use group present");
                let use_part = &mut use_grp.parts[0];
                let mut ofold = fold_part.fold.take().expect("fold present");
                if chain_fold {
                    let k1 = ofold.inits.len();
                    let parallel_stage0 = ofold.stages.len() <= 1 && {
                        let ufold = use_part.fold.as_ref().expect("consumer fold present");
                        let u0 = ufold.stages.first().copied().unwrap_or(ufold.inits.len());
                        let stage0_roots: Vec<At> = ufold.inits[..u0]
                            .iter()
                            .chain(&ufold.next[..u0])
                            .chain(&ufold.joined[..u0])
                            .cloned()
                            .collect();
                        !use_part.reaches_any(&stage0_roots, &fold_result_set)
                    };
                    let ufold = use_part.fold.take().expect("consumer fold present");
                    use_part.shift_held(k1);
                    let stages = if parallel_stage0 {
                        if ufold.stages.len() <= 1 {
                            Vec::new()
                        } else {
                            ufold.stages.into_iter().map(|end| k1 + end).collect()
                        }
                    } else {
                        let mut stages = if ofold.stages.is_empty() { vec![k1] } else { ofold.stages };
                        if ufold.stages.is_empty() {
                            stages.push(k1 + ufold.inits.len());
                        } else {
                            stages.extend(ufold.stages.into_iter().map(|end| k1 + end));
                        }
                        stages
                    };
                    ofold.inits.extend(ufold.inits);
                    ofold.next.extend(ufold.next);
                    ofold.joined.extend(ufold.joined);
                    ofold.then = ufold.then;
                    ofold.stages = stages;
                    use_part.fold = Some(ofold);
                } else {
                    let then = use_part.dims[use_rows..].to_vec();
                    use_part.renumber(&|dim| if dim < use_rows { dim } else { dim + over_len });
                    use_part.dims.truncate(use_rows);
                    ofold.then = then;
                    use_part.fold = Some(ofold);
                }
                use_part.starts.extend(fold_part.starts);
                use_part.known.extend(fold_part.known);
                let mut new_result_slot: Vec<Option<usize>> = Vec::with_capacity(fold_grp.results.len());
                for &r in &fold_grp.results {
                    let root = self.views.viewed(r).0;
                    if live_after.contains(&root) || !eligible_results.contains(&r) {
                        new_result_slot.push(Some(use_grp.results.len()));
                        use_grp.results.push(r);
                    } else {
                        new_result_slot.push(None);
                    }
                }
                let mut stored_of: HashMap<Value, At> = HashMap::with_capacity(fold_part.stores.len());
                for mut put in fold_part.stores {
                    let r = fold_grp.results[put.result];
                    if eligible_results.contains(&r) {
                        stored_of.insert(r, put.of.clone());
                    }
                    if let Some(slot) = new_result_slot[put.result] {
                        put.result = slot;
                        use_part.stores.push(put);
                    }
                }
                for key in refs {
                    if let Some(fold_of) = stored_of.get(&key.0) && *fold_of != key {
                        use_part.known.insert(key, Made::Same(fold_of.clone()));
                    }
                }
                for r in &fold_grp.results {
                    use_grp.asks.remove(r);
                }
                use_grp.asks.extend(&fold_grp.asks);
                use_grp.folded = use_grp.folded.merge_folded(fold_grp.folded);
            }
        }
    }

    /// Lowers a fused `Group` into `(Loops, reads, writes, folded)` without mutating `Fuser`,
    /// shared between [`Self::finish`] and donated-alias verification in `Pass::stores_where_asked`.
    fn lower_group(&self, group: Group) -> (Loops, Vec<Value>, Vec<Value>, KernelCost) {
        let mut writer = Writer {
            values: &self.program.values,
            constants: &self.constants,
            inputs: group.updates.into_iter().collect(),
        };
        let parts = group.parts.into_iter().map(|part| writer.part(part)).collect();
        let mut reads = writer.inputs;
        let in_place = if group.updates.is_some() { vec![(0, 0)] } else { Vec::new() };
        let mut loops = Loops {
            inputs: self.buffers(&reads),
            outputs: self.buffers(&group.results),
            parts,
            in_place,
            scalars: Vec::new(),
        };
        if let Some(into) = group.updates.filter(|_| !loops.can_update(0, 0)) {
            // The update is made of elements it may be stored over, and so of the value as it is before.
            let nodes = loops.parts.iter_mut().flat_map(|part| &mut part.nodes);
            for node in nodes {
                if let loops::Node::Load { input: input @ 0, .. } = node {
                    *input = reads.len();
                }
            }
            loops.inputs.push(loops.inputs[0]);
            reads.push(into);
        }
        (loops, reads, group.results, group.folded)
    }

    /// The work that `group` is; none where its result has the bytes of something else.
    fn finish(
        &mut self,
        group: Group,
        idx: usize,
        frame_defined: &HashSet<Value>,
        mutated_in_frame: &mut HashSet<Value>,
        reads_by_value: &mut HashMap<Value, Vec<usize>>,
        fence_prefix: &[usize],
    ) -> Option<Work> {
        if let Some(into) = group.updates {
            self.updated.insert(group.results[0], into);
        }
        let (loops, reads, writes, folded) = self.lower_group(group);
        // Bytes side by side of what nothing writes, as a layer of a stack of weights or an
        // immutable workspace bank, are read where they are, from a place where any tensor may start.
        if let Some(offset) = copied_from(&loops) {
            let (source, result) = (reads[0], writes[0]);
            let (host, to_host) = (self.hosted.contains(&source), self.hosted.contains(&result));
            let (from, at) = self.views.viewed(source);
            let merge_uses = |reads_by_value: &mut HashMap<Value, Vec<usize>>, from: Value, result: Value, idx: usize| {
                let moved = reads_by_value.remove(&result).unwrap_or_default();
                let entry = reads_by_value.entry(from).or_default();
                entry.retain(|&u| u != idx);
                entry.extend(moved);
            };
            if host == to_host && loops.inputs[0].count == loops.outputs[0].count {
                self.views.same.insert(result, source);
                if mutated_in_frame.contains(&result) {
                    mutated_in_frame.insert(from);
                }
                merge_uses(reads_by_value, from, result, idx);
                return None;
            }
            let workspace_view = !host
                && !to_host
                && frame_defined.contains(&from)
                && !mutated_in_frame.contains(&from)
                && !mutated_in_frame.contains(&result)
                && !self.updated.contains_key(&from)
                && !self.hosted.contains(&from)
                && {
                    let result_last = reads_by_value.get(&result).and_then(|v| v.iter().copied().max()).unwrap_or(idx);
                    let from_other_last = reads_by_value
                        .get(&from)
                        .and_then(|v| v.iter().copied().filter(|&u| u != idx).max());
                    result_last < usize::MAX
                        && (from_other_last.is_some_and(|other| result_last <= other)
                            || (fence_prefix[result_last + 1] == fence_prefix[idx]
                                && self.shape(result).bytes().saturating_mul(8) >= self.shape(from).bytes()))
                };
            if !host && !to_host && (self.may_view(from) || workspace_view) {
                self.views.within.insert(result, (from, at + offset));
                merge_uses(reads_by_value, from, result, idx);
                return None;
            }
        }
        Some(Work { reads, writes, doing: Doing::Loops(Box::new(loops)), folded })
    }
}

/// Of `loops`, of more than a block's steps on a device of `device` threads, the same with each fold that the threads of
/// a warp share taken by a thread alone, where those are a block's steps or fewer and no fold is of more turns than a
/// launch is worth: the launch that they save as a phase of their neighbours' is worth more than the turns that the
/// warp saves each step (`FOLD`). A fold that goes over steps after it stays shared: the warp's threads store those side
/// by side, and a thread alone would one after another.
fn alone(loops: &Loops, device: Parallelism) -> Option<Loops> {
    let shared = |part: &Part| part.fold.as_ref().is_some_and(|fold| !fold.joined.is_empty());
    let short = |part: &Part| {
        part.fold.as_ref().is_none_or(|fold| fold.then.is_empty() && fold.dims.iter().product::<u64>() <= FOLD)
    };
    if !loops.parts.iter().any(shared) || !loops.parts.iter().all(short) {
        return None;
    }
    let mut alone = loops.clone();
    alone.parts.iter_mut().filter_map(|part| part.fold.as_mut()).for_each(|fold| fold.joined.clear());
    alone.phase_steps(device).is_ok_and(|steps| steps <= BLOCK).then_some(alone)
}

/// The input positions at which `work` reads `value`, itself or an overlapping view.
pub(crate) fn reads_overlapping(work: &Work, value: Value, views: &Views, program: &Program) -> Vec<usize> {
    (0..work.reads.len())
        .filter(|&nth| views.overlaps(program, work.reads[nth], value))
        .collect()
}

/// Whether `work` can compute `value` in `old`'s storage in place: it reads nothing overlapping
/// `old`, or only what its loop/phase can safely overwrite via [`Loops::try_update`]. Single owner
/// shared by `Placer::updates` and alias co-packing (`can_alias_all`).
pub(crate) fn try_update_work(
    work: &mut Work,
    value: Value,
    old: Value,
    views: &Views,
    program: &Program,
) -> bool {
    // Each arm gets the original value in its goal. It decides where the old bytes are dead, just
    // as a loop body does. A branch that returns the donor itself then performs no update.
    if matches!(work.doing, Doing::Choose { .. }) {
        return true;
    }
    let reads = reads_overlapping(work, old, views, program);
    let to = work.writes.iter().position(|&write| write == value).expect("the result being placed");
    match reads[..] {
        [] => true,
        [from] if work.updates().contains(&(to, from)) => true,
        [from] => {
            let (loops, output, input) = match &mut work.doing {
                Doing::Loops(loops) => (loops.as_mut(), to, from),
                Doing::Phases(phases) => match (phases.stored(to), phases.given(from)) {
                    (Some((phase, output)), Some((of, input))) if phase == of => {
                        (&mut phases.phases[phase], output, input)
                    }
                    _ => return false,
                },
                _ => return false,
            };
            loops.try_update(output, input)
        }
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct Span {
    base: Value,
    value: Value,
    start: u64,
    len: u64,
}

impl Span {
    fn of(value: Value, views: &Views, program: &Program) -> Self {
        let (base, start) = views.viewed(value);
        let len = program.values[value].bytes() as u64;
        Self { base, value, start, len }
    }

    #[inline]
    fn overlaps(self, other: Self) -> bool {
        self.base == other.base
            && (self.value == other.value
                || rime_graph::overlap(self.start, self.len, other.start, other.len))
    }
}

/// Pre-resolved byte intervals for a single `Work` item (`reads`, `writes` including in-place
/// updated inputs, and donated `alias_targets`), eliminating repeated `views.viewed` traversals
/// and temporary `Vec` allocations across `copack_alias_siblings`, `defer_alias_writers`, and `beside`.
struct WorkSpans {
    reads: Vec<Span>,
    writes: Vec<Span>,
    targets: Vec<Span>,
}

impl WorkSpans {
    fn of(work: &Work, alias_of: &HashMap<Value, Value>, views: &Views, program: &Program) -> Self {
        let reads = work.reads.iter().map(|&v| Span::of(v, views, program)).collect();
        let writes = work
            .writes
            .iter()
            .copied()
            .chain(work.updates().into_iter().map(|(_, input)| work.reads[input]))
            .map(|v| Span::of(v, views, program))
            .collect();
        let targets = work
            .writes
            .iter()
            .filter_map(|&w| alias_of.get(&views.is(w)).copied())
            .map(|v| Span::of(v, views, program))
            .collect();
        Self { reads, writes, targets }
    }
}

fn spans_overlap(a: &[Span], b: &[Span]) -> bool {
    a.iter().any(|&x| b.iter().any(|&y| x.overlaps(y)))
}

/// True data/in-place hazard between `before` and `next` (without alias targets).
fn data_waits_spans(before: &WorkSpans, next: &WorkSpans) -> bool {
    spans_overlap(&before.writes, &next.reads)
        || spans_overlap(&next.writes, &before.reads)
        || spans_overlap(&before.writes, &next.writes)
}

fn reads_alias_spans(reader: &WorkSpans, writer: &WorkSpans) -> bool {
    !writer.targets.is_empty() && spans_overlap(&reader.reads, &writer.targets)
}

/// Per-segment inverted index of `reads`, `writes`, and `targets` keyed by `Span::base`.
#[derive(Default)]
struct SpanIndex {
    reads: HashMap<Value, BTreeSet<usize>>,
    writes: HashMap<Value, BTreeSet<usize>>,
    targets: HashMap<Value, BTreeSet<usize>>,
}

impl SpanIndex {
    fn insert(&mut self, idx: usize, spans: &WorkSpans) {
        for &r in &spans.reads {
            self.reads.entry(r.base).or_default().insert(idx);
        }
        for &w in &spans.writes {
            self.writes.entry(w.base).or_default().insert(idx);
        }
        for &t in &spans.targets {
            self.targets.entry(t.base).or_default().insert(idx);
        }
    }

    fn remove(&mut self, idx: usize, spans: &WorkSpans) {
        for &r in &spans.reads {
            if let Some(set) = self.reads.get_mut(&r.base) {
                set.remove(&idx);
            }
        }
        for &w in &spans.writes {
            if let Some(set) = self.writes.get_mut(&w.base) {
                set.remove(&idx);
            }
        }
        for &t in &spans.targets {
            if let Some(set) = self.targets.get_mut(&t.base) {
                set.remove(&idx);
            }
        }
    }

    fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.targets.clear();
    }

    fn last_reader_of_targets(
        &self,
        targets: &[Span],
        range: impl std::ops::RangeBounds<usize> + Clone,
        spans: &[WorkSpans],
        active: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let mut last = None;
        for &target in targets {
            let Some(readers) = self.reads.get(&target.base) else {
                continue;
            };
            for &idx in readers.range(range.clone()).rev() {
                if last.is_some_and(|best| idx <= best) {
                    break;
                }
                if active(idx) && spans[idx].reads.iter().any(|&r| r.overlaps(target)) {
                    last = Some(idx);
                    break;
                }
            }
        }
        last
    }

    fn has_data_wait_in(
        &self,
        item: &WorkSpans,
        range: impl std::ops::RangeBounds<usize> + Clone,
        spans: &[WorkSpans],
        active: impl Fn(usize) -> bool,
    ) -> bool {
        let check_map = |map: &HashMap<Value, BTreeSet<usize>>, queries: &[Span], want_writes: bool| {
            queries.iter().any(|&q| {
                map.get(&q.base).is_some_and(|set| {
                    set.range(range.clone()).any(|&idx| {
                        active(idx) && {
                            let other = if want_writes { &spans[idx].writes } else { &spans[idx].reads };
                            other.iter().any(|&s| s.overlaps(q))
                        }
                    })
                })
            })
        };
        check_map(&self.writes, &item.reads, true)
            || check_map(&self.reads, &item.writes, false)
            || check_map(&self.writes, &item.writes, true)
    }

    fn has_target_read_in(
        &self,
        reader: &WorkSpans,
        range: impl std::ops::RangeBounds<usize> + Clone,
        spans: &[WorkSpans],
        active: impl Fn(usize) -> bool,
    ) -> bool {
        reader.reads.iter().any(|&r| {
            self.targets.get(&r.base).is_some_and(|set| {
                set.range(range.clone()).any(|&idx| {
                    active(idx) && spans[idx].targets.iter().any(|&t| r.overlaps(t))
                })
            })
        })
    }

    fn has_reader_of_targets_in(
        &self,
        writer: &WorkSpans,
        range: impl std::ops::RangeBounds<usize> + Clone,
        spans: &[WorkSpans],
        active: impl Fn(usize) -> bool,
    ) -> bool {
        writer.targets.iter().any(|&t| {
            self.reads.get(&t.base).is_some_and(|set| {
                set.range(range.clone()).any(|&idx| {
                    active(idx) && spans[idx].reads.iter().any(|&r| r.overlaps(t))
                })
            })
        })
    }
}

/// Stably partitions `slice` in place so `!move_last` elements precede `move_last` elements,
/// touching only `slice` (`O(slice.len())`, zero suffix shifting).
fn stable_partition_in_place<T>(slice: &mut [T], move_last: &[bool]) {
    let n = slice.len();
    debug_assert_eq!(n, move_last.len());
    let mut order = Vec::with_capacity(n);
    order.extend((0..n).filter(|&k| !move_last[k]));
    order.extend((0..n).filter(|&k| move_last[k]));
    let mut placed = vec![false; n];
    for start in 0..n {
        if placed[start] || order[start] == start {
            placed[start] = true;
            continue;
        }
        let mut cur = start;
        while !placed[order[cur]] {
            let next = order[cur];
            placed[cur] = true;
            slice.swap(cur, next);
            cur = next;
        }
        placed[cur] = true;
    }
}

/// Lazy descending k-way merge over a small set of `BTreeSet<usize>` ranges (avoids materializing
/// all prior entries when a conflict or match stops early).
struct RevMerge<'a> {
    iters: Vec<(usize, std::collections::btree_set::Range<'a, usize>)>,
}

impl<'a> RevMerge<'a> {
    fn new() -> Self {
        Self { iters: Vec::new() }
    }

    fn push_range(&mut self, set: Option<&'a BTreeSet<usize>>, min_at: usize) {
        if let Some(set) = set {
            let mut iter = set.range(min_at..);
            if let Some(&last) = iter.next_back() {
                self.iters.push((last, iter));
            }
        }
    }

    fn next_max(&mut self) -> Option<usize> {
        let best_i = (0..self.iters.len()).max_by_key(|&i| self.iters[i].0)?;
        let val = self.iters[best_i].0;
        if let Some(&prev) = self.iters[best_i].1.next_back() {
            self.iters[best_i].0 = prev;
        } else {
            let _ = self.iters.swap_remove(best_i);
        }
        Some(val)
    }
}

/// Applies `transform` independently to each contiguous fence-free segment of `work`.
fn transform_fence_free_segments(
    work: Vec<Work>,
    mut transform: impl FnMut(Vec<Work>) -> Vec<Work>,
) -> Vec<Work> {
    let mut out = Vec::with_capacity(work.len());
    let mut seg = Vec::new();
    for item in work {
        if item.is_fence() {
            if !seg.is_empty() {
                out.extend(transform(std::mem::take(&mut seg)));
            }
            out.push(item);
        } else {
            seg.push(item);
        }
    }
    if !seg.is_empty() {
        out.extend(transform(seg));
    }
    out
}

/// Verifies that every alias-bound output in `work` still satisfies `try_update_work` together
/// with all other alias outputs in `work`.
fn can_alias_all(
    work: &Work,
    alias_of: &HashMap<Value, Value>,
    views: &Views,
    program: &Program,
) -> bool {
    let mut test = work.clone();
    for &written in &work.writes {
        let Some(&old) = alias_of.get(&views.is(written)) else {
            continue;
        };
        if !try_update_work(&mut test, written, old, views, program) {
            return false;
        }
    }
    true
}

/// Whether moving `moving_later` past `staying_earlier` would place a read of some donated root
/// (or overlapping view) after an earlier work that aliases that donated root.
fn creates_reverse_alias_hazard_spans(moving_later: &[&WorkSpans], staying_earlier: &[&WorkSpans]) -> bool {
    let mut targets_by_base: HashMap<Value, Vec<Span>> = HashMap::new();
    for earlier in staying_earlier {
        for &t in &earlier.targets {
            targets_by_base.entry(t.base).or_default().push(t);
        }
    }
    if targets_by_base.is_empty() {
        return false;
    }
    moving_later.iter().any(|moved| {
        moved.reads.iter().any(|&r| {
            targets_by_base
                .get(&r.base)
                .is_some_and(|ts| ts.iter().any(|&t| r.overlaps(t)))
        })
    })
}

/// Co-packs donated alias writers with same-shape `Doing::Loops` siblings that still read their
/// donated input before unrelated horizontal packing consumes the `MOST_BUFFERS` budget. Moving an
/// earlier alias writer (such as Adam `m`/`v`) forward into its later reader (such as a parameter
/// update fused with a late bf16 cast) lets `Loops::try_update` merge both into one part via
/// `Part::together`, preserving in-place aliasing and deduplicating shared arithmetic.
fn copack_alias_siblings(
    work: Vec<Work>,
    alias_of: &HashMap<Value, Value>,
    views: &Views,
    program: &Program,
) -> Vec<Work> {
    if alias_of.is_empty() {
        return work;
    }
    transform_fence_free_segments(work, |seg| {
        let n = seg.len();
        let mut spans: Vec<WorkSpans> = seg
            .iter()
            .map(|w| WorkSpans::of(w, alias_of, views, program))
            .collect();
        let mut index = SpanIndex::default();
        for (idx, sp) in spans.iter().enumerate() {
            index.insert(idx, sp);
        }
        let mut slots: Vec<Option<Work>> = seg.into_iter().map(Some).collect();
        for i in 0..n {
            if !matches!(slots[i].as_ref().map(|w| &w.doing), Some(Doing::Loops(_)))
                || spans[i].targets.is_empty()
            {
                continue;
            }
            let target = if let Some(j) =
                index.last_reader_of_targets(&spans[i].targets, (i + 1).., &spans, |k| slots[k].is_some())
            {
                let legal = matches!(slots[j].as_ref().map(|w| &w.doing), Some(Doing::Loops(_)))
                    && fit_beside(slots[j].as_ref().unwrap(), slots[i].as_ref().unwrap())
                    && !index.has_data_wait_in(&spans[i], (i + 1)..=j, &spans, |k| slots[k].is_some())
                    && !index.has_target_read_in(&spans[i], (i + 1)..j, &spans, |k| slots[k].is_some());
                legal.then_some(j)
            } else if let Some(p) =
                index.last_reader_of_targets(&spans[i].targets, ..i, &spans, |k| slots[k].is_some())
            {
                // No later reader: check the latest earlier compatible `Doing::Loops` reader of our
                // donated root (closing cyclic permutations like `A=a-b, B=b-c, C=c-a` even past
                // unrelated banks before `beside` saturates `MOST_BUFFERS`).
                let legal = matches!(slots[p].as_ref().map(|w| &w.doing), Some(Doing::Loops(_)))
                    && fit_beside(slots[p].as_ref().unwrap(), slots[i].as_ref().unwrap())
                    && !index.has_data_wait_in(&spans[i], p..i, &spans, |k| slots[k].is_some())
                    && !index.has_reader_of_targets_in(&spans[i], (p + 1)..i, &spans, |k| slots[k].is_some());
                legal.then_some(p)
            } else {
                None
            };
            if let Some(dest) = target {
                let candidate = join(
                    slots[dest].as_ref().unwrap().clone(),
                    slots[i].as_ref().unwrap().clone(),
                );
                if can_alias_all(&candidate, alias_of, views, program) {
                    index.remove(i, &spans[i]);
                    index.remove(dest, &spans[dest]);
                    slots[i] = None;
                    spans[dest] = WorkSpans::of(&candidate, alias_of, views, program);
                    slots[dest] = Some(candidate);
                    index.insert(dest, &spans[dest]);
                }
            }
        }
        slots.into_iter().flatten().collect()
    })
}

/// Topologically defers any remaining alias writer past later independent readers of its donated
/// input (including view overlaps) within each fence-free segment so `Placer::is_over` holds.
fn defer_alias_writers(
    work: Vec<Work>,
    alias_of: &HashMap<Value, Value>,
    views: &Views,
    program: &Program,
) -> Vec<Work> {
    if alias_of.is_empty() {
        return work;
    }
    transform_fence_free_segments(work, |mut seg| {
        let mut spans: Vec<WorkSpans> = seg
            .iter()
            .map(|w| WorkSpans::of(w, alias_of, views, program))
            .collect();
        let mut index = SpanIndex::default();
        for (idx, sp) in spans.iter().enumerate() {
            index.insert(idx, sp);
        }
        let max_moves = seg.len();
        let mut scan_hi = seg.len();
        for _ in 0..max_moves {
            let mut moved_hi = None;
            for i in (0..scan_hi).rev() {
                if spans[i].targets.is_empty() {
                    continue;
                }
                let Some(j) = index.last_reader_of_targets(&spans[i].targets, (i + 1).., &spans, |_| true) else {
                    continue;
                };
                // Closure of works in `i..=j` that transitively depend on `seg[i]`, in O(span).
                let span = j - i + 1;
                let mut in_closure = vec![false; span];
                in_closure[0] = true;
                let mut cl_reads: HashMap<Value, Vec<Span>> = HashMap::new();
                let mut cl_writes: HashMap<Value, Vec<Span>> = HashMap::new();
                let record = |sp: &WorkSpans,
                              cl_reads: &mut HashMap<Value, Vec<Span>>,
                              cl_writes: &mut HashMap<Value, Vec<Span>>| {
                    for &r in &sp.reads {
                        cl_reads.entry(r.base).or_default().push(r);
                    }
                    for &w in &sp.writes {
                        cl_writes.entry(w.base).or_default().push(w);
                    }
                };
                record(&spans[i], &mut cl_reads, &mut cl_writes);
                let hits = |map: &HashMap<Value, Vec<Span>>, list: &[Span]| {
                    list.iter().any(|&s| map.get(&s.base).is_some_and(|vs| vs.iter().any(|&v| s.overlaps(v))))
                };
                for rel in 1..span {
                    let sp = &spans[i + rel];
                    if hits(&cl_writes, &sp.reads) || hits(&cl_reads, &sp.writes) || hits(&cl_writes, &sp.writes) {
                        in_closure[rel] = true;
                        record(sp, &mut cl_reads, &mut cl_writes);
                    }
                }
                if in_closure[span - 1] {
                    continue;
                }
                let moving_later: Vec<&WorkSpans> = (0..span)
                    .filter(|&rel| in_closure[rel])
                    .map(|rel| &spans[i + rel])
                    .collect();
                let staying_earlier: Vec<&WorkSpans> = (1..span)
                    .filter(|&rel| !in_closure[rel])
                    .map(|rel| &spans[i + rel])
                    .collect();
                if creates_reverse_alias_hazard_spans(&moving_later, &staying_earlier) {
                    continue;
                }
                for (k, sp) in spans.iter().enumerate().take(j + 1).skip(i) {
                    index.remove(k, sp);
                }
                stable_partition_in_place(&mut seg[i..=j], &in_closure);
                stable_partition_in_place(&mut spans[i..=j], &in_closure);
                for (k, sp) in spans.iter().enumerate().take(j + 1).skip(i) {
                    index.insert(k, sp);
                }
                moved_hi = Some(j + 1);
                break;
            }
            let Some(next_hi) = moved_hi else {
                break;
            };
            scan_hi = next_hi;
        }
        seg
    })
}

#[derive(Default)]
struct EpochReads {
    whole: Option<usize>,
    slice_all: Option<usize>,
    slices: std::collections::BTreeMap<(u64, u64), usize>,
    max_slice_len: u64,
}

impl EpochReads {
    fn record(&mut self, start: u64, len: u64, base_bytes: u64, ep: usize) {
        if start == 0 && len >= base_bytes {
            self.whole = Some(self.whole.map_or(ep, |cur| cur.min(ep)));
        } else {
            self.slice_all = Some(self.slice_all.map_or(ep, |cur| cur.min(ep)));
            self.max_slice_len = self.max_slice_len.max(len);
            self.slices
                .entry((start, start + len))
                .and_modify(|cur| *cur = (*cur).min(ep))
                .or_insert(ep);
        }
    }

    fn min_overlapping(&self, start: u64, len: u64, base_bytes: u64) -> Option<usize> {
        let mut best = self.whole;
        if start == 0 && len >= base_bytes {
            if let Some(s) = self.slice_all {
                best = Some(best.map_or(s, |cur| cur.min(s)));
            }
            return best;
        }
        if self.slices.is_empty() {
            return best;
        }
        let end = start.saturating_add(len);
        let min_off = start.saturating_sub(self.max_slice_len.saturating_sub(1));
        for (&(off, s_end), &ep) in self.slices.range((min_off, 0)..(end, 0)) {
            if s_end > start && off < end {
                best = Some(best.map_or(ep, |cur| cur.min(ep)));
            }
        }
        best
    }
}

/// Earliest fence index (`0..=total_fences`) matching `is_fence` reachable from each work's
/// consumers. Keeping horizontal `beside()` merges within one consumer-fence epoch prevents a
/// tiny scalar feeding an early collective/barrier from pinning multi-GiB future-layer loops
/// into the same kernel (and conversely prevents future-layer loops from stalling collectives).
fn consumer_fence_epoch_for(
    work: &[Work],
    spans: &[WorkSpans],
    results: &[Value],
    views: &Views,
    program: &Program,
    is_fence: impl Fn(&Work) -> bool,
) -> Vec<usize> {
    let n = work.len();
    let mut fence_before = Vec::with_capacity(n + 1);
    let mut fences = 0usize;
    for w in work {
        fence_before.push(fences);
        if is_fence(w) {
            fences += 1;
        }
    }
    let total_fences = fences;
    let result_roots: HashSet<Value> = results.iter().map(|&r| views.viewed(r).0).collect();
    let mut read_epochs: HashMap<Value, EpochReads> = HashMap::new();
    let mut zero_epochs: HashMap<Value, usize> = HashMap::new();
    let mut epoch = vec![total_fences; n];
    for idx in (0..n).rev() {
        let ep = if is_fence(&work[idx]) {
            fence_before[idx]
        } else {
            let mut earliest = usize::MAX;
            for &w in &spans[idx].writes {
                if result_roots.contains(&w.base) {
                    earliest = earliest.min(total_fences);
                }
                if w.len == 0 {
                    if let Some(&e) = zero_epochs.get(&w.value) {
                        earliest = earliest.min(e);
                    }
                } else if let Some(re) = read_epochs.get(&w.base) {
                    let base_bytes = program.values[w.base].bytes() as u64;
                    if let Some(e) = re.min_overlapping(w.start, w.len, base_bytes) {
                        earliest = earliest.min(e);
                    }
                }
            }
            if earliest == usize::MAX { fence_before[idx] } else { earliest }
        };
        epoch[idx] = ep;
        for &r in &spans[idx].reads {
            if r.len == 0 {
                zero_epochs
                    .entry(r.value)
                    .and_modify(|cur| *cur = (*cur).min(ep))
                    .or_insert(ep);
            } else {
                let base_bytes = program.values[r.base].bytes() as u64;
                read_epochs.entry(r.base).or_default().record(r.start, r.len, base_bytes, ep);
            }
        }
    }
    epoch
}

type FreeBuckets = std::collections::BTreeMap<usize, BTreeSet<usize>>;

#[derive(Default)]
struct BesideIndex {
    spans: SpanIndex,
    /// Open `Doing::Loops` indices in the current segment indexed by `epoch -> free_inputs`,
    /// where `free_inputs = MOST_BUFFERS - reads.len()` (when `writes.len() < MOST_BUFFERS`).
    open_by_free: HashMap<usize, FreeBuckets>,
    /// Open `Doing::Loops` indices in the current segment indexed by `(epoch, exact_read_value) -> free_inputs`.
    shared_by_free: HashMap<(usize, Value), FreeBuckets>,
    /// Open `Doing::Loops` indices since `hard_seg_start` indexed by `exact_read_value` for
    /// cross-fence shared-read fusion when no intervening fence consumes the slot.
    shared_across_fences: HashMap<Value, BTreeSet<usize>>,
    /// Open `Doing::Loops` indices within the current contiguous loops-only run (`>= loops_run_start`)
    /// indexed by `(epoch, depth) -> free_inputs` for O(1) shrinking-loop depth packing.
    open_in_run: HashMap<(usize, usize), FreeBuckets>,
}

impl BesideIndex {
    fn insert_bucket(map: &mut FreeBuckets, free: usize, idx: usize) {
        map.entry(free).or_default().insert(idx);
    }

    fn remove_bucket(map: &mut FreeBuckets, free: usize, idx: usize) {
        if let Some(set) = map.get_mut(&free) {
            set.remove(&idx);
            if set.is_empty() {
                map.remove(&free);
            }
        }
    }

    fn has_room(work: &Work) -> bool {
        work.writes.len() < MOST_BUFFERS && fits_buffer_abi(work.reads.len(), work.writes.len() + 1, 0)
    }

    fn insert(&mut self, idx: usize, work: &Work, epoch: usize, depth: usize, in_run: bool, sp: &WorkSpans) {
        self.spans.insert(idx, sp);
        if matches!(work.doing, Doing::Loops(_)) && Self::has_room(work) {
            let free_in = MOST_BUFFERS.saturating_sub(work.reads.len());
            Self::insert_bucket(self.open_by_free.entry(epoch).or_default(), free_in, idx);
            for &r in &work.reads {
                Self::insert_bucket(self.shared_by_free.entry((epoch, r)).or_default(), free_in, idx);
                self.shared_across_fences.entry(r).or_default().insert(idx);
            }
            if in_run {
                Self::insert_bucket(self.open_in_run.entry((epoch, depth)).or_default(), free_in, idx);
            }
        }
    }

    fn remove(&mut self, idx: usize, work: &Work, epoch: usize, depth: usize, in_run: bool, sp: &WorkSpans) {
        self.spans.remove(idx, sp);
        if matches!(work.doing, Doing::Loops(_)) && Self::has_room(work) {
            let free_in = MOST_BUFFERS.saturating_sub(work.reads.len());
            if let Some(buckets) = self.open_by_free.get_mut(&epoch) {
                Self::remove_bucket(buckets, free_in, idx);
            }
            for &r in &work.reads {
                if let Some(buckets) = self.shared_by_free.get_mut(&(epoch, r)) {
                    Self::remove_bucket(buckets, free_in, idx);
                }
                if let Some(set) = self.shared_across_fences.get_mut(&r) {
                    set.remove(&idx);
                    if set.is_empty() {
                        self.shared_across_fences.remove(&r);
                    }
                }
            }
            if in_run && let Some(buckets) = self.open_in_run.get_mut(&(epoch, depth)) {
                Self::remove_bucket(buckets, free_in, idx);
                if buckets.is_empty() {
                    self.open_in_run.remove(&(epoch, depth));
                }
            }
        }
    }

    fn clear_run(&mut self) {
        self.open_in_run.clear();
    }

    fn clear_segment(&mut self) {
        self.open_by_free.clear();
        self.shared_by_free.clear();
        self.open_in_run.clear();
    }

    fn clear(&mut self) {
        self.spans.clear();
        self.open_by_free.clear();
        self.shared_by_free.clear();
        self.shared_across_fences.clear();
        self.open_in_run.clear();
    }
}

struct JoinedSlot {
    work: Work,
    epoch: usize,
    real_fence_epoch: usize,
    depth: usize,
    int_write_bytes: u64,
}

/// `work` with loops that wait for nothing of each other in one kernel, one launch: each joins an
/// earlier open loop slot that neither it nor anything between them conflicts with, preferring
/// shared-read slots (including across soft fences when no intervening non-barrier fence consumes
/// the slot).
fn beside(
    work: Vec<Work>,
    results: &[Value],
    alias_of: &HashMap<Value, Value>,
    views: &Views,
    hosted: &HashSet<Value>,
    program: &Program,
) -> Vec<Work> {
    let initial_spans: Vec<WorkSpans> = work
        .iter()
        .map(|w| WorkSpans::of(w, alias_of, views, program))
        .collect();
    let epochs = consumer_fence_epoch_for(&work, &initial_spans, results, views, program, Work::is_fence);
    let real_fence_epochs =
        consumer_fence_epoch_for(&work, &initial_spans, results, views, program, Work::is_non_barrier_fence);
    let result_roots: HashSet<Value> = results.iter().map(|&r| views.viewed(r).0).collect();
    let mut joined: Vec<JoinedSlot> = Vec::with_capacity(work.len());
    let mut joined_spans: Vec<WorkSpans> = Vec::with_capacity(work.len());
    let mut index = BesideIndex::default();
    let mut hard_seg_start = 0usize;
    let mut seg_start = 0usize;
    let mut loops_run_start = 0usize;
    let mut curr_fence_idx = 0usize;
    let mut curr_real_fence_idx = 0usize;

    'next: for (((next, next_span), next_epoch), next_real_fence_epoch) in
        work.into_iter().zip(initial_spans).zip(epochs).zip(real_fence_epochs)
    {
        if next.is_fence() {
            let hard = next.is_hard_fence(program);
            let idx = joined.len();
            curr_fence_idx += 1;
            if next.is_non_barrier_fence() {
                curr_real_fence_idx += 1;
            }
            if hard {
                index.clear();
                joined.push(JoinedSlot {
                    work: next,
                    epoch: next_epoch,
                    real_fence_epoch: next_real_fence_epoch,
                    depth: 0,
                    int_write_bytes: 0,
                });
                joined_spans.push(next_span);
                hard_seg_start = joined.len();
            } else {
                index.spans.insert(idx, &next_span);
                index.clear_segment();
                joined.push(JoinedSlot {
                    work: next,
                    epoch: next_epoch,
                    real_fence_epoch: next_real_fence_epoch,
                    depth: 0,
                    int_write_bytes: 0,
                });
                joined_spans.push(next_span);
            }
            seg_start = joined.len();
            loops_run_start = joined.len();
            continue;
        }
        let next_int_write_bytes: u64 = next
            .writes
            .iter()
            .filter(|&&w| !result_roots.contains(&views.viewed(w).0))
            .map(|&w| program.values[w].bytes() as u64)
            .fold(0u64, u64::saturating_add);
        let mut next_depth = 0usize;
        let is_dyn_dim0 = |work: &Work| -> bool {
            !program.dynamic_dim0.is_empty()
                && matches!(&work.doing, Doing::Loops(l) if l.parts.len() == 1 && l.parts[0].fold.is_none())
                && !work.writes.is_empty()
                && work.writes.iter().all(|&w| {
                    program.dynamic_dim0.contains_key(&w) || program.dynamic_dim0.contains_key(&views.is(w))
                })
        };
        if matches!(&next.doing, Doing::Loops(_))
            && !next.writes.is_empty()
            && !is_dyn_dim0(&next)
            && hard_seg_start < joined.len()
        {
            let mut conflicts = RevMerge::new();
            for &r in &next_span.reads {
                conflicts.push_range(index.spans.writes.get(&r.base), hard_seg_start);
                conflicts.push_range(index.spans.targets.get(&r.base), hard_seg_start);
            }
            for &w in &next_span.writes {
                conflicts.push_range(index.spans.reads.get(&w.base), hard_seg_start);
                conflicts.push_range(index.spans.writes.get(&w.base), hard_seg_start);
            }
            for &t in &next_span.targets {
                conflicts.push_range(index.spans.reads.get(&t.base), hard_seg_start);
                conflicts.push_range(index.spans.writes.get(&t.base), hard_seg_start);
                conflicts.push_range(index.spans.targets.get(&t.base), hard_seg_start);
            }

            let mut stop_strict = hard_seg_start;
            let mut stop_inclusive = hard_seg_start;
            let mut hoist_zeros: Vec<usize> = Vec::new();
            let mut last_c = None;
            while let Some(c) = conflicts.next_max() {
                if last_c == Some(c) {
                    continue;
                }
                last_c = Some(c);
                if c < stop_strict || c < stop_inclusive {
                    break;
                }
                if c >= seg_start && matches!(joined[c].work.doing, Doing::Zero) && joined[c].work.reads.is_empty() {
                    if data_waits_spans(&joined_spans[c], &next_span) {
                        hoist_zeros.push(c);
                        // Stop before anything earlier in the segment that conflicts with this zero.
                        for &w in &joined_spans[c].writes {
                            for map in [&index.spans.reads, &index.spans.writes] {
                                if let Some(set) = map.get(&w.base) {
                                    for &prev in set.range(..c).rev() {
                                        if prev < stop_strict {
                                            break;
                                        }
                                        if data_waits_spans(&joined_spans[prev], &joined_spans[c]) {
                                            stop_strict = stop_strict.max(prev + 1);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if data_waits_spans(&joined_spans[c], &next_span)
                    || (!next_span.targets.is_empty()
                        && (spans_overlap(&joined_spans[c].writes, &next_span.targets)
                            || spans_overlap(&joined_spans[c].targets, &next_span.targets)))
                {
                    stop_strict = stop_strict.max(c + 1);
                    break;
                }
                if reads_alias_spans(&joined_spans[c], &next_span)
                    || reads_alias_spans(&next_span, &joined_spans[c])
                {
                    stop_inclusive = stop_inclusive.max(c);
                    break;
                }
            }

            let seg_stop_strict = stop_strict.max(seg_start);
            next_depth = if seg_stop_strict == seg_start { 0 } else { joined[seg_stop_strict - 1].depth + 1 };
            let min_cross_at = stop_strict.max(stop_inclusive);
            let min_at = min_cross_at.max(seg_start);
            let mut unique_reads: Vec<Value> = next.reads.clone();
            unique_reads.sort_unstable();
            unique_reads.dedup();
            let disjoint_free_in = unique_reads.len();
            let next_read_bytes: u64 = unique_reads
                .iter()
                .map(|&r| program.values[r].bytes() as u64)
                .fold(0u64, u64::saturating_add);
            let shrinking = next_int_write_bytes < next_read_bytes && next_span.targets.is_empty();

            let try_slot = |at: usize| -> Option<(usize, Option<Work>)> {
                if is_dyn_dim0(&joined[at].work) || !fit_beside(&joined[at].work, &next) {
                    return None;
                }
                let alias_hazard = reads_alias_spans(&joined_spans[at], &next_span)
                    || reads_alias_spans(&next_span, &joined_spans[at]);
                if !alias_hazard {
                    return Some((at, None));
                }
                let candidate = join(joined[at].work.clone(), next.clone());
                can_alias_all(&candidate, alias_of, views, program).then_some((at, Some(candidate)))
            };

            let mut chosen: Option<(usize, Option<Work>)> = None;
            if seg_start < joined.len() && !unique_reads.is_empty() {
                // Prioritize legal same-epoch open slots that share the most read bytes with
                // `next` so sibling kernels sharing large activations/moments fuse into one read
                // pass before unrelated kernels consume the buffer budget.
                let mut shared_scores: HashMap<usize, u64> = HashMap::new();
                for &r in &unique_reads {
                    let r_bytes = program.values[r].bytes() as u64;
                    if r_bytes == 0 {
                        continue;
                    }
                    if let Some(buckets) = index.shared_by_free.get(&(next_epoch, r)) {
                        for set in buckets.values() {
                            for &at in set.range(min_at..) {
                                *shared_scores.entry(at).or_default() += r_bytes;
                            }
                        }
                    }
                }
                if !shared_scores.is_empty() {
                    let mut ranked: Vec<(u64, usize)> =
                        shared_scores.into_iter().map(|(at, bytes)| (bytes, at)).collect();
                    ranked.sort_unstable_by(|a, b| b.cmp(a));
                    for (_, at) in ranked {
                        if let Some(hit) = try_slot(at) {
                            chosen = Some(hit);
                            break;
                        }
                    }
                }
            }

            // Cross-fence shared-read horizontal fusion (prioritized ahead of disjoint same-segment
            // packing so heavy loops sharing device inputs across unrelated soft fences eliminate
            // duplicate HBM reads): requires zero RAW/WAR/WAW hazards across `(at..next)`, never
            // hoists `Space::PinnedHost` offload transfers across fences (which would defeat
            // activation offloading), and bounds workspace growth (`next_int_write_bytes <= shared`
            // when no intervening fence consumes `joined[at]`, or `next_int_write_bytes == 0` for
            // zero-workspace donated/frame-result updates crossing only `Op::Barrier`s).
            let touches_hosted = |w: &Work| {
                w.reads
                    .iter()
                    .chain(&w.writes)
                    .any(|&v| hosted.contains(&v) || hosted.contains(&views.viewed(v).0))
            };
            if chosen.is_none()
                && hoist_zeros.is_empty()
                && min_cross_at < seg_start
                && !unique_reads.is_empty()
                && !touches_hosted(&next)
            {
                let mut cross_scores: HashMap<usize, u64> = HashMap::new();
                for &r in &unique_reads {
                    if hosted.contains(&r) || hosted.contains(&views.viewed(r).0) {
                        continue;
                    }
                    let r_bytes = program.values[r].bytes() as u64;
                    if r_bytes == 0 {
                        continue;
                    }
                    if let Some(set) = index.shared_across_fences.get(&r) {
                        for &at in set.range(min_cross_at..seg_start) {
                            let epoch_ok = joined[at].epoch >= curr_fence_idx
                                || (joined[at].real_fence_epoch >= curr_real_fence_idx
                                    && next_int_write_bytes == 0);
                            if epoch_ok && !touches_hosted(&joined[at].work) {
                                *cross_scores.entry(at).or_default() += r_bytes;
                            }
                        }
                    }
                }
                if !cross_scores.is_empty() {
                    let mut ranked: Vec<(u64, usize)> = cross_scores
                        .into_iter()
                        .filter(|&(_, bytes)| bytes > 0 && next_int_write_bytes <= bytes)
                        .map(|(at, bytes)| (bytes, at))
                        .collect();
                    ranked.sort_unstable_by(|a, b| b.cmp(a));
                    for (_, at) in ranked {
                        if let Some(hit) = try_slot(at) {
                            chosen = Some(hit);
                            break;
                        }
                    }
                }
            }

            if chosen.is_none() && seg_start < joined.len() {
                // For shrinking loops (e.g. parallel Stage 1/2 folds in global grad norm) inside a
                // contiguous loops-only run, check the latest open slot at exact `(next_epoch, next_depth)`
                // in O(1) while keeping cumulative intermediate write bytes bounded by one read pass.
                if shrinking
                    && hoist_zeros.is_empty()
                    && let Some(buckets) = index.open_in_run.get(&(next_epoch, next_depth))
                {
                    let run_min = min_at.max(loops_run_start);
                    let mut depth_merge = RevMerge::new();
                    for (_, set) in buckets.range(disjoint_free_in..) {
                        depth_merge.push_range(Some(set), run_min);
                    }
                    if let Some(at) = depth_merge.next_max()
                        && joined[at].int_write_bytes.saturating_add(next_int_write_bytes) <= next_read_bytes
                    {
                        chosen = try_slot(at);
                    }
                }

                if chosen.is_none() {
                    let mut open_merge = RevMerge::new();
                    if let Some(buckets) = index.open_by_free.get(&next_epoch) {
                        for (_, set) in buckets.range(disjoint_free_in..) {
                            open_merge.push_range(Some(set), min_at);
                        }
                    }
                    // Any loop with `free_in < disjoint_free_in` must share at least
                    // `need_shared = disjoint_free_in - free_in` reads with `next`; by pigeonhole
                    // it must appear in one of the `unique_reads.len() - need_shared + 1` smallest buckets.
                    if !unique_reads.is_empty() {
                        for free_in in 0..disjoint_free_in {
                            let need_shared = disjoint_free_in - free_in;
                            let mut by_len: Vec<(usize, &BTreeSet<usize>)> = unique_reads
                                .iter()
                                .filter_map(|&r| {
                                    index
                                        .shared_by_free
                                        .get(&(next_epoch, r))
                                        .and_then(|b| b.get(&free_in))
                                        .map(|s| (s.len(), s))
                                })
                                .collect();
                            if by_len.len() < need_shared {
                                continue;
                            }
                            by_len.sort_unstable_by_key(|&(len, _)| len);
                            let take_k = by_len.len() - need_shared + 1;
                            for &(_, set) in &by_len[..take_k] {
                                open_merge.push_range(Some(set), min_at);
                            }
                        }
                    }

                    let mut last_at = None;
                    while let Some(at) = open_merge.next_max() {
                        if last_at == Some(at) {
                            continue;
                        }
                        last_at = Some(at);
                        if let Some(hit) = try_slot(at) {
                            chosen = Some(hit);
                            break;
                        }
                    }
                }
            }

            if let Some((at, prebuilt)) = chosen {
                hoist_zeros.retain(|&z| z > at);
                let max_z = hoist_zeros.iter().copied().max().unwrap_or(at);
                for k in at..=max_z {
                    let slot = &joined[k];
                    if k >= seg_start {
                        index.remove(k, &slot.work, slot.epoch, slot.depth, k >= loops_run_start, &joined_spans[k]);
                    } else {
                        // Cross-fence slot lives only in `spans` + `shared_across_fences` (already cleared from segment maps).
                        index.spans.remove(k, &joined_spans[k]);
                        for &r in &slot.work.reads {
                            if let Some(set) = index.shared_across_fences.get_mut(&r) {
                                set.remove(&k);
                                if set.is_empty() {
                                    index.shared_across_fences.remove(&r);
                                }
                            }
                        }
                    }
                }
                let merged = match prebuilt {
                    Some(cand) => cand,
                    None => {
                        let before = std::mem::replace(&mut joined[at].work, Work {
                            reads: Vec::new(),
                            writes: Vec::new(),
                            doing: Doing::Zero,
                            folded: KernelCost::default(),
                        });
                        join(before, next)
                    }
                };
                joined_spans[at] = WorkSpans::of(&merged, alias_of, views, program);
                joined[at].work = merged;
                joined[at].epoch = joined[at].epoch.min(next_epoch);
                joined[at].real_fence_epoch = joined[at].real_fence_epoch.min(next_real_fence_epoch);
                joined[at].depth = joined[at].depth.max(next_depth);
                joined[at].int_write_bytes = joined[at].int_write_bytes.saturating_add(next_int_write_bytes);
                if !hoist_zeros.is_empty() {
                    let mut move_last = vec![true; max_z - at + 1];
                    for &z in &hoist_zeros {
                        move_last[z - at] = false;
                    }
                    stable_partition_in_place(&mut joined[at..=max_z], &move_last);
                    stable_partition_in_place(&mut joined_spans[at..=max_z], &move_last);
                    index.clear_run();
                    loops_run_start = joined.len();
                }
                for k in at..=max_z {
                    let slot = &joined[k];
                    if k >= seg_start {
                        index.insert(k, &slot.work, slot.epoch, slot.depth, k >= loops_run_start, &joined_spans[k]);
                    } else {
                        index.spans.insert(k, &joined_spans[k]);
                        if matches!(slot.work.doing, Doing::Loops(_)) && BesideIndex::has_room(&slot.work) {
                            for &r in &slot.work.reads {
                                index.shared_across_fences.entry(r).or_default().insert(k);
                            }
                        }
                    }
                }
                continue 'next;
            }
        }
        let idx = joined.len();
        let is_loops = matches!(&next.doing, Doing::Loops(_));
        if !is_loops {
            index.clear_run();
            loops_run_start = idx + 1;
        }
        index.insert(idx, &next, next_epoch, next_depth, is_loops && idx >= loops_run_start, &next_span);
        joined.push(JoinedSlot {
            work: next,
            epoch: next_epoch,
            real_fence_epoch: next_real_fence_epoch,
            depth: next_depth,
            int_write_bytes: next_int_write_bytes,
        });
        joined_spans.push(next_span);
    }
    joined.into_iter().map(|slot| slot.work).collect()
}

/// The phases of `before`, its loops or phases, then the loops of `next` as one more: each input of those that `before`
/// writes is bound to the phase and output that last stored it. What `next` updates in place of that, it stores in that
/// memory, which then holds what `next` makes of it.
fn phase_after(before: Work, next: Work, fresh: &mut HashMap<Value, Value>) -> Work {
    let (mut phases, mut reads) = match before.doing {
        Doing::Loops(loops) => {
            let bound = vec![None; loops.inputs.len()];
            (Phases { phases: vec![*loops], bound: vec![bound] }, before.reads)
        }
        Doing::Phases(phases) => (*phases, before.reads),
        _ => unreachable!("only loops and phases have phases after them"),
    };
    let Doing::Loops(loops) = next.doing else { unreachable!("only loops are a phase") };
    // The phase and output that last stored each of `before`'s writes.
    let mut last: Vec<(usize, usize)> =
        (0..before.writes.len()).map(|nth| phases.stored(nth).expect("a write of each output with memory of its own")).collect();
    for (phase, (slots, (own, bound))) in phases.slots().iter().zip(phases.phases.iter().zip(&phases.bound)).enumerate() {
        for (output, _) in own.in_place.iter().filter(|(_, input)| bound[*input].is_some()) {
            last[slots[*output]] = (phase, *output);
        }
    }
    let bound = next.reads.iter().map(|value| before.writes.iter().position(|write| write == value).map(|at| last[at]));
    let bound: Vec<Option<(usize, usize)>> = bound.collect();
    reads.extend(next.reads.iter().zip(&bound).filter(|(_, bound)| bound.is_none()).map(|(value, _)| *value));
    let mut writes = before.writes;
    let mut own = Vec::with_capacity(next.writes.len());
    for (output, value) in next.writes.iter().enumerate() {
        let over = loops.in_place.iter().find(|(own, _)| *own == output).and_then(|(_, input)| bound[*input]);
        match over.and_then(|(phase, stored)| last.iter().position(|place| *place == (phase, stored))) {
            Some(slot) => {
                let replaced = writes[slot];
                if let Some(end) = fresh.remove(&replaced) {
                    fresh.insert(*value, if end == replaced { *value } else { end });
                }
                for end in fresh.values_mut() {
                    if *end == replaced {
                        *end = *value;
                    }
                }
                writes[slot] = *value;
            }
            None => own.push(*value),
        }
    }
    writes.extend(own);
    phases.phases.push(*loops);
    phases.bound.push(bound);
    Work {
        reads,
        writes,
        doing: Doing::Phases(Box::new(phases)),
        folded: before.folded.merge_folded(next.folded),
    }
}

/// Shared read-slot merger for [`fit_beside`] and [`join`]: isolates inputs updated in place
/// while deduplicating non-updated reads into the earliest matching slot.
fn merge_beside_reads(
    before_reads: &[Value],
    before_updated: &[(usize, usize)],
    next_reads: &[Value],
    next_updated: &[(usize, usize)],
) -> (Vec<Value>, Vec<usize>) {
    let mut kept_apart: Vec<usize> = before_updated.iter().map(|(_, input)| *input).collect();
    let theirs_updated: Vec<usize> = next_updated.iter().map(|(_, input)| *input).collect();
    let mut reads = before_reads.to_vec();
    let mut inputs = Vec::with_capacity(next_reads.len());
    for (nth, &value) in next_reads.iter().enumerate() {
        let apart = theirs_updated.contains(&nth);
        let shared = (!apart).then(|| (0..reads.len()).find(|at| reads[*at] == value && !kept_apart.contains(at)));
        let at = shared.flatten().unwrap_or_else(|| {
            reads.push(value);
            reads.len() - 1
        });
        if apart {
            kept_apart.push(at);
        }
        inputs.push(at);
    }
    (reads, inputs)
}

/// Whether loops of `before` and `next` together fit within the kernel parameter ABI.
fn fit_beside(before: &Work, next: &Work) -> bool {
    let (Doing::Loops(mine), Doing::Loops(theirs)) = (&before.doing, &next.doing) else {
        let more = next.reads.iter().filter(|value| !before.reads.contains(value)).count();
        return fits_buffer_abi(before.reads.len() + more, before.writes.len() + next.writes.len(), 0);
    };
    let (reads, _) = merge_beside_reads(&before.reads, &mine.in_place, &next.reads, &theirs.in_place);
    fits_buffer_abi(
        reads.len(),
        before.writes.len() + next.writes.len(),
        mine.scalars.len() + theirs.scalars.len(),
    )
}

/// The loops of `before` and of `next`, which waits for nothing of it, in one kernel.
fn join(before: Work, next: Work) -> Work {
    let (Doing::Loops(mine), Doing::Loops(theirs)) = (before.doing, next.doing) else {
        unreachable!("only loops are joined")
    };
    let (reads, inputs) = merge_beside_reads(&before.reads, &mine.in_place, &next.reads, &theirs.in_place);
    let writes = [before.writes, next.writes].concat();
    Work {
        reads,
        writes,
        doing: Doing::Loops(Box::new(mine.beside(*theirs, &inputs))),
        folded: before.folded.merge_folded(next.folded),
    }
}

impl Fuser<'_> {
    /// Whether what is side by side in `value` may be read where it is: one of `viewable`, or a version of one that a
    /// run makes in place, which a view of it reads as it is then, whatever later versions are made there after.
    fn may_view(&self, mut value: Value) -> bool {
        loop {
            if self.viewable.contains(&value) {
                return true;
            }
            let Some(into) = self.updated.get(&value) else {
                return false;
            };
            value = self.views.viewed(*into).0;
        }
    }
}

impl Views {
    /// The name of the same value before any reshapes and bitcasts.
    pub(crate) fn is(&self, mut value: Value) -> Value {
        while let Some(same) = self.same.get(&value) {
            value = *same;
        }
        value
    }

    /// The value whose bytes `value` is, and the byte of those it starts at.
    pub(crate) fn viewed(&self, value: Value) -> (Value, u64) {
        let mut value = self.is(value);
        let mut at = 0;
        while let Some((within, from)) = self.within.get(&value) {
            (value, at) = (self.is(*within), at + from);
        }
        (value, at)
    }

    pub(crate) fn overlaps(&self, program: &Program, left: Value, right: Value) -> bool {
        Span::of(left, self, program).overlaps(Span::of(right, self, program))
    }
}

/// A view preserves the distance between any two elements and starts on a tensor boundary.
fn view_offset(from: &Index, to: &Index, dims: &[u64], bytes: u64) -> Option<u64> {
    view_bytes(from.over(dims).offset_from(&to.over(dims))?, bytes)
}

/// Byte alignment is identical for a materialized slice and a proposed
/// layer view whose index will be resolved when its loop is written out.
pub(crate) fn view_bytes(elements: u64, bytes: u64) -> Option<u64> {
    elements.checked_mul(bytes).filter(|at| at.is_multiple_of(rime_graph::ALIGN))
}

/// The byte offset of a contiguous copy. Sources of views already start on a tensor boundary.
fn copied_from(loops: &Loops) -> Option<u64> {
    let ([input], [output], [part]) = (&loops.inputs[..], &loops.outputs[..], &loops.parts[..]) else { return None };
    let (_, from, at) = loops.copy_indices(part)?;
    let bytes = input.ty.bytes();
    let offset = view_offset(from, at, &part.dims, bytes)?;
    let fits = offset / bytes <= input.count.checked_sub(output.count)?;
    (loops.in_place.is_empty() && fits && part.dims.iter().product::<u64>() == output.count).then_some(offset)
}

/// Decodes little-endian bytes of a splat `Literal` into the bit pattern expected by `loops::Node::Const`.
fn literal_word(bytes: &[u8]) -> u64 {
    bytes.iter().rev().fold(0u64, |bits, &byte| (bits << 8) | u64::from(byte))
}

/// Extracts `(Ty, bits)` for a splat `Literal` when its element type is loop-storable.
fn literal_bits(element: Element, literal: &Literal) -> Option<(Ty, u64)> {
    let ty = stored(element)?;
    if !literal.splat || literal.bytes.len() != element.bytes() {
        return None;
    }
    Some((ty, literal_word(&literal.bytes)))
}

/// A result assembled from entire inputs. A fresh one needs a partition of the whole result.
/// An update keeps the bytes outside its written interval, so long as no other part reads
/// that input. Its only use then is the alias that passes the rest through unchanged.
pub(crate) fn assembled(loops: &Loops, output: usize, prior: Option<usize>) -> Option<Vec<(usize, u64)>> {
    if let Some(prior) = prior
        && loops.parts.iter().flat_map(|part| &part.nodes).any(|node| {
            matches!(node, loops::Node::Load { input, .. } if *input == prior)
        })
    {
        return None;
    }
    let writes = |part: &&Part| part.stores.iter().any(|store| store.output == output);
    let mut pieces = Vec::new();
    let mut end = 0;
    for part in loops.parts.iter().filter(writes) {
        let (input, from, at) = loops.copy_indices(part)?;
        let buffer = loops.inputs[input];
        let offset = view_offset(at, from, &part.dims, buffer.ty.bytes())?;
        let entire = Index::ravel(&counters(part.dims.len()), &part.dims);
        if (offset != end && (prior.is_none() || !pieces.is_empty()))
            || part.dims.iter().product::<u64>() != buffer.count
            || view_offset(from, &entire, &part.dims, buffer.ty.bytes()) != Some(0)
        {
            return None;
        }
        pieces.push((input, offset));
        end = offset + buffer.count * buffer.ty.bytes();
    }
    let written = loops.outputs[output];
    let size = written.count * written.ty.bytes();
    (!pieces.is_empty() && (end == size || (prior.is_some() && end < size))).then_some(pieces)
}

/// Remove the copies of results already in place, retaining everything they were fused with.
/// Only whole parts are removed: each eliminated store was its part's sole output (copy_indices).
pub(crate) fn omit_assembled(work: &mut Work, placed: &HashSet<Value>) -> bool {
    let Doing::Loops(loops) = &mut work.doing else { return true };
    if !work.writes.iter().any(|value| placed.contains(value)) {
        return true;
    }
    let mut keep = Vec::new();
    let mut outputs = vec![0; work.writes.len()];
    for (nth, value) in work.writes.iter().enumerate() {
        if !placed.contains(value) {
            outputs[nth] = keep.len();
            keep.push(nth);
        }
    }
    if keep.is_empty() {
        return false;
    }
    loops.parts.retain(|part| part.stores.iter().any(|store| !placed.contains(&work.writes[store.output])));
    loops.in_place.retain(|&(output, _)| !placed.contains(&work.writes[output]));
    work.writes = keep.iter().map(|&index| work.writes[index]).collect();
    loops.outputs = keep.iter().map(|&index| loops.outputs[index]).collect();
    let mut inputs = vec![None; work.reads.len()];
    let mut reads = Vec::new();
    let mut take = |slot: &mut usize| {
        *slot = *inputs[*slot].get_or_insert_with(|| {
            reads.push(*slot);
            reads.len() - 1
        });
    };
    for part in &mut loops.parts {
        for store in &mut part.stores {
            store.output = outputs[store.output];
        }
        for node in &mut part.nodes {
            if let loops::Node::Load { input, .. } = node {
                take(input);
            }
        }
    }
    for (output, input) in &mut loops.in_place {
        *output = outputs[*output];
        take(input);
    }
    work.reads = reads.iter().map(|&index| work.reads[index]).collect();
    loops.inputs = reads.iter().map(|&index| loops.inputs[index]).collect();
    true
}

/// Records every 0-D scalar splat constant defined in `program` once per `Fuser::frame` invocation.
fn scalar_splats(program: &Program) -> HashMap<Value, Vec<u8>> {
    let mut splats = HashMap::new();
    for body in &program.bodies {
        for node in &body.nodes {
            if let (Op::Constant(literal), [value]) = (&node.op, &node.results[..])
                && literal.splat
                && program.values[*value].dims.is_empty()
            {
                splats.insert(*value, literal.bytes.clone());
            }
        }
    }
    splats
}

struct MultiOutputTarget {
    group: usize,
    part: usize,
    inline_ats: Vec<Vec<Index>>,
    store_at: Vec<Index>,
}

/// One frame's operations, from the last to the first.
struct Pass<'f, 'p> {
    fuser: &'f mut Fuser<'p>,
    /// Canonical viewed roots of frame inputs (caller-owned for the whole frame, never workspace).
    frame_args: HashSet<Value>,
    /// Frame outputs (caller-owned storage, so delaying them frees zero workspace).
    frame_results: HashSet<Value>,
    /// Frame donation map (`result -> donated_input`), canonicalized through `views.same`.
    alias_of: HashMap<Value, Value>,
    /// Values that have to be in memory.
    needed: HashSet<Value>,
    /// Largest `rev_pos` (earliest forward-order non-loop read) recorded for each canonical value
    /// (`0` for frame results; larger `rev_pos` means an earlier kernel/barrier/place/in-place read).
    earliest_elsewhere_rev: HashMap<Value, usize>,
    /// Largest `rev_pos` (earliest forward-order in-place or donated update) recorded per value.
    earliest_update_rev: HashMap<Value, usize>,
    /// The elements of each value that loops ask for, each with the group and part that does.
    asked: HashMap<Value, Vec<(usize, usize, Vec<Index>)>>,
    groups: Vec<Group>,
    /// Winning `TileLoop` partition ID from `fusion::partition_unified` for each rooted group.
    group_winning_id: Vec<Option<usize>>,
    /// Reverse work index at which each group was rooted (smaller = later in forward order).
    group_rev_pos: Vec<usize>,
    /// Count of fences seen later in forward order when each group was rooted; matching
    /// `self.fences_seen` proves zero fences separate the current node from that group.
    group_fence_epoch: Vec<usize>,
    /// Count of emitted work items when each group was rooted; matching `self.emitted_work`
    /// proves zero standalone work intervenes between the current node and that group.
    group_emitted_epoch: Vec<usize>,
    /// Fences encountered so far in the reverse walk.
    fences_seen: usize,
    /// Emitted non-loop work items and rooted loop groups encountered so far in the reverse walk.
    emitted_work: usize,
    /// Smallest `rev_pos` (latest forward-order consumer) recorded for each canonical/root value.
    latest_use_rev: HashMap<Value, usize>,
    /// Canonical values updated in place later in the frame (visited earlier during reverse walk).
    updated_in_frame: HashSet<Value>,
    /// Current work item's reverse index during the frame walk (`0` reserved for frame results).
    rev_pos: usize,
    /// How each value that a node of the frame computes is made: see [`Making`].
    makes: HashMap<Value, Making>,
    /// Single-reduce source for elementwise fold-epilogue chains.
    fold_source: HashMap<Value, ReduceSource>,
    /// Values pre-indexed as forced into memory by any non-loop consumer (including earlier ones
    /// not yet reached during the reverse walk), barrier, or layout-changing bitcast.
    pre_needed: HashSet<Value>,
    /// Forward consumer count per value across the frame (used to detect multi-use heavy boundaries).
    use_counts: HashMap<Value, usize>,
    /// Direct view-op parent (`Reshape`/`Bitcast`/`BitcastBytes`/`Slice`/`Barrier`) for detecting
    /// late `views.same`/`views.within` backing allocations before `Fuser::finish`.
    view_parent: HashMap<Value, Value>,
    /// 0-D scalar splat constant bytes for O(1) neutral-initializer checks on parallel reductions.
    splats: &'f mut HashMap<Value, Vec<u8>>,
}

/// How a node of a frame makes its results, for what computing one again at several places costs.
enum Making {
    /// In a few non-SFU ALU/index instructions (`is_cheap`, `is_free`, `side_by_side`).
    Light { operands: Vec<Value>, reindexes: bool },
    /// Into memory, where a loop reads it (`is_root`, constants, tensors).
    Stored,
    /// In more (SFU/transcendental), tracking operands for transitive liveness and alias checks.
    Heavy { operands: Vec<Value>, reindexes: bool },
}

impl Pass<'_, '_> {
    fn shape(&self, value: Value) -> &Shape {
        self.fuser.shape(value)
    }

    fn shapes(&self, values: &[Value]) -> Vec<Shape> {
        self.fuser.shapes(values)
    }

    fn note_read(&mut self, value: Value, rev_pos: usize) {
        let canon = self.fuser.views.is(value);
        self.latest_use_rev
            .entry(canon)
            .and_modify(|cur| *cur = (*cur).min(rev_pos))
            .or_insert(rev_pos);
        let root = self.fuser.views.viewed(value).0;
        if root != canon {
            self.latest_use_rev
                .entry(root)
                .and_modify(|cur| *cur = (*cur).min(rev_pos))
                .or_insert(rev_pos);
        }
    }

    fn note_elsewhere_read(&mut self, value: Value, rev_pos: usize) {
        let canon = self.fuser.views.is(value);
        self.earliest_elsewhere_rev
            .entry(canon)
            .and_modify(|cur| *cur = (*cur).max(rev_pos))
            .or_insert(rev_pos);
    }

    fn note_update(&mut self, value: Value, rev_pos: usize) {
        let canon = self.fuser.views.is(value);
        self.updated_in_frame.insert(canon);
        self.earliest_update_rev
            .entry(canon)
            .and_modify(|cur| *cur = (*cur).max(rev_pos))
            .or_insert(rev_pos);
        let root = self.fuser.views.viewed(value).0;
        if root != canon {
            self.updated_in_frame.insert(root);
            self.earliest_update_rev
                .entry(root)
                .and_modify(|cur| *cur = (*cur).max(rev_pos))
                .or_insert(rev_pos);
        }
    }

    fn record_work(&mut self, work: Work, found: &mut Vec<Result<Work, usize>>) {
        self.needed.extend(&work.reads);
        for &read in &work.reads {
            self.note_elsewhere_read(read, self.rev_pos);
            self.note_read(read, self.rev_pos);
        }
        if work.is_fence() {
            self.fences_seen += 1;
        }
        self.emitted_work += 1;
        found.push(Ok(work));
    }

    /// Follows both resolved `views.viewed` links and pre-scanned pure view ops
    /// (`Reshape`/`Bitcast`/`BitcastBytes`/`Slice`/`Barrier`) to the largest underlying allocation
    /// root that `Fuser::finish` may alias onto via `views.same`/`views.within`.
    fn potential_alloc_root(&self, mut value: Value) -> Value {
        let mut seen = HashSet::new();
        while seen.insert(value) {
            let viewed = self.fuser.views.viewed(value).0;
            if viewed != value {
                value = viewed;
                continue;
            }
            if let Some(&parent) = self.view_parent.get(&value) {
                value = parent;
                continue;
            }
            break;
        }
        value
    }

    fn ask(&mut self, (group, part): (usize, usize), (value, at): At) {
        self.groups[group].asks.insert(value);
        self.note_read(value, self.group_rev_pos[group]);
        let asked = self.asked.entry(value).or_default();
        let new = (group, part, at);
        if !asked.contains(&new) {
            asked.push(new);
        }
    }

    /// Whether `node` is one that only ever starts a loop of its own.
    fn roots(&self, node: &Node) -> bool {
        is_root(&node.op) && !matches!(node.op, Op::Concatenate { .. })
    }

    /// Whether `node` puts two tensors side by side, which a loop that asks for it computes as it goes: the second's
    /// element where the first has none. Each element it asks for then loads one of each, a load more than the one
    /// of a tensor of them, which saves storing that tensor, loading it again, and a launch.
    fn side_by_side(&self, node: &Node) -> bool {
        let nonempty = node.operands.iter().filter(|value| self.shape(**value).count() > 0).count();
        matches!(node.op, Op::Concatenate { .. }) && nonempty == 2
    }

    /// Whether `node` is a constant that is there before anything runs.
    fn is_tensor(&self, node: &Node) -> bool {
        let known = |literal: &Literal| literal.splat && stored(self.shape(node.results[0]).element).is_some();
        matches!(node.op, Op::PartitionId | Op::ReplicaId | Op::DynamicDim { .. })
            || matches!(&node.op, Op::Constant(literal) if !known(literal))
    }

    /// Whether a node belonging to `node_win` may fuse into consumer `group` without crossing
    /// winning `TileLoop` partition boundaries selected by `fusion::partition_unified`.
    fn winning_group_compatible(&self, node_win: Option<usize>, group: usize) -> bool {
        if self.fuser.winning_group_of.is_empty() {
            return true;
        }
        match (node_win, self.group_winning_id[group]) {
            (Some(nw), Some(gw)) => nw == gw,
            (Some(_), None) => false,
            (None, _) => true,
        }
    }

    fn node(&mut self, node: &Node) {
        // A view whose element width or lane count differs from its source shares the
        // exact same byte buffer; bind it at its original address before index fusion.
        if let (Op::Reshape | Op::Bitcast | Op::BitcastBytes, [source], [result]) =
            (&node.op, &node.operands[..], &node.results[..])
            && (matches!(node.op, Op::BitcastBytes)
                || self.shape(*source).element == Element::C128
                || self.shape(*result).element == Element::C128
                || (matches!(node.op, Op::Reshape)
                    && self.shape(*source).element != self.shape(*result).element))
        {
            self.fuser.views.same.insert(*result, *source);
            if self.frame_results.contains(result) {
                self.frame_results.insert(*source);
            }
            if let Some(old) = self.alias_of.get(result).copied() {
                self.alias_of.insert(*source, old);
            }
            self.needed.insert(*source);
            self.note_elsewhere_read(*source, self.rev_pos);
            let pos = self.latest_use_rev.get(result).copied().unwrap_or(self.rev_pos);
            self.note_read(*source, pos);
            if self.updated_in_frame.contains(result) {
                let u_pos = self.earliest_update_rev.get(result).copied().unwrap_or(self.rev_pos);
                self.note_update(*source, u_pos);
            }
            return;
        }
        if !self.fuser.fits(node) {
            self.fuser.refused.insert(crate::frames::name_of(self.fuser.program, node));
            return;
        }
        if let &[result] = &node.results[..]
            && let Some(src) = crate::apart::renamed(node, &self.fuser.program.values)
            && self.updated_in_frame.contains(&self.fuser.views.is(result))
        {
            let u_pos = self.earliest_update_rev.get(&self.fuser.views.is(result)).copied().unwrap_or(self.rev_pos);
            self.note_update(src, u_pos);
        }
        // What is brought back to the device is there, for what reads it to read it there and not from the host.
        if matches!(node.op, Op::Place(Space::Device)) {
            self.needed.extend(&node.results);
            for &r in &node.results {
                self.note_elsewhere_read(r, self.rev_pos);
            }
        }
        let results = self.shapes(&node.results);
        if results.iter().all(|shape| shape.count() == 0) {
            return;
        }
        let mut needed = node.results.iter().any(|value| self.needed.contains(value));
        if !needed && !node.results.iter().any(|value| self.asked.contains_key(value)) {
            return;
        }
        if self.within(node) {
            return;
        }
        let node_win = node.results.iter().find_map(|v| self.fuser.winning_group_of.get(v).copied());
        let mut asked = match node.results[..] {
            [result] if !self.roots(node) => self.asked.remove(&result).unwrap_or_default(),
            _ => Vec::new(),
        };
        if !asked.is_empty() && !self.fuser.winning_group_of.is_empty() {
            let before = asked.len();
            asked.retain(|&(group, _, _)| self.winning_group_compatible(node_win, group));
            if asked.len() < before {
                needed = true;
            }
        }
        let joins = !asked.is_empty() && self.can_join(node, &asked, &results[0], needed);
        // Multi-output fusion: when `result` actually has a second reader (`needed` or another
        // consumer part) and would otherwise materialize a standalone root launch, compute and
        // store it inside its unique earliest bijective consumer part (non-folding, non-chained
        // fold via native in-fold store, or chained `(fold, then)` storing in `then` or `fold`)
        // when fence-free, donation-safe, and workspace-neutral. Keep pure `Reshape`/`Bitcast`/
        // `Slice` views standalone so `Fuser::finish` turns them into zero-copy views.
        if (needed || (!joins && asked.len() > 1))
            && crate::apart::renamed(node, &self.fuser.program.values).is_none()
            && !matches!(node.op, Op::Slice { .. })
            && (!matches!(node.op, Op::Concatenate { .. }) || self.side_by_side(node))
            && let Some(MultiOutputTarget { group, part, inline_ats, store_at }) =
                self.stores_where_asked(node, &asked, &results[0], needed)
        {
            let result = node.results[0];
            self.groups[group].asks.remove(&result);
            for at in inline_ats {
                self.compute((group, part), node, at);
            }
            let Group { parts, results: stored, .. } = &mut self.groups[group];
            stored.push(result);
            parts[part].put(stored.len() - 1, Index::ravel(&store_at, &results[0].dims), (result, store_at));
            if let Some(old) = self.alias_of.get(&self.fuser.views.is(result)).copied() {
                self.note_update(old, self.group_rev_pos[group]);
            }
            return;
        }
        if joins {
            let result_val = node.results[0];
            let mut pending = asked;
            let mut cursor = 0;
            while cursor < pending.len() {
                let (group, part, at) = pending[cursor].clone();
                let split = match &node.op {
                    Op::Concatenate { dim } => self.concat_split_pieces(group, part, *dim, &at, &node.operands),
                    Op::Pad { low, interior } => self.pad_split_pieces(group, part, node, (low, interior), &at),
                    _ => None,
                };
                if let Some((axis, pieces)) = split {
                    let (new_parts, new_extents) = self.split_part_along(group, part, axis, &pieces);
                    Self::shift_asks_for_split(
                        &mut pending,
                        cursor,
                        (group, part, axis),
                        &pieces,
                        &new_parts,
                        &new_extents,
                    );
                    let (group, part, at) = pending[cursor].clone();
                    self.groups[group].asks.remove(&result_val);
                    self.compute((group, part), node, at);
                } else {
                    self.groups[group].asks.remove(&result_val);
                    self.compute((group, part), node, at);
                }
                cursor += 1;
            }
        } else if needed && !asked.is_empty() {
            self.inline_widening_convert(node, &asked, &results[0]);
        }
        if needed || !joins {
            self.root(node, &results);
        }
    }

    fn shift_asks_for_split(
        entries: &mut Vec<(usize, usize, Vec<Index>)>,
        start: usize,
        (group, part, axis): (usize, usize, usize),
        pieces: &[(u64, u64)],
        part_ids: &[usize],
        extents: &[Vec<u64>],
    ) {
        let mut extra = Vec::new();
        let mut matched = 0usize;
        for entry in &mut entries[start..] {
            if entry.0 == group && entry.1 == part {
                matched += 1;
                let orig_at = entry.2.clone();
                for (idx, (&sub_part, &(shift, _))) in part_ids.iter().zip(pieces).enumerate() {
                    let shifted = Index::dim(axis).plus(&Index::constant(shift as i64));
                    let ext = &extents[idx];
                    let sub_at: Vec<Index> = orig_at
                        .iter()
                        .map(|ix| ix.with_dims(&|d| if d == axis { shifted.clone() } else { Index::dim(d) }, ext))
                        .collect();
                    if idx == 0 {
                        entry.2 = sub_at;
                    } else {
                        extra.push((group, sub_part, sub_at));
                    }
                }
            }
        }
        if matched <= 1 {
            // `part_ids[1..]` are brand-new part indices, so one source ask cannot produce duplicates.
            entries.extend(extra);
        } else {
            let mut seen: HashSet<(usize, usize, Vec<Index>)> = HashSet::with_capacity(matched + extra.len());
            let mut write = start;
            for read in start..entries.len() {
                if entries[read].0 != group || entries[read].1 != part || seen.insert(entries[read].clone()) {
                    if write != read {
                        entries.swap(write, read);
                    }
                    write += 1;
                }
            }
            entries.truncate(write);
            entries.extend(extra.into_iter().filter(|item| seen.insert(item.clone())));
        }
    }

    /// If `at[dim]` stays strictly inside one nonempty operand of `Op::Concatenate { dim }`,
    /// returns that operand's index in `operands`.
    fn concat_direct_operand(
        &self,
        group: usize,
        part: usize,
        dim: usize,
        at: &[Index],
        operands: &[Value],
    ) -> Option<usize> {
        let extents = self.groups[group].parts[part].extents();
        let (lo, hi) = at.get(dim)?.bounds(&extents);
        let mut first = 0u64;
        for (nth, &op_val) in operands.iter().enumerate() {
            let sh = self.shape(op_val);
            if sh.count() == 0 {
                continue;
            }
            let size = sh.dims[dim];
            let end = first.checked_add(size)?;
            if lo >= i128::from(first) && hi < i128::from(end) {
                return Some(nth);
            }
            first = end;
        }
        None
    }

    /// Whether an `Op::Concatenate { dim }` with any number of nonempty operands can join `asked`
    /// without emitting any `Select`: every ask either stays inside a single operand (e.g.
    /// `Scatter`/`Gather` constant-axis `starts = Concat([layer, page, slot])`) or splits cleanly
    /// along the innermost vector axis with at most one splitting ask per `(group, part)`.
    fn direct_or_splittable_concat(
        &self,
        node: &Node,
        asked: &[(usize, usize, Vec<Index>)],
    ) -> bool {
        let Op::Concatenate { dim } = node.op else {
            return false;
        };
        let mut split_parts: HashSet<(usize, usize)> = HashSet::new();
        for (group, part, at) in asked {
            if self.concat_direct_operand(*group, *part, dim, at, &node.operands).is_some() {
                continue;
            }
            if self.concat_split_pieces(*group, *part, dim, at, &node.operands).is_some()
                && split_parts.insert((*group, *part))
            {
                continue;
            }
            return false;
        }
        !asked.is_empty()
    }

    /// Whether splitting `(group, part)` along `axis` into `pieces` preserves 16-byte store
    /// vectorization whenever `axis` is the innermost vector dimension (warp-shared folds
    /// vectorize along their fold axis rather than `open.dims[inner]`).
    fn split_pieces_preserve_vec(&self, group: usize, part: usize, axis: usize, pieces: &[(u64, u64)]) -> bool {
        let grp = &self.groups[group];
        let open = &grp.parts[part];
        if axis + 1 != open.dims.len()
            || open.fold.as_ref().is_some_and(|fold| !fold.joined.is_empty())
        {
            return true;
        }
        let min_elem_bytes = open
            .stores
            .iter()
            .map(|put| self.shape(grp.results[put.result]).element.bytes() as u64)
            .min()
            .unwrap_or(16)
            .max(1);
        let vec_lanes = (16 / min_elem_bytes).max(1);
        !(vec_lanes > 1
            && open.dims[axis].is_multiple_of(vec_lanes)
            && pieces.iter().any(|&(_, len)| !len.is_multiple_of(vec_lanes)))
    }

    /// Splits a span `[base, base + span)` along a zero-interior `Op::Pad` axis into up to three
    /// non-empty `(local_shift, piece_len)` intervals (`low_pad`, `data`, `high_pad`), returning
    /// `None` when the whole span stays inside a single region.
    fn pad_axis_pieces(base: i128, span: u64, low: i64, src_size: u64) -> Option<Vec<(u64, u64)>> {
        let span_end = base.checked_add(i128::from(span))?;
        let in_lo = i128::from(low);
        let in_hi = in_lo.checked_add(i128::from(src_size))?;
        let mut pieces = Vec::with_capacity(3);
        for (lo, hi) in [
            (base, span_end.min(in_lo)),
            (base.max(in_lo), span_end.min(in_hi)),
            (base.max(in_hi), span_end),
        ] {
            if lo < hi {
                pieces.push((u64::try_from(lo - base).ok()?, u64::try_from(hi - lo).ok()?));
            }
        }
        (pieces.len() > 1).then_some(pieces)
    }

    /// Splits a consumer part (including warp/column folds) asking for a zero-interior `Op::Pad`
    /// along its single innermost own axis (`axis + 1 == open.dims.len()`), eliminating
    /// `Start::Padded` scalar loads and dead-branch reads on padded strips without orthogonal
    /// Cartesian part growth.
    fn pad_split_pieces(
        &self,
        group: usize,
        part: usize,
        node: &Node,
        (low, interior): (&[i64], &[u64]),
        at: &[Index],
    ) -> Option<(usize, Vec<(u64, u64)>)> {
        let src_shape = self.shape(node.operands[0]);
        let open = &self.groups[group].parts[part];
        if src_shape.count() == 0 || open.dims.is_empty() {
            return None;
        }
        let inner_axis = open.dims.len() - 1;
        for d in (0..low.len()).rev() {
            if interior[d] != 0 {
                continue;
            }
            let Some((axis, base_off)) = at.get(d).and_then(Index::dim_offset) else {
                continue;
            };
            if axis != inner_axis {
                continue;
            }
            if let Some(pieces) = Self::pad_axis_pieces(i128::from(base_off), open.dims[axis], low[d], src_shape.dims[d])
                && self.split_pieces_preserve_vec(group, part, axis, &pieces)
            {
                return Some((axis, pieces));
            }
        }
        None
    }

    /// Selects one zero-interior padded axis for a standalone `Fuser::root` `Op::Pad`: prefers an
    /// aligned innermost axis (rescuing 16-byte vectorization), else the outermost padded axis
    /// (separating zero-read pad strips from contiguous data without degrading inner alignment).
    fn pad_root_split_pieces(
        &self,
        group: usize,
        part: usize,
        node: &Node,
        (low, interior): (&[i64], &[u64]),
    ) -> Option<(usize, Vec<(u64, u64)>)> {
        let src_shape = self.shape(node.operands[0]);
        let open = &self.groups[group].parts[part];
        let rank = open.dims.len();
        if src_shape.count() == 0 || rank == 0 {
            return None;
        }
        let inner = rank - 1;
        if interior[inner] == 0
            && let Some(pieces) = Self::pad_axis_pieces(0, open.dims[inner], low[inner], src_shape.dims[inner])
            && self.split_pieces_preserve_vec(group, part, inner, &pieces)
        {
            return Some((inner, pieces));
        }
        for d in 0..inner {
            if interior[d] == 0
                && let Some(pieces) = Self::pad_axis_pieces(0, open.dims[d], low[d], src_shape.dims[d])
            {
                return Some((d, pieces));
            }
        }
        None
    }

    /// When an `Open` part (non-folding or folding) asks for an `Op::Concatenate { dim }` along
    /// its innermost own axis spanning multiple operands (e.g. RoPE `Concat(q_lo, q_hi)` feeding
    /// `Convert`/KV `Scatter`, or `Reduce(Concat(Q, K, dim=2), dim=3)`), returns `(axis, pieces)`
    /// (`(local_shift, piece_len)`) so splitting eliminates `Start::Padded` scalar fallbacks and
    /// dead-branch reads.
    ///
    /// Outer concat axes stay unsplit because `Start::Padded` on an outer counter already stays
    /// vector-invariant along the innermost axis (`!needs[start].axis`) and avoiding orthogonal
    /// outer splits prevents Cartesian `2^k` part growth. Restricting to the single innermost own
    /// axis bounds total parts linearly by distinct aligned split points without any static cap.
    fn concat_split_pieces(
        &self,
        group: usize,
        part: usize,
        dim: usize,
        at: &[Index],
        operands: &[Value],
    ) -> Option<(usize, Vec<(u64, u64)>)> {
        let grp = &self.groups[group];
        let open = &grp.parts[part];
        if open.dims.is_empty() {
            return None;
        }
        let (axis, base_off) = at.get(dim)?.dim_offset()?;
        if axis + 1 != open.dims.len() || base_off < 0 {
            return None;
        }
        let base = base_off as u64;
        let span_end = base.checked_add(open.dims[axis])?;
        let mut first = 0u64;
        let mut pieces = Vec::new();
        for &op_val in operands {
            let sh = self.shape(op_val);
            if sh.count() == 0 {
                continue;
            }
            let size = sh.dims[dim];
            let end = first.checked_add(size)?;
            let ov_lo = base.max(first);
            let ov_hi = span_end.min(end);
            if ov_lo < ov_hi {
                pieces.push((ov_lo - base, ov_hi - ov_lo));
            }
            first = end;
        }
        if pieces.len() <= 1 || !self.split_pieces_preserve_vec(group, part, axis, &pieces) {
            return None;
        }
        Some((axis, pieces))
    }

    /// Splits `self.groups[group].parts[part]` along `axis` into `pieces`, updating every pending
    /// ask of `group` in `self.asked`, and returns `(part_ids, part_extents)`.
    fn split_part_along(
        &mut self,
        group: usize,
        part: usize,
        axis: usize,
        pieces: &[(u64, u64)],
    ) -> (Vec<usize>, Vec<Vec<u64>>) {
        let orig = self.groups[group].parts[part].clone();
        let mut part_ids = Vec::with_capacity(pieces.len());
        let mut extents = Vec::with_capacity(pieces.len());
        for (idx, &(shift, len)) in pieces.iter().enumerate() {
            let sub = orig.split_along(axis, shift, len);
            extents.push(sub.extents());
            if idx == 0 {
                self.groups[group].parts[part] = sub;
                part_ids.push(part);
            } else {
                let id = self.groups[group].parts.len();
                self.groups[group].parts.push(sub);
                part_ids.push(id);
            }
        }
        let asked_vals: Vec<Value> = self.groups[group].asks.iter().copied().collect();
        for val in asked_vals {
            if let Some(entries) = self.asked.get_mut(&val) {
                Self::shift_asks_for_split(entries, 0, (group, part, axis), pieces, &part_ids, &extents);
            }
        }
        (part_ids, extents)
    }

    /// Inlines a widening `Op::Convert` (`src.bytes < dst.bytes`, same device space) into each
    /// asking `loops` group where `src` is already live at or past that group (`latest_use_rev`).
    /// Never extends `src`'s lifetime, cuts HBM read traffic by `dst.bytes / src.bytes >= 2x`, and
    /// lets `dst` free right after its last non-loop consumer instead of staying pinned for loops.
    fn inline_widening_convert(
        &mut self,
        node: &Node,
        asked: &[(usize, usize, Vec<Index>)],
        of: &Shape,
    ) {
        let (Op::Convert, &[src], &[result]) = (&node.op, &node.operands[..], &node.results[..])
        else {
            return;
        };
        let src_el = self.shape(src).element;
        if stored(src_el).is_none()
            || src_el.bytes() >= of.element.bytes()
            || self.fuser.hosted.contains(&src)
            || self.fuser.hosted.contains(&result)
        {
            return;
        }
        let canon_src = self.fuser.views.is(src);
        let canon_res = self.fuser.views.is(result);
        let Some(&src_last_rev) = self.latest_use_rev.get(&canon_src) else {
            return;
        };
        let mut eligible: HashSet<usize> = HashSet::new();
        for &(group, _, _) in asked {
            if src_last_rev <= self.group_rev_pos[group] {
                let Group { asks, results, updates, .. } = &self.groups[group];
                // Never inline into a group that updates `src` in place (an overlapping read such
                // as a shifted slice would fail `Loops::can_update` and force a whole-bank copy)
                // or updates `result` itself (which retains `result` in `asks` as its destination).
                if updates.is_some_and(|u| {
                    let cu = self.fuser.views.is(u);
                    cu == canon_src || cu == canon_res
                }) {
                    continue;
                }
                let more = usize::from(!asks.contains(&src));
                if fits_buffer_abi(asks.len().saturating_sub(1) + more, results.len(), 0) {
                    eligible.insert(group);
                }
            }
        }
        if eligible.is_empty() {
            return;
        }
        for (group, part, at) in asked {
            if eligible.contains(group) {
                self.groups[*group].asks.remove(&result);
                self.compute((*group, *part), node, at.clone());
            }
        }
    }

    /// Whether `open` visits every element of `of` bijectively in linear element order across all
    /// its counters (including a non-chained fold), with no broadcast repetition or transposition.
    fn is_bijective_grid(open: &Open, at: &[Index], of: &Shape) -> bool {
        if open.fold.as_ref().is_some_and(|fold| !fold.then.is_empty()) {
            return false;
        }
        let extents = open.extents();
        let linear = Index::ravel(&counters(extents.len()), &extents).over(&extents);
        open.steps() == of.count() as u64
            && Index::ravel(at, &of.dims).over(&extents) == linear
    }

    /// Whether `at` walks `of` bijectively in linear element order over the sub-grid
    /// `(outer_dims, inner_dims)` whose inner counters start at `inner_start`.
    fn is_subgrid_bijective(
        at: &[Index],
        of: &Shape,
        outer_dims: &[u64],
        inner_dims: &[u64],
        inner_start: usize,
    ) -> bool {
        let outer = outer_dims.len();
        let inner = inner_dims.len();
        let steps = outer_dims
            .iter()
            .chain(inner_dims)
            .try_fold(1u64, |acc, &d| acc.checked_mul(d));
        if steps != Some(of.count() as u64) {
            return false;
        }
        let inner_end = inner_start + inner;
        if !at.iter().all(|ix| {
            ix.starts().is_empty()
                && ix
                    .counters()
                    .into_iter()
                    .all(|d| d < outer || (d >= inner_start && d < inner_end))
        }) {
            return false;
        }
        let mut sub_ext = Vec::with_capacity(outer + inner);
        sub_ext.extend_from_slice(outer_dims);
        sub_ext.extend_from_slice(inner_dims);
        let mapped: Vec<Index> = at
            .iter()
            .map(|ix| ix.with_counters(&|d| if d < outer { d } else { d - inner_start + outer }))
            .collect();
        let linear = Index::ravel(&counters(sub_ext.len()), &sub_ext).over(&sub_ext);
        Index::ravel(&mapped, &of.dims).over(&sub_ext) == linear
    }

    /// Whether `asks` inside `(open)` visit every element of `of` bijectively once per pass:
    /// either one ask on a non-chained grid (or one zone of a chained fold), or a `(fold, then)`
    /// pair on a chained warp-shared fold (`LayerNorm` `x - mean`, `Softmax` `exp(x - m)`).
    fn is_bijective_in_part(open: &Open, asks: &[&[Index]], of: &Shape) -> bool {
        let Some(fold) = &open.fold else {
            return matches!(asks, [at] if Self::is_bijective_grid(open, at, of));
        };
        if fold.then.is_empty() {
            return matches!(asks, [at] if Self::is_bijective_grid(open, at, of));
        }
        let outer = &open.dims;
        let fold_start = outer.len();
        let then_start = fold_start + fold.dims.len();
        match asks {
            [at] => {
                Self::is_subgrid_bijective(at, of, outer, &fold.dims, fold_start)
                    || Self::is_subgrid_bijective(at, of, outer, &fold.then, then_start)
            }
            [a, b] => {
                (Self::is_subgrid_bijective(a, of, outer, &fold.dims, fold_start)
                    && Self::is_subgrid_bijective(b, of, outer, &fold.then, then_start))
                    || (Self::is_subgrid_bijective(b, of, outer, &fold.dims, fold_start)
                        && Self::is_subgrid_bijective(a, of, outer, &fold.then, then_start))
            }
            _ => false,
        }
    }

    /// Collects transitive stored leaves reachable from `roots` through non-stored operations
    /// (stopping at `needed`, pre-indexed non-loop reads `pre_needed`, `Making::Stored`, multi-use
    /// `Making::Heavy` materialization boundaries, or unknown values). Returns `(leaves, visited,
    /// reindexed_roots)` where `reindexed_roots` holds viewed roots reachable through at least one
    /// non-coordinate-preserving unvisited op (`reindexes == true`).
    fn trace_operand_leaves(&self, roots: &[Value]) -> (Vec<Value>, HashSet<Value>, HashSet<Value>) {
        let mut stack: Vec<(Value, bool)> = roots.iter().map(|&v| (v, false)).collect();
        let mut visited: HashSet<Value> = HashSet::new();
        let mut seen_state: HashSet<(Value, bool)> = HashSet::new();
        let mut leaves: Vec<Value> = Vec::new();
        let mut leaf_seen: HashSet<Value> = HashSet::new();
        let mut reindexed_roots: HashSet<Value> = HashSet::new();
        while let Some((value, reindexed)) = stack.pop() {
            if !seen_state.insert((value, reindexed)) {
                continue;
            }
            visited.insert(value);
            if reindexed {
                reindexed_roots.insert(self.fuser.views.viewed(value).0);
            }
            if self.needed.contains(&value) || self.pre_needed.contains(&value) {
                if leaf_seen.insert(value) {
                    leaves.push(value);
                }
                continue;
            }
            match self.makes.get(&value) {
                Some(Making::Light { operands, reindexes }) => {
                    let next_reindexed = reindexed || *reindexes;
                    for &op_v in operands {
                        stack.push((op_v, next_reindexed));
                    }
                }
                Some(Making::Heavy { operands, reindexes }) => {
                    if self.use_counts.get(&value).copied().unwrap_or(0) > 1 {
                        if leaf_seen.insert(value) {
                            leaves.push(value);
                        }
                        continue;
                    }
                    let next_reindexed = reindexed || *reindexes;
                    for &op_v in operands {
                        stack.push((op_v, next_reindexed));
                    }
                }
                Some(Making::Stored) | None => {
                    if leaf_seen.insert(value) {
                        leaves.push(value);
                    }
                }
            }
        }
        (leaves, visited, reindexed_roots)
    }

    /// Picks the unique earliest forward-order bijective consumer `(group, part)` in `asked`
    /// (non-folding, non-chained fold via native in-fold store, or chained `(fold, then)` with
    /// single-zone or dual `(at_fold, at_then)` asks) that can compute and store `node`'s needed
    /// `result` as an additional output without crossing a fence, breaking a zero-copy frame
    /// donation, clobbering an updated operand, or increasing live workspace across intervening
    /// work. Returns `(group, part, inline_ats, store_at)`.
    fn stores_where_asked(
        &self,
        node: &Node,
        asked: &[(usize, usize, Vec<Index>)],
        of: &Shape,
        needed: bool,
    ) -> Option<MultiOutputTarget> {
        let [result] = &node.results[..] else {
            return None;
        };
        if of.count() as u64 <= BLOCK
            || stored(of.element).is_none()
            || matches!(node.op, Op::Place(_))
            || self.fuser.hosted.contains(result)
            || asked.is_empty()
        {
            return None;
        }
        // Largest `group_rev_pos` is the earliest consumer in forward execution order.
        let best_rev = asked.iter().map(|(g, _, _)| self.group_rev_pos[*g]).max()?;
        let mut target: Option<(usize, usize)> = None;
        let mut target_ats: Vec<Vec<Index>> = Vec::new();
        for (g, p, at) in asked {
            if self.group_rev_pos[*g] == best_rev {
                match target {
                    None => target = Some((*g, *p)),
                    Some((tg, tp)) if tg == *g && tp == *p => {}
                    Some(_) => return None,
                }
                if !target_ats.contains(at) {
                    target_ats.push(at.clone());
                }
            }
        }
        let (group, part) = target?;
        // Never materialize a dead store when no reader exists outside `(group, part)`.
        if !needed && asked.iter().all(|&(g, p, _)| (g, p) == (group, part)) {
            return None;
        }
        let elsewhere_rev = self
            .earliest_elsewhere_rev
            .get(&self.fuser.views.is(*result))
            .copied()
            .unwrap_or(0);
        if elsewhere_rev >= best_rev || self.group_fence_epoch[group] != self.fences_seen {
            return None;
        }
        let Group { parts, results, updates, asks, .. } = &self.groups[group];
        if updates.is_some() || results.iter().any(|r| self.fuser.hosted.contains(r)) {
            return None;
        }
        let open = &parts[part];
        let store_at = match (&open.fold, target_ats.as_slice()) {
            (None, [at]) => {
                if self.is_pure_linear_copy_of(group, part, at, *result, of)
                    || !Self::is_bijective_grid(open, at, of)
                {
                    return None;
                }
                at.clone()
            }
            (Some(fold), [at]) if fold.then.is_empty() => {
                if !Self::is_bijective_grid(open, at, of) {
                    return None;
                }
                at.clone()
            }
            (Some(fold), [at]) => {
                let fold_start = open.dims.len();
                let then_start = fold_start + fold.dims.len();
                if Self::is_subgrid_bijective(at, of, &open.dims, &fold.then, then_start)
                    || Self::is_subgrid_bijective(at, of, &open.dims, &fold.dims, fold_start)
                {
                    at.clone()
                } else {
                    return None;
                }
            }
            (Some(fold), [a, b]) if !fold.then.is_empty() => {
                if matches!(node.op, Op::Gather(_)) {
                    return None;
                }
                let fold_start = open.dims.len();
                let then_start = fold_start + fold.dims.len();
                if Self::is_subgrid_bijective(a, of, &open.dims, &fold.dims, fold_start)
                    && Self::is_subgrid_bijective(b, of, &open.dims, &fold.then, then_start)
                {
                    b.clone()
                } else if Self::is_subgrid_bijective(b, of, &open.dims, &fold.dims, fold_start)
                    && Self::is_subgrid_bijective(a, of, &open.dims, &fold.then, then_start)
                {
                    a.clone()
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let more = node.operands.iter().filter(|value| !asks.contains(value)).count();
        if !fits_buffer_abi(asks.len().saturating_sub(1) + more, results.len() + 1, 0) {
            return None;
        }
        let (leaves, visited, reindexed_roots) = self.trace_operand_leaves(&node.operands);
        // For dual `(at_fold, at_then)` evaluation inside a chained fold, bound extra leaf reads
        // by `2 * out_bytes` so non-`FoldCache` rows never increase HBM traffic (`2*R + W <= R + 3*W`).
        if target_ats.len() > 1 {
            let out_count = of.count();
            let extra_leaf_bytes: u128 = leaves
                .iter()
                .filter(|l| !asks.contains(l))
                .map(|&l| {
                    let sh = self.shape(l);
                    if sh.count() <= 1 {
                        0
                    } else {
                        (sh.count().min(out_count) as u128).saturating_mul(sh.element.bytes() as u128)
                    }
                })
                .fold(0u128, u128::saturating_add);
            if extra_leaf_bytes > 2u128.saturating_mul(of.bytes() as u128) {
                return None;
            }
        }
        // Reject if any direct or transitive operand (or its viewed root) is mutated strictly
        // before `group` in forward order (`u > best_rev`), including earlier frame donations.
        let updated_before = |v: Value| {
            let canon = self.fuser.views.is(v);
            let root = self.fuser.views.viewed(v).0;
            self.earliest_update_rev.get(&canon).is_some_and(|&u| u > best_rev)
                || self.earliest_update_rev.get(&root).is_some_and(|&u| u > best_rev)
        };
        if visited.iter().copied().any(updated_before) {
            return None;
        }
        // If `group` or `result` writes any donated frame output, preserve every zero-copy
        // donation: reject transitive reindexing ancestors of those donated inputs, and prove the
        // merged multi-output group still satisfies `can_alias_all`.
        let donated_inputs: HashSet<Value> = results
            .iter()
            .chain(std::iter::once(result))
            .filter_map(|&r| self.alias_of.get(&self.fuser.views.is(r)))
            .map(|&old| self.fuser.views.viewed(old).0)
            .collect();
        if !donated_inputs.is_empty() {
            if donated_inputs.iter().any(|root| reindexed_roots.contains(root)) {
                return None;
            }
            let mut cand = self.groups[group].clone();
            cand.asks.remove(result);
            let operand_shapes = self.shapes(&node.operands);
            for at in &target_ats {
                let extra_asks = cand.parts[part].compute(node, at.clone(), &operand_shapes, of);
                for (v, _) in extra_asks {
                    cand.asks.insert(v);
                }
            }
            cand.results.push(*result);
            cand.parts[part].put(
                cand.results.len() - 1,
                Index::ravel(&store_at, &of.dims),
                (*result, store_at.clone()),
            );
            let (loops, reads, writes, folded) = self.fuser.lower_group(cand);
            let cand_work = Work { reads, writes, doing: Doing::Loops(Box::new(loops)), folded };
            if !can_alias_all(&cand_work, &self.alias_of, &self.fuser.views, self.fuser.program) {
                return None;
            }
        }
        // Zero-memory-regression check: when standalone work intervenes between `node` and `group`,
        // credit `of.bytes()` ONLY when `result` actually lives in workspace (not a caller-owned
        // frame output) and measure extended workspace across BOTH immediate operands and
        // transitive stored leaves resolved to their viewed allocation roots.
        if self.group_emitted_epoch[group] != self.emitted_work {
            let saved_workspace_bytes = if self.frame_results.contains(result)
                || self.frame_results.contains(&self.fuser.views.is(*result))
            {
                0
            } else {
                of.bytes() as u64
            };
            let extended_of = |values: &[Value], follow_views: bool| -> u64 {
                let mut seen_roots: HashSet<Value> = HashSet::new();
                let mut bytes = 0u64;
                for &v in values {
                    let root = if follow_views {
                        self.potential_alloc_root(v)
                    } else {
                        self.fuser.views.viewed(v).0
                    };
                    if !seen_roots.insert(root) || self.frame_args.contains(&root) {
                        continue;
                    }
                    let live_past = self.latest_use_rev.get(&root).is_some_and(|&lu| lu <= best_rev)
                        || self
                            .latest_use_rev
                            .get(&self.fuser.views.is(v))
                            .is_some_and(|&lu| lu <= best_rev);
                    if !live_past && self.shape(root).count() > 1 {
                        bytes = bytes.saturating_add(self.shape(root).bytes() as u64);
                    }
                }
                bytes
            };
            let immediate_extended = extended_of(&node.operands, false);
            let leaf_extended = extended_of(&leaves, false);
            let alloc_root_extended = extended_of(&leaves, true);
            if immediate_extended.max(leaf_extended).max(alloc_root_extended) > saved_workspace_bytes {
                return None;
            }
        }
        Some(MultiOutputTarget { group, part, inline_ats: target_ats, store_at })
    }

    /// Whether `(group, part, at)` is a single-part pure linear copy of `result` that `copied_from`
    /// turns into a zero-copy `views.same` alias when `result` stays a standalone root.
    fn is_pure_linear_copy_of(
        &self,
        group: usize,
        part: usize,
        at: &[Index],
        result: Value,
        of: &Shape,
    ) -> bool {
        let Group { parts, results, updates, .. } = &self.groups[group];
        if parts.len() != 1
            || results.len() != 1
            || updates.is_some()
            || self.fuser.hosted.contains(&result) != self.fuser.hosted.contains(&results[0])
        {
            return false;
        }
        parts[part].is_pure_linear_copy_of(&(result, at.to_vec()), of)
    }

    /// Whether `asked` is a single pure linear copy (e.g. `Reshape(Concatenate)` feeding a GEMM).
    fn is_pure_linear_copy(&self, node: &Node, asked: &[(usize, usize, Vec<Index>)], of: &Shape) -> bool {
        let ([(group, part, at)], [result]) = (asked, &node.results[..]) else {
            return false;
        };
        self.is_pure_linear_copy_of(*group, *part, at, *result, of)
    }

    /// Whether `node` (a 0-D scalar) executes or depends on a heavy or SFU scalar op whose
    /// broadcast repetition across a full-GPU consumer loop (`steps > parallel.resident`) should
    /// materialize in a 1-thread launch.
    fn scalar_expensive(&self, node: &Node) -> bool {
        !is_cheap(&node.op) || !self.light(&node.operands)
    }

    /// Whether `node`'s result is an elementwise epilogue of an un-needed `Op::Reduce` whose
    /// entire intermediate path stays unmaterialized/single-use and whose actual
    /// [`Self::fold_within_part_plan`] (`fold_plan`, `MOST_BUFFERS`, `!split`, warp-shared `then`)
    /// succeeds on every asking consumer part so the fold will inline and hoist `node` out of
    /// `then` (1× per reduced row rather than once per broadcast element).
    fn is_hoistable_fold_epilogue(
        &self,
        node: &Node,
        asked: &[(usize, usize, Vec<Index>)],
        of: &Shape,
    ) -> bool {
        let Some(src) = self.fold_source.get(&node.results[0]) else {
            return false;
        };
        if self.shape(src.result).count() != of.count() {
            return false;
        }
        if src.path.iter().any(|v| {
            self.needed.contains(v)
                || self.pre_needed.contains(v)
                || self.asked.contains_key(v)
                || self.use_counts.get(v).copied().unwrap_or(0) != 1
        }) {
            return false;
        }
        let count: u64 = src.over.iter().product();
        let inputs = [src.input];
        let inits = [src.init];
        let place = |at: &[Index], turn: &[Index]| {
            vec![Reduction::place_one(src.input_rank, &src.kept, &src.dims, at, turn)]
        };
        let mut total_rows = 0u64;
        for (group, part, at) in asked {
            let asks = &self.groups[*group].asks;
            let extra = src
                .extra_operands
                .iter()
                .chain(&node.operands)
                .filter(|v| !src.path.contains(v) && !asks.contains(v))
                .collect::<HashSet<_>>()
                .len();
            let Some(plan) =
                self.fold_within_part_plan((*group, *part, at), (&inputs, &inits), &src.over, &place, count, extra)
            else {
                return false;
            };
            let Some(next_total) = total_rows.checked_add(plan.steps) else {
                return false;
            };
            total_rows = next_total;
        }
        total_rows <= of.count() as u64
    }

    /// Per-consumer HBM bytes read by `Op::Gather(data, starts)` over light/stored unmutated
    /// operands: unique stored leaves of `data` at `of.count()` elements plus unique stored leaves
    /// of `starts` at their full buffer sizes. Returns `None` if any operand depends on a `Heavy`
    /// op or a value updated in place later in the frame.
    fn gather_read_bytes(&self, node: &Node, of: &Shape) -> Option<u128> {
        let [data, starts] = &node.operands[..] else {
            return None;
        };
        let collect_leaves = |root: Value| -> Option<Vec<Value>> {
            let mut left = vec![root];
            let mut seen = HashSet::new();
            let mut leaves = Vec::new();
            while let Some(value) = left.pop() {
                if self.updated_in_frame.contains(&self.fuser.views.is(value)) {
                    return None;
                }
                if !seen.insert(value) {
                    continue;
                }
                if self.needed.contains(&value) {
                    leaves.push(value);
                    continue;
                }
                match self.makes.get(&value) {
                    Some(Making::Light { operands, .. }) => left.extend(operands),
                    Some(Making::Heavy { .. }) => return None,
                    Some(Making::Stored) | None => leaves.push(value),
                }
            }
            Some(leaves)
        };
        let data_leaves = collect_leaves(*data)?;
        let start_leaves = collect_leaves(*starts)?;
        let data_elem_bytes: u128 = data_leaves
            .into_iter()
            .map(|v| self.shape(v).element.bytes() as u128)
            .sum();
        let start_bytes: u128 = start_leaves
            .into_iter()
            .map(|v| self.shape(v).bytes() as u128)
            .sum();
        Some((of.count() as u128).saturating_mul(data_elem_bytes).saturating_add(start_bytes))
    }

    /// Whether the loops that ask for elements of `node`'s result, of shape `of`, are to compute them.
    fn can_join(&self, node: &Node, asked: &[(usize, usize, Vec<Index>)], of: &Shape, needed: bool) -> bool {
        // What is in memory anyway is read from there, but for what is not made of anything.
        if needed && !node.operands.is_empty() {
            return false;
        }
        let few = asked.iter().all(|(group, _, _)| {
            let Group { asks, results, .. } = &self.groups[*group];
            let more = node.operands.iter().filter(|value| !asks.contains(value)).count();
            fits_buffer_abi(asks.len() - 1 + more, results.len(), 0)
        });
        if is_free(&node.op) {
            return few;
        }
        if matches!(node.op, Op::Concatenate { .. }) {
            // `nonempty > 2` only joins when every ask resolves directly to one operand (or splits
            // cleanly into direct innermost sub-parts), so `Open::compute`'s 2-way `Select` branch
            // is reachable only for `side_by_side` (`nonempty == 2`).
            return (self.side_by_side(node) || self.direct_or_splittable_concat(node, asked))
                && few
                && !self.is_pure_linear_copy(node, asked, of);
        }
        let all: u64 = asked.iter().map(|(group, part, _)| self.groups[*group].parts[*part].steps()).sum();
        let (first, _, _) = asked[0];
        let single_group = asked.iter().all(|(group, _, _)| *group == first);
        if of.count() == 1
            && !single_group
            && all > self.fuser.parallel.resident
            && self.scalar_expensive(node)
        {
            return false;
        }
        // Group asks by `(group, part)` so chained warp-shared `(fold, then)` pairs (`LayerNorm`
        // `x - mean`, `Softmax` `exp(x - m)`) are checked uniformly alongside single-ask consumers.
        let mut asks_by_part: BTreeMap<(usize, usize), Vec<&[Index]>> = BTreeMap::new();
        for (group, part, at) in asked {
            asks_by_part.entry((*group, *part)).or_default().push(at.as_slice());
        }
        let once_each = asks_by_part.len() == asked.len();
        let operands_safe = || {
            let (_, visited, _) = self.trace_operand_leaves(&node.operands);
            !visited.iter().any(|&v| {
                let canon = self.fuser.views.is(v);
                let root = self.fuser.views.viewed(v).0;
                asks_by_part.keys().any(|&(group, _)| {
                    let rev = self.group_rev_pos[group];
                    self.earliest_update_rev.get(&canon).is_some_and(|&u| u > rev)
                        || self.earliest_update_rev.get(&root).is_some_and(|&u| u > rev)
                })
            })
        };
        let same_fence = || asks_by_part.keys().all(|&(group, _)| self.group_fence_epoch[group] == self.fences_seen);
        let safe_asks = || {
            same_fence()
                && asks_by_part.keys().all(|&(group, _)| self.groups[group].updates.is_none())
                && operands_safe()
        };
        let all_bijective = || {
            asks_by_part.iter().all(|(&(group, part), part_asks)| {
                Self::is_bijective_in_part(&self.groups[group].parts[part], part_asks, of)
            })
        };
        // Unify SFU classification (`Divide`, `Exp`, `Exp2`, `Log`, `Log2`, `Logistic`, `Tanh`,
        // `Sqrt`, `Rsqrt`, `Sine`, `Cosine` on f32/f16/bf16) before cheap ALU handling and return
        // directly so failed SFU safety checks (fence crossing, operand mutation, or broadcast
        // amplification) can never fall through to `alone`.
        if is_sfu(&node.op, of.element) {
            if of.count() == 1 {
                return few && once_each && same_fence() && operands_safe();
            }
            if !few || !safe_asks() {
                return false;
            }
            return all_bijective()
                || (once_each && single_group && all <= of.count() as u64)
                || (once_each && self.is_hoistable_fold_epilogue(node, asked, of));
        }
        if is_cheap(&node.op) {
            // Non-SFU ALU ops fuse across `once_each` asks, safe bijective `(fold, then)` pairs,
            // or tiny prefix-sum/scan loops (`all <= FOLD`) over light operands.
            let fold_then = !once_each && safe_asks() && all_bijective();
            let again = all <= FOLD && self.light(&node.operands);
            if !(few && (once_each || fold_then || again)) {
                return false;
            }
            // For non-scalar multi-consumer or externally-needed trees, derive inlining vs
            // single materialization (or multi-output fusion via `stores_where_asked`) from HBM
            // traffic so deep multi-leaf sum trees never duplicate `k * R_tree` HBM reads.
            if of.count() > 1 && (needed || !single_group) {
                let (leaves, _, _) = self.trace_operand_leaves(&node.operands);
                let out_count = of.count();
                let leaf_bytes = |v: Value| -> u128 {
                    let sh = self.shape(v);
                    if sh.count() <= 1 {
                        0
                    } else {
                        (sh.count().min(out_count) as u128).saturating_mul(sh.element.bytes() as u128)
                    }
                };
                let distinct_groups: BTreeSet<usize> = asks_by_part.keys().map(|&(g, _)| g).collect();
                let k = distinct_groups.len() as u128;
                let inlined_reads: u128 = distinct_groups
                    .iter()
                    .map(|&g| {
                        leaves
                            .iter()
                            .filter(|l| !self.groups[g].asks.contains(l))
                            .map(|&l| leaf_bytes(l))
                            .fold(0u128, u128::saturating_add)
                    })
                    .fold(0u128, u128::saturating_add);
                let out_bytes = of.bytes() as u128;
                let total_leaf_bytes: u128 = leaves
                    .iter()
                    .map(|&l| leaf_bytes(l))
                    .fold(0u128, u128::saturating_add);
                let materialized = total_leaf_bytes
                    .saturating_add(k.saturating_add(1).saturating_mul(out_bytes));
                return inlined_reads <= materialized;
            }
            return true;
        }
        // A bijective gather over light/stored unmutated operands (e.g. MoE backward row-gather of
        // a padded `bf16 -> f32` activation feeding both a scaling cast and a row reduction) visits
        // every element once per consumer. Fuse across `k` consumers whenever total inlined reads
        // (`k * read_bytes`) stay strictly below materialized traffic (`read_bytes + (k + 1) *
        // out_bytes`, i.e. 1 write + `k` reads avoided), deriving fanout from HBM traffic alone.
        if matches!(node.op, Op::Gather(_))
            && few
            && once_each
            && asked.iter().all(|(group, part, at)| {
                self.groups[*group].updates.is_none()
                    && Self::is_bijective_grid(&self.groups[*group].parts[*part], at, of)
            })
            && let Some(read_bytes) = self.gather_read_bytes(node, of)
            && {
                let k = asked.len() as u128;
                let inlined = k.saturating_mul(read_bytes);
                let materialized =
                    read_bytes.saturating_add(k.saturating_add(1).saturating_mul(of.bytes() as u128));
                inlined < materialized
            }
        {
            return true;
        }
        // A number of its own, made of numbers of their own or of memory, each step makes again in the few instructions
        // that make it, which is less than a launch of its own and a load of it in each.
        if of.count() == 1 {
            return few && once_each;
        }
        let alone = once_each && single_group;
        let steps = asked.iter().map(|(group, part, _)| self.groups[*group].parts[*part].steps());
        few && alone && steps.sum::<u64>() <= of.count() as u64
    }

    /// Whether what `values` are made of, down to what is in memory, is all made in a few non-SFU
    /// instructions.
    fn light(&self, values: &[Value]) -> bool {
        let (mut left, mut seen) = (values.to_vec(), HashSet::new());
        while let Some(value) = left.pop() {
            if self.needed.contains(&value) || !seen.insert(value) {
                continue;
            }
            match self.makes.get(&value) {
                Some(Making::Light { operands, .. }) => left.extend(operands),
                Some(Making::Heavy { .. }) => return false,
                Some(Making::Stored) | None => {}
            }
        }
        true
    }

    fn compute(&mut self, of: (usize, usize), node: &Node, at: Vec<Index>) {
        let (operands, result) = (self.shapes(&node.operands), self.shape(node.results[0]).clone());
        let asks = self.groups[of.0].parts[of.1].compute(node, at, &operands, &result);
        asks.into_iter().for_each(|ask| self.ask(of, ask));
    }

    /// A group of `parts` for `results`, which are all it has.
    fn group(&mut self, parts: Vec<Open>, results: &[Value]) -> usize {
        self.emitted_work += 1;
        self.groups.push(Group {
            parts,
            results: results.to_vec(),
            updates: None,
            asks: BTreeSet::new(),
            folded: KernelCost::default(),
        });
        let win_id = results.iter().find_map(|v| self.fuser.winning_group_of.get(v).copied());
        self.group_winning_id.push(win_id);
        self.group_rev_pos.push(self.rev_pos);
        self.group_fence_epoch.push(self.fences_seen);
        self.group_emitted_epoch.push(self.emitted_work);
        for &r in results {
            if let Some(old) = self.alias_of.get(&self.fuser.views.is(r)).copied() {
                self.note_update(old, self.rev_pos);
            }
        }
        self.groups.len() - 1
    }

    /// Starts a loop from `node`.
    fn root(&mut self, node: &Node, results: &[Shape]) {
        match &node.op {
            Op::Reduce { .. } | Op::Dot(_) => {
                let first_group = self.groups.len();
                let Some(Folds { folding, inputs, inits, over, place, zero }) = self.folds(node) else {
                    unreachable!("reductions and products fold")
                };
                self.fold(&folding, (&inputs, &inits), (&results[0].dims, &over), &*place, &node.results);
                if let Op::Dot(dot) = &node.op && self.groups.len() > first_group {
                    let mac = self.shape(node.operands[0]).element.mac_flops().max(results[0].element.mac_flops());
                    if mac > 0.0 {
                        let flops = mac * dot.products(self.shape(node.operands[0]), &results[0]);
                        let cost = self.folded_dot_cost(node.results[0], flops);
                        self.groups[first_group].folded = self.groups[first_group].folded.merge_folded(cost);
                    }
                }
                zero.iter().for_each(|zero| self.node(zero));
            }
            Op::Concatenate { dim } => self.concatenate(*dim, node, &results[0]),
            Op::DynamicUpdateSlice if self.shape(node.operands[1]).count() > 0 => self.update(node),
            Op::Scatter(scatter) if self.shape(node.operands[2]).count() > 0 => self.scatter(scatter, node),
            op => {
                let own = counters(results[0].dims.len());
                let mut part = Open::over(&results[0].dims);
                let at = Index::ravel(&own, &results[0].dims);
                part.put(0, at, (node.results[0], own.clone()));
                let group = self.group(vec![part], &node.results);
                if matches!(op, Op::DynamicUpdateSlice | Op::Scatter(_)) {
                    // An update of nothing.
                    let from = (node.operands[0], own.clone());
                    self.groups[group].parts[0].known.insert((node.results[0], own), Made::Same(from.clone()));
                    self.ask((group, 0), from);
                } else if let Op::Pad { low, interior } = op
                    && let Some((axis, pieces)) = self.pad_root_split_pieces(group, 0, node, (low, interior))
                {
                    let (new_parts, new_extents) = self.split_part_along(group, 0, axis, &pieces);
                    for (idx, (&sub_part, &(shift, _))) in new_parts.iter().zip(&pieces).enumerate() {
                        let shifted = Index::dim(axis).plus(&Index::constant(shift as i64));
                        let ext = &new_extents[idx];
                        let sub_at: Vec<Index> = own
                            .iter()
                            .map(|ix| ix.with_dims(&|d| if d == axis { shifted.clone() } else { Index::dim(d) }, ext))
                            .collect();
                        self.compute((group, sub_part), node, sub_at);
                    }
                } else {
                    self.compute((group, 0), node, own);
                }
            }
        }
    }

    /// The parts of `node`'s result, each from one operand, or from one of several nodes that join as many as fit.
    fn concatenate(&mut self, dim: usize, node: &Node, result: &Shape) {
        let operands: Vec<Value> = node.operands.iter().copied().filter(|value| self.shape(*value).count() > 0).collect();
        if !fits_buffer_abi(operands.len(), 1, 0) {
            let joined: Vec<Node> = operands.chunks(MOST_BUFFERS).map(|some| {
                let size = some.iter().map(|value| self.shape(*value).dims[dim]).sum();
                let mut dims = result.dims.clone();
                dims[dim] = size;
                let results = vec![self.fuser.value(result.element, dims)];
                Node { op: node.op.clone(), operands: some.to_vec(), results, captures: Vec::new() }
            }).collect();
            let all = joined.iter().map(|node| node.results[0]).collect();
            self.concatenate(dim, &Node { operands: all, ..node.clone() }, result);
            for node in joined.iter().rev() {
                let shape = self.shape(node.results[0]).clone();
                self.concatenate(dim, node, &shape);
            }
            return;
        }
        let mut first = 0;
        let mut parts = Vec::with_capacity(operands.len());
        for value in &operands {
            let dims = &self.shape(*value).dims;
            let own = counters(dims.len());
            let mut to = own.clone();
            to[dim] = Index::constant(first).plus(&to[dim]);
            first += dims[dim] as i64;
            let mut part = Open::over(dims);
            part.put(0, Index::ravel(&to, &result.dims), (*value, own));
            parts.push(part);
        }
        let group = self.group(parts, &node.results);
        for (part, value) in operands.into_iter().enumerate() {
            let own = counters(result.dims.len());
            self.ask((group, part), (value, own));
        }
    }

    /// The update of `node`, stored where it goes in what the result is an update of.
    fn update(&mut self, node: &Node) {
        let [into, from, starts @ ..] = &node.operands[..] else {
            return;
        };
        let (whole, dims) = (self.shape(*into).dims.clone(), self.shape(*from).dims.clone());
        let own = counters(dims.len());
        let mut part = Open::over(&dims);
        let mut asks = vec![(*from, own.clone())];
        let mut to = Vec::with_capacity(own.len());
        for (dim, start) in starts.iter().enumerate() {
            let most = whole[dim] - dims[dim];
            let at = if let Some(&known) = self.fuser.constants.get(start) {
                Index::constant(known.clamp(0, i128::from(most)) as i64)
            } else if most == 0 {
                Index::default()
            } else {
                let at = (*start, Vec::new());
                asks.push(at.clone());
                part.start(Start::Element(at), most)
            };
            to.push(at.plus(&own[dim]));
        }
        part.put(0, Index::ravel(&to, &whole), (*from, own));
        self.updated(part, asks, *into, node);
    }

    /// Slices that go into what `node`'s result is an update of, where starts say.
    fn scatter(&mut self, scatter: &Scatter, node: &Node) {
        let [into, starts, updates] = node.operands[..] else {
            return;
        };
        let (whole, dims) = (self.shape(into).dims.clone(), self.shape(updates).dims.clone());
        let own = counters(dims.len());
        let of = |dim: Option<usize>| dim.map(|dim| own[dim].clone());
        let mut part = Open::over(&dims);
        let mut asks = vec![(updates, own.clone())];
        let mut inside = Vec::new();
        let mut to = Vec::with_capacity(whole.len());
        for (along, size) in scatter.to.iter().zip(&whole) {
            let mut place = of(along.at).unwrap_or_default();
            if let Some(nth) = along.start {
                let number = Index::constant(nth as i64);
                let start = scatter.starts.iter().map(|dim| of(*dim).unwrap_or_else(|| number.clone())).collect();
                let start = (starts, start);
                asks.push(start.clone());
                inside.push(part.starts.len());
                place = part.start(Start::Element(start), size - along.size).plus(&place);
            }
            to.push(place);
        }
        let by = scatter.by.and_then(binary);
        part.stores.push(Put { result: 0, at: Index::ravel(&to, &whole), of: (updates, own), inside, by, unique: scatter.unique });
        self.updated(part, asks, into, node);
    }

    /// Has `part`, which asks for `asks`, update `into` where it is to `node`'s result.
    fn updated(&mut self, part: Open, asks: Vec<At>, into: Value, node: &Node) {
        let group = self.group(vec![part], &node.results);
        self.groups[group].updates = Some(into);
        self.groups[group].asks.insert(into);
        self.needed.insert(into);
        let pos = self.group_rev_pos[group];
        self.note_elsewhere_read(into, pos);
        self.note_update(into, pos);
        self.note_read(into, pos);
        asks.into_iter().for_each(|ask| self.ask((group, 0), ask));
    }

    /// What `node` folds, where it is a reduction or a product.
    fn folds(&mut self, node: &Node) -> Option<Folds> {
        match &node.op {
            Op::Reduce { dims, body } => {
                let reduction = self.reduction(node, *body, dims);
                let (inputs, inits) = node.operands.split_at(node.results.len());
                let over = reduction.size(dims);
                Some(Folds {
                    folding: reduction.folding.clone(),
                    inputs: inputs.to_vec(),
                    inits: inits.to_vec(),
                    over,
                    place: Box::new(move |at: &[Index], turn: &[Index]| reduction.place(at, turn)),
                    zero: None,
                })
            }
            Op::Dot(dot) => Some(self.dot(dot, node)),
            _ => None,
        }
    }

    fn dot(&mut self, dot: &Dot, node: &Node) -> Folds {
        let (a, b) = (self.shape(node.operands[0]).clone(), self.shape(node.operands[1]).clone());
        let of = self.shape(node.results[0]).element;
        let sum = dot.accumulator.unwrap_or(match of {
            Element::F4E2M1FN | Element::F16 | Element::Bf16 => Element::F32,
            _ => of,
        });
        let mut scalar = |element: Element| self.fuser.value(element, Vec::new());
        let node_of = |op: Op, operands: &[Value], result: Value| Node {
            op,
            operands: operands.to_vec(),
            results: vec![result],
            captures: Vec::new(),
        };
        let (zero, held, one, two, next, out) =
            (scalar(sum), scalar(sum), scalar(a.element), scalar(b.element), scalar(sum), scalar(of));
        let (x, y, product) = (scalar(sum), scalar(sum), scalar(sum));
        let mut nodes = vec![node_of(Op::Convert, &[one], x), node_of(Op::Convert, &[two], y)];
        if ty(sum).is_some_and(Ty::is_float) {
            nodes.push(node_of(Op::Fma, &[x, y, held], next));
        } else {
            nodes.push(node_of(Op::Binary(Binary::Multiply), &[x, y], product));
            nodes.push(node_of(Op::Binary(Binary::Add), &[held, product], next));
        }
        nodes.push(node_of(Op::Convert, &[held], out));
        // What it starts from is a value like any other.
        let zero_bytes = vec![0; sum.bytes()];
        self.splats.insert(zero, zero_bytes.clone());
        let nothing = node_of(Op::Constant(Literal { bytes: zero_bytes, splat: true }), &[], zero);
        let folding = Folding { held: vec![held], each: vec![one, two], nodes, next: vec![next], out: vec![out] };
        let (a_free, b_free) = dot.free(a.dims.len(), b.dims.len());
        let over: Vec<u64> = dot.contract.iter().map(|(dim, _)| a.dims[*dim]).collect();
        let (dot, ranks) = (dot.clone(), (a.dims.len(), b.dims.len()));
        let place = move |at: &[Index], turn: &[Index]| -> Vec<Vec<Index>> {
            let (batch, rest) = at.split_at(dot.batch.len());
            let (rows, columns) = rest.split_at(a_free.len());
            let mut own = [vec![Index::default(); ranks.0], vec![Index::default(); ranks.1]];
            for ((i, j), at) in dot.batch.iter().zip(batch).chain(dot.contract.iter().zip(turn)) {
                own[0][*i].clone_from(at);
                own[1][*j].clone_from(at);
            }
            a_free.iter().zip(rows).for_each(|(dim, at)| own[0][*dim].clone_from(at));
            b_free.iter().zip(columns).for_each(|(dim, at)| own[1][*dim].clone_from(at));
            own.into()
        };
        let inputs = node.operands.clone();
        Folds { folding, inputs, inits: vec![zero], over, place: Box::new(place), zero: Some(nothing) }
    }

    /// Folds the elements of `inputs` over dimensions of extents `over`, for each of `dims`. `place` says where the
    /// element of each input is, by the counters of both. Where there are few to fold for and many to fold, pieces of
    /// them are folded first, each by a thread of its own or by the threads of a warp.
    fn fold(
        &mut self,
        folding: &Folding,
        (inputs, inits): (&[Value], &[Value]),
        (dims, over): (&[u64], &[u64]),
        place: &Place<'_>,
        results: &[Value],
    ) {
        let count: u64 = over.iter().product();
        let own = counters(dims.len());
        if count == 0 {
            let mut part = Open::over(dims);
            let mut asks = Vec::new();
            for (nth, (init, held)) in inits.iter().zip(&folding.held).enumerate() {
                part.known.insert((*held, Vec::new()), Made::Same((*init, Vec::new())));
                part.put(nth, Index::ravel(&own, dims), (folding.out[nth], Vec::new()));
                asks.push((*init, Vec::new()));
            }
            self.fuser.scalars(&mut part, &folding.nodes);
            let group = self.group(vec![part], results);
            asks.into_iter().for_each(|ask| self.ask((group, 0), ask));
            return;
        }
        let steps: u64 = dims.iter().product();
        let turn: Vec<Index> = (dims.len()..dims.len() + over.len()).map(Index::dim).collect();
        let plan = self.fold_plan(inputs, &place(&own, &turn), (dims, over), (count, steps));
        let shared = plan.shared;
        let Some(SplitFold { across, runs }) = plan.split else {
            let to = Index::ravel(&own, dims);
            let (part, _, asked_inits) = self.folded_final(folding, inits, (dims, over), Some(&to), shared);
            let group = self.group(vec![part], results);
            self.ask_all((group, 0), (inputs, &asked_inits), folding, place(&own, &turn));
            return;
        };
        // The first fold distributes whole pieces over the resident threads. Their storage order
        // is chosen by the second fold: a warp can sum a column's partials together if they are
        // contiguous. For a short sum, adjacent threads read the partials of adjacent columns.
        let spans = runs.into_iter().filter(|&(repeated, len)| repeated != 0 && len != 0);
        let pieces = spans.clone().map(|(repeated, _)| repeated).sum();
        let by_column = across && !self.shared((pieces, steps), false, false);
        let partials = move |indices: &[Index], piece: &[Index]| {
            if by_column { [piece, indices].concat() } else { [indices, piece].concat() }
        };
        let to = if by_column { [&[pieces][..], dims].concat() } else { [dims, &[pieces]].concat() };
        let between: Vec<Value> = folding
            .held
            .iter()
            .map(|held| {
                let element = self.shape(*held).element;
                self.fuser.value(element, to.clone())
            })
            .collect();
        // What pieces of a fold come to was made where the fold was.
        for (piece, result) in between.iter().zip(results) {
            if let Some(origin) = self.fuser.program.origins.get(result).cloned() {
                self.fuser.program.origins.insert(*piece, origin);
            }
        }
        // What the pieces come to is folded as they were, which the fold's own body does for a reduction: in the steps of
        // what is made of it, where those would take the fold itself so ([`Self::within`]).
        let last = self.combine(folding);
        let rank = dims.len();
        let held = between.len();
        let there = move |at: &[Index], turn: &[Index]| vec![partials(at, turn); held];
        let second = Folds {
            folding: last.clone(),
            inputs: between.clone(),
            inits: inits.to_vec(),
            over: vec![pieces],
            place: Box::new(there),
            zero: None,
        };
        if !matches!(results, [result] if self.folded_within(*result, second, 0.0)) {
            self.fold(&last, (&between, inits), (dims, &[pieces]), &there, results);
        }

        let stage1 = self.neutralize_fold(folding, inits, false);
        let mut parts = Vec::new();
        let mut asks = Vec::new();
        // Shared pieces take a warp each, and as many of those as there are threads in all. Where steps side by side
        // read side by side, the part's own counters are the last, after the piece's.
        let (mut depth, mut piece_at) = (0, 0);
        for (repeated, len) in spans {
            let (all, own_at, nth) = if repeated == 1 {
                (dims.to_vec(), own.clone(), Index::constant(0))
            } else if across {
                ([&[repeated], dims].concat(), (1..=rank).map(Index::dim).collect(), Index::dim(0))
            } else {
                ([dims, &[repeated]].concat(), own.clone(), Index::dim(rank))
            };
            let result = nth.clone().plus(&Index::constant(piece_at as i64));
            let at = Index::ravel(&partials(&own_at, &[result]), &to);
            parts.push(self.folded(
                folding,
                &stage1.inits,
                (&all, &[len]),
                (&folding.held, &at),
                shared && len >= WARP,
                &stage1.nodes,
            ));
            let turn = nth.times(len as i64).plus(&Index::constant(depth as i64)).plus(&Index::dim(all.len()));
            let extents = [&all[..], &[len]].concat();
            asks.push(place(&own_at, &turn.unravel(over, &extents)));
            depth += len * repeated;
            piece_at += repeated;
        }
        let group = self.group(parts, &between);
        for (part, places) in asks.into_iter().enumerate() {
            self.ask_all((group, part), (inputs, &stage1.asked_inits), folding, places);
        }
    }

    /// `node`, a reduction over `dims` by `body`, as a fold.
    fn reduction(&self, node: &Node, body: usize, dims: &[usize]) -> Reduction {
        let body = &self.fuser.program.bodies[body];
        let (held, each) = body.args.split_at(node.results.len());
        let folding = Folding {
            held: held.to_vec(),
            each: each.to_vec(),
            nodes: body.nodes.clone(),
            next: body.results.clone(),
            out: held.to_vec(),
        };
        let input = self.shape(node.operands[0]).dims.clone();
        let kept = (0..input.len()).filter(|dim| !dims.contains(dim)).collect();
        Reduction { folding, kept, dims: dims.to_vec(), input, inputs: node.results.len() }
    }

    /// Select a cold matrix's issue grid before asking whether the
    /// fold fits inside a consuming launch. Its depth alone says
    /// nothing about the number of bytes it must stream.
    fn fold_plan(
        &self,
        inputs: &[Value],
        places: &[Vec<Index>],
        (own, over): (&[u64], &[u64]),
        (count, steps): (u64, u64),
    ) -> FoldPlan {
        let addresses: Vec<_> = inputs.iter().zip(places)
            .map(|(&value, at)| Index::ravel(at, &self.shape(value).dims)).collect();
        let largest = inputs.iter().zip(&addresses).max_by_key(|(input, _)| self.shape(**input).bytes());
        let row = largest.and_then(|(&value, at)| Some((self.shape(value), at.row_width(own, &addresses)?)));
        let across = row.is_some();
        // A row-major fold whose largest input coalesces along the warp-shared fold axis stays
        // warp-shared even when `steps * WARP > resident`, avoiding 32x uncoalesced 1-thread/row
        // loads and preserving single-launch `folded_within` fusion on large prefill/training grids.
        let fold_coalesced = !across
            && largest
                .and_then(|(_, at)| at.shared_fold_unit_width(own.len(), over, &addresses))
                .is_some_and(|width| width >= WARP);
        // When `over.len() > 1` and an input still holds an unvisited expression (`Light`/`Heavy`),
        // downstream inlining (such as a per-axis broadcast bias) can prevent `Part::simplify`
        // from collapsing `over`'s axes; bound `shared_extent` by the single widest axis in `over`.
        let all_final = inputs.iter().all(|v| matches!(self.makes.get(v), None | Some(Making::Stored)));
        let shared_extent = if over.len() <= 1 || all_final {
            Index::shared_fold_extent(own.len(), over, &addresses).map_or(0, |(_, w)| w)
        } else {
            over.iter().copied().max().unwrap_or(0)
        };
        let parallel = self.fuser.parallel;
        let shared = self.shared((count, steps), across, fold_coalesced);
        let lanes = if shared { WARP } else { 1 };
        let alone = count.saturating_mul(steps).div_ceil(parallel.resident);
        let limit = if shared {
            warp_fold_unsplit_limit(parallel, count, steps, shared_extent).expect("shared fold fits warp grid")
        } else {
            alone.max(FOLD)
        };
        let stream = row.and_then(|(shape, columns)| {
            let matrix = Buffer { ty: stored(shape.element)?, count: shape.count() as u64 };
            parallel.stream_pieces(matrix, count, steps, columns)
        });
        let split = if let Some(runs) = stream {
            (runs.iter().map(|(n, _)| n).sum::<u64>() > 1).then_some(SplitFold { across, runs })
        } else if count > limit {
            let piece = (alone * lanes).next_multiple_of(16);
            Some(SplitFold { across, runs: [(count / piece, piece), (1, count % piece), (0, 0)] })
        } else { None };
        FoldPlan { shared, limit, split }
    }

    /// Whether the threads of a warp share each fold of `count` turns for each of `steps`, each taking a 32nd of its
    /// turns: where its largest input coalesces along the warp-shared fold axis or there are few steps to fill the
    /// device. Where memory lies side by side `across` the part's steps instead, one thread per step is already
    /// coalesced and avoids warp-shuffle overhead.
    fn shared(&self, (count, steps): (u64, u64), across: bool, coalesced: bool) -> bool {
        !across
            && warp_fold_unsplit_limit(self.fuser.parallel, count, steps, 0).is_some()
            && (coalesced || steps.saturating_mul(WARP) <= self.fuser.parallel.resident)
    }

    /// Folds `node`, a reduction or a product whose result steps of parts ask for, in each of those parts' own steps,
    /// where all of them ask for each element once at most and the fold is short enough not to be split: what a part
    /// makes of what the fold comes to, it works out after the fold, so that the fold and what is made of it are one
    /// launch, as a router's product of a few rows is with what its scores are made of.
    ///
    /// Where the place it asks at moves with only the part's first counters, as a row's norm is asked for at each of
    /// its columns, those go round the fold, and each of their steps goes over the others after it: the threads of a
    /// warp share both, each column by one of them, as they would in a loop of their own.
    fn folded_dot_cost(&self, result: Value, flops: f64) -> KernelCost {
        let (model_flops, known) = match self.fuser.program.remat_state([result]) {
            RematState::Recomputed => (0.0, true),
            RematState::Original => (flops, true),
            RematState::Missing => (flops, false),
        };
        KernelCost {
            hardware_flops: flops,
            model_flops,
            bounded: false,
            exact_group: None,
            unknown_work: false,
            folded_provenance: Some(known),
        }
    }

    fn within(&mut self, node: &Node) -> bool {
        let (Op::Reduce { .. } | Op::Dot(_), [result]) = (&node.op, &node.results[..]) else {
            return false;
        };
        if self.asked_apart(*result).is_none() {
            return false;
        }
        let dot_mac = match node.op {
            Op::Dot(_) => self.shape(node.operands[0]).element.mac_flops().max(self.shape(*result).element.mac_flops()),
            _ => 0.0,
        };
        self.folds(node).is_some_and(|folds| self.folded_within(*result, folds, dot_mac))
    }

    /// What parts ask for `result` at, where each asks for elements of its own, as the queries' heads and the keys' do
    /// of a norm of each head, and nothing else needs it.
    fn asked_apart(&self, result: Value) -> Option<Vec<(usize, usize, Vec<Index>)>> {
        let asked = self.asked.get(&result)?;
        let node_win = self.fuser.winning_group_of.get(&result).copied();
        if !asked.iter().all(|&(group, _, _)| self.winning_group_compatible(node_win, group)) {
            return None;
        }
        let parts: BTreeSet<(usize, usize)> = asked.iter().map(|(group, part, _)| (*group, *part)).collect();
        (!self.needed.contains(&result) && parts.len() == asked.len()).then(|| asked.clone())
    }

    /// Shared per-consumer fold eligibility check used by both [`Self::folded_within`] and
    /// [`Self::is_hoistable_fold_epilogue`]: verifies that folding `(inputs, inits, over, place)`
    /// into `(group, part, at)` fits `MOST_BUFFERS`, does not split, and uses warp-shared
    /// `fold_plan` whenever `then` is non-empty.
    fn fold_within_part_plan(
        &self,
        (group, part, at): (usize, usize, &[Index]),
        (inputs, inits): (&[Value], &[Value]),
        over: &[u64],
        place: &Place<'_>,
        count: u64,
        extra_buffers: usize,
    ) -> Option<FoldWithinPart> {
        let open = &self.groups[group].parts[part];
        if open.fold.is_some() || count == 0 {
            return None;
        }
        let rows = open.moved_by(at).last().map_or(0, |dim| dim + 1);
        let (own, then) = (open.dims[..rows].to_vec(), open.dims[rows..].to_vec());
        let (steps, after) = (own.iter().product::<u64>(), then.iter().product::<u64>());
        let turn: Vec<Index> = (rows..rows + over.len()).map(Index::dim).collect();
        let FoldPlan { shared, limit, split } =
            self.fold_plan(inputs, &place(at, &turn), (&own, over), (count, steps));
        let Group { asks, results, updates, .. } = &self.groups[group];
        let more = inputs.iter().chain(inits).filter(|value| !asks.contains(value)).count();
        let few = fits_buffer_abi(asks.len().saturating_sub(1) + more + extra_buffers, results.len(), 0);
        // A thread that goes over a row by itself reads and writes it a column at a time, apart from its
        // neighbours', and what is updated in place is read before any of it is stored, which turns after a fold
        // are not.
        let later = then.is_empty() || (shared && updates.is_none() && after <= limit);
        (split.is_none() && few && later).then_some(FoldWithinPart { rows, own, then, steps, shared })
    }

    /// Has `folds`, which make `result`, folded in the steps of the parts that ask for it, as [`Self::within`] has a
    /// node's; whether they are. When `dot_mac > 0.0` (original `Op::Dot` folded directly into consumer parts, never
    /// partial-sum combines), records each consumer part's actual `dot_mac * steps * count` FLOPs on its group.
    fn folded_within(
        &mut self,
        result: Value,
        Folds { folding, inputs, inits, over, place, zero }: Folds,
        dot_mac: f64,
    ) -> bool {
        let Some(asked) = self.asked_apart(result) else {
            return false;
        };
        let count = over.iter().product::<u64>();
        let mut within = Vec::with_capacity(asked.len());
        for (group, part, at) in asked {
            let Some(FoldWithinPart { rows, own, then, steps, shared }) =
                self.fold_within_part_plan((group, part, &at), (&inputs, &inits), &over, &*place, count, 0)
            else {
                return false;
            };
            within.push(((group, part, at), (rows, own, then), (steps, shared)));
        }
        let steps: u64 = within.iter().map(|(_, _, (steps, _))| steps).sum();
        if steps > self.shape(result).count() as u64 {
            return false;
        }
        self.asked.remove(&result);
        for ((group, part, at), (rows, own, then), (part_steps, shared)) in within {
            self.groups[group].asks.remove(&result);
            if !then.is_empty() {
                self.later((group, part), rows, over.len());
            }
            let (folded, out_val, asked_inits) =
                self.folded_final(&folding, &inits, (&own, &over), None, shared);
            let open = &mut self.groups[group].parts[part];
            open.dims = own;
            open.fold = folded.fold.map(|fold| OpenFold { then, ..fold });
            open.known.extend(folded.known);
            open.known.insert((result, at.clone()), Made::Same((out_val, Vec::new())));
            if dot_mac > 0.0 {
                let flops = dot_mac * (part_steps as f64) * (count as f64);
                let cost = self.folded_dot_cost(result, flops);
                self.groups[group].folded = self.groups[group].folded.merge_folded(cost);
            }
            let turn: Vec<Index> = (rows..rows + over.len()).map(Index::dim).collect();
            self.ask_all((group, part), (&inputs, &asked_inits), &folding, place(&at, &turn));
        }
        zero.iter().for_each(|zero| self.node(zero));
        true
    }

    /// Numbers the counters of part `part` of `group` from `from` on `by` later, in what it has and asks for, as the
    /// counters of a fold come before them.
    fn later(&mut self, (group, part): (usize, usize), from: usize, by: usize) {
        let to = |dim: usize| if dim < from { dim } else { dim + by };
        self.groups[group].parts[part].renumber(&to);
        for asks in self.asked.values_mut() {
            for (_, _, at) in asks.iter_mut().filter(|(of, nth, _)| (*of, *nth) == (group, part)) {
                *at = at.iter().map(|index| index.with_counters(&to)).collect();
            }
        }
    }

    /// A fold like `folding`, of what pieces of it came to: two of what it holds become one as its body would make
    /// them, or as their sum where its body takes more than one element.
    fn combine(&mut self, folding: &Folding) -> Folding {
        if folding.each.len() == folding.held.len() {
            return folding.clone();
        }
        let elements: Vec<Element> = folding.held.iter().map(|held| self.shape(*held).element).collect();
        let each: Vec<Value> = elements.into_iter().map(|element| self.fuser.value(element, Vec::new())).collect();
        let mut nodes = folding.nodes.clone();
        for ((held, one), next) in folding.held.iter().zip(&each).zip(&folding.next) {
            nodes.retain(|node| node.results[0] != *next);
            let (op, operands) = (Op::Binary(Binary::Add), vec![*held, *one]);
            nodes.push(Node { op, operands, results: vec![*next], captures: Vec::new() });
        }
        Folding { each, nodes, ..folding.clone() }
    }

    /// `folding` with values of its own for all but what it holds, so that a part can have it beside the folding it was
    /// made of.
    fn apart(&mut self, folding: &Folding) -> Folding {
        let mut names: HashMap<Value, Value> = HashMap::new();
        for value in folding.each.iter().chain(folding.nodes.iter().flat_map(|node| &node.results)) {
            let shape = self.shape(*value).clone();
            names.insert(*value, self.fuser.value(shape.element, shape.dims));
        }
        let name = |values: &[Value]| -> Vec<Value> {
            values.iter().map(|value| *names.get(value).unwrap_or(value)).collect()
        };
        let nodes = folding.nodes.iter().map(|node| Node {
            op: node.op.clone(),
            operands: name(&node.operands),
            results: name(&node.results),
            captures: name(&node.captures),
        });
        let nodes = nodes.collect();
        let (each, next, out) = (name(&folding.each), name(&folding.next), name(&folding.out));
        Folding { held: folding.held.clone(), each, nodes, next, out }
    }

    /// For each slot `nth` of `folding`, returns `Some((by, neutral_bytes))` when it is an
    /// independent non-idempotent associative binary reduction (`Add`, `Multiply`, `Xor`) whose
    /// initializer `inits[nth]` is not known to be a neutral identity element.
    fn non_neutral_combiners(&self, folding: &Folding, inits: &[Value]) -> Vec<Option<(Binary, Vec<u8>)>> {
        let count = folding.held.len();
        if folding.each.len() != count || inits.len() != count {
            return vec![None; count];
        }
        (0..count)
            .map(|nth| {
                let (held, each, next) = (folding.held[nth], folding.each[nth], folding.next[nth]);
                if folding.out[nth] != held {
                    return None;
                }
                let (def_idx, def) = folding
                    .nodes
                    .iter()
                    .enumerate()
                    .find(|(_, node)| node.results == [next])?;
                let Op::Binary(by @ (Binary::Add | Binary::Multiply | Binary::Xor)) = def.op else {
                    return None;
                };
                if def.operands != [held, each] && def.operands != [each, held] {
                    return None;
                }
                let coupled = folding.nodes.iter().enumerate().any(|(i, node)| {
                    i != def_idx
                        && node
                            .operands
                            .iter()
                            .chain(&node.captures)
                            .any(|&v| v == held || v == next)
                }) || folding
                    .next
                    .iter()
                    .enumerate()
                    .any(|(j, &res)| j != nth && (res == held || res == next));
                if coupled {
                    return None;
                }
                let element = self.shape(held).element;
                let init = inits[nth];
                if self.splats.get(&init).is_some_and(|bytes| is_worth_nothing(element, by, bytes)) {
                    return None;
                }
                Some((by, nothing(element, by)?))
            })
            .collect()
    }

    /// Replaces non-neutral `Add`/`Multiply`/`Xor` initializers with neutral scalar constants for
    /// parallel partial folds. When `apply_inits` is true (final stage), emits a single post-fold
    /// `Binary(by, real_init, held)` output node and keeps `real_init` in `asked_inits`; when
    /// false (intermediate split stage), omits `real_init` because the final stage applies it once.
    fn neutralize_fold(&mut self, folding: &Folding, inits: &[Value], apply_inits: bool) -> NeutralizedFold {
        let combiners = self.non_neutral_combiners(folding, inits);
        let mut part_inits = inits.to_vec();
        let mut part_out = folding.out.clone();
        let mut nodes = Vec::new();
        let mut asked_inits = Vec::new();
        for (nth, combiner) in combiners.into_iter().enumerate() {
            let Some((by, neutral_bytes)) = combiner else {
                asked_inits.push(inits[nth]);
                continue;
            };
            let element = self.shape(folding.held[nth]).element;
            let neutral = self.fuser.value(element, Vec::new());
            nodes.push(Node {
                op: Op::Constant(Literal { bytes: neutral_bytes, splat: true }),
                operands: Vec::new(),
                results: vec![neutral],
                captures: Vec::new(),
            });
            part_inits[nth] = neutral;
            if apply_inits {
                let combined = self.fuser.value(element, Vec::new());
                nodes.push(Node {
                    op: Op::Binary(by),
                    operands: vec![inits[nth], folding.held[nth]],
                    results: vec![combined],
                    captures: Vec::new(),
                });
                part_out[nth] = combined;
                asked_inits.push(inits[nth]);
            }
        }
        NeutralizedFold { inits: part_inits, out: part_out, nodes, asked_inits }
    }

    /// Builds the final fold part for either standalone (`store_to = Some(to)`) or fused-`then`
    /// (`store_to = None`) lowering, neutralizing non-neutral initializers when `shared` is true.
    fn folded_final(
        &mut self,
        folding: &Folding,
        inits: &[Value],
        (dims, over): (&[u64], &[u64]),
        store_to: Option<&Index>,
        shared: bool,
    ) -> (Open, Value, Vec<Value>) {
        let empty = Index::default();
        if shared {
            let nf = self.neutralize_fold(folding, inits, true);
            let out_slice = if store_to.is_some() { &nf.out[..] } else { &[][..] };
            let part = self.folded(
                folding,
                &nf.inits,
                (dims, over),
                (out_slice, store_to.unwrap_or(&empty)),
                true,
                &nf.nodes,
            );
            (part, nf.out[0], nf.asked_inits)
        } else {
            let out_slice = if store_to.is_some() { &folding.out[..] } else { &[][..] };
            let part = self.folded(
                folding,
                inits,
                (dims, over),
                (out_slice, store_to.unwrap_or(&empty)),
                false,
                &[],
            );
            (part, folding.out[0], inits.to_vec())
        }
    }

    /// A part that folds over `over` for each of `dims`, and stores `out` at `to` in each result. The threads of a warp
    /// share each fold where it is `shared`.
    fn folded(
        &mut self,
        folding: &Folding,
        inits: &[Value],
        (dims, over): (&[u64], &[u64]),
        (out, to): (&[Value], &Index),
        shared: bool,
        extra_nodes: &[Node],
    ) -> Open {
        let scalars = |values: &[Value]| -> Vec<At> { values.iter().map(|value| (*value, Vec::new())).collect() };
        let mut part = Open::over(dims);
        let mut joined = Vec::new();
        if shared {
            let join = self.combine(folding);
            let join = self.apart(&join);
            for (nth, beside) in join.each.iter().enumerate() {
                part.known.insert((*beside, Vec::new()), Made::Beside(nth));
            }
            self.fuser.scalars(&mut part, &join.nodes);
            joined = scalars(&join.next);
        }
        let (inits, next) = (scalars(inits), scalars(&folding.next));
        part.fold = Some(OpenFold { dims: over.to_vec(), inits, next, joined, then: Vec::new(), stages: Vec::new() });
        for (nth, held) in folding.held.iter().enumerate() {
            part.known.insert((*held, Vec::new()), Made::Held(nth));
        }
        self.fuser.scalars(&mut part, &folding.nodes);
        self.fuser.scalars(&mut part, extra_nodes);
        scalars(out).into_iter().enumerate().for_each(|(nth, out)| part.put(nth, to.clone(), out));
        part
    }

    /// Asks for one element of each of `inputs`, for a fold's body, and for what it starts from.
    fn ask_all(
        &mut self,
        of: (usize, usize),
        (inputs, inits): (&[Value], &[Value]),
        folding: &Folding,
        places: Vec<Vec<Index>>,
    ) {
        for ((input, each), at) in inputs.iter().zip(&folding.each).zip(places) {
            let known = &mut self.groups[of.0].parts[of.1].known;
            known.insert((*each, Vec::new()), Made::Same((*input, at.clone())));
            self.ask(of, (*input, at));
        }
        inits.iter().for_each(|init| self.ask(of, (*init, Vec::new())));
    }
}

/// Writes down the loops of one kernel.
struct Writer<'p> {
    constants: &'p HashMap<Value, i128>,
    values: &'p [Shape],
    inputs: Vec<Value>,
}

/// The nodes of one part.
#[derive(Default)]
struct Nodes {
    nodes: Vec<loops::Node>,
    known: HashMap<loops::Node, usize>,
    /// The node of each element.
    of: HashMap<At, usize>,
    /// The node of each of the part's starts.
    starts: HashMap<usize, usize>,
}

impl Nodes {
    fn add(&mut self, node: loops::Node) -> usize {
        let nodes = &mut self.nodes;
        *self.known.entry(node).or_insert_with_key(|node| {
            nodes.push(node.clone());
            nodes.len() - 1
        })
    }

    fn number(&mut self, val: i64) -> usize {
        self.add(loops::Node::Const(Ty::S64, val as u64))
    }

    fn binary(&mut self, op: loops::Binary, a: usize, b: usize) -> usize {
        self.add(loops::Node::Binary(op, a, b))
    }

    /// `index` with the nodes of its starts, which are there if those of the values it is by are.
    fn place(&mut self, known: &Known, index: &Index) -> Index {
        for start in named(known, index) {
            if self.starts.contains_key(&start) {
                continue;
            }
            let (of, most) = &known.1[start];
            let of = match of {
                Start::Element(at) => self.of[at],
                Start::Padded(inside) => {
                    let from = self.above_low(known, inside);
                    let by = self.number(inside.by as i64);
                    if inside.by == 1 { from } else { self.binary(loops::Binary::Divide, from, by) }
                }
            };
            let node = self.add(loops::Node::Start { of, most: *most });
            self.starts.insert(start, node);
        }
        index.with_starts(&|start| self.starts[&start])
    }

    /// Where a step is in a padded dimension, as an integer from its low end on.
    fn above_low(&mut self, known: &Known, Inside { at, low, .. }: &Inside) -> usize {
        let at = self.place(known, at);
        let (at, low) = (self.add(loops::Node::Count(at)), self.number(*low));
        self.binary(loops::Binary::Subtract, at, low)
    }

    /// Whether integer `of` is from 0 to `most`. One below zero is a large one without its sign.
    fn is_at_most(&mut self, of: usize, most: u64) -> usize {
        let of = self.add(loops::Node::Convert(Ty::S64, of));
        let of = self.add(loops::Node::Bitcast(Ty::U64, of));
        let most = self.add(loops::Node::Const(Ty::U64, most));
        self.add(loops::Node::Compare(loops::Compare::Le, of, most))
    }

    fn is_inside(&mut self, known: &Known, inside: &Inside) -> usize {
        let from = self.above_low(known, inside);
        let (zero, by) = (self.number(0), self.number(inside.by as i64));
        // The last of them is followed by nothing.
        let end = self.number(((inside.size - 1) * inside.by + 1) as i64);
        let (above, below) = (
            self.add(loops::Node::Compare(loops::Compare::Ge, from, zero)),
            self.add(loops::Node::Compare(loops::Compare::Lt, from, end)),
        );
        let both = self.binary(loops::Binary::And, above, below);
        if inside.by == 1 {
            return both;
        }
        let rest = self.binary(loops::Binary::Remainder, from, by);
        let whole = self.add(loops::Node::Compare(loops::Compare::Eq, rest, zero));
        self.binary(loops::Binary::And, both, whole)
    }
}

/// How a part computes elements, and the starts that its indices name.
type Known = (HashMap<At, Made>, Vec<(Start, u64)>);

impl Writer<'_> {
    fn part(&mut self, part: Open) -> Part {
        let Open { dims, fold, known, starts, stores } = part;
        let known: Known = (known, starts);
        let mut nodes = Nodes::default();
        let fold = fold.map(|OpenFold { dims, inits, next, joined, then, stages }| {
            let mut fold_inputs: Vec<((u8, usize), &At)> = known
                .0
                .iter()
                .filter_map(|(at, made)| match *made {
                    Made::Held(nth) => Some(((0u8, nth), at)),
                    Made::Beside(nth) => Some(((1u8, nth), at)),
                    _ => None,
                })
                .collect();
            fold_inputs.sort_unstable_by_key(|&(key, at)| (key, at.0));
            let stage_ends: Vec<usize> = if stages.is_empty() { vec![inits.len()] } else { stages.clone() };
            let mut init_nodes: Vec<usize> = Vec::with_capacity(inits.len());
            let mut start = 0usize;
            for end in stage_ends {
                for init in &inits[start..end] {
                    init_nodes.push(self.element(&mut nodes, &known, init));
                }
                for &((kind, nth), at) in &fold_inputs {
                    if nth >= start && nth < end {
                        let node = if kind == 0 { loops::Node::Held(nth) } else { loops::Node::Beside(nth) };
                        let node = nodes.add(node);
                        nodes.of.insert(at.clone(), node);
                    }
                }
                start = end;
            }
            let next = next.iter().map(|next| self.element(&mut nodes, &known, next)).collect();
            let joined = joined.iter().map(|joined| self.element(&mut nodes, &known, joined)).collect();
            Fold { dims, inits: init_nodes, next, joined, then, stages }
        });
        let stores = stores.into_iter().map(|Put { result, at, of, inside, by, unique }| {
            for value in values(&known, &at) {
                self.element(&mut nodes, &known, &value);
            }
            let of = self.element(&mut nodes, &known, &of);
            let mut when = None;
            for (start, most) in inside.into_iter().map(|start| &known.1[start]) {
                if let Start::Element(start) = start {
                    let start = self.element(&mut nodes, &known, start);
                    let fits = nodes.is_at_most(start, *most);
                    when = Some(when.map_or(fits, |when| nodes.binary(loops::Binary::And, when, fits)));
                }
            }
            Store { output: result, at: nodes.place(&known, &at), of, when, by, unique }
        });
        let stores = stores.collect();
        Part { dims, nodes: nodes.nodes, fold, stores }
    }

    /// The node of element `wanted`, after those of all it is computed from.
    fn element(&mut self, nodes: &mut Nodes, known: &Known, wanted: &At) -> usize {
        let mut open = vec![(wanted.clone(), false)];
        while let Some((at, ready)) = open.pop() {
            if nodes.of.contains_key(&at) {
                continue;
            }
            let made = known.0.get(&at);
            if ready {
                let node = self.make(nodes, known, &at, made);
                nodes.of.insert(at, node);
                continue;
            }
            let from = match made {
                None => at.1.iter().flat_map(|at| values(known, at)).collect(),
                Some(Made::Same(from)) => vec![from.clone()],
                Some(Made::Op(_, from)) => from.clone(),
                Some(Made::Count(at)) => values(known, at),
                Some(Made::Held(_) | Made::Beside(_)) => Vec::new(),
                Some(Made::Inside(inside, from, with)) => {
                    let steps = inside.iter().flat_map(|inside| values(known, &inside.at));
                    steps.chain([from.clone(), with.clone()]).collect()
                }
            };
            open.push((at, true));
            open.extend(from.into_iter().map(|from| (from, false)));
        }
        nodes.of[wanted]
    }

    fn make(&mut self, nodes: &mut Nodes, known: &Known, at: &At, made: Option<&Made>) -> usize {
        let shape = &self.values[at.0];
        // Every type here has one: an operation of another is refused before.
        let ty = stored(shape.element).unwrap_or(Ty::U8);
        match made {
            // An integer captured by the loop and the same literal in its body must
            // produce the same start expression, including for a dynamic layer update.
            None if self.constants.contains_key(&at.0) => {
                let bits = self.constants[&at.0] as u64;
                nodes.add(loops::Node::Const(ty, bits & (u64::MAX >> (64 - 8 * ty.bytes()))))
            }
            None => {
                let input = self.inputs.iter().position(|value| *value == at.0).unwrap_or_else(|| {
                    self.inputs.push(at.0);
                    self.inputs.len() - 1
                });
                let at = nodes.place(known, &Index::ravel(&at.1, &shape.dims));
                nodes.add(loops::Node::Load { input, at })
            }
            Some(Made::Same(from)) => nodes.of[from],
            Some(Made::Held(nth)) => nodes.add(loops::Node::Held(*nth)),
            Some(Made::Beside(nth)) => nodes.add(loops::Node::Beside(*nth)),
            Some(Made::Count(at)) => {
                let at = nodes.place(known, at);
                let count = nodes.add(loops::Node::Count(at));
                if ty == Ty::S64 { count } else { nodes.add(loops::Node::Convert(ty, count)) }
            }
            Some(Made::Inside(inside, from, with)) => {
                let (from, with) = (nodes.of[from], nodes.of[with]);
                let all = inside.iter().map(|inside| nodes.is_inside(known, inside)).collect::<Vec<_>>();
                let all = all.into_iter().reduce(|a, b| nodes.binary(loops::Binary::And, a, b));
                all.map_or(from, |all| nodes.add(loops::Node::Select(all, from, with)))
            }
            Some(Made::Op(op, from)) => {
                let of = |nth: usize| nodes.of[&from[nth]];
                let own = |nth: usize| self.values[from[nth].0].element;
                let node = match op {
                    Op::Constant(literal) => loops::Node::Const(ty, literal_word(&literal.bytes)),
                    Op::Unary(op) => match unary(*op) {
                        Some(op) => loops::Node::Unary(op, of(0)),
                        None => return of(0),
                    },
                    Op::Binary(op) => match binary(*op) {
                        Some(op) => loops::Node::Binary(op, of(0), of(1)),
                        None => return of(0),
                    },
                    Op::Compare(op) => loops::Node::Compare(compare(*op), of(0), of(1)),
                    Op::Select => loops::Node::Select(of(0), of(1), of(2)),
                    Op::Fma => loops::Node::Fma(of(0), of(1), of(2)),
                    Op::Clamp => {
                        let (low, val, high) = (of(0), of(1), of(2));
                        let above = nodes.binary(loops::Binary::Maximum, val, low);
                        loops::Node::Binary(loops::Binary::Minimum, above, high)
                    }
                    _ if stored(own(0)) == Some(ty) => return of(0),
                    Op::Bitcast => loops::Node::Bitcast(ty, of(0)),
                    _ => loops::Node::Convert(ty, of(0)),
                };
                nodes.add(node)
            }
        }
    }
}

/// The numbers of the starts that `index` names, and of those that they name in turn, each before those that name it.
fn named(known: &Known, index: &Index) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    let mut left = index.starts();
    while let Some(start) = left.pop() {
        if found.insert(start) {
            match &known.1[start].0 {
                Start::Element((_, at)) => left.extend(at.iter().flat_map(Index::starts)),
                Start::Padded(inside) => left.extend(inside.at.starts()),
            }
        }
    }
    found
}

/// The values that `index` is by.
fn values(known: &Known, index: &Index) -> Vec<At> {
    let starts = named(known, index).into_iter();
    let value = |start: usize| match &known.1[start].0 {
        Start::Element(at) => Some(at.clone()),
        Start::Padded(_) => None,
    };
    starts.filter_map(value).collect()
}

#[cfg(test)]
pub(crate) mod tests;
