//! What a device does as work in order: `main`, and what each turn of its loops does.
//!
//! On a device that runs Rime's kernels, composites Rime knows and plain matrix products stay whole and become
//! kernels, and the rest is their definition. Loops and branches are frames of their own there. Where operations are
//! computed by their definition, they stay as they are.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use rime_ptx::codegen::loops::Parallelism;
use rime_xla::loops::{Loops, Phases, Sort};
use rime_xla::schema::COMPOSITE_ROW_NORM_FWD;

use crate::Error;
use crate::exchange::{Exchange, Kind, reduced_as, together};
use crate::compile::Target;
use crate::kernel::{FoldHint, Found, Kernel, KernelCost, Kernels};
use crate::flat::{Copier, constants, definition, record_constants, turns};
use crate::number::{Element, Number};
use crate::partition::Local;
use crate::program::{Binary, Body, Compare, Composite, Literal, Node, Op, Origin, Program, Shape, Value};

/// Work in order, done once or in each turn of a loop.
#[derive(Clone, Debug, Default)]
pub(crate) struct Frame {
    /// What it starts from, which whoever runs it has.
    pub(crate) args: Vec<Value>,
    pub(crate) work: Vec<Work>,
    pub(crate) results: Vec<Value>,
}

#[derive(Clone, Debug)]
pub(crate) struct Work {
    pub(crate) reads: Vec<Value>,
    pub(crate) writes: Vec<Value>,
    pub(crate) doing: Doing,
    /// Per-dot FLOP accounting for `Op::Dot`s folded into `Doing::Loops`/`Doing::Phases`.
    pub(crate) folded: KernelCost,
}

#[derive(Clone, Debug)]
pub(crate) enum ChooseKind {
    /// One `U32[1]` selector clamped to `0..frames.len()` (lowered to a single native
    /// `Step::if_else` for 2 arms or `Step::switch_exhaustive` for `>= 3` arms).
    Select(Value),
    /// Per-arm 1-hot `U32[1]` flags for non-shared multi-rank per-arm-collective `Op::Case`.
    Flags(Vec<Value>),
}

#[derive(Clone, Debug)]
pub(crate) enum Doing {
    /// One operation. It reads its operands, then what its bodies know as its captures.
    Node(Node),
    Kernel(Arc<Kernel>),
    Loops(Box<Loops>),
    /// Loops one after another in one block: what it writes is what its phases store, in their order, and what it
    /// reads what they are given ([`Phases::buffers`]).
    Phases(Box<Phases>),
    /// One pass of a sort.
    Sort(Box<Sort>),
    /// Each of what it writes is what this device gets of what it reads at that place. All of a tensor is one row of
    /// elements here: parts of or for other devices lie one after the other.
    Exchange(Exchange),
    /// The largest of a condition among devices that go by it and meet where it leads. It has to be the same for all of
    /// them already, but only what comes from an exchange shows them that it is. Where it is `shared`, the program says
    /// that it is, and else that is to be shown.
    Agreed { what: Exchange, shared: bool },
    /// Turns that each make of the state, which is what it writes, the next. It reads what the state starts as, then
    /// what its frames use of the values around them.
    Loop { turns: Turns, body: Frame },
    /// Mutually exclusive branches selected either by a single clamped `U32[1]` selector
    /// (`ChooseKind::Select`) or per-arm 1-hot flags (`ChooseKind::Flags`).
    Choose { kind: ChooseKind, frames: Vec<Frame> },
    /// Sends the first of what it reads to the host on `channel`, or receives from there the first of what it writes
    /// where it is not `to_host`. The token it reads orders it after what made that, and the token it writes, what
    /// takes that after it. It is done whether or not anything needs what it writes.
    Transfer { channel: i64, to_host: bool },
    /// Invokes a registered external custom call (typed XLA FFI or legacy untyped).
    CustomCall(Box<crate::program::CustomCall>),
    /// Fill the result with zero bytes. For a dependency token this
    /// orders its users after its inputs without writing any data.
    Zero,
}

#[derive(Clone, Debug)]
pub(crate) enum Turns {
    Count(u32),
    Extent(usize),
    /// As long as the one result of this frame, a `U32` that it computes of the state, is not zero.
    While(Frame),
}

impl Work {
    pub(crate) fn new(reads: Vec<Value>, writes: Vec<Value>, doing: Doing) -> Self {
        Self { reads, writes, doing, folded: KernelCost::default() }
    }

    /// A host transfer is observable through every level of control flow enclosing it.
    fn transfers(&self, program: &Program) -> bool {
        match &self.doing {
            Doing::Transfer { .. } => true,
            Doing::CustomCall(call) => call.has_side_effect,
            Doing::Loop { turns, body } => body.transfers(program)
                || matches!(turns, Turns::While(condition) if condition.transfers(program)),
            Doing::Choose { frames, .. } => frames.iter().any(|frame| frame.transfers(program)),
            Doing::Node(node) => transfers_in(program, &node.op.bodies()),
            _ => false,
        }
    }

    /// Whether this work acts as an ordering fence across which independent work must not be
    /// reordered or hoisted (collectives, control flow, host transfers, explicit barriers/tokens).
    pub(crate) fn is_fence(&self) -> bool {
        matches!(
            self.doing,
            Doing::Exchange(_)
                | Doing::Agreed { .. }
                | Doing::Loop { .. }
                | Doing::Choose { .. }
                | Doing::Transfer { .. }
                | Doing::CustomCall(_)
                | Doing::Node(Node { op: Op::Barrier | Op::After | Op::Send { .. } | Op::Recv { .. } | Op::CustomCall(_), .. })
        ) || (matches!(self.doing, Doing::Zero) && !self.reads.is_empty())
    }

    /// Whether this fence is a real scheduling/memory boundary (collectives, loops, branches,
    /// transfers, externals) rather than a zero-cost `Op::Barrier` optimization barrier.
    pub(crate) fn is_non_barrier_fence(&self) -> bool {
        self.is_fence() && !matches!(self.doing, Doing::Node(Node { op: Op::Barrier, .. }))
    }

    /// Whether this fence can observe external host/token state (preventing cross-fence hoisting
    /// of even data-disjoint loops). Pure GPU collectives, loops, branches, and barriers whose
    /// full tensor spans are tracked are soft fences across which strictly data-independent loops
    /// sharing read inputs may merge when no intervening fence consumes the target slot.
    pub(crate) fn is_hard_fence(&self, program: &Program) -> bool {
        matches!(
            self.doing,
            Doing::Transfer { .. }
                | Doing::CustomCall(_)
                | Doing::Node(Node { op: Op::After | Op::Send { .. } | Op::Recv { .. } | Op::CustomCall(_), .. })
        ) || (matches!(self.doing, Doing::Zero) && !self.reads.is_empty())
            || (matches!(self.doing, Doing::Loop { .. } | Doing::Choose { .. }) && self.transfers(program))
    }

    /// An operation that has no bodies.
    fn of(node: Node) -> Self {
        Self::new(node.operands.clone(), node.results.clone(), Doing::Node(node))
    }

    /// Each of what it writes that takes the memory of something it reads.
    pub(crate) fn updates(&self) -> Vec<(usize, usize)> {
        match &self.doing {
            Doing::Kernel(kernel) => kernel
                .updates
                .iter()
                .chain(&kernel.optional_updates)
                .copied()
                .collect(),
            Doing::Loops(loops) => loops.in_place.clone(),
            Doing::Phases(phases) => phases.in_place(),
            Doing::Loop { .. } => (0..self.writes.len()).map(|nth| (nth, nth)).collect(),
            Doing::Exchange(what) if what.kind == Kind::RaggedAllToAll => vec![(0, 1)],
            Doing::CustomCall(call) => call.aliases.clone(),
            Doing::Node(_)
            | Doing::Sort(_)
            | Doing::Exchange(_)
            | Doing::Agreed { .. }
            | Doing::Choose { .. }
            | Doing::Transfer { .. }
            | Doing::Zero => Vec::new(),
        }
    }

    /// Updates that MUST alias in place (requiring a pre-copy if placement could not share storage).
    pub(crate) fn required_updates(&self) -> Vec<(usize, usize)> {
        match &self.doing {
            Doing::Kernel(kernel) => kernel.updates.clone(),
            _ => self.updates(),
        }
    }

    fn constant(&self) -> Option<Constant> {
        match &self.doing {
            Doing::Node(Node { op: Op::Constant(literal), .. }) => Some(Constant::Literal(literal.clone())),
            Doing::Node(Node { op: Op::PartitionId, .. }) => Some(Constant::Device),
            Doing::Node(Node { op: Op::ReplicaId, .. }) => Some(Constant::Replica),
            Doing::Node(Node { op: Op::DynamicDim { slot, .. }, .. }) => Some(Constant::DynamicDim(*slot)),
            Doing::Node(Node { op: Op::Work(field), .. }) => Some(Constant::Work(*field)),
            _ => None,
        }
    }
}

/// What a tensor holds before any step.
#[derive(Clone, Debug)]
pub enum Constant {
    Literal(Literal),
    /// The partition coordinate (`device % partitions`) of the device running the program.
    Device,
    /// The replica coordinate (`device / partitions`) of the device running the program.
    Replica,
    /// Runtime bounded-dynamic input extent `slot` (`S32[1]`), patched in `DynamicWorkHeader` aux table.
    DynamicDim(usize),
    /// A trip count bound to the header's loop-pass word.
    LoopPasses(usize),
    Work(crate::program::WorkField),
    /// Runtime active CTA count (`U32[1]`) for gated stage `stage`, patched in `DynamicWorkHeader` stages table.
    StageTiles(usize),
}

/// What one device does, or the definition of each operation where there is no `device`, its kernels each summing in one
/// order where runs are to agree to the bit (`deterministic`). `without` gets what no kernel could be found for, and why; `declined` the composites of Rime's own that no kernel takes, with their shapes and why;
/// and `refused` what cannot be done over several devices.
pub(crate) fn frames(
    local: &mut Local,
    hosted: &HashSet<Value>,
    parallel: Option<Parallelism>,
    (target, deterministic): (&Target, bool),
    without: &mut BTreeSet<String>,
    declined: &mut BTreeSet<String>,
    refused: &mut BTreeSet<String>,
) -> Result<Frame, Error> {
    let Local { program, inputs, shared, local_inputs, .. } = local;
    let (main, fixed) = (program.main().body, constants(program));
    let refused = &mut *refused;
    let (narrowed_casts, strided_row_norms) = if target.device.is_some() {
        device_rewrite_targets(program, hosted, parallel)
    } else {
        (HashMap::new(), HashSet::new())
    };
    let (device, kernels) = (target.device.as_ref(), &target.kernels);
    if let Some(device) = device {
        prewarm_kernels(program, main, (device, deterministic), kernels, &narrowed_casts, &strided_row_norms);
    }
    let mut writer = Writer {
        program: &mut *program,
        sent_at_start: local.speeds.sent_at_start(),
        device,
        kernels,
        deterministic,
        without,
        declined,
        refused,
        same: HashMap::new(),
        fixed,
        shared,
        narrowed_casts,
        strided_row_norms,
        inlined: HashSet::new(),
        copier: None,
    };
    let frame = writer.frame(main)?;
    crate::alike::check(program, &frame, inputs, local_inputs, refused);
    Ok(frame)
}

/// Narrowing target for a single-use `f32` GEMM/GMM/TGMM/Dot result consumed by a same-body
/// `Op::Convert` to `bf16`/`f16` (directly or through single-use byte-preserving `Reshape`
/// or unit-dim `Broadcast`, such as `[1, M, N] -> [M, N]` emitted by `for_kernels`).
#[derive(Clone)]
struct NarrowTarget {
    /// Value with the product's shape and narrowed element type passed to `Kernel::for_narrowed_output`.
    narrow_out: Value,
    /// The original `Op::Convert` result value.
    convert_dst: Value,
    /// Single-use intermediate values (`Reshape` / unit-`Broadcast`) skipped when narrowing succeeds.
    mids: Vec<Value>,
}

/// Returns the contiguous trailing stride-1 element extent when `Op::Slice` is strictly
/// non-contiguous (or misaligned below `rime_graph::ALIGN`, so `views.within` cannot alias it
/// zero-copy) while still having 4-byte-aligned start and outer slice strides for vectorized
/// `rime_loops` loads.
fn strided_row_slice_tail(
    src_dims: &[u64],
    slice_dims: &[u64],
    start: &[u64],
    stride: &[u64],
    elem_bytes: u64,
) -> Option<u64> {
    let rank = src_dims.len();
    if rank == 0
        || slice_dims.len() != rank
        || start.len() != rank
        || stride.len() != rank
        || src_dims.contains(&0)
        || slice_dims.contains(&0)
    {
        return None;
    }
    let mut src_strides = vec![1u64; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        src_strides[d] = src_strides[d + 1].checked_mul(src_dims[d + 1])?;
    }
    let mut start_elems = 0u64;
    for d in 0..rank {
        start_elems = start_elems.checked_add(start[d].checked_mul(src_strides[d])?)?;
    }
    let start_bytes = start_elems.checked_mul(elem_bytes)?;
    let slice_count = slice_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let mut tail = 1u64;
    let mut tail_start = rank;
    for d in (0..rank).rev() {
        if slice_dims[d] == 1 {
            tail_start = d;
            // A singleton slice out of a wider dim (`src_dims[d] > 1`) leaves a gap in `src`,
            // so outer dims have stride `>= src_dims[d]` and are not unit-stride contiguous.
            if src_dims[d] > 1 {
                break;
            }
            continue;
        }
        if stride[d] != 1 {
            break;
        }
        tail = tail.checked_mul(slice_dims[d])?;
        tail_start = d;
        if slice_dims[d] < src_dims[d] || start[d] > 0 {
            break;
        }
    }
    // Whole slice is already contiguous and `ALIGN`-aligned: `views.within` aliases it zero-copy.
    if tail == slice_count && start_bytes.is_multiple_of(rime_graph::ALIGN) {
        return None;
    }
    if !start_bytes.is_multiple_of(4) {
        return None;
    }
    for d in 0..tail_start {
        if slice_dims[d] > 1 {
            let outer_stride_bytes = stride[d].checked_mul(src_strides[d])?.checked_mul(elem_bytes)?;
            if !outer_stride_bytes.is_multiple_of(4) {
                return None;
            }
        }
    }
    Some(tail)
}

fn is_pure_loop_body(program: &Program, body_id: usize, allow_reduce: bool) -> bool {
    let body = &program.bodies[body_id];
    !body.nodes.is_empty()
        && body.nodes.iter().all(|node| {
            node.captures.is_empty()
                && match &node.op {
                    Op::Constant(_)
                    | Op::Unary(_)
                    | Op::Binary(_)
                    | Op::Compare(_)
                    | Op::Select
                    | Op::Clamp
                    | Op::Fma
                    | Op::Convert
                    | Op::Bitcast
                    | Op::Broadcast { .. }
                    | Op::Reshape
                    | Op::Transpose { .. }
                    | Op::Slice { .. } => true,
                    Op::Reduce { body: inner, .. } if allow_reduce => is_pure_loop_body(program, *inner, false),
                    _ => false,
                }
        })
}

/// Geometry and fallback-body eligibility for folding a strided-slice `rime.row_norm_fwd` into
/// `rime_loops` via `FoldHint::StridedRowNorm`; Stage 4 attribute validation and explicit launch
/// override checks (`threads_per_block`, `uses_pdl`, `accurate`, hooks, etc.) remain owned by
/// `Kernel::for_node_with`.
fn is_inlinable_row_norm_geometry(
    program: &Program,
    node: &Node,
    comp: &Composite,
    slice_tail: u64,
    parallel: Parallelism,
) -> bool {
    if comp.name != COMPOSITE_ROW_NORM_FWD || node.operands.is_empty() || node.results.is_empty() {
        return false;
    }
    let x_shape = &program.values[node.operands[0]];
    if x_shape.dims.len() < 2
        || x_shape.count() == 0
        || !node
            .operands
            .iter()
            .chain(&node.results)
            .all(|&v| matches!(program.values[v].element, Element::Bf16 | Element::F16 | Element::F32))
    {
        return false;
    }
    let cols = *x_shape.dims.last().expect("rank >= 2");
    let rows = (x_shape.count() as u64) / cols;
    let elem_bytes = x_shape.element.bytes() as u64;
    if !slice_tail.is_multiple_of(cols)
        || !(cols.saturating_mul(elem_bytes)).is_multiple_of(4)
        || crate::fuse::warp_fold_unsplit_limit(parallel, cols, rows, cols).is_none_or(|limit| cols > limit)
    {
        return false;
    }
    let def = program.body_of(comp.function);
    def.args.len() == node.operands.len()
        && def.results.len() == node.results.len()
        && def.nodes.iter().any(|n| matches!(n.op, Op::Reduce { .. }))
        && is_pure_loop_body(program, program.functions[comp.function].body, true)
}

/// Computes both device rewrite target maps in one `uses` sweep over `program.bodies`:
/// 1. Single-use `f32` GEMM/GMM/TGMM/Dot outputs eligible for direct epilogue narrowing;
/// 2. Strided-slice `rime.row_norm_fwd` calls eligible for `FoldHint::StridedRowNorm` so Stage 4
///    validates them and folds ordinary plain norms into warp-shared `FoldCache` `rime_loops`.
fn device_rewrite_targets(
    program: &mut Program,
    hosted: &HashSet<Value>,
    parallel: Option<Parallelism>,
) -> (HashMap<Value, NarrowTarget>, HashSet<Value>) {
    let mut uses: HashMap<Value, usize> = HashMap::new();
    for body in &program.bodies {
        for node in &body.nodes {
            for &v in node.operands.iter().chain(&node.captures) {
                *uses.entry(v).or_insert(0) += 1;
            }
        }
        for &v in &body.results {
            *uses.entry(v).or_insert(0) += 1;
        }
    }
    let mut pending: Vec<(Value, Value, Vec<Value>)> = Vec::new();
    let mut strided_row_norms: HashSet<Value> = HashSet::new();
    for body in &program.bodies {
        let mut sole_convert: HashMap<Value, Value> = HashMap::new();
        let mut sole_pass: HashMap<Value, Value> = HashMap::new();
        let mut single_use_slice_tail: HashMap<Value, u64> = HashMap::new();
        for node in &body.nodes {
            if let (Op::Convert, &[src], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                && uses.get(&src) == Some(&1)
                && !program.no_fusion.contains(&dst)
                && program.values[src].element == Element::F32
                && matches!(program.values[dst].element, Element::Bf16 | Element::F16)
            {
                sole_convert.insert(src, dst);
            } else if let (&[src], &[dst]) = (&node.operands[..], &node.results[..])
                && uses.get(&src) == Some(&1)
                && program.values[src].element == Element::F32
                && crate::simplify::is_same_bytes(&node.op, &program.values[src], &program.values[dst])
            {
                sole_pass.insert(src, dst);
            }
            if let Some(parallel) = parallel {
                if let (Op::Slice { start, stride }, &[src], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && uses.get(&dst) == Some(&1)
                    && !hosted.contains(&src)
                    && !hosted.contains(&dst)
                    && let Some(tail) = strided_row_slice_tail(
                        &program.values[src].dims,
                        &program.values[dst].dims,
                        start,
                        stride,
                        program.values[dst].element.bytes() as u64,
                    )
                {
                    single_use_slice_tail.insert(dst, tail);
                } else if let (Op::Reshape, &[src], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                    && uses.get(&dst) == Some(&1)
                    && !hosted.contains(&dst)
                    && program.values[src].element == program.values[dst].element
                    && let Some(&tail) = single_use_slice_tail.get(&src)
                {
                    single_use_slice_tail.insert(dst, tail);
                } else if let Op::Composite(comp) = &node.op
                    && let Some(&x) = node.operands.first()
                    && !node.results.iter().any(|r| hosted.contains(r))
                    && !node.operands.iter().any(|o| hosted.contains(o))
                    && let Some(&tail) = single_use_slice_tail.get(&x)
                    && is_inlinable_row_norm_geometry(program, node, comp, tail, parallel)
                {
                    strided_row_norms.insert(node.results[0]);
                }
            }
        }
        for node in &body.nodes {
            let &[out] = &node.results[..] else { continue };
            let mut cur = out;
            let mut mids = Vec::new();
            let convert_dst = loop {
                if let Some(&dst) = sole_convert.get(&cur) {
                    break Some(dst);
                }
                if let Some(&next) = sole_pass.get(&cur) {
                    mids.push(next);
                    cur = next;
                } else {
                    break None;
                }
            };
            if let Some(convert_dst) = convert_dst
                && !program.is_no_fusion(node)
                && crate::kernel::narrowed_composite_node(program, node, convert_dst).is_some()
            {
                pending.push((out, convert_dst, mids));
            }
        }
    }
    let mut targets = HashMap::with_capacity(pending.len());
    for (out, convert_dst, mids) in pending {
        let needs_reshape = program.values[out].dims != program.values[convert_dst].dims;
        let narrow_out = if needs_reshape {
            let dims = program.values[out].dims.clone();
            let element = program.values[convert_dst].element;
            program.values.push(Shape { element, dims });
            program.values.len() - 1
        } else {
            convert_dst
        };
        targets.insert(out, NarrowTarget { narrow_out, convert_dst, mids });
    }
    (targets, strided_row_norms)
}

#[derive(PartialEq, Eq, Hash)]
enum PrewarmOpKey<'a> {
    Dot(&'a crate::program::Dot, bool),
    Grouped(crate::program::Grouped),
    Composite(&'a str, u32, Vec<(&'a str, crate::simplify::SettingKey)>),
}

fn prewarm_weight(op: &Op) -> usize {
    use rime_xla::schema::CompositeFamily;
    match op {
        Op::Composite(Composite { name, .. }) => {
            match rime_xla::schema::schema_for(name).map(|s| s.family) {
                Some(
                    CompositeFamily::AttentionPrefill
                    | CompositeFamily::AttentionDecodeQsa
                    | CompositeFamily::RecurrenceStep
                    | CompositeFamily::ChannelWalk
                    | CompositeFamily::IndexerScores
                    | CompositeFamily::TiledFused,
                ) => 16,
                Some(CompositeFamily::Gemm | CompositeFamily::GemmExt) => 8,
                Some(CompositeFamily::Rows | CompositeFamily::Reduction | CompositeFamily::BitPacking) => 2,
                None => 1,
            }
        }
        Op::Grouped(_) => 8,
        Op::Dot(_) => 4,
        _ => 1,
    }
}

/// Pre-warms `kernels` across all reachable composite and product nodes in parallel (deduplicated
/// across repeated layers and LPT-scheduled so heavy attention/recurrence/GEMM kernels start first)
/// so `Writer::frame` hits the thread-safe cache in O(1) with deterministic ordering.
fn prewarm_kernels(
    program: &Program,
    main: usize,
    (device, deterministic): (&rime_xla::wire::DeviceTarget, bool),
    kernels: &Kernels,
    narrowed_casts: &HashMap<Value, NarrowTarget>,
    strided_row_norms: &HashSet<Value>,
) {
    let mut bodies = vec![main];
    let mut seen = HashSet::from([main]);
    let mut unique_keys = HashSet::new();
    let mut nodes: Vec<&Node> = Vec::new();
    let mut next = 0;
    while next < bodies.len() {
        let body = bodies[next];
        next += 1;
        for node in &program.bodies[body].nodes {
            if program.is_no_fusion(node) {
                continue;
            }
            let op_key = match &node.op {
                Op::Dot(dot) => {
                    let self_dot = node.operands.len() == 2 && node.operands[0] == node.operands[1];
                    Some(PrewarmOpKey::Dot(dot, self_dot))
                }
                Op::Grouped(kind) => Some(PrewarmOpKey::Grouped(*kind)),
                Op::Composite(Composite { name, version, attrs, function }) => {
                    if !name.starts_with("rime.") {
                        let inner = program.functions[*function].body;
                        if seen.insert(inner) {
                            bodies.push(inner);
                        }
                    }
                    let attr_keys = attrs
                        .iter()
                        .map(|(k, v)| (k.as_str(), crate::simplify::SettingKey::from(v)))
                        .collect();
                    Some(PrewarmOpKey::Composite(name.as_str(), *version, attr_keys))
                }
                Op::Call { function } => {
                    let inner = program.functions[*function].body;
                    if seen.insert(inner) {
                        bodies.push(inner);
                    }
                    None
                }
                Op::While { condition, body } => {
                    for inner in [*condition, *body] {
                        if seen.insert(inner) {
                            bodies.push(inner);
                        }
                    }
                    None
                }
                Op::Case { bodies: arms } => {
                    for &inner in arms {
                        if seen.insert(inner) {
                            bodies.push(inner);
                        }
                    }
                    None
                }
                Op::Manual { body, .. } if seen.insert(*body) => {
                    bodies.push(*body);
                    None
                }
                _ => None,
            };
            if let Some(op_key) = op_key {
                let narrow_out = match &node.results[..] {
                    &[out] => narrowed_casts.get(&out).map(|t| program.values[t.narrow_out].element),
                    _ => None,
                };
                let strided = node.results.first().is_some_and(|r| strided_row_norms.contains(r));
                let in_shapes: Vec<&Shape> = node.operands.iter().map(|&v| &program.values[v]).collect();
                let out_shapes: Vec<&Shape> = node.results.iter().map(|&v| &program.values[v]).collect();
                if unique_keys.insert((op_key, in_shapes, out_shapes, narrow_out, strided)) {
                    nodes.push(node);
                }
            }
        }
    }
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(nodes.len());
    if workers <= 1 {
        return;
    }
    let _ = rime_xla::try_map_lpt(
        &nodes,
        workers,
        |node| prewarm_weight(&node.op),
        |&node| -> Result<(), ()> {
            if let &[out] = &node.results[..]
                && let Some(target) = narrowed_casts.get(&out)
                && matches!(
                    Kernel::for_narrowed_output(
                        program,
                        node,
                        target.narrow_out,
                        (device, deterministic),
                        kernels,
                    ),
                    Ok(Some(_))
                )
            {
                return Ok(());
            }
            let hint = if node.results.first().is_some_and(|r| strided_row_norms.contains(r)) {
                FoldHint::StridedRowNorm
            } else {
                FoldHint::None
            };
            let _ = Kernel::for_node_with(program, node, (device, deterministic), kernels, hint);
            Ok(())
        },
    );
}

/// The operations of `program` that nothing here computes and that a run of `frame` does: its own, those of the bodies
/// they go into, and those of the composites among them that are written out; not those of a composite a kernel takes,
/// whose definition never runs.
pub(crate) fn unknown(program: &Program, frame: &Frame, is_gpu: bool) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    unknown_in_frame(program, frame, is_gpu, &mut found);
    found
}

fn unknown_in_frame(program: &Program, frame: &Frame, is_gpu: bool, found: &mut BTreeSet<String>) {
    for work in &frame.work {
        match &work.doing {
            Doing::Node(node) => unknown_in_node(program, node, is_gpu, found),
            Doing::Loop { turns, body } => {
                if let Turns::While(condition) = turns {
                    unknown_in_frame(program, condition, is_gpu, found);
                }
                unknown_in_frame(program, body, is_gpu, found);
            }
            Doing::Choose { frames, .. } => {
                frames.iter().for_each(|frame| unknown_in_frame(program, frame, is_gpu, found))
            }
            Doing::CustomCall(call) => {
                if !crate::ffi::is_registered(&call.target, call.api_version == 4, is_gpu) {
                    found.insert(format!("stablehlo.custom_call to {}", call.target));
                }
            }
            Doing::Kernel(_)
            | Doing::Loops(_)
            | Doing::Phases(_)
            | Doing::Sort(_)
            | Doing::Exchange(_)
            | Doing::Agreed { .. }
            | Doing::Transfer { .. }
            | Doing::Zero => {}
        }
    }
}

fn unknown_in_node(program: &Program, node: &Node, is_gpu: bool, found: &mut BTreeSet<String>) {
    match &node.op {
        Op::Region(region) => { found.insert(format!("{region:?}")); }
        Op::Work(field) if !is_gpu => { found.insert(format!("device work input {field:?}")); }
        Op::Unknown(name) => {
            found.insert(name.clone());
        }
        Op::CustomCall(call) if !crate::ffi::is_registered(&call.target, call.api_version == 4, is_gpu) => {
            found.insert(format!("stablehlo.custom_call to {}", call.target));
        }
        _ => {}
    }
    let function = match &node.op {
        Op::Composite(Composite { function, .. }) => Some(program.functions[*function].body),
        _ => None,
    };
    for body in node.op.bodies().into_iter().chain(function) {
        for inner in &program.bodies[body].nodes {
            unknown_in_node(program, inner, is_gpu, found);
        }
    }
}

struct Writer<'p> {
    program: &'p mut Program,
    sent_at_start: u64,
    device: Option<&'p rime_xla::wire::DeviceTarget>,
    kernels: &'p Kernels,
    /// Whether runs are to agree to the bit: each kernel sums in one order.
    deterministic: bool,
    without: &'p mut BTreeSet<String>,
    declined: &'p mut BTreeSet<String>,
    refused: &'p mut BTreeSet<String>,
    /// Values that are others by another name: what a composite that is written out starts from and returns.
    same: HashMap<Value, Value>,
    /// Integers that are the same in every run.
    fixed: HashMap<Value, i128>,
    /// Loops and branches whose condition the program says is the same on all devices.
    shared: &'p mut BTreeSet<usize>,
    /// Single-use `f32` composite/product outputs eligible for direct epilogue narrowing into their sole `Convert`.
    narrowed_casts: HashMap<Value, NarrowTarget>,
    /// Plain `rime.row_norm_fwd` outputs whose sole-use strided-slice input lowers directly via `rime_loops`.
    strided_row_norms: HashSet<Value>,
    /// Composite functions already inlined once; any further inline freshens internal IDs lazily.
    inlined: HashSet<usize>,
    copier: Option<Copier>,
}

impl Writer<'_> {
    /// A value like `value` and apart from it.
    fn another(&mut self, value: Value) -> Value {
        self.value(self.program.values[value].clone())
    }

    fn value(&mut self, shape: Shape) -> Value {
        self.program.values.push(shape);
        self.program.values.len() - 1
    }

    fn named(&self, values: &[Value]) -> Vec<Value> {
        let is = |value: &Value| {
            let mut value = *value;
            while let Some(same) = self.same.get(&value) {
                value = *same;
            }
            value
        };
        values.iter().map(is).collect()
    }

    /// Writes out body `of`.
    fn frame(&mut self, of: usize) -> Result<Frame, Error> {
        let Body { args, nodes, results } = self.program.bodies[of].clone();
        let mut left: Vec<Node> = nodes.into_iter().rev().collect();
        let mut work = Vec::new();
        let mut skipped_converts: HashSet<Value> = HashSet::new();
        let mut skipped_mids: HashSet<Value> = HashSet::new();
        let mut reshaped_converts: HashMap<Value, Value> = HashMap::new();
        while let Some(mut node) = left.pop() {
            if let &[res] = &node.results[..] {
                if skipped_mids.remove(&res) {
                    continue;
                }
                if matches!(node.op, Op::Convert) {
                    if skipped_converts.remove(&res) {
                        continue;
                    }
                    if let Some(narrow_out) = reshaped_converts.remove(&res) {
                        work.push(Work::new(
                            vec![narrow_out],
                            vec![res],
                            Doing::Node(Node {
                                op: Op::Reshape,
                                operands: vec![narrow_out],
                                results: vec![res],
                                captures: Vec::new(),
                            }),
                        ));
                        continue;
                    }
                }
            }
            let captured = self.named(&node.captures);
            node.operands = self.named(&node.operands);
            if let Some(device) = self.device {
                if let &[out] = &node.results[..]
                    && let Some(target) = self.narrowed_casts.get(&out).cloned()
                    && let Some(kernel) = Kernel::for_narrowed_output(
                        self.program,
                        &node,
                        target.narrow_out,
                        (device, self.deterministic),
                        self.kernels,
                    )?
                {
                    skipped_mids.extend(&target.mids);
                    let prod_origin = self.program.origins.get(&out).cloned();
                    let conv_origin = self.program.origins.get(&target.convert_dst).cloned();
                    let extra = prod_origin.as_ref().map(|o| o.names.clone()).unwrap_or_default();
                    match Origin::resolve_products([prod_origin], conv_origin, extra) {
                        Some(merged) => {
                            self.program.origins.insert(target.narrow_out, merged);
                        }
                        None => {
                            self.program.origins.remove(&target.narrow_out);
                        }
                    }
                    if target.narrow_out != target.convert_dst {
                        reshaped_converts.insert(target.convert_dst, target.narrow_out);
                    } else {
                        skipped_converts.insert(target.convert_dst);
                    }
                    let reads = if matches!(node.op, Op::Dot(_)) && kernel.name == rime_xla::schema::COMPOSITE_SYRK {
                        node.operands[..1].to_vec()
                    } else {
                        node.operands
                    };
                    work.push(Work::new(reads, vec![target.narrow_out], Doing::Kernel(kernel)));
                    continue;
                }
                let hint = if node.results.first().is_some_and(|r| self.strided_row_norms.contains(r)) {
                    FoldHint::StridedRowNorm
                } else {
                    FoldHint::None
                };
                match Kernel::for_node_with(self.program, &node, (device, self.deterministic), self.kernels, hint)? {
                    Found::Kernel(kernel) => {
                        let Node { op, operands, results: writes, .. } = node;
                        let reads = if matches!(op, Op::Dot(_)) && kernel.name == rime_xla::schema::COMPOSITE_SYRK {
                            operands[..1].to_vec()
                        } else {
                            operands
                        };
                        work.push(Work::new(reads, writes, Doing::Kernel(kernel)));
                        continue;
                    }
                    // A composite of Rime's own that its kernels decline is refused, with why, and not computed by its
                    // definition in loops many times slower than a kernel; any other's definition may do without one.
                    Found::Nothing(Some(why)) if matches!(&node.op, Op::Grouped(_))
                        || matches!(&node.op, Op::Composite(found) if found.name.starts_with("rime.")) => {
                        let shapes = |values: &[Value]| -> Vec<String> {
                            values.iter().map(|value| format!("{:?} {}", self.program.values[*value].dims, self.program.values[*value].element)).collect()
                        };
                        let (ins, outs) = (shapes(&node.operands), shapes(&node.results));
                        self.declined.insert(format!("{why}, of {} into {}", ins.join(" and "), outs.join(" and ")));
                        continue;
                    }
                    Found::Nothing(why) => self.without.extend(why),
                    Found::Loops => {}
                }
            }
            match node.op {
                Op::Composite(Composite { function, .. }) => {
                    let no_fusion = self.program.is_no_fusion(&node);
                    if !no_fusion && self.inlined.insert(function) {
                        let (nodes, same) = definition(&node, self.program.body_of(function));
                        self.same.extend(same);
                        left.extend(nodes.into_iter().rev());
                    } else {
                        let copier = self.copier.get_or_insert_with(|| Copier::new(self.program));
                        let inlined = copier.inline_body(self.program, &node, function, no_fusion);
                        record_constants(self.program, &inlined.nodes, &mut self.fixed);
                        for (old, new) in inlined.bodies {
                            if self.shared.contains(&old) {
                                self.shared.insert(new);
                            }
                            record_constants(self.program, &self.program.bodies[new].nodes, &mut self.fixed);
                        }
                        self.same.extend(inlined.results);
                        left.extend(inlined.nodes.into_iter().rev());
                    }
                }
                Op::Exchange(what) if self.device.is_some() => {
                    self.exchange(&what, &node.operands, node.results, &mut work);
                }
                Op::While { condition, body } if self.device.is_some() => {
                    let count = turns(self.program, (condition, body), &node.operands, &self.fixed);
                    if count == Some(0) {
                        self.same.extend(node.results.into_iter().zip(node.operands));
                        continue;
                    }
                    if count == Some(1) {
                        // There is no next turn to keep a private state for. Inlining also
                        // lets this turn's arithmetic fuse with its callers and consumers.
                        let (nodes, same) = definition(&node, &self.program.bodies[body]);
                        self.same.extend(same);
                        left.extend(nodes.into_iter().rev());
                        continue;
                    }
                    let among = self.partners(&[condition, body]);
                    let shared = self.shared.contains(&condition);
                    let extent = if self.device.is_some() && count.is_none() && among.iter().all(|group| group.len() == 1) {
                        crate::flat::extent_turns(self.program, condition, body, &node.operands, &self.fixed)
                    } else {
                        None
                    };
                    let turns = match (count, extent) {
                        (Some(count), _) => Turns::Count(count),
                        (_, Some(slot)) => Turns::Extent(slot),
                        (None, None) => {
                            let mut condition = self.frame(condition)?;
                            let flag = self.scalar(Op::Convert, &condition.results, Element::U32);
                            condition.results.clone_from(&flag.writes);
                            condition.work.push(flag);
                            condition.results[0] = self.agreed(condition.results[0], &among, shared, &mut condition.work);
                            Turns::While(condition)
                        }
                    };
                    let body = self.frame(body)?;
                    let reads = [node.operands, captured].concat();
                    work.push(Work::new(reads, node.results, Doing::Loop { turns, body }));
                }
                Op::Case { bodies } if self.device.is_some() => {
                    let among: Vec<Vec<Vec<u32>>> = bodies.iter().map(|body| self.partners(&[*body])).collect();
                    let shared = bodies.first().is_some_and(|body| self.shared.contains(body));
                    let multi_rank = among.iter().flatten().any(|group| group.len() > 1);
                    let mut index = node.operands[0];
                    // Device-local branches lower to one native `CU_GRAPH_COND_TYPE_IF` (`len == 2`)
                    // or `CU_GRAPH_COND_TYPE_SWITCH` (`len >= 3`) node with zero per-arm flag clears;
                    // multi-rank collective branches keep `ChooseKind::Flags` for `schedule::events`.
                    if bodies.len() >= 2 && !multi_rank {
                        let (sel, mut decide) = self.selector(index, bodies.len());
                        work.append(&mut decide);
                        let mut frames = Vec::with_capacity(bodies.len());
                        for body in bodies {
                            frames.push(self.frame(body)?);
                        }
                        let mut reads = Vec::with_capacity(1 + captured.len());
                        reads.push(sel);
                        reads.extend(captured);
                        work.push(Work::new(reads, node.results, Doing::Choose { kind: ChooseKind::Select(sel), frames }));
                    } else {
                        // A shared decision must be agreed as a single index.
                        // Independent maxima of one-hot flags can enable two arms
                        // when floating reductions on peers round differently.
                        if shared && multi_rank {
                            let connected = together(self.program.devices(), among.iter().flatten().map(Vec::as_slice));
                            let word = self.scalar(Op::Convert, &[index], Element::U32);
                            index = word.writes[0];
                            work.push(word);
                            index = self.agreed(index, &connected, true, &mut work);
                        }
                        let (mut flags, mut decide) = self.flags(index, bodies.len());
                        for (flag, among) in flags.iter_mut().zip(&among) {
                            *flag = self.agreed(*flag, among, shared, &mut decide);
                        }
                        work.append(&mut decide);
                        let mut frames = Vec::with_capacity(bodies.len());
                        for (body, among) in bodies.into_iter().zip(&among) {
                            let mut frame = self.frame(body)?;
                            let over = self.constant(Element::U32, 0);
                            let flag = over.writes[0];
                            frame.work.push(over);
                            let flag = self.agreed(flag, among, shared, &mut frame.work);
                            frame.results.push(flag);
                            frames.push(frame);
                        }
                        let reads = [flags.clone(), captured].concat();
                        work.push(Work::new(reads, node.results, Doing::Choose { kind: ChooseKind::Flags(flags), frames }));
                    }
                }
                Op::Send { channel } | Op::Recv { channel } => {
                    let doing = Doing::Transfer { channel, to_host: matches!(node.op, Op::Send { .. }) };
                    work.push(Work::new(node.operands, node.results, doing));
                }
                Op::CustomCall(call) => {
                    work.push(Work::new(node.operands, node.results, Doing::CustomCall(call)));
                }
                Op::After => work.push(Work::new(node.operands, node.results, Doing::Zero)),
                _ => {
                    let reads = [&node.operands[..], &captured].concat();
                    work.push(Work::new(reads, node.results.clone(), Doing::Node(node)));
                }
            }
        }
        let results = self.named(&results);
        let mut frame = Frame { args, work, results };
        frame.drop_unused(self.program);
        frame.join(self.program, self.sent_at_start);
        Ok(frame)
    }

    /// One operation of new values of these types, all of them scalars.
    fn scalar(&mut self, op: Op, reads: &[Value], element: Element) -> Work {
        let result = self.value(Shape { element, dims: Vec::new() });
        Work::of(Node { op, operands: reads.to_vec(), results: vec![result], ..Node::default() })
    }

    fn constant(&mut self, element: Element, val: i64) -> Work {
        let mut bytes = vec![0; element.bytes()];
        Number::Int(val).write(element, &mut bytes);
        self.scalar(Op::Constant(Literal { bytes, splat: true }), &[], element)
    }

    /// A flag for each of `count` branches, of which the one that `index` names is 1 and the others 0, and the work
    /// that computes them.
    /// Produces the `U32[1]` selector for `Until::Select`:
    /// - for `count == 2` (`Step::if_else(sel, arm0, arm1)`): `1` when `index == 0` (`arm0` runs
    ///   as `when_nonzero`), `0` otherwise (`arm1` runs as `when_zero`), keeping `arm0`, `arm1`
    ///   in strict pre-order matching `abi/ffi` custom calls and `plan::flatten`;
    /// - for `count >= 3` (`Step::switch_exhaustive`): clamps `index` to `0..count`, sending `< 0`
    ///   or `>= count - 1` to the default last arm `count - 1`.
    fn selector(&mut self, index: Value, count: usize) -> (Value, Vec<Work>) {
        let elem = self.program.values[index].element;
        if count == 2 {
            let zero = self.constant(elem, 0);
            let is_zero = self.scalar(Op::Compare(Compare::Eq), &[index, zero.writes[0]], Element::Pred);
            let word = self.scalar(Op::Convert, &[is_zero.writes[0]], Element::U32);
            let sel = word.writes[0];
            return (sel, vec![zero, is_zero, word]);
        }
        let wide = if matches!(elem, Element::S64 | Element::U64) { Element::S64 } else { Element::S32 };
        let mut work = Vec::new();
        let idx = if elem == wide {
            index
        } else {
            let cast = self.scalar(Op::Convert, &[index], wide);
            let v = cast.writes[0];
            work.push(cast);
            v
        };
        let last = (count - 1) as i64;
        let zero = self.constant(wide, 0);
        let last_c = self.constant(wide, last);
        let ge0 = self.scalar(Op::Compare(Compare::Ge), &[idx, zero.writes[0]], Element::Pred);
        let lt_last = self.scalar(Op::Compare(Compare::Lt), &[idx, last_c.writes[0]], Element::Pred);
        let in_range = self.scalar(Op::Binary(Binary::And), &[ge0.writes[0], lt_last.writes[0]], Element::Pred);
        let clamped = self.scalar(Op::Select, &[in_range.writes[0], idx, last_c.writes[0]], wide);
        let word = self.scalar(Op::Convert, &[clamped.writes[0]], Element::U32);
        let sel = word.writes[0];
        work.extend([zero, last_c, ge0, lt_last, in_range, clamped, word]);
        (sel, work)
    }

    fn flags(&mut self, index: Value, count: usize) -> (Vec<Value>, Vec<Work>) {
        let mut work = vec![self.scalar(Op::Convert, &[index], Element::S32)];
        let index = work[0].writes[0];
        let mut compare = |writer: &mut Self, op: Compare, to: usize| {
            let to = writer.constant(Element::S32, to as i64);
            let is = writer.scalar(Op::Compare(op), &[index, to.writes[0]], Element::Pred);
            let found = is.writes[0];
            work.extend([to, is]);
            found
        };
        let last = count - 1;
        let mut chosen: Vec<Value> = (0..last).map(|nth| compare(self, Compare::Eq, nth)).collect();
        // The last is for all that the others are not for.
        let (below, above) = (compare(self, Compare::Lt, 0), compare(self, Compare::Ge, last));
        let either = self.scalar(Op::Binary(Binary::Or), &[below, above], Element::Pred);
        chosen.push(either.writes[0]);
        work.push(either);
        let flags: Vec<Work> = chosen.iter().map(|pred| self.scalar(Op::Convert, &[*pred], Element::U32)).collect();
        let found = flags.iter().map(|flag| flag.writes[0]).collect();
        work.extend(flags);
        (found, work)
    }

    /// The groups of devices that exchange tensors with each other in `bodies`, in one step or through others. All of a
    /// group have to go the same way through these, and each group may go its own.
    fn partners(&self, bodies: &[usize]) -> Vec<Vec<u32>> {
        let mut groups = Vec::new();
        visit(self.program, bodies, &mut |op| {
            if let Op::Exchange(what) = op {
                groups.extend(what.groups.iter().cloned());
            }
        });
        together(self.program.devices(), groups.iter().map(Vec::as_slice))
    }

    /// `flag` as each group of `among` has it. Where it is `shared`, it is the same for all anyway but for what kernels
    /// that add up floats in any order may make of it.
    fn agreed(&mut self, flag: Value, among: &[Vec<u32>], shared: bool, work: &mut Vec<Work>) -> Value {
        if among.iter().all(|group| group.len() == 1) {
            return flag;
        }
        let result = self.another(flag);
        let what = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: among.to_vec() };
        work.push(Work::new(vec![flag], vec![result], Doing::Agreed { what, shared }));
        result
    }
}

// --- exchanges ----------------------------------------------------------------------------------

impl Writer<'_> {
    /// One operation on `from`, whose result is of `dims` and `element`.
    fn node(&mut self, op: Op, from: Value, (element, dims): (Element, Vec<u64>), work: &mut Vec<Work>) -> Value {
        let result = self.value(Shape { element, dims });
        work.push(Work::of(Node { op, operands: vec![from], results: vec![result], ..Node::default() }));
        result
    }

    /// `from` with its dimension `dim` in `count` parts, one after the other in memory.
    fn parts(&mut self, from: Value, dim: usize, count: u64, work: &mut Vec<Work>) -> Value {
        let Shape { element, dims } = self.program.values[from].clone();
        let mut each = dims.clone();
        each[dim] /= count;
        let apart = [&dims[..dim], &[count], &each[dim..]].concat();
        let apart = self.node(Op::Reshape, from, (element, apart), work);
        let order = [&[dim][..], &(0..dim).collect::<Vec<_>>(), &(dim + 1..=dims.len()).collect::<Vec<_>>()].concat();
        let op = Op::transpose(order, &self.program.values[apart].dims);
        self.node(op, apart, (element, [&[count], &each[..]].concat()), work)
    }

    /// The other way: the first dimension of `from` counts parts, which become one along `dim` of the rest.
    fn joined(&mut self, from: Value, dim: usize, result: Value, work: &mut Vec<Work>) {
        let Shape { element, dims } = self.program.values[from].clone();
        let order = [&(1..=dim).collect::<Vec<_>>()[..], &[0], &(dim + 1..dims.len()).collect::<Vec<_>>()].concat();
        let to = order.iter().map(|dim| dims[*dim]).collect();
        let apart = self.node(Op::transpose(order, &dims), from, (element, to), work);
        let node = Node { op: Op::Reshape, operands: vec![apart], results: vec![result], ..Node::default() };
        work.push(Work::of(node));
    }

    /// Writes an exchange out as one of rows of elements, with what brings its operands and results in that form.
    fn exchange(&mut self, what: &Exchange, operands: &[Value], results: Vec<Value>, work: &mut Vec<Work>) {
        // Rows, wherever they start, into an output: in the form they have, a device alone too.
        if what.kind == Kind::RaggedAllToAll {
            work.push(Work::new(operands.to_vec(), results, Doing::Exchange(what.clone())));
            return;
        }
        let count = what.groups.first().map_or(1, |group| group.len() as u64);
        // A device alone gets what it gives, unless a permutation says that it gets nothing.
        if what.identity() {
            self.same.extend(results.into_iter().zip(operands.iter().copied()));
            return;
        }
        let (mut given, mut got) = (Vec::new(), Vec::new());
        let mut after = Vec::new();
        for (from, to) in operands.iter().copied().zip(results) {
            let (of, element) = (self.program.values[from].clone(), self.program.values[from].element);
            let mut own = from;
            match what.kind {
                Kind::ReduceScatter { dim, .. } => own = self.parts(from, dim, count, work),
                Kind::AllToAll { split, .. } => own = self.parts(from, split, count, work),
                _ => {}
            }
            let by = match what.kind {
                Kind::AllReduce(by) | Kind::ReduceScatter { by, .. } => reduced_as(element, by).map(|(of, _)| of),
                _ => Some(element),
            };
            let Some(sum) = by else {
                self.refused.insert(format!("{:?} of {:?} {element} over devices", what.kind, of.dims));
                return;
            };
            if sum != element {
                let dims = self.program.values[own].dims.clone();
                own = self.node(Op::Convert, own, (sum, dims), work);
            }
            given.push(own);
            let dims = self.program.values[to].dims.clone();
            let theirs = match what.kind {
                Kind::AllGather { .. } => Some([&[count], &of.dims[..]].concat()),
                Kind::AllToAll { .. } => Some(self.program.values[own].dims.clone()),
                _ if sum != element => Some(dims),
                _ => None,
            };
            let Some(theirs) = theirs else {
                got.push(to);
                continue;
            };
            let raw = self.value(Shape { element: sum, dims: theirs });
            got.push(raw);
            match what.kind {
                Kind::AllGather { dim } | Kind::AllToAll { concat: dim, .. } => self.joined(raw, dim, to, &mut after),
                _ => {
                    let node = Node { op: Op::Convert, operands: vec![raw], results: vec![to], ..Node::default() };
                    after.push(Work::of(node));
                }
            }
        }
        let as_reduced = |by: Binary| reduced_as(self.program.values[operands[0]].element, by).map_or(by, |(_, by)| by);
        // Of rows, whose parts lie along the first dimension.
        let kind = match &what.kind {
            Kind::AllReduce(by) => Kind::AllReduce(as_reduced(*by)),
            Kind::ReduceScatter { by, .. } => Kind::ReduceScatter { by: as_reduced(*by), dim: 0 },
            Kind::AllGather { .. } => Kind::AllGather { dim: 0 },
            Kind::AllToAll { .. } => Kind::AllToAll { split: 0, concat: 0 },
            Kind::Permute(pairs) => Kind::Permute(pairs.clone()),
            Kind::RaggedAllToAll => Kind::RaggedAllToAll,
        };
        work.push(Work::new(given, got, Doing::Exchange(Exchange { kind, groups: what.groups.clone() })));
        work.append(&mut after);
    }
}

/// Calls `see` with every operation in `bodies`, and in the bodies that those have or call.
pub(crate) fn visit(program: &Program, bodies: &[usize], see: &mut dyn FnMut(&Op)) {
    for body in within(program, bodies) {
        program.bodies[body].nodes.iter().for_each(|node| see(&node.op));
    }
}

/// `bodies`, and the bodies that those have or call, each once and before those within it.
pub(crate) fn within(program: &Program, bodies: &[usize]) -> Vec<usize> {
    let (mut found, mut open, mut seen) = (Vec::new(), bodies.to_vec(), BTreeSet::new());
    while let Some(body) = open.pop() {
        if !seen.insert(body) {
            continue;
        }
        found.push(body);
        for node in &program.bodies[body].nodes {
            if let Op::Call { function } | Op::Composite(Composite { function, .. }) = node.op {
                open.push(program.functions[function].body);
            }
            open.extend(node.op.bodies());
        }
    }
    found
}

/// A condition with transfers has to run on each test, including the last false test.
pub(crate) fn transfers_in(program: &Program, bodies: &[usize]) -> bool {
    if bodies.is_empty() {
        return false;
    }
    within(program, bodies).into_iter().any(|body| {
        program.bodies[body].nodes.iter().any(|node| {
            matches!(node.op, Op::Send { .. } | Op::Recv { .. })
                || matches!(&node.op, Op::CustomCall(call) if call.has_side_effect)
        })
    })
}

impl Frame {
    fn transfers(&self, program: &Program) -> bool {
        self.work.iter().any(|work| work.transfers(program))
    }

    /// Drops the work whose results nothing needs.
    fn drop_unused(&mut self, program: &Program) {
        let mut needed: HashSet<Value> = self.results.iter().copied().collect();
        let mut kept: Vec<Work> = Vec::with_capacity(self.work.len());
        for work in std::mem::take(&mut self.work).into_iter().rev() {
            if work.writes.iter().any(|value| needed.contains(value)) || work.transfers(program) {
                needed.extend(&work.reads);
                kept.push(work);
            }
        }
        kept.reverse();
        self.work = kept;
    }

    /// Has exchanges of one kind among the same devices be one, where neither needs what the other makes and both send no
    /// more than `most` bytes: what it takes longer to start than to send. Only the fence-free ancestors of the second
    /// exchange (within the same `most`-byte write budget) move ahead of the joined exchange; unrelated work stays in
    /// place so coalescing never hoists future-layer activations or barriers across earlier consumers.
    fn join(&mut self, program: &Program, most: u64) {
        let bytes = |values: &[Value]| values.iter().map(|value| program.values[*value].bytes() as u64).sum::<u64>();
        let is_renamed = |work: &Work| {
            matches!(&work.doing, Doing::Node(node) if crate::apart::renamed(node, &program.values).is_some())
        };
        let mut done: Vec<Work> = Vec::with_capacity(self.work.len());
        let mut last_exchange: HashMap<Exchange, (usize, u64, u64)> = HashMap::new();
        for work in std::mem::take(&mut self.work) {
            // A ragged all-to-all's rows land where each device says, of one output.
            let Doing::Exchange(what) = &work.doing else {
                done.push(work);
                continue;
            };
            if what.kind == Kind::RaggedAllToAll {
                done.push(work);
                continue;
            }
            let (work_r, work_w) = (bytes(&work.reads), bytes(&work.writes));
            let work_sent = work_r.max(work_w);
            let Some(&(first, first_r, first_w)) = last_exchange
                .get(what)
                .filter(|&&(_, fr, fw)| fr.max(fw).saturating_add(work_sent) <= most)
            else {
                let idx = done.len();
                last_exchange.insert(what.clone(), (idx, work_r, work_w));
                done.push(work);
                continue;
            };
            // Single backward closure of `work`'s operands within `done[first + 1..]`: hoist only
            // these exact ancestors, refusing if `work` depends on `done[first]`, if any ancestor
            // is a fence, or if non-alias hoisted writes exceed `most`.
            let tail = &done[first + 1..];
            let mut need: HashSet<Value> = work.reads.iter().copied().collect();
            let mut before = vec![false; tail.len()];
            let mut hoisted_bytes = 0u64;
            let mut can_hoist = true;
            for idx in (0..tail.len()).rev() {
                let other = &tail[idx];
                if !other.writes.iter().any(|value| need.contains(value)) {
                    continue;
                }
                if other.is_fence() {
                    can_hoist = false;
                    break;
                }
                if !is_renamed(other) {
                    hoisted_bytes = hoisted_bytes.saturating_add(bytes(&other.writes));
                    if hoisted_bytes > most {
                        can_hoist = false;
                        break;
                    }
                }
                before[idx] = true;
                need.extend(&other.reads);
            }
            if !can_hoist || done[first].writes.iter().any(|value| need.contains(value)) {
                let idx = done.len();
                last_exchange.insert(what.clone(), (idx, work_r, work_w));
                done.push(work);
                continue;
            }
            let mut rest = done.split_off(first).into_iter();
            let mut both = rest.next().expect("first index within done");
            let mut late = Vec::new();
            for (other, move_before) in rest.zip(before) {
                if move_before {
                    done.push(other);
                } else {
                    late.push(other);
                }
            }
            let merged_at = done.len();
            let merged_key = what.clone();
            both.reads.extend(work.reads);
            both.writes.extend(work.writes);
            done.push(both);
            done.append(&mut late);
            last_exchange.insert(
                merged_key,
                (merged_at, first_r.saturating_add(work_r), first_w.saturating_add(work_w)),
            );
            for (idx, item) in done.iter().enumerate().skip(merged_at + 1) {
                if let Doing::Exchange(ex) = &item.doing
                    && ex.kind != Kind::RaggedAllToAll
                    && let Some(entry) = last_exchange.get_mut(ex)
                {
                    entry.0 = idx;
                }
            }
        }
        self.work = done;
    }

    /// The values it has that are the same in every run.
    pub(crate) fn constants(&self) -> impl Iterator<Item = (Value, Constant)> {
        self.work.iter().filter_map(|work| Some((*work.writes.first()?, work.constant()?)))
    }
}

/// An operation and its shapes, for whoever has to do without it.
pub(crate) fn name_of(program: &Program, node: &Node) -> String {
    let shapes = |values: &[Value]| -> String {
        let shown = values.iter().map(|value| {
            let Shape { element, dims } = &program.values[*value];
            let dims: String = dims.iter().map(|size| format!("{size}x")).collect();
            format!("{dims}{element}")
        });
        shown.collect::<Vec<_>>().join(", ")
    };
    let op = format!("{:?}", node.op);
    let op = op.split([' ', '{', '(']).next().unwrap_or_default().to_lowercase();
    let op = match &node.op {
        Op::Unary(op) => format!("{op:?}").to_lowercase(),
        Op::Binary(op) => format!("{op:?}").to_lowercase(),
        // A pass of one, and all the program has is that.
        Op::Merge { .. } => "sort".into(),
        _ => op,
    };
    format!("{op} of ({}) into ({})", shapes(&node.operands), shapes(&node.results))
}
