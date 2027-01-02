//! What a compiled program holds of memory and when, exposed as a compiler-owned typed report on
//! loaded, deserialized, and offline executables (via `PJRT_Executable_GetCostAnalysis` under
//! [`COST_ANALYSIS_KEY`]) and as JSON ([`plan`]) for offline serialized executables.
//!
//! The steps are in the order they run, a loop's turn between its start and its end. Each tensor says its bytes, shape
//! and type, whose it is, the steps between which it holds something, and where what it holds was made: the name JAX
//! gave the place, the file and line of the source, and the names `checkpoint_name` gave it. Each loop says the tensors
//! of its state that each turn writes a row of, as a scan stacks what its turns make.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use crate::Error;
use crate::compile::{Action, Compiled, Constant, Step, Tensor, Until};
use crate::exchange::Kind as ExchangeKind;
use crate::number::Element;
use crate::program::{Composite, Grouped, Literal, Node, Op, Origin, Program, RematState, Space, Value};

/// Earliest legacy memory plan report format version decoded for inline reports.
pub const MIN_FORMAT: u32 = 1;

/// Current memory plan report format version.
pub const FORMAT: u32 = 2;

/// Legacy cost-analysis key for inline base64 memory plan reports (still accepted by `rime.memory_plan`).
pub const COST_ANALYSIS_KEY: &str = "rime.memory_plan";

/// Lightweight cost-analysis key carrying an executable's fingerprint so compile-only executables
/// without `.fingerprint` resolve their live plan lazily through `rime_pjrt_memory_plan_bytes`
/// without constructing or base64-encoding the plan inside `PJRT_Executable_GetCostAnalysis`.
pub const PLAN_ID_COST_ANALYSIS_KEY: &str = "rime.memory_plan_id";

/// Property keys under which `PJRT_Executable_GetCostAnalysis` exposes per-call FLOP counts.
pub const FLOPS_KEY: &str = "flops";
pub const HARDWARE_FLOPS_KEY: &str = "hardware_flops";
pub const MODEL_FLOPS_KEY: &str = "model_flops";
pub const BOUNDED_FLOPS_KEY: &str = "bounded_flops";
pub const UNSIZED_LAUNCHES_KEY: &str = "unsized_launches";

/// Per-call FLOP accounting for a compiled executable, exposed via `PJRT_Executable_GetCostAnalysis`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostAnalysis {
    /// Every floating-point multiply-add pair (`2 * MACs`) the device runs per call, counting
    /// recomputed forward ops each time they execute.
    pub hardware_flops: f64,
    /// Model FLOPs excluding recomputed forward ops (`rematted_computation` and kernel-internal
    /// recomputations such as FlashAttention backward scores); `None` when any product lacks
    /// provenance to distinguish recomputes from originals.
    pub model_flops: Option<f64>,
    /// Portion of `hardware_flops` derived from a stated upper bound (e.g. runtime-offset grouped
    /// GEMM, packed/paged attention, or unequal conditional arms) rather than an exact count.
    pub bounded_flops: f64,
    /// Count of launches whose work cannot be sized statically (e.g. unrecognized composites or
    /// matrix launches inside an unbounded `Until::Zero` loop).
    pub unsized_launches: f64,
}

#[derive(Default)]
struct CostAccum {
    hardware_flops: f64,
    model_flops: f64,
    bounded_flops: f64,
    unsized_launches: f64,
    work_launches: f64,
    provenance_known: bool,
}

impl CostAccum {
    fn new() -> Self {
        Self { provenance_known: true, ..Self::default() }
    }
}

/// Checks call-site remat provenance for a single step using `step.definitions` only (never
/// falling back to `compiled.tensors[w].origin`, which can belong to an unrelated earlier occupant
/// of a reused workspace slot).
fn step_remat_state(compiled: &Compiled, step: &Step) -> RematState {
    if step.recomputed {
        RematState::Recomputed
    } else {
        compiled.program.remat_state(step.definitions.iter().map(|&(_, source)| source))
    }
}

/// True when `lit` of `element` is the exact 2-element constant `[0, m]`, proving a 1-group
/// grouped GEMM covers all `m` rows exactly rather than as an upper bound.
fn is_exact_single_group_literal(lit: &Literal, element: Element, m: u64) -> bool {
    let w = element.bytes();
    if lit.splat || lit.bytes.len() != 2 * w {
        return false;
    }
    let start = crate::number::Number::read(element, &lit.bytes[..w]).integer(element);
    let end = crate::number::Number::read(element, &lit.bytes[w..]).integer(element);
    start == 0 && end == i128::from(m)
}

/// True when a 1-group grouped GMM/TGMM's decoded `offsets` operand (`off_idx`) is the exact
/// constant `[0, req_m]` matching its decoded logical row extent `req_m`.
fn is_full_single_group_offsets(compiled: &Compiled, step: &Step, off_idx: usize, req_m: u64) -> bool {
    let Some(&off_id) = step.reads.get(off_idx) else {
        return false;
    };
    let off = &compiled.tensors[off_id];
    if off.shape.dims.as_slice() != [2] {
        return false;
    }
    let Some(Constant::Literal(lit)) = &off.constant else {
        return false;
    };
    is_exact_single_group_literal(lit, off.shape.element, req_m)
}

/// Shared Host context for pricing nested `While`, `Case`, `Call`, and `Composite` bodies inside
/// `Action::Define`.
struct HostCostCtx<'a> {
    program: &'a Program,
    fixed: HashMap<Value, i128>,
    literals: HashMap<Value, &'a Literal>,
}

impl<'a> HostCostCtx<'a> {
    fn new(program: &'a Program) -> Self {
        let fixed = crate::flat::constants(program);
        let mut literals = HashMap::new();
        for body in &program.bodies {
            for node in &body.nodes {
                if let (Op::Constant(lit), [dst]) = (&node.op, &node.results[..]) {
                    literals.insert(*dst, lit);
                }
            }
        }
        Self { program, fixed, literals }
    }

    fn is_full_single_group(&self, a: Value, off: Value) -> bool {
        let a_shape = &self.program.values[a];
        let off_shape = &self.program.values[off];
        if a_shape.dims.is_empty() || off_shape.dims.as_slice() != [2] {
            return false;
        }
        self.literals
            .get(&off)
            .is_some_and(|lit| is_exact_single_group_literal(lit, off_shape.element, a_shape.dims[0]))
    }
}

fn grouped_flops(kind: Grouped, a: &[u64], b: &[u64], out: &[u64], mac: f64) -> f64 {
    match kind {
        Grouped::Forward | Grouped::Input if a.len() >= 2 && out.len() >= 2 => {
            mac * (a[0] as f64) * (a[1] as f64) * (out[1] as f64)
        }
        Grouped::Weight if a.len() >= 2 && b.len() >= 2 => {
            mac * (a[0] as f64) * (a[1] as f64) * (b[1] as f64)
        }
        _ => 0.0,
    }
}

fn record_product(acc: &mut CostAccum, trips: f64, flops: f64, bounded: bool, remat: RematState) {
    if flops <= 0.0 {
        return;
    }
    acc.work_launches += trips;
    acc.hardware_flops += trips * flops;
    if bounded {
        acc.bounded_flops += trips * flops;
    }
    match remat {
        RematState::Original => acc.model_flops += trips * flops,
        RematState::Recomputed => {}
        RematState::Missing => acc.provenance_known = false,
    }
}

/// Combines mutually exclusive choice arms (used identically by device `Until::Choice` and Host
/// `Op::Case`): exact when every arm has identical exact work, else bounded by the max-work arm.
/// Always propagates `max_work` launches so an enclosing dynamic loop is arm-order-invariant.
fn combine_choice_arms(arm_accs: &[CostAccum], trips: f64, acc: &mut CostAccum) {
    let Some(first) = arm_accs.first() else { return };
    let max_work = arm_accs.iter().map(|a| a.work_launches).fold(0.0f64, f64::max);
    let uniform_exact = arm_accs.iter().all(|a| {
        a.hardware_flops == first.hardware_flops
            && a.model_flops == first.model_flops
            && a.provenance_known == first.provenance_known
            && a.bounded_flops == 0.0
            && a.unsized_launches == 0.0
    });
    if uniform_exact {
        acc.hardware_flops += trips * first.hardware_flops;
        acc.model_flops += trips * first.model_flops;
        acc.work_launches += trips * max_work;
        acc.provenance_known &= first.provenance_known;
    } else {
        let max_hw = arm_accs.iter().map(|a| a.hardware_flops).fold(0.0f64, f64::max);
        let max_model = arm_accs.iter().map(|a| a.model_flops).fold(0.0f64, f64::max);
        let max_unsized = arm_accs.iter().map(|a| a.unsized_launches).fold(0.0f64, f64::max);
        acc.hardware_flops += trips * max_hw;
        acc.bounded_flops += trips * max_hw;
        acc.model_flops += trips * max_model;
        acc.unsized_launches += trips * max_unsized;
        acc.work_launches += trips * max_work;
        acc.provenance_known &= arm_accs.iter().all(|a| a.provenance_known);
    }
}

/// Accounts for an unbounded dynamic loop (`Until::Zero` or Host uncounted `Op::While`) without
/// guessing a trip count: any inner matrix/attention launches count toward `unsized_launches`.
fn record_dynamic_loop(inner: &CostAccum, trips: f64, acc: &mut CostAccum) {
    if inner.work_launches > 0.0 {
        acc.unsized_launches += trips * inner.work_launches;
        acc.work_launches += trips * inner.work_launches;
        acc.provenance_known &= inner.provenance_known;
    }
}

fn accumulate_host_body(ctx: &HostCostCtx<'_>, body: usize, trips: f64, acc: &mut CostAccum) {
    for node in &ctx.program.bodies[body].nodes {
        accumulate_host_node(ctx, node, trips, acc);
    }
}

fn accumulate_host_node(ctx: &HostCostCtx<'_>, node: &Node, trips: f64, acc: &mut CostAccum) {
    match &node.op {
        Op::Dot(dot) if !node.operands.is_empty() && !node.results.is_empty() => {
            let a = &ctx.program.values[node.operands[0]];
            let out = &ctx.program.values[node.results[0]];
            let mac = a.element.mac_flops().max(out.element.mac_flops());
            if mac > 0.0 {
                let flops = mac * dot.products(a, out);
                record_product(acc, trips, flops, false, ctx.program.remat_state(node.results.iter().copied()));
            }
        }
        Op::Grouped(kind) if node.operands.len() >= 3 && !node.results.is_empty() => {
            let a_sh = &ctx.program.values[node.operands[0]];
            let out_sh = &ctx.program.values[node.results[0]];
            let mac = a_sh.element.mac_flops().max(out_sh.element.mac_flops());
            if mac > 0.0 {
                let b = &ctx.program.values[node.operands[1]].dims;
                let flops = grouped_flops(*kind, &a_sh.dims, b, &out_sh.dims, mac);
                let bounded = !ctx.is_full_single_group(node.operands[0], node.operands[2]);
                record_product(acc, trips, flops, bounded, ctx.program.remat_state(node.results.iter().copied()));
            }
        }
        Op::While { condition, body } => {
            // Host `eval` evaluates the condition once before the loop and again after every turn
            // (matching Device's initial condition check + in-loop condition check).
            accumulate_host_body(ctx, *condition, trips, acc);
            match crate::flat::turns(ctx.program, (*condition, *body), &node.operands, &ctx.fixed) {
                Some(0) => {}
                Some(count) => {
                    let turns = trips * f64::from(count);
                    accumulate_host_body(ctx, *body, turns, acc);
                    accumulate_host_body(ctx, *condition, turns, acc);
                }
                None => {
                    let mut inner = CostAccum::new();
                    accumulate_host_body(ctx, *body, 1.0, &mut inner);
                    accumulate_host_body(ctx, *condition, 1.0, &mut inner);
                    record_dynamic_loop(&inner, trips, acc);
                }
            }
        }
        Op::Case { bodies } => {
            let arm_accs: Vec<CostAccum> = bodies
                .iter()
                .map(|&b| {
                    let mut arm_acc = CostAccum::new();
                    accumulate_host_body(ctx, b, 1.0, &mut arm_acc);
                    arm_acc
                })
                .collect();
            combine_choice_arms(&arm_accs, trips, acc);
        }
        Op::Call { function } | Op::Composite(Composite { function, .. }) => {
            accumulate_host_body(ctx, ctx.program.functions[*function].body, trips, acc);
        }
        _ => {}
    }
}

fn accumulate_steps<'a>(
    compiled: &'a Compiled,
    host_ctx: &mut Option<HostCostCtx<'a>>,
    steps: &[Step],
    trips: f64,
    acc: &mut CostAccum,
) {
    for step in steps {
        match &step.action {
            Action::Launch(kernel) => {
                let cost = kernel.cost;
                if cost.unknown_work {
                    acc.unsized_launches += trips;
                    acc.work_launches += trips;
                    continue;
                }
                if cost.hardware_flops == 0.0 {
                    continue;
                }
                acc.work_launches += trips;
                acc.hardware_flops += trips * cost.hardware_flops;
                let bounded = cost.bounded
                    && !cost.exact_group.is_some_and(|(off_idx, req_m)| {
                        is_full_single_group_offsets(compiled, step, off_idx as usize, u64::from(req_m))
                    });
                if bounded {
                    acc.bounded_flops += trips * cost.hardware_flops;
                }
                if step.recomputed {
                    continue;
                }
                match cost.folded_provenance {
                    Some(true) => acc.model_flops += trips * cost.model_flops,
                    Some(false) => acc.provenance_known = false,
                    None => match step_remat_state(compiled, step) {
                        RematState::Original => acc.model_flops += trips * cost.model_flops,
                        RematState::Recomputed => {}
                        RematState::Missing => acc.provenance_known = false,
                    },
                }
            }
            Action::Define(node) => match &node.op {
                Op::Dot(dot) if !step.reads.is_empty() && !step.writes.is_empty() => {
                    let a = &compiled.tensors[step.reads[0]].shape;
                    let out = &compiled.tensors[step.writes[0]].shape;
                    let mac = a.element.mac_flops().max(out.element.mac_flops());
                    if mac > 0.0 {
                        let flops = mac * dot.products(a, out);
                        record_product(acc, trips, flops, false, step_remat_state(compiled, step));
                    }
                }
                Op::Grouped(kind) if step.reads.len() >= 3 && !step.writes.is_empty() => {
                    let a_sh = &compiled.tensors[step.reads[0]].shape;
                    let out_sh = &compiled.tensors[step.writes[0]].shape;
                    let mac = a_sh.element.mac_flops().max(out_sh.element.mac_flops());
                    if mac > 0.0 {
                        let b = &compiled.tensors[step.reads[1]].shape.dims;
                        let flops = grouped_flops(*kind, &a_sh.dims, b, &out_sh.dims, mac);
                        let req_m = a_sh.dims.first().copied().unwrap_or(0);
                        let bounded = !is_full_single_group_offsets(compiled, step, 2, req_m);
                        record_product(acc, trips, flops, bounded, step_remat_state(compiled, step));
                    }
                }
                Op::While { .. } | Op::Case { .. } | Op::Call { .. } | Op::Composite(_) => {
                    let ctx = host_ctx.get_or_insert_with(|| HostCostCtx::new(&compiled.program));
                    if step.recomputed {
                        let mut sub = CostAccum::new();
                        accumulate_host_node(ctx, node, trips, &mut sub);
                        acc.hardware_flops += sub.hardware_flops;
                        acc.bounded_flops += sub.bounded_flops;
                        acc.unsized_launches += sub.unsized_launches;
                        acc.work_launches += sub.work_launches;
                    } else {
                        accumulate_host_node(ctx, node, trips, acc);
                    }
                }
                _ => {}
            },
            Action::Loop { until: Until::Count(count), steps: inner, .. } => {
                if *count > 0 {
                    accumulate_steps(compiled, host_ctx, inner, trips * f64::from(*count), acc);
                }
            }
            Action::Loop { until: Until::Choice | Until::Select(_), steps: arms, .. } => {
                let mut arm_accs = Vec::with_capacity(arms.len());
                for arm in arms {
                    let mut arm_acc = CostAccum::new();
                    match &arm.action {
                        Action::Loop { steps: arm_steps, .. } => {
                            accumulate_steps(compiled, host_ctx, arm_steps, 1.0, &mut arm_acc);
                        }
                        _ => accumulate_steps(compiled, host_ctx, std::slice::from_ref(arm), 1.0, &mut arm_acc),
                    }
                    arm_accs.push(arm_acc);
                }
                combine_choice_arms(&arm_accs, trips, acc);
            }
            Action::Loop { until: Until::Zero(_) | Until::Extent(_), steps: inner, .. } => {
                let mut inner_acc = CostAccum::new();
                accumulate_steps(compiled, host_ctx, inner, 1.0, &mut inner_acc);
                record_dynamic_loop(&inner_acc, trips, acc);
            }
            Action::Loop { until: Until::Arm, steps: inner, .. } => {
                accumulate_steps(compiled, host_ctx, inner, trips, acc);
            }
            Action::CustomCall(call) => {
                let is_py_callback = call.target.starts_with("xla_ffi_") && call.target.ends_with("_callback");
                if !is_py_callback {
                    acc.unsized_launches += trips;
                    acc.work_launches += trips;
                }
            }
            Action::Copy
            | Action::Zero
            | Action::Exchange(..)
            | Action::Land { .. }
            | Action::Peer(..)
            | Action::Transfer { .. }
            | Action::Barrier => {}
        }
    }
}

/// Computes per-call FLOP accounting for `compiled`.
pub fn cost_analysis(compiled: &Compiled) -> CostAnalysis {
    let mut acc = CostAccum::new();
    let mut host_ctx = None;
    accumulate_steps(compiled, &mut host_ctx, &compiled.steps, 1.0, &mut acc);
    CostAnalysis {
        hardware_flops: acc.hardware_flops,
        model_flops: acc.provenance_known.then_some(acc.model_flops),
        bounded_flops: acc.bounded_flops,
        unsized_launches: acc.unsized_launches,
    }
}

const REPORT_MAGIC: &[u8; 4] = b"RMPL";

const STEP_KINDS: [&str; 8] = [
    "kernel",
    "library",
    "copy",
    "exchange",
    "transfer",
    "barrier",
    "loop_start",
    "loop_end",
];

const TENSOR_KINDS: [&str; 4] = ["parameter", "output", "workspace", "temporary"];

const COLLECTIVE_KINDS: [&str; 6] = [
    "all_gather",
    "reduce_scatter",
    "all_reduce",
    "all_to_all",
    "ragged_all_to_all",
    "collective_permute",
];

/// Resolves a step kind string against the canonical set emitted by [`Plan`].
pub fn step_kind(name: &str) -> Option<&'static str> {
    STEP_KINDS.iter().copied().find(|&kind| kind == name)
}

/// Resolves a collective kind string against the canonical set emitted on exchange steps.
pub fn collective_kind(name: &str) -> Option<&'static str> {
    COLLECTIVE_KINDS.iter().copied().find(|&kind| kind == name)
}

fn exchange_collective(kind: &ExchangeKind) -> &'static str {
    match kind {
        ExchangeKind::AllGather { .. } => "all_gather",
        ExchangeKind::ReduceScatter { .. } => "reduce_scatter",
        ExchangeKind::AllReduce(_) => "all_reduce",
        ExchangeKind::AllToAll { .. } => "all_to_all",
        ExchangeKind::RaggedAllToAll => "ragged_all_to_all",
        ExchangeKind::Permute(_) => "collective_permute",
    }
}

/// Whether steps of `kind` consume their `reads` as data by default (excluding scheduling-only
/// `barrier` and `loop_start`/`loop_end` markers).
pub fn step_reads_data(kind: &str) -> bool {
    !matches!(kind, "barrier" | "loop_start" | "loop_end")
}

/// Resolves a tensor kind string against the canonical set emitted by [`Plan`].
pub fn tensor_kind(name: &str) -> Option<&'static str> {
    TENSOR_KINDS.iter().copied().find(|&kind| kind == name)
}

/// Memory plan for PJRT bytes or the IFRT serialization returned by
/// `client.serialize_executable` on a loaded JAX executable, rendered as JSON.
pub fn plan(bytes: &[u8]) -> Result<String, Error> {
    Ok(json(&of_serialized(bytes)?))
}

/// Typed memory plan decoded from PJRT or IFRT serialized executable bytes.
pub fn of_serialized(bytes: &[u8]) -> Result<Plan, Error> {
    let compiled = crate::serial::for_plan(bytes)?;
    Ok(of(&compiled))
}

struct LivePlan {
    id: String,
    compiled: Arc<Compiled>,
    encoded: OnceLock<Vec<u8>>,
}

impl LivePlan {
    fn bytes(&self) -> &[u8] {
        self.encoded.get_or_init(|| encode_report_bytes(&of(&self.compiled)))
    }
}

#[derive(Default)]
struct LivePlans {
    by_id: HashMap<String, Weak<LivePlan>>,
    by_fingerprint: HashMap<String, Vec<Weak<LivePlan>>>,
}

static NEXT_PLAN_ID: AtomicU64 = AtomicU64::new(1);
static LIVE_PLANS: Mutex<Option<LivePlans>> = Mutex::new(None);

/// RAII registration exposing a live [`Compiled`] executable's memory plan on demand via
/// [`live_plan_bytes`] without computing or encoding it during `PJRT_Executable_GetCostAnalysis`.
///
/// Each live executable receives a unique executable-specific [`Self::id`] (`by_id`) so distinct
/// live executables sharing one `compiled.fingerprint` (e.g. differing in source origins,
/// checkpoint names, or memory-constrained remat variants) never return each other's report.
pub(crate) struct RegisteredPlan(Arc<LivePlan>);

impl RegisteredPlan {
    pub(crate) fn register(compiled: Arc<Compiled>) -> Self {
        // Include the registry's process-unique static address so distinct loaded PJRT DSOs never
        // collide on `p{registry:x}-{seq}:{fingerprint}` even when both compile identical-fingerprint modules.
        let registry = (&raw const LIVE_PLANS).addr();
        let seq = NEXT_PLAN_ID.fetch_add(1, Ordering::Relaxed);
        let id = format!("p{registry:x}-{seq}:{}", compiled.fingerprint);
        let fp = compiled.fingerprint.clone();
        let entry = Arc::new(LivePlan { id: id.clone(), compiled, encoded: OnceLock::new() });
        let weak = Arc::downgrade(&entry);
        let mut guard = LIVE_PLANS.lock().unwrap_or_else(PoisonError::into_inner);
        let plans = guard.get_or_insert_with(LivePlans::default);
        plans.by_id.insert(id, Weak::clone(&weak));
        let slot = plans.by_fingerprint.entry(fp).or_default();
        slot.retain(|w| w.strong_count() > 0);
        slot.push(weak);
        Self(entry)
    }

    pub(crate) fn id(&self) -> &str {
        &self.0.id
    }
}

impl Drop for RegisteredPlan {
    fn drop(&mut self) {
        let mut guard = LIVE_PLANS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(plans) = guard.as_mut() {
            plans.by_id.remove(&self.0.id);
            if let Some(slot) = plans.by_fingerprint.get_mut(&self.0.compiled.fingerprint) {
                let mine = Arc::as_ptr(&self.0);
                slot.retain(|w| w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), mine));
                if slot.is_empty() {
                    plans.by_fingerprint.remove(&self.0.compiled.fingerprint);
                }
            }
        }
    }
}

/// Outcome of looking up a live executable's memory plan by unique plan ID or fingerprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LivePlanLookup {
    /// No live executable in this registry matches the key.
    Missing,
    /// Exactly one live executable matches the key; carries its compact binary `RMPL` bytes.
    Unique(Vec<u8>),
    /// Two or more live executables in this registry share this fingerprint.
    Ambiguous,
}

/// Looks up the compact binary `RMPL` memory plan bytes for a live compiled, cache-hit
/// deserialized, or compile-only executable by its unique executable-specific `rime.memory_plan_id`
/// or by its `compiled.fingerprint`, preserving local fingerprint ambiguity as
/// [`LivePlanLookup::Ambiguous`] so multi-DSO callers never mistake an ambiguous registry for
/// missing and return a sibling DSO's plan.
pub fn lookup_live_plan_bytes(key: &str) -> LivePlanLookup {
    let found = {
        let guard = LIVE_PLANS.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(plans) = guard.as_ref() else {
            return LivePlanLookup::Missing;
        };
        if let Some(entry) = plans.by_id.get(key).and_then(Weak::upgrade) {
            Some(entry)
        } else {
            let Some(entries) = plans.by_fingerprint.get(key) else {
                return LivePlanLookup::Missing;
            };
            let mut matches = entries.iter().filter_map(Weak::upgrade);
            let Some(first) = matches.next() else {
                return LivePlanLookup::Missing;
            };
            if matches.next().is_some() {
                return LivePlanLookup::Ambiguous;
            }
            Some(first)
        }
    };
    match found {
        Some(entry) => LivePlanLookup::Unique(entry.bytes().to_vec()),
        None => LivePlanLookup::Missing,
    }
}

/// Returns the compact binary `RMPL` memory plan bytes for a live compiled, cache-hit
/// deserialized, or compile-only executable identified either by its unique executable-specific
/// `rime.memory_plan_id` or (when unambiguous: exactly one live executable matches) by its
/// `compiled.fingerprint`, computing the plan lazily on first request.
pub fn live_plan_bytes(key: &str) -> Option<Vec<u8>> {
    match lookup_live_plan_bytes(key) {
        LivePlanLookup::Unique(bytes) => Some(bytes),
        LivePlanLookup::Missing | LivePlanLookup::Ambiguous => None,
    }
}

/// What a program holds of memory and when.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub format: u32,
    /// The bytes of the workspace that its plan packs its temporaries into, with the buffers of its exchanges apart on
    /// a device ([`Compiled::workspace`](crate::compile::Compiled)).
    pub temporary_bytes: u64,
    pub steps: Vec<Said>,
    pub tensors: Vec<Held>,
    pub loops: Vec<Looped>,
}

/// A step, its tensors by number.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Said {
    pub kind: &'static str,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
    /// Values consumed by the computation, excluding scheduling edges
    /// and the destination pointer of an in-place fill.
    pub data_reads: Vec<usize>,
    pub fills: Vec<usize>,
    pub write_names: Vec<Option<String>>,
    /// Collective operation name for `"exchange"` steps (`None` for non-exchange steps).
    pub collective: Option<&'static str>,
    /// Partition-ID device groups (XLA `replica_groups` sense) for `"exchange"` steps.
    pub replica_groups: Vec<Vec<u32>>,
    /// Whether this device exchange runs asynchronously with at least one data-independent
    /// compute launch in the same CUDA graph segment.
    pub overlaps_compute: bool,
}

impl Said {
    /// First non-empty producer op name among this step's outputs, if any.
    pub fn name(&self) -> Option<&str> {
        self.write_names.iter().flatten().next().map(String::as_str)
    }
}

/// A tensor: its bytes, shape and XLA's name of its type; whose it is (a parameter's or output's, by number, or the
/// program's own, a library kernel's scratch among those); the first and last steps that use it; and its origin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub storage: usize,
    pub memory_space: Space,
    pub in_workspace: bool,
    pub bytes: usize,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub kind: &'static str,
    pub number: Option<usize>,
    pub used: Option<(usize, usize)>,
    pub origin: Origin,
    pub lifetimes: Vec<Lifetime>,
}

/// One logical occupant of a storage root, inclusive at both ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lifetime {
    pub storage: usize,
    pub first: usize,
    pub last: usize,
    pub origin: Origin,
    pub complete: bool,
}

/// A loop: the steps that start and end it, its static trip count where known, and the tensors of
/// its state that each turn writes a row of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Looped {
    pub start: usize,
    pub end: usize,
    pub trip_count: Option<u32>,
    pub stacked: Vec<usize>,
    pub stack_lifetimes: Vec<Lifetime>,
}

/// Formats an [`Origin`]'s source `(file, line)` consistently across typed and JSON views.
pub fn format_source(origin: &Origin) -> Option<String> {
    origin.source.as_ref().map(|(file, line)| format!("{file}:{line}"))
}

/// Parses a `"file:line"` string rendered by [`format_source`], preserving empty filenames
/// (e.g. `":42"` emitted from MLIR `loc("":42:1)`).
pub fn parse_source(source: &str) -> Result<(String, u64), Error> {
    let Some((file, line)) = source.rsplit_once(':') else {
        return Err(Error::invalid(format!("invalid source location {source:?}: expected 'file:line'")));
    };
    let line = line.parse::<u64>().map_err(|_| {
        Error::invalid(format!("invalid source location {source:?}: line number must be a non-negative integer"))
    })?;
    Ok((file.to_owned(), line))
}

/// The plan of `compiled`.
pub(crate) fn of(compiled: &Compiled) -> Plan {
    let overlaps = crate::placement::exchange_overlaps(compiled);
    let mut step_id = 0usize;
    let mut flat = Flattened::default();
    flatten(compiled, &compiled.steps, &overlaps, &mut step_id, &mut flat);
    debug_assert_eq!(step_id, overlaps.len());
    // The lifetime of a backing allocation includes every read of its
    // views. Record intervals in the same traversal for all tensors.
    let mut kinds = vec![("temporary", None); compiled.tensors.len()];
    for id in flat.scratch {
        kinds[id] = ("workspace", None);
    }
    for (nth, &id) in compiled.outputs.iter().enumerate() {
        kinds[id] = ("output", Some(nth));
    }
    for (nth, &id) in compiled.inputs.iter().enumerate() {
        kinds[id] = ("parameter", Some(nth));
    }
    let mut uses = vec![None; kinds.len()];
    for (at, step) in flat.steps.iter().enumerate() {
        for &id in step.reads.iter().chain(&step.writes) {
            uses[id].get_or_insert((at, at)).1 = at;
            if let Some((root, _)) = compiled.tensors[id].within {
                uses[root].get_or_insert((at, at)).1 = at;
            }
        }
    }
    let mut lifetimes = occupants(compiled, &flat.steps, &flat.definitions, &flat.loops, &flat.loop_complete);
    for (scan, complete_flags) in flat.loops.iter_mut().zip(&flat.loop_complete) {
        for (&root, &complete) in scan.stacked.iter().zip(complete_flags) {
            let here = lifetimes[root].iter().find(|v| v.first <= scan.start && scan.end <= v.last);
            let mut lifetime = here.expect("the owning loop spans all of its stack writes").clone();
            lifetime.complete = complete;
            scan.stack_lifetimes.push(lifetime);
        }
    }
    let tensors = (compiled.tensors.iter().enumerate())
        .map(|(nth, tensor)| {
            let (kind, number) = kinds[nth];
            let lifetimes = std::mem::take(&mut lifetimes[nth]);
            let used = lifetimes.first().zip(lifetimes.last()).map(|(a, b)| (a.first, b.last)).or(uses[nth]);
            let storage = Tensor::root(&compiled.tensors, nth);
            let (bytes, shape) = (tensor.shape.bytes(), tensor.shape.dims.clone());
            let (dtype, origin) = (xla_name(tensor.shape.element), tensor.origin.clone().unwrap_or_default());
            let root = &compiled.tensors[storage];
            let (memory_space, in_workspace) = (root.space, root.in_workspace);
            Held { storage, memory_space, in_workspace, bytes, shape, dtype, kind, number, used, origin, lifetimes }
        })
        .collect();
    Plan {
        format: FORMAT,
        temporary_bytes: compiled.workspace,
        steps: flat.steps,
        tensors,
        loops: flat.loops,
    }
}

#[derive(Default)]
struct Flattened {
    steps: Vec<Said>,
    definitions: Vec<Vec<(usize, Value)>>,
    loops: Vec<Looped>,
    loop_complete: Vec<Vec<bool>>,
    scratch: Vec<usize>,
}

/// Account for all external roots of a loop over its entire duration.
/// Its internal slots live only in their turn. A fresh whole write can
/// start a new lifetime after sharing or replay renames an allocation.
fn occupants(
    compiled: &Compiled,
    steps: &[Said],
    definitions: &[Vec<(usize, Value)>],
    loops: &[Looped],
    loop_complete: &[Vec<bool>],
) -> Vec<Vec<Lifetime>> {
    let mut lives = vec![Vec::<Lifetime>::new(); compiled.tensors.len()];
    let entered: HashMap<_, _> = loops.iter().enumerate().map(|(i, l)| (l.start, (i, l))).collect();
    let storage = |id| Tensor::root(&compiled.tensors, id);
    for (at, step) in steps.iter().enumerate() {
        let outer = entered.get(&at).copied();
        let last = outer.map_or(at, |(_, l)| l.end);
        let producer = &steps[last];
        let producer_defs = &definitions[last];
        let mut roots = HashMap::<usize, (bool, Option<usize>)>::new();
        for &id in &step.reads {
            roots.entry(storage(id)).or_default().0 = true;
        }
        for (i, &id) in producer.writes.iter().enumerate() {
            let root = storage(id);
            let (read, write) = roots.entry(root).or_default();
            if id != root {
                *read = true;
            }
            *write = Some(i);
        }
        for (root, (read, output)) in roots {
            let versions = &mut lives[root];
            // The parent summary already covered this access, including
            // the structural marker at the end of the loop.
            if versions.last().is_some_and(|v| v.last >= at) {
                continue;
            }
            let stack = outer.and_then(|(li, l)| {
                l.stacked.iter().position(|&s| s == root).map(|i| loop_complete[li][i])
            });
            let origin = output
                .and_then(|i| producer_defs.iter().find(|(pos, _)| *pos == i))
                .and_then(|(_, source)| compiled.program.origins.get(source));
            let tensor = &compiled.tensors[root];
            if versions.is_empty() || tensor.in_workspace && (!read || stack == Some(true)) {
                let initial = versions.is_empty().then_some(tensor.origin.as_ref()).flatten();
                let origin = origin.or(initial).cloned().unwrap_or_default();
                versions.push(Lifetime { storage: root, first: at, last, origin, complete: stack == Some(true) });
            } else if let Some(current) = versions.last_mut() {
                current.last = last;
                if stack == Some(false) {
                    current.complete = false;
                }
            }
        }
    }
    lives
}

/// Adds `steps` to `flat` in the order they run, a loop's turn between its start and its end: each loop to `loops`, and
/// the tensors that only a kernel's launches use to `scratch`.
fn flatten(
    compiled: &Compiled,
    steps: &[Step],
    overlaps: &[bool],
    step_id: &mut usize,
    flat: &mut Flattened,
) {
    let storage = |id| Tensor::root(&compiled.tensors, id);
    for step in steps {
        let id = *step_id;
        *step_id += 1;
        let (reads, writes) = (step.reads.clone(), step.writes.clone());
        let mut write_names = vec![None; writes.len()];
        for &(index, source) in &step.definitions {
            if let Some(dest) = write_names.get_mut(index) {
                *dest = compiled.program.origins.get(&source).and_then(|o| o.name.clone());
            }
        }
        let mut fills = Vec::new();
        let mut data_reads = reads.clone();
        let mut collective = None;
        let mut replica_groups = Vec::new();
        let mut overlaps_compute = false;
        let kind = match &step.action {
            Action::Launch(kernel) => {
                flat.scratch.extend(&step.writes[step.writes.len() - kernel.scratch.len()..]);
                if !kernel.fill_inputs.is_empty() {
                    data_reads = reads
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &id)| {
                            if kernel.fill_inputs.contains(&i) {
                                fills.push(storage(id));
                                None
                            } else {
                                Some(id)
                            }
                        })
                        .collect();
                }
                if matches!(kernel.name.as_str(), "loops" | "sort") { "kernel" } else { "library" }
            }
            Action::Define(Node { op: Op::Exchange(what), .. }) => {
                collective = Some(exchange_collective(&what.kind));
                replica_groups = what.groups.clone();
                "exchange"
            }
            Action::Define(_) | Action::Land { .. } => "kernel",
            Action::Copy => "copy",
            Action::Zero => {
                fills.extend(writes.iter().copied().map(storage));
                "copy"
            }
            Action::Exchange(what, _) | Action::Peer(what, _) => {
                collective = Some(exchange_collective(&what.kind));
                replica_groups = what.groups.clone();
                overlaps_compute = overlaps[id];
                "exchange"
            }
            Action::Transfer { .. } => "transfer",
            Action::CustomCall(_) => "library",
            Action::Barrier => "barrier",
            Action::Loop { until, steps, stacks, .. } => {
                let start = flat.steps.len();
                flat.steps.push(Said { kind: "loop_start", reads, ..Said::default() });
                flat.definitions.push(Vec::new());
                flatten(compiled, steps, overlaps, step_id, flat);
                let (stacked, complete) = stacks.iter().map(|s| (storage(s.tensor), s.complete)).unzip();
                let trip_count = match until {
                    Until::Count(n) => Some(*n),
                    Until::Zero(_) | Until::Extent(_) | Until::Choice | Until::Select(_) | Until::Arm => None,
                };
                flat.loops.push(Looped {
                    start,
                    end: flat.steps.len(),
                    trip_count,
                    stacked,
                    stack_lifetimes: Vec::new(),
                });
                flat.loop_complete.push(complete);
                flat.steps.push(Said { kind: "loop_end", writes, write_names, ..Said::default() });
                flat.definitions.push(step.definitions.clone());
                continue;
            }
        };
        if !step_reads_data(kind) {
            data_reads.clear();
        }
        let data = |&id: &usize| compiled.tensors[id].shape.bytes() != 0;
        data_reads.retain(data);
        fills.retain(data);
        flat.steps.push(Said {
            kind,
            reads,
            writes,
            write_names,
            data_reads,
            fills,
            collective,
            replica_groups,
            overlaps_compute,
        });
        flat.definitions.push(step.definitions.clone());
    }
}

// ------------------------------------------------------------------------------------------------
// Compact UTF-8 report encoding (used by `PJRT_Executable_GetCostAnalysis` and `rime.memory_plan`)
// ------------------------------------------------------------------------------------------------

struct ReportWriter<'a> {
    strings: Vec<&'a str>,
    intern: HashMap<&'a str, usize>,
    body: Vec<u8>,
}

impl<'a> ReportWriter<'a> {
    fn new() -> Self {
        Self { strings: Vec::new(), intern: HashMap::new(), body: Vec::new() }
    }

    fn intern(&mut self, text: &'a str) -> usize {
        if let Some(&id) = self.intern.get(text) {
            return id;
        }
        let id = self.strings.len();
        self.strings.push(text);
        self.intern.insert(text, id);
        id
    }

    fn put_u8(&mut self, v: u8) {
        self.body.push(v);
    }

    fn put_varint(&mut self, v: u64) {
        crate::options::write_varint(&mut self.body, v);
    }

    fn put_usize(&mut self, v: usize) {
        self.put_varint(v as u64);
    }

    fn put_str(&mut self, s: &'a str) {
        let id = self.intern(s);
        self.put_usize(id);
    }

    fn put_opt_str(&mut self, s: Option<&'a str>) {
        match s {
            None => self.put_usize(0),
            Some(text) => {
                let id = self.intern(text);
                self.put_usize(id + 1);
            }
        }
    }

    fn put_usize_list(&mut self, list: &[usize]) {
        self.put_usize(list.len());
        for &item in list {
            self.put_usize(item);
        }
    }

    fn put_origin(&mut self, origin: &'a Origin) {
        self.put_opt_str(origin.name.as_deref());
        match &origin.source {
            None => self.put_usize(0),
            Some((file, line)) => {
                let id = self.intern(file);
                self.put_usize(id + 1);
                self.put_varint(*line);
            }
        }
        self.put_usize(origin.names.len());
        for name in &origin.names {
            self.put_str(name);
        }
    }

    fn put_lifetime(&mut self, life: &'a Lifetime) {
        self.put_usize(life.storage);
        self.put_usize(life.first);
        self.put_usize(life.last);
        self.put_u8(u8::from(life.complete));
        self.put_origin(&life.origin);
    }

    fn finish(self, format: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.body.len() + self.strings.len() * 16);
        out.extend_from_slice(REPORT_MAGIC);
        out.extend_from_slice(&format.to_le_bytes());
        crate::options::write_varint(&mut out, self.strings.len() as u64);
        for s in self.strings {
            crate::options::write_varint(&mut out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        out.extend_from_slice(&self.body);
        out
    }
}

struct ReportReader<'a> {
    rest: &'a [u8],
    strings: Vec<String>,
}

impl<'a> ReportReader<'a> {
    fn read_u8(&mut self) -> Result<u8, Error> {
        let Some((&b, tail)) = self.rest.split_first() else {
            return Err(Error::invalid("memory plan report ended early"));
        };
        self.rest = tail;
        Ok(b)
    }

    fn read_varint(&mut self) -> Result<u64, Error> {
        crate::options::read_varint(&mut self.rest)
            .map_err(|_| Error::invalid("malformed varint in memory plan report"))
    }

    fn read_usize(&mut self) -> Result<usize, Error> {
        usize::try_from(self.read_varint()?).map_err(|_| Error::invalid("index overflow in memory plan report"))
    }

    fn read_bool(&mut self) -> Result<bool, Error> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(Error::invalid(format!("invalid bool tag {other} in memory plan report"))),
        }
    }

    fn read_str(&mut self) -> Result<String, Error> {
        let id = self.read_usize()?;
        self.strings
            .get(id)
            .cloned()
            .ok_or_else(|| Error::invalid(format!("string index {id} out of bounds in memory plan report")))
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, Error> {
        let raw = self.read_usize()?;
        if raw == 0 {
            return Ok(None);
        }
        let id = raw - 1;
        self.strings
            .get(id)
            .cloned()
            .map(Some)
            .ok_or_else(|| Error::invalid(format!("string index {id} out of bounds in memory plan report")))
    }

    fn read_usize_list(&mut self) -> Result<Vec<usize>, Error> {
        let n = self.read_usize()?;
        if n > self.rest.len() {
            return Err(Error::invalid("list length exceeds remaining memory plan report bytes"));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_usize()?);
        }
        Ok(out)
    }

    fn read_origin(&mut self) -> Result<Origin, Error> {
        let name = self.read_opt_str()?;
        let source = match self.read_opt_str()? {
            None => None,
            Some(file) => Some((file, self.read_varint()?)),
        };
        let n = self.read_usize()?;
        if n > self.rest.len() {
            return Err(Error::invalid("origin names length exceeds remaining memory plan report bytes"));
        }
        let mut names = Vec::with_capacity(n);
        for _ in 0..n {
            names.push(self.read_str()?);
        }
        Ok(Origin { name, source, names })
    }

    fn read_lifetime(&mut self) -> Result<Lifetime, Error> {
        let storage = self.read_usize()?;
        let first = self.read_usize()?;
        let last = self.read_usize()?;
        let complete = self.read_bool()?;
        let origin = self.read_origin()?;
        Ok(Lifetime { storage, first, last, origin, complete })
    }
}

fn step_kind_tag(kind: &str) -> u8 {
    STEP_KINDS
        .iter()
        .position(|&k| k == kind)
        .expect("known memory plan step kind") as u8
}

fn tensor_kind_tag(kind: &str) -> u8 {
    TENSOR_KINDS
        .iter()
        .position(|&k| k == kind)
        .expect("known memory plan tensor kind") as u8
}

fn collective_kind_tag(kind: Option<&str>) -> u8 {
    match kind {
        None => 0,
        Some(name) => {
            COLLECTIVE_KINDS
                .iter()
                .position(|&k| k == name)
                .expect("known memory plan collective kind") as u8
                + 1
        }
    }
}

/// Encodes `plan` as compact binary `RMPL` bytes (no base64) in the current [`FORMAT`].
pub fn encode_report_bytes(plan: &Plan) -> Vec<u8> {
    encode_report_bytes_for(plan, FORMAT)
}

fn encode_report_bytes_for(plan: &Plan, version: u32) -> Vec<u8> {
    let mut w = ReportWriter::new();
    w.put_varint(plan.temporary_bytes);

    w.put_usize(plan.steps.len());
    for step in &plan.steps {
        w.put_u8(step_kind_tag(step.kind));
        w.put_usize_list(&step.reads);
        w.put_usize_list(&step.writes);
        w.put_usize_list(&step.data_reads);
        w.put_usize_list(&step.fills);
        w.put_usize(step.write_names.len());
        for name in &step.write_names {
            w.put_opt_str(name.as_deref());
        }
        if version >= 2 {
            w.put_u8(collective_kind_tag(step.collective));
            w.put_usize(step.replica_groups.len());
            for group in &step.replica_groups {
                w.put_usize(group.len());
                for &rank in group {
                    w.put_varint(u64::from(rank));
                }
            }
            w.put_u8(u8::from(step.overlaps_compute));
        }
    }

    w.put_usize(plan.tensors.len());
    for t in &plan.tensors {
        w.put_usize(t.storage);
        w.put_u8(t.memory_space as u8);
        w.put_u8(u8::from(t.in_workspace));
        w.put_usize(t.bytes);
        w.put_usize(t.shape.len());
        for &dim in &t.shape {
            w.put_varint(dim);
        }
        w.put_str(&t.dtype);
        w.put_u8(tensor_kind_tag(t.kind));
        match t.number {
            None => w.put_u8(0),
            Some(n) => {
                w.put_u8(1);
                w.put_usize(n);
            }
        }
        match t.used {
            None => w.put_u8(0),
            Some((first, last)) => {
                w.put_u8(1);
                w.put_usize(first);
                w.put_usize(last);
            }
        }
        w.put_origin(&t.origin);
        w.put_usize(t.lifetimes.len());
        for life in &t.lifetimes {
            w.put_lifetime(life);
        }
    }

    w.put_usize(plan.loops.len());
    for lp in &plan.loops {
        w.put_usize(lp.start);
        w.put_usize(lp.end);
        if version >= 2 {
            match lp.trip_count {
                None => w.put_u8(0),
                Some(n) => {
                    w.put_u8(1);
                    w.put_varint(u64::from(n));
                }
            }
        }
        w.put_usize_list(&lp.stacked);
        w.put_usize(lp.stack_lifetimes.len());
        for life in &lp.stack_lifetimes {
            w.put_lifetime(life);
        }
    }

    w.finish(version)
}

/// Encodes `plan` as a compact ASCII UTF-8 base64 report.
pub fn encode_report(plan: &Plan) -> String {
    rime_xla::compile::encode_base64_standard(&encode_report_bytes(plan))
}

/// Decodes a memory plan report produced by [`encode_report`].
pub fn decode_report(encoded: &str) -> Result<Plan, Error> {
    let raw = rime_xla::compile::decode_base64_standard(encoded.trim())
        .ok_or_else(|| Error::invalid("memory plan report is not valid base64"))?;
    decode_report_bytes(&raw)
}

/// Decodes a compact binary `RMPL` memory plan report produced by [`encode_report_bytes`],
/// accepting legacy FORMAT 1 inline reports with FORMAT 2 collective/trip-count metadata unknown.
pub fn decode_report_bytes(raw: &[u8]) -> Result<Plan, Error> {
    if raw.len() < 8 || &raw[..4] != REPORT_MAGIC {
        return Err(Error::invalid("bytes are not a Rime memory plan report"));
    }
    let format = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if !(MIN_FORMAT..=FORMAT).contains(&format) {
        return Err(Error::invalid(format!(
            "unsupported memory plan report format {format} (expected {MIN_FORMAT}..={FORMAT})"
        )));
    }
    let mut r = ReportReader { rest: &raw[8..], strings: Vec::new() };
    let n_strings = r.read_usize()?;
    if n_strings > r.rest.len() {
        return Err(Error::invalid("string table count exceeds remaining memory plan report bytes"));
    }
    r.strings.reserve(n_strings);
    for _ in 0..n_strings {
        let len = r.read_usize()?;
        let Some((slice, tail)) = r.rest.split_at_checked(len) else {
            return Err(Error::invalid("string entry exceeds memory plan report bytes"));
        };
        let text = std::str::from_utf8(slice)
            .map_err(|_| Error::invalid("invalid UTF-8 string in memory plan report"))?
            .to_owned();
        r.rest = tail;
        r.strings.push(text);
    }

    let temporary_bytes = r.read_varint()?;

    let n_steps = r.read_usize()?;
    if n_steps > r.rest.len() {
        return Err(Error::invalid("step count exceeds remaining memory plan report bytes"));
    }
    let mut steps = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let kind_tag = r.read_u8()? as usize;
        let kind = *STEP_KINDS
            .get(kind_tag)
            .ok_or_else(|| Error::invalid(format!("unknown step kind tag {kind_tag} in memory plan report")))?;
        let reads = r.read_usize_list()?;
        let writes = r.read_usize_list()?;
        let data_reads = r.read_usize_list()?;
        let fills = r.read_usize_list()?;
        let n_names = r.read_usize()?;
        if n_names > r.rest.len() {
            return Err(Error::invalid("write_names length exceeds remaining memory plan report bytes"));
        }
        let mut write_names = Vec::with_capacity(n_names);
        for _ in 0..n_names {
            write_names.push(r.read_opt_str()?);
        }
        let (collective, replica_groups, overlaps_compute) = if format >= 2 {
            let collective = match r.read_u8()? {
                0 => None,
                tag => Some(*COLLECTIVE_KINDS.get(usize::from(tag - 1)).ok_or_else(|| {
                    Error::invalid(format!("unknown collective kind tag {tag} in memory plan report"))
                })?),
            };
            let n_groups = r.read_usize()?;
            if n_groups > r.rest.len() {
                return Err(Error::invalid("replica_groups length exceeds remaining memory plan report bytes"));
            }
            let mut replica_groups = Vec::with_capacity(n_groups);
            for _ in 0..n_groups {
                let glen = r.read_usize()?;
                if glen > r.rest.len() {
                    return Err(Error::invalid("replica group length exceeds remaining memory plan report bytes"));
                }
                let mut group = Vec::with_capacity(glen);
                for _ in 0..glen {
                    let id = u32::try_from(r.read_varint()?)
                        .map_err(|_| Error::invalid("partition id overflow in memory plan report"))?;
                    group.push(id);
                }
                replica_groups.push(group);
            }
            let overlaps_compute = r.read_bool()?;
            (collective, replica_groups, overlaps_compute)
        } else {
            (None, Vec::new(), false)
        };
        steps.push(Said {
            kind, reads, writes, data_reads, fills, write_names,
            collective, replica_groups, overlaps_compute,
        });
    }

    let n_tensors = r.read_usize()?;
    if n_tensors > r.rest.len() {
        return Err(Error::invalid("tensor count exceeds remaining memory plan report bytes"));
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let storage = r.read_usize()?;
        let memory_space = match r.read_u8()? {
            0 => Space::Device,
            1 => Space::PinnedHost,
            other => {
                return Err(Error::invalid(format!(
                    "unknown memory space tag {other} in memory plan report"
                )));
            }
        };
        let in_workspace = r.read_bool()?;
        let bytes = r.read_usize()?;
        let rank = r.read_usize()?;
        if rank > r.rest.len() {
            return Err(Error::invalid("shape rank exceeds remaining memory plan report bytes"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(r.read_varint()?);
        }
        let dtype = r.read_str()?;
        let kind_tag = r.read_u8()? as usize;
        let kind = *TENSOR_KINDS
            .get(kind_tag)
            .ok_or_else(|| Error::invalid(format!("unknown tensor kind tag {kind_tag} in memory plan report")))?;
        let number = if r.read_bool()? { Some(r.read_usize()?) } else { None };
        let used = if r.read_bool()? {
            Some((r.read_usize()?, r.read_usize()?))
        } else {
            None
        };
        let origin = r.read_origin()?;
        let n_lives = r.read_usize()?;
        if n_lives > r.rest.len() {
            return Err(Error::invalid("lifetimes count exceeds remaining memory plan report bytes"));
        }
        let mut lifetimes = Vec::with_capacity(n_lives);
        for _ in 0..n_lives {
            lifetimes.push(r.read_lifetime()?);
        }
        tensors.push(Held {
            storage,
            memory_space,
            in_workspace,
            bytes,
            shape,
            dtype,
            kind,
            number,
            used,
            origin,
            lifetimes,
        });
    }

    let n_loops = r.read_usize()?;
    if n_loops > r.rest.len() {
        return Err(Error::invalid("loop count exceeds remaining memory plan report bytes"));
    }
    let mut loops = Vec::with_capacity(n_loops);
    for _ in 0..n_loops {
        let start = r.read_usize()?;
        let end = r.read_usize()?;
        let trip_count = if format >= 2 && r.read_bool()? {
            Some(
                u32::try_from(r.read_varint()?)
                    .map_err(|_| Error::invalid("trip_count overflow in memory plan report"))?,
            )
        } else {
            None
        };
        let stacked = r.read_usize_list()?;
        let n_sl = r.read_usize()?;
        if n_sl > r.rest.len() {
            return Err(Error::invalid("stack_lifetimes count exceeds remaining memory plan report bytes"));
        }
        let mut stack_lifetimes = Vec::with_capacity(n_sl);
        for _ in 0..n_sl {
            stack_lifetimes.push(r.read_lifetime()?);
        }
        loops.push(Looped { start, end, trip_count, stacked, stack_lifetimes });
    }

    if !r.rest.is_empty() {
        return Err(Error::invalid(format!(
            "{} trailing bytes in memory plan report",
            r.rest.len()
        )));
    }
    let plan = Plan { format, temporary_bytes, steps, tensors, loops };
    validate_plan(&plan)?;
    Ok(plan)
}

/// Validates every index, interval, format tag, and loop marker invariant of `plan`.
pub fn validate_plan(plan: &Plan) -> Result<(), Error> {
    if !(MIN_FORMAT..=FORMAT).contains(&plan.format) {
        return Err(Error::invalid(format!(
            "unsupported memory plan report format {} (expected {MIN_FORMAT}..={FORMAT})",
            plan.format
        )));
    }
    let n_tensors = plan.tensors.len();
    let n_steps = plan.steps.len();
    let check_tensor = |id: usize, what: &str| {
        if id < n_tensors {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "{what} tensor index {id} out of bounds for {n_tensors} tensors"
            )))
        }
    };
    let check_interval = |first: usize, last: usize, what: &str| {
        if first <= last && last < n_steps {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "{what} interval [{first}, {last}] invalid for {n_steps} steps"
            )))
        }
    };
    let check_lifetime = |life: &Lifetime, what: &str| {
        check_tensor(life.storage, what)?;
        check_interval(life.first, life.last, what)
    };

    for (si, step) in plan.steps.iter().enumerate() {
        if step.write_names.len() != step.writes.len() {
            return Err(Error::invalid(format!(
                "step {si} write_names length {} does not match writes length {}",
                step.write_names.len(),
                step.writes.len()
            )));
        }
        for &id in step
            .reads
            .iter()
            .chain(&step.writes)
            .chain(&step.data_reads)
            .chain(&step.fills)
        {
            check_tensor(id, "step operand")?;
        }
        if step.kind != "exchange" {
            if step.collective.is_some() || !step.replica_groups.is_empty() || step.overlaps_compute {
                return Err(Error::invalid(format!(
                    "non-exchange step {si} ({}) cannot carry collective metadata",
                    step.kind
                )));
            }
        } else {
            if let Some(c) = step.collective
                && collective_kind(c).is_none()
            {
                return Err(Error::invalid(format!("unknown collective kind {c:?} on step {si}")));
            }
            let mut seen = std::collections::HashSet::new();
            for group in &step.replica_groups {
                if group.is_empty() {
                    return Err(Error::invalid(format!("step {si} has an empty replica_group")));
                }
                for &rank in group {
                    if !seen.insert(rank) {
                        return Err(Error::invalid(format!(
                            "step {si} replica_groups repeats partition id {rank}"
                        )));
                    }
                }
            }
        }
    }

    for (ti, tensor) in plan.tensors.iter().enumerate() {
        check_tensor(tensor.storage, "tensor storage")?;
        if let Some((first, last)) = tensor.used {
            check_interval(first, last, &format!("tensor {ti} used"))?;
        }
        for life in &tensor.lifetimes {
            check_lifetime(life, "tensor lifetime")?;
        }
    }

    for (li, lp) in plan.loops.iter().enumerate() {
        if lp.start >= lp.end || lp.end >= n_steps {
            return Err(Error::invalid(format!(
                "loop {li} span [{}, {}] invalid for {n_steps} steps",
                lp.start, lp.end
            )));
        }
        if plan.steps[lp.start].kind != "loop_start" || plan.steps[lp.end].kind != "loop_end" {
            return Err(Error::invalid(format!(
                "loop {li} endpoints ({}, {}) are not loop_start/loop_end",
                plan.steps[lp.start].kind, plan.steps[lp.end].kind
            )));
        }
        if lp.stacked.len() != lp.stack_lifetimes.len() {
            return Err(Error::invalid(format!(
                "loop {li} stacked length {} does not match stack_lifetimes length {}",
                lp.stacked.len(),
                lp.stack_lifetimes.len()
            )));
        }
        for (&slot, life) in lp.stacked.iter().zip(&lp.stack_lifetimes) {
            check_tensor(slot, "loop stacked")?;
            check_lifetime(life, "loop stack_lifetime")?;
            if life.storage != slot || life.first > lp.start || life.last < lp.end {
                return Err(Error::invalid(format!(
                    "loop {li} stack lifetime {:?} does not match stacked slot {slot} spanning [{}, {}]",
                    (life.storage, life.first, life.last),
                    lp.start,
                    lp.end
                )));
            }
        }
    }
    Ok(())
}

/// `plan` as JSON, its steps and tensors by their numbers.
pub fn json(plan: &Plan) -> String {
    let list = |items: Vec<String>| items.join(", ");
    let steps = plan.steps.iter().map(|step| {
        let Said {
            kind, reads, writes, data_reads, fills, write_names,
            collective, replica_groups, overlaps_compute,
        } = step;
        let name = step.name().map_or_else(|| "null".to_owned(), quoted);
        let names = list(write_names.iter().map(|n| n.as_deref().map_or_else(|| "null".to_owned(), quoted)).collect());
        let collective = collective.map_or_else(|| "null".to_owned(), quoted);
        format!(
            "{{\"kind\": \"{kind}\", \"reads\": {reads:?}, \"writes\": {writes:?}, \
             \"data_reads\": {data_reads:?}, \"fills\": {fills:?}, \"name\": {name}, \"write_names\": [{names}], \
             \"collective\": {collective}, \"replica_groups\": {replica_groups:?}, \"overlaps_compute\": {overlaps_compute}}}"
        )
    });
    let lifetimes = |all: &[Lifetime]| {
        list(
            all.iter()
                .map(|v| {
                    let Lifetime { storage, first, last, origin, complete } = v;
                    format!(
                        "{{\"storage\": {storage}, \"first\": {first}, \"last\": {last}, \"complete\": {complete}, {}}}",
                        provenance(origin)
                    )
                })
                .collect(),
        )
    };
    let tensors = plan.tensors.iter().map(|held| {
        let Held { storage, memory_space, in_workspace, bytes, shape, dtype, kind, number, used, origin, lifetimes: spans } =
            held;
        let memory_space = memory_space.name();
        let (first, last) = (used.map(|(first, _)| first), used.map(|(_, last)| last));
        format!(
            "{{\"bytes\": {bytes}, \"shape\": {shape:?}, \"dtype\": \"{dtype}\", \"kind\": \"{kind}\", \"number\": {}, \
             \"first\": {}, \"last\": {}, {}, \"storage\": {storage}, \"memory_space\": \"{memory_space}\", \
             \"in_workspace\": {in_workspace}, \"lifetimes\": [{}]}}",
            or_null(*number),
            or_null(first),
            or_null(last),
            provenance(origin),
            lifetimes(spans),
        )
    });
    let loops = plan.loops.iter().map(|Looped { start, end, trip_count, stacked, stack_lifetimes }| {
        let trip = trip_count.map_or_else(|| "null".to_owned(), |n| n.to_string());
        format!(
            "{{\"start\": {start}, \"end\": {end}, \"trip_count\": {trip}, \"stacked\": {stacked:?}, \"stack_lifetimes\": [{}]}}",
            lifetimes(stack_lifetimes)
        )
    });
    format!(
        "{{\"format\": {}, \"temporary_bytes\": {}, \"steps\": [{}], \"tensors\": [{}], \"loops\": [{}]}}",
        plan.format,
        plan.temporary_bytes,
        list(steps.collect()),
        list(tensors.collect()),
        list(loops.collect()),
    )
}

fn provenance(origin: &Origin) -> String {
    let Origin { name, names, .. } = origin;
    let source = format_source(origin);
    format!(
        "\"name\": {}, \"source\": {}, \"names\": [{}]",
        name.as_deref().map_or_else(|| "null".to_owned(), quoted),
        source.as_deref().map_or_else(|| "null".to_owned(), quoted),
        names.iter().map(|name| quoted(name)).collect::<Vec<_>>().join(", "),
    )
}

fn or_null(number: Option<usize>) -> String {
    number.map_or_else(|| "null".to_owned(), |number| number.to_string())
}

/// `text` as a JSON string.
fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for each in text.chars() {
        match each {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            each if u32::from(each) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(each))),
            each => out.push(each),
        }
    }
    out.push('"');
    out
}

/// XLA's name of `element`, its `PrimitiveType` in lower case, as Dew names types.
fn xla_name(element: Element) -> String {
    let name = element.name();
    match element {
        Element::Pred => "pred".to_owned(),
        Element::C64 => "c64".to_owned(),
        Element::C128 => "c128".to_owned(),
        _ => match (name.strip_prefix("ui"), name.strip_prefix('i')) {
            (Some(bits), _) => format!("u{bits}"),
            (None, Some(bits)) => format!("s{bits}"),
            _ => name.to_lowercase(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::{Target, compile};
    use crate::exchange::Exchange;
    use crate::fuse::tests::Maker;
    use crate::options::Options;
    use crate::program::{Binary, Compare, Dot, Unary};

    #[test]
    fn report_codec_round_trips_empty_and_rich_plans_and_rejects_bad_format() {
        let empty = Plan {
            format: FORMAT,
            temporary_bytes: 0,
            steps: Vec::new(),
            tensors: Vec::new(),
            loops: Vec::new(),
        };
        let empty_enc = encode_report(&empty);
        assert_eq!(decode_report(&empty_enc).unwrap(), empty);
        assert_eq!(
            json(&empty),
            format!("{{\"format\": {FORMAT}, \"temporary_bytes\": 0, \"steps\": [], \"tensors\": [], \"loops\": []}}")
        );

        let origin = Origin {
            name: Some("jit(step)/scan/dot".into()),
            source: Some(("model.py".into(), 42)),
            names: vec!["residual".into(), "attn".into()],
        };
        let life = Lifetime { storage: 2, first: 0, last: 4, origin: origin.clone(), complete: true };
        let rich = Plan {
            format: FORMAT,
            temporary_bytes: 65536,
            steps: vec![
                Said {
                    kind: "loop_start",
                    reads: vec![0],
                    writes: vec![],
                    data_reads: vec![],
                    fills: vec![],
                    write_names: vec![],
                    ..Said::default()
                },
                Said {
                    kind: "library",
                    reads: vec![0, 1],
                    writes: vec![2],
                    data_reads: vec![0],
                    fills: vec![1],
                    write_names: vec![Some("jit(step)/scan/dot".into())],
                    ..Said::default()
                },
                Said {
                    kind: "exchange",
                    reads: vec![2],
                    writes: vec![2],
                    data_reads: vec![2],
                    fills: vec![],
                    write_names: vec![None],
                    collective: Some("all_reduce"),
                    replica_groups: vec![vec![0, 1], vec![2, 3]],
                    overlaps_compute: true,
                },
                Said {
                    kind: "loop_end",
                    reads: vec![],
                    writes: vec![2],
                    data_reads: vec![],
                    fills: vec![],
                    write_names: vec![None],
                    ..Said::default()
                },
                Said {
                    kind: "kernel",
                    reads: vec![2],
                    writes: vec![1],
                    data_reads: vec![2],
                    fills: vec![],
                    write_names: vec![Some("jit(step)/out".into())],
                    ..Said::default()
                },
            ],
            tensors: vec![
                Held {
                    storage: 0,
                    memory_space: Space::PinnedHost,
                    in_workspace: false,
                    bytes: 4096,
                    shape: vec![32, 32],
                    dtype: "f32".into(),
                    kind: "parameter",
                    number: Some(0),
                    used: Some((0, 1)),
                    origin: Origin::default(),
                    lifetimes: vec![],
                },
                Held {
                    storage: 1,
                    memory_space: Space::Device,
                    in_workspace: false,
                    bytes: 8192,
                    shape: vec![4, 32, 32],
                    dtype: "bf16".into(),
                    kind: "output",
                    number: Some(0),
                    used: Some((1, 4)),
                    origin: Origin::default(),
                    lifetimes: vec![],
                },
                Held {
                    storage: 2,
                    memory_space: Space::Device,
                    in_workspace: true,
                    bytes: 8192,
                    shape: vec![4, 32, 32],
                    dtype: "bf16".into(),
                    kind: "temporary",
                    number: None,
                    used: Some((0, 4)),
                    origin: origin.clone(),
                    lifetimes: vec![life.clone()],
                },
            ],
            loops: vec![Looped {
                start: 0,
                end: 3,
                trip_count: Some(8),
                stacked: vec![2],
                stack_lifetimes: vec![life],
            }],
        };
        let encoded = encode_report(&rich);
        let decoded = decode_report(&encoded).unwrap();
        assert_eq!(decoded, rich);
        assert_eq!(json(&decoded), json(&rich));

        // Legacy FORMAT 1 inline reports decode cleanly with FORMAT 2 metadata unknown, and
        // re-encoding upgrades cleanly to current FORMAT 2 wire bytes.
        let v1_raw = encode_report_bytes_for(&rich, 1);
        let v1_b64 = rime_xla::compile::encode_base64_standard(&v1_raw);
        let v1_decoded = decode_report(&v1_b64).expect("legacy FORMAT 1 report must decode");
        assert_eq!(v1_decoded.format, 1);
        assert_eq!(v1_decoded.temporary_bytes, rich.temporary_bytes);
        assert_eq!(v1_decoded.tensors, rich.tensors);
        assert_eq!(v1_decoded.steps.len(), rich.steps.len());
        for step in &v1_decoded.steps {
            assert_eq!(step.collective, None);
            assert!(step.replica_groups.is_empty());
            assert!(!step.overlaps_compute);
        }
        assert_eq!(v1_decoded.loops.len(), 1);
        assert_eq!(v1_decoded.loops[0].trip_count, None);
        assert_eq!(v1_decoded.loops[0].stacked, rich.loops[0].stacked);
        let upgraded = decode_report(&encode_report(&v1_decoded)).expect("re-encoded FORMAT 1 plan decodes as FORMAT 2");
        assert_eq!(upgraded.format, FORMAT);
        assert_eq!(upgraded.tensors, v1_decoded.tensors);

        // Wrong format versions (0 and FORMAT + 1) are refused explicitly in both decoding and validation.
        for bad_ver in [0u32, FORMAT + 1] {
            let mut raw_bad = encode_report_bytes(&rich);
            raw_bad[4..8].copy_from_slice(&bad_ver.to_le_bytes());
            let err = decode_report_bytes(&raw_bad).unwrap_err();
            assert!(err.message.contains("unsupported memory plan report format"), "got: {}", err.message);
            assert!(validate_plan(&Plan { format: bad_ver, ..rich.clone() }).is_err());
        }

        // Structurally invalid references, intervals, paired lengths, loop markers, and collective metadata are refused.
        let mut bad_tensor_ref = rich.clone();
        bad_tensor_ref.steps[1].reads.push(99);
        assert!(decode_report(&encode_report(&bad_tensor_ref)).is_err());

        let mut bad_storage = rich.clone();
        bad_storage.tensors[2].storage = 99;
        assert!(decode_report(&encode_report(&bad_storage)).is_err());

        let mut bad_interval = rich.clone();
        bad_interval.tensors[2].used = Some((4, 1));
        assert!(decode_report(&encode_report(&bad_interval)).is_err());

        let mut bad_step_oob = rich.clone();
        bad_step_oob.tensors[2].lifetimes[0].last = 5;
        assert!(decode_report(&encode_report(&bad_step_oob)).is_err());

        let mut bad_write_names = rich.clone();
        bad_write_names.steps[1].write_names.clear();
        assert!(decode_report(&encode_report(&bad_write_names)).is_err());

        let mut bad_loop_marker = rich.clone();
        bad_loop_marker.loops[0].end = 4;
        assert!(decode_report(&encode_report(&bad_loop_marker)).is_err());

        let mut bad_loop_pair = rich.clone();
        bad_loop_pair.loops[0].stack_lifetimes.clear();
        assert!(decode_report(&encode_report(&bad_loop_pair)).is_err());

        let mut bad_non_exchange_coll = rich.clone();
        bad_non_exchange_coll.steps[1].collective = Some("all_gather");
        assert!(validate_plan(&bad_non_exchange_coll).is_err());

        let mut bad_non_exchange_overlap = rich.clone();
        bad_non_exchange_overlap.steps[1].overlaps_compute = true;
        assert!(validate_plan(&bad_non_exchange_overlap).is_err());

        let mut bad_empty_group = rich.clone();
        bad_empty_group.steps[2].replica_groups.push(Vec::new());
        assert!(validate_plan(&bad_empty_group).is_err());

        let mut bad_dup_rank = rich.clone();
        bad_dup_rank.steps[2].replica_groups = vec![vec![0, 1], vec![1, 2]];
        assert!(validate_plan(&bad_dup_rank).is_err());

        // Truncated / non-base64 / bad-magic payloads are refused.
        assert!(decode_report("not!base64").is_err());
        assert!(decode_report(&rime_xla::compile::encode_base64_standard(b"BAD!1234")).is_err());

        // `parse_source` / `step_kind` / `collective_kind` / `tensor_kind` / `validate_plan` format gate.
        for (file, line) in [("dir/file.py", 42), ("C:\\a\\b.py", 7), ("", 42)] {
            let origin = Origin { name: None, source: Some((file.into(), line)), names: Vec::new() };
            let formatted = format_source(&origin).unwrap();
            assert_eq!(parse_source(&formatted).unwrap(), (file.into(), line));
        }
        assert!(parse_source("no_colon").is_err());
        assert!(parse_source("file.py:abc").is_err());
        assert_eq!(step_kind("loop_start"), Some("loop_start"));
        assert_eq!(step_kind("unknown"), None);
        assert_eq!(collective_kind("all_gather"), Some("all_gather"));
        assert_eq!(collective_kind("ragged_all_to_all"), Some("ragged_all_to_all"));
        assert_eq!(collective_kind("unknown"), None);
        assert!(!step_reads_data("barrier") && !step_reads_data("loop_start") && !step_reads_data("loop_end"));
        assert!(step_reads_data("kernel"));
        assert_eq!(tensor_kind("temporary"), Some("temporary"));
        assert_eq!(tensor_kind("unknown"), None);
    }

    #[test]
    fn multi_device_plan_exposes_collectives_groups_overlap_and_loop_trip_counts() {
        let dev4 = Target::cuda_offline("h100", &[("num_devices".into(), crate::Value::Integer(4))])
            .expect("offline 4xH100 target");
        let dev2_nvlink = Target::cuda_offline("h100", &[("num_devices".into(), crate::Value::Integer(2))])
            .expect("offline 2xH100 target");
        let dev2_remote = Target::cuda_offline(
            "h100",
            &[("num_devices".into(), crate::Value::Integer(2)), ("peers".into(), crate::Value::Bool(false))],
        )
        .expect("offline 2xH100 cross-node target");
        let host4 = Target { devices: vec![0, 1, 2, 3], ..Target::default() };
        let dot2 = Dot { batch: Vec::new(), contract: vec![(1, 0)], accumulator: None, tf32: false };

        let build_spmd = |seed: u64,
                          n: u32,
                          in_shapes: &[(Element, &[u64])],
                          fill: &dyn Fn(&mut Maker, &[Value]) -> Vec<Value>|
         -> Program {
            let mut m = Maker::new(seed);
            let params: Vec<Value> = in_shapes.iter().map(|&(e, d)| m.param(e, d)).collect();
            let outs = fill(&mut m, &params);
            let mut prog = m.returns(&outs);
            prog.partitions = n;
            prog
        };

        // 1. Overlapped AllGather (4 devices, groups [[0, 1], [2, 3]]) in a diamond with an
        //    independent GEMM (`y_dot = y @ w`, `out = y_dot @ ag`, so `y_dot` must precede `out`
        //    while remaining independent of `ag`): CUDA reports `overlaps_compute = true`; Host `false`.
        let prog_overlap = build_spmd(
            213281,
            4,
            &[(Element::F32, &[16, 32]), (Element::F32, &[32, 32]), (Element::F32, &[32, 32])],
            &|m, args| {
                let ag = m.op(
                    0,
                    Op::Exchange(Exchange { kind: ExchangeKind::AllGather { dim: 0 }, groups: vec![vec![0, 1], vec![2, 3]] }),
                    &[args[0]],
                    (Element::F32, &[32, 32]),
                );
                let y_dot = m.op(0, Op::Dot(dot2.clone()), &[args[1], args[2]], (Element::F32, &[32, 32]));
                let out = m.op(0, Op::Dot(dot2.clone()), &[y_dot, ag], (Element::F32, &[32, 32]));
                vec![out]
            },
        );
        let opts4 = Options { partitions: 4, ..Options::default() };
        let plan_ov_dev = of(&compile(prog_overlap.clone(), &opts4, &dev4).expect("compile overlapped 4xH100"));
        assert_eq!(decode_report(&encode_report(&plan_ov_dev)).unwrap(), plan_ov_dev);
        let ag_dev = plan_ov_dev
            .steps
            .iter()
            .find(|s| s.kind == "exchange")
            .expect("overlapped plan must contain exchange step");
        assert_eq!(ag_dev.collective, Some("all_gather"));
        assert_eq!(ag_dev.replica_groups, vec![vec![0, 1], vec![2, 3]]);
        assert!(ag_dev.overlaps_compute, "AllGather beside independent GEMM must report overlaps_compute=true");

        let plan_ov_host = of(&compile(prog_overlap, &opts4, &host4).expect("compile overlapped Host"));
        let ag_host = plan_ov_host.steps.iter().find(|s| s.kind == "exchange").expect("host exchange");
        assert_eq!(ag_host.collective, Some("all_gather"));
        assert_eq!(ag_host.replica_groups, vec![vec![0, 1], vec![2, 3]]);
        assert!(!ag_host.overlaps_compute, "Host backend must report overlaps_compute=false");

        // 2. Serialized Launch -> AllReduce([[0, 2], [1, 3]]) -> Launch: `overlaps_compute = false`.
        let prog_serial = build_spmd(213282, 4, &[(Element::F32, &[8, 8])], &|m, args| {
            let pre = m.op(0, Op::Unary(Unary::Exp), &[args[0]], (Element::F32, &[8, 8]));
            let ar = m.op(
                0,
                Op::Exchange(Exchange { kind: ExchangeKind::AllReduce(Binary::Add), groups: vec![vec![0, 2], vec![1, 3]] }),
                &[pre],
                (Element::F32, &[8, 8]),
            );
            let post = m.op(0, Op::Binary(Binary::Multiply), &[ar, ar], (Element::F32, &[8, 8]));
            vec![post]
        });
        let plan_ser = of(&compile(prog_serial, &opts4, &dev4).expect("compile serialized 4xH100"));
        let ar_step = plan_ser.steps.iter().find(|s| s.kind == "exchange").expect("serialized exchange");
        assert_eq!(ar_step.collective, Some("all_reduce"));
        assert_eq!(ar_step.replica_groups, vec![vec![0, 2], vec![1, 3]]);
        assert!(!ar_step.overlaps_compute, "strictly serialized AllReduce must report overlaps_compute=false");

        // 3. Remaining collective kinds on 2xH100: reduce_scatter, all_to_all, collective_permute,
        //    NVLink ragged_all_to_all, and cross-node ragged_all_to_all (all_gather + all_to_all + local kernel).
        let opts2 = Options { partitions: 2, ..Options::default() };
        let prog_multi_coll = build_spmd(213283, 2, &[(Element::F32, &[4, 8])], &|m, args| {
            let rs = m.op(
                0,
                Op::Exchange(Exchange {
                    kind: ExchangeKind::ReduceScatter { by: Binary::Add, dim: 0 },
                    groups: vec![vec![0, 1]],
                }),
                &[args[0]],
                (Element::F32, &[2, 8]),
            );
            let a2a = m.op(
                0,
                Op::Exchange(Exchange {
                    kind: ExchangeKind::AllToAll { split: 1, concat: 0 },
                    groups: vec![vec![0, 1]],
                }),
                &[rs],
                (Element::F32, &[4, 4]),
            );
            let cp = m.op(
                0,
                Op::Exchange(Exchange {
                    kind: ExchangeKind::Permute(vec![(0, 1), (1, 0)]),
                    groups: vec![vec![0, 1]],
                }),
                &[a2a],
                (Element::F32, &[4, 4]),
            );
            let out = m.op(0, Op::Reshape, &[cp], (Element::F32, &[2, 8]));
            vec![out]
        });
        let plan_multi = of(&compile(prog_multi_coll, &opts2, &dev2_nvlink).expect("compile multi-collective"));
        let colls: Vec<(&str, Vec<Vec<u32>>)> = plan_multi
            .steps
            .iter()
            .filter(|s| s.kind == "exchange")
            .map(|s| (s.collective.expect("every exchange carries collective"), s.replica_groups.clone()))
            .collect();
        assert_eq!(
            colls,
            vec![
                ("reduce_scatter", vec![vec![0, 1]]),
                ("all_to_all", vec![vec![0, 1]]),
                ("collective_permute", vec![vec![0, 1]]),
            ]
        );

        let prog_ragged = build_spmd(
            213284,
            2,
            &[
                (Element::S32, &[4, 4]),
                (Element::S32, &[4, 4]),
                (Element::S32, &[2]),
                (Element::S32, &[2]),
                (Element::S32, &[2]),
                (Element::S32, &[2]),
            ],
            &|m, args| {
                let r = m.op(
                    0,
                    Op::Exchange(Exchange { kind: ExchangeKind::RaggedAllToAll, groups: vec![vec![0, 1]] }),
                    args,
                    (Element::S32, &[4, 4]),
                );
                vec![r]
            },
        );
        let plan_rag_nvlink = of(&compile(prog_ragged.clone(), &opts2, &dev2_nvlink).expect("compile NVLink ragged"));
        let rag_nv_colls: Vec<Option<&str>> = plan_rag_nvlink
            .steps
            .iter()
            .filter(|s| s.kind == "exchange")
            .map(|s| s.collective)
            .collect();
        assert_eq!(rag_nv_colls, vec![Some("ragged_all_to_all")]);

        let plan_rag_remote = of(&compile(prog_ragged, &opts2, &dev2_remote).expect("compile cross-node ragged"));
        let mut rag_rem_colls: Vec<Option<&str>> = plan_rag_remote
            .steps
            .iter()
            .filter(|s| s.kind == "exchange")
            .map(|s| s.collective)
            .collect();
        rag_rem_colls.sort();
        assert_eq!(rag_rem_colls, vec![Some("all_gather"), Some("all_to_all")]);
        assert!(
            plan_rag_remote.steps.iter().any(|s| s.kind == "kernel"),
            "cross-node Action::Land must emit as local kernel step, not untyped exchange"
        );

        fn add_while<F>(
            m: &mut Maker,
            state: &[Value],
            limit: Result<i64, Value>,
            step_body: F,
        ) -> Vec<Value>
        where
            F: FnOnce(&mut Maker, usize, &[Value]) -> Vec<Value>,
        {
            let cond = m.body(state);
            let ci = m.program.bodies[cond].args[0];
            let lim = match limit {
                Ok(n) => m.splat(cond, Element::S32, &[], n),
                Err(v) => v,
            };
            let more = m.op(cond, Op::Compare(Compare::Lt), &[ci, lim], (Element::Pred, &[]));
            m.program.bodies[cond].results = vec![more];
            let turn = m.body(state);
            let args = m.program.bodies[turn].args.clone();
            let one = m.splat(turn, Element::S32, &[], 1);
            let ni = m.op(turn, Op::Binary(Binary::Add), &[args[0], one], (Element::S32, &[]));
            let mut next = vec![ni];
            next.extend(step_body(m, turn, &args[1..]));
            m.program.bodies[turn].results = next;
            let outs: Vec<Value> = state.iter().map(|&v| m.like(v)).collect();
            m.node(0, Op::While { condition: cond, body: turn }, state, outs.clone());
            outs
        }

        // 4. Loop trip_count + nested child-frame overlap: static counted `While` (`Some(4)`)
        //    containing an overlapped AllGather beside independent compute, dynamic `While` (`None`),
        //    and `Case` (`None`).
        let prog_loop_ov = build_spmd(
            213285,
            2,
            &[(Element::F32, &[16, 32]), (Element::F32, &[32, 32]), (Element::F32, &[32, 32])],
            &|m, args| {
                let i0 = m.splat(0, Element::S32, &[], 0);
                let w = args[2];
                let outs = add_while(m, &[i0, args[0], args[1]], Ok(4), |m, turn, st| {
                    let ag = m.op(
                        turn,
                        Op::Exchange(Exchange { kind: ExchangeKind::AllGather { dim: 0 }, groups: vec![vec![0, 1]] }),
                        &[st[0]],
                        (Element::F32, &[32, 32]),
                    );
                    let y_dot = m.op(turn, Op::Dot(dot2.clone()), &[st[1], w], (Element::F32, &[32, 32]));
                    let ny = m.op(turn, Op::Dot(dot2.clone()), &[y_dot, ag], (Element::F32, &[32, 32]));
                    let nx = m.op(
                        turn,
                        Op::Slice { start: vec![0, 0], stride: vec![1, 1] },
                        &[ny],
                        (Element::F32, &[16, 32]),
                    );
                    vec![nx, ny]
                });
                vec![outs[1], outs[2]]
            },
        );
        let plan_counted = of(&compile(prog_loop_ov, &opts2, &dev2_nvlink).expect("compile counted overlapped while"));
        assert_eq!(decode_report(&encode_report(&plan_counted)).unwrap(), plan_counted);
        assert!(
            plan_counted.loops.iter().any(|l| l.trip_count == Some(4)),
            "counted 4-trip while loop must expose trip_count=Some(4), got {:?}",
            plan_counted.loops
        );
        let inner_ag = plan_counted
            .steps
            .iter()
            .find(|s| s.kind == "exchange")
            .expect("counted loop must contain AllGather");
        assert_eq!(inner_ag.collective, Some("all_gather"));
        assert!(inner_ag.overlaps_compute, "in-loop AllGather beside independent GEMM must report overlaps_compute=true");

        // Dynamic `Until::Zero` loop + conditional `Case` expose `trip_count = None`.
        let dev1 = Target::cuda_offline("h100", &[]).expect("offline 1xH100");
        let opts1 = Options::default();
        let mut md = Maker::new(213286);
        let x = md.param(Element::F32, &[16]);
        let lim_param = md.param(Element::S32, &[]);
        let i0 = md.splat(0, Element::S32, &[], 0);
        let d_outs = add_while(&mut md, &[i0, x], Err(lim_param), |m, turn, st| {
            vec![m.op(turn, Op::Unary(Unary::Exp), &[st[0]], (Element::F32, &[16]))]
        });
        let plan_dynamic = of(&compile(md.returns(&[d_outs[1]]), &opts1, &dev1).expect("compile dynamic while"));
        assert_eq!(decode_report(&encode_report(&plan_dynamic)).unwrap(), plan_dynamic);
        assert!(
            !plan_dynamic.loops.is_empty() && plan_dynamic.loops.iter().all(|l| l.trip_count.is_none()),
            "dynamic while loop must expose trip_count=None, got {:?}",
            plan_dynamic.loops
        );

        let mut mc = Maker::new(213287);
        let idx = mc.param(Element::S32, &[]);
        let x = mc.param(Element::F32, &[16]);
        let b0 = mc.body(&[]);
        let y0 = mc.op(b0, Op::Unary(Unary::Exp), &[x], (Element::F32, &[16]));
        mc.program.bodies[b0].results = vec![y0];
        let b1 = mc.body(&[]);
        let y1 = mc.op(b1, Op::Unary(Unary::Negate), &[x], (Element::F32, &[16]));
        mc.program.bodies[b1].results = vec![y1];
        let chosen = mc.op(0, Op::Case { bodies: vec![b0, b1] }, &[idx], (Element::F32, &[16]));
        let plan_case = of(&compile(mc.returns(&[chosen]), &opts1, &dev1).expect("compile case"));
        assert!(
            !plan_case.loops.is_empty() && plan_case.loops.iter().all(|l| l.trip_count.is_none()),
            "conditional Case arms must expose trip_count=None, got {:?}",
            plan_case.loops
        );
    }
}
