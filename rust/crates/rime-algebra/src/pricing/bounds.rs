//! Exact work accumulation, directed-downward MILP lower bounds, and monotone branch-and-bound
//! evaluators shared by `RegionPriceSpec` and `ChunkPriceSpec`.

use rime_facts::FactsError;
use rime_facts::catalog::TargetSpec;
use rime_facts::exact::ExactSum;
use rime_facts::work::{
    Chain, PricedTarget, Rates, ScalarWork, UnitSeconds, Work, by_buffer_add, chained,
    grouped_for_flags, parallel_chains, path, step_latency, units_seconds_scalars,
};

use crate::validate::choice::calibrated_pair;
use super::{ChunkPriceSpec, PriceSchedule, RegionPriceSpec};
use crate::extract::{ExactCost, ExtractGraph, Level, MultiLevelCost, UNCHOSEN, exactly, whole_value};

/// Order-independent exact `Work` + `extra` accumulator built on `ExactSum`.
///
/// Guarantees exact summation of arbitrary integer or floating counts across chosen DAG nodes
/// regardless of traversal order, and strict subset monotonicity (`A ⊆ B => work(A) <= work(B)`)
/// for branch-and-bound pruning.
#[derive(Debug, Clone, Default)]
pub struct ExactWorkSum {
    scalars: ScalarWorkSum,
    device_reads: Vec<f64>,
    span: f64,
    chains: Vec<rime_facts::work::Chain>,
}

impl ExactWorkSum {
    /// Adds `w` and `extra`: `UnrepresentableChains` where the chains together are no list.
    pub fn add(&mut self, w: &Work, extra: f64) -> Result<(), FactsError> {
        self.scalars.add(w, extra);
        if !w.device_reads.is_empty() {
            self.device_reads = by_buffer_add(&self.device_reads, &w.device_reads);
        }
        if w.span > self.span {
            self.span = w.span;
        }
        if !w.chains.is_empty() {
            self.chains = parallel_chains(&self.chains, &w.chains)?;
        }
        Ok(())
    }

    /// The summed work, and the extras' exact sum.
    pub fn finish(self) -> (Work, ExactSum) {
        let (mut work, extra) = self.scalars.finish();
        work.span = self.span;
        work.device_reads = self.device_reads;
        work.chains = self.chains;
        (work, extra)
    }
}

/// One column layout for both the choice checker and the incremental evaluator.
/// The final column is also retained unrounded for lexicographic comparison.
#[derive(Debug, Clone, Default)]
pub(super) struct ScalarWorkSum([ExactSum; super::WORK_CHOICE_SUM_WIDTH]);

impl ScalarWorkSum {
    fn reset(&mut self) {
        for col in &mut self.0 {
            col.reset();
        }
    }

    pub(super) fn add(&mut self, w: &Work, extra: f64) {
        for (col, amount) in self.0.iter_mut().zip(super::work_choice_sums(w, extra)) {
            col.add(amount);
        }
    }

    pub(super) fn finish(&self) -> (Work, ExactSum) {
        let sums: [f64; super::WORK_CHOICE_SUM_WIDTH] =
            std::array::from_fn(|i| self.0[i].finish());
        (super::work_from_choice_sums(&sums, 0.0).0, self.0[sums.len() - 1])
    }
}

/// Reusable allocation-free exact scalar `Work` + `extra` accumulator, with the widest span and the
/// slowest chain.
#[derive(Debug, Clone, Default)]
struct ExactWorkAcc {
    scalars: ScalarWorkSum,
    span: f64,
    max_chain_secs: f64,
}

impl ExactWorkAcc {
    #[inline]
    fn reset(&mut self) {
        self.scalars.reset();
        self.span = 0.0;
        self.max_chain_secs = 0.0;
    }

    #[inline]
    fn add_work(&mut self, w: &Work, extra: f64, chain_secs: f64, min_span_one: bool, track_span: bool) {
        self.scalars.add(w, extra);
        if track_span {
            let s = if min_span_one && w.span < 1.0 { 1.0 } else { w.span };
            if s > self.span {
                self.span = s;
            }
        }
        if chain_secs.is_nan() || chain_secs > self.max_chain_secs {
            self.max_chain_secs = chain_secs;
        }
    }

    #[inline]
    fn finish_scalars(&mut self) -> (ScalarWork, f64, f64, ExactSum) {
        let (sw, extra) = self.scalars.finish();
        (sw.scalars(), self.span, self.max_chain_secs, extra)
    }
}

/// Checks whether one latency `Chain` lies in the monotone domain (all scalar counters finite
/// non-negative; its stages are at least one by type) where `B.outlasts(A) => waited(B) >= waited(A)` for all finite
/// non-negative target latencies, so `chained(parallel_chains(S)) == max_{c in S} waited(c)`.
pub fn chain_is_monotone_and_certifiable(c: &Chain) -> bool {
    let nonneg_finite = |v: f64| v.is_finite() && v >= 0.0;
    nonneg_finite(c.span)
        && nonneg_finite(c.products)
        && nonneg_finite(c.columns)
        && nonneg_finite(c.mma_products)
        && nonneg_finite(c.mma_columns)
        && nonneg_finite(c.fences)
        && nonneg_finite(c.fence_bytes)
        && nonneg_finite(c.barriers)
        && nonneg_finite(c.copies)
        && nonneg_finite(c.copy_bytes)
        && nonneg_finite(c.whole_copies)
        && nonneg_finite(c.whole_copy_bytes)
        && nonneg_finite(c.stores)
        && nonneg_finite(c.store_bytes)
        && nonneg_finite(c.reduced_stores)
        && nonneg_finite(c.reduced_store_bytes)
        && nonneg_finite(c.exposed)
        && nonneg_finite(c.seconds)
}

/// Checks whether every chain latency coefficient of `target` is finite and non-negative so
/// `Chain::outlasts` preserves `Latencies::waited` ordering without `0 * +inf = NaN` or inversion.
pub fn latencies_are_finite_nonneg(target: &TargetSpec) -> bool {
    let ok = |v: f64| v.is_finite() && v >= 0.0;
    let ok_pair = |opt: Option<(f64, f64)>| opt.is_none_or(|(a, b)| ok(a) && ok(b));
    target.kernel_step_seconds().is_none_or(ok)
        && ok_pair(target.product_latency())
        && ok_pair(target.mma_latency())
        && ok_pair(target.fence_latency())
        && ok_pair(target.store_latency())
        && ok_pair(target.store_reduce_latency())
        && target.barrier_seconds().is_none_or(ok)
        && ok_pair(target.copy_latency())
}

#[inline]
fn eval_canonical_chains_secs(target: &TargetSpec, chains: &mut Vec<Chain>) -> f64 {
    if chains.is_empty() {
        return 0.0;
    }
    let taken = std::mem::take(chains);
    let tmp = Work {
        chains: taken,
        ..Work::default()
    };
    let secs = chained(&tmp, target);
    *chains = tmp.chains;
    chains.clear();
    secs
}

/// Checks whether a single `Work` + `extra` entry has strictly non-negative, finite scalar
/// counters and zero `issue_excess` subtraction, independent of latency `Chain` entries (which
/// are only priced under `PriceSchedule::Walk`).
pub fn scalar_work_is_monotone_and_certifiable(w: &Work, extra: f64) -> bool {
    let nonneg_finite = |v: f64| v.is_finite() && v >= 0.0;
    if extra.is_nan() || extra < 0.0 {
        return false;
    }
    if w.issue_excess != 0.0 {
        return false;
    }
    nonneg_finite(w.flops)
        && nonneg_finite(w.operations)
        && nonneg_finite(w.exponentials)
        && nonneg_finite(w.conversions)
        && nonneg_finite(w.device_bytes)
        && nonneg_finite(w.l2_bytes)
        && nonneg_finite(w.compulsory_l2_bytes)
        && nonneg_finite(w.shared_bytes)
        && nonneg_finite(w.tf32_flops)
        && nonneg_finite(w.span)
        && nonneg_finite(w.fp8_flops)
        && nonneg_finite(w.nvfp4_flops)
        && nonneg_finite(w.nvfp4_k96_flops)
        && nonneg_finite(w.kernels)
        && nonneg_finite(w.kept_bytes)
        && nonneg_finite(w.integer_operations)
        && nonneg_finite(w.integer_multiply_adds)
        && nonneg_finite(w.fused_multiply_adds)
        && nonneg_finite(w.shuffles)
        && nonneg_finite(w.global_reductions)
        && nonneg_finite(w.partial_reductions)
        && nonneg_finite(w.whole_reductions)
        && nonneg_finite(w.pair_reductions)
        && nonneg_finite(w.bulk_reductions)
        && nonneg_finite(w.control)
}

/// Precomputed hardware schedule parameters shared across zero-allocation B&B candidate evaluations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedObjective {
    scale: f64,
    schedule: PriceSchedule,
    at: Rates,
    fixed_seconds: f64,
    step_lat: Option<f64>,
    is_tpu: bool,
    l2_shares_reductions: bool,
    /// Whether the fixed and step seconds are finite and non-negative (every rate is positive).
    seconds_monotone: bool,
}

impl ResolvedObjective {
    pub(crate) fn new(target: &PricedTarget, schedule: PriceSchedule) -> Self {
        let device = schedule != PriceSchedule::Walk;
        let at = *target.rates(device);
        let facts = target.spec();
        let fixed_seconds = facts.fixed_seconds().unwrap_or(0.0);
        let step_lat = step_latency(facts, device);
        let seconds_monotone = fixed_seconds.is_finite()
            && fixed_seconds >= 0.0
            && step_lat.is_none_or(|lat| lat.is_finite() && lat >= 0.0);
        Self {
            schedule,
            scale: if device { target.fused_scale() } else { 1.0 },
            at,
            fixed_seconds,
            step_lat,
            is_tpu: facts.is_tpu(),
            l2_shares_reductions: facts.architecture().rates.l2_shares_reductions,
            seconds_monotone,
        }
    }

    pub(crate) fn span_price(&self, span: f64) -> f64 {
        calibrated_pair(0.0, self.step_lat.map_or(0.0, |lat| span * lat), self.scale).1
    }

    fn evaluate(&self, work: &ScalarWork, span: f64, chain_secs: f64) -> PricePair {
        let units = units_seconds_scalars(work, &self.at);
        let peak = self.step_lat.map_or(0.0, |lat| span * lat);
        if self.schedule == PriceSchedule::Walk {
            PricePair {
                pieces: Pieces::Walk(grouped_for_flags(
                    units, self.is_tpu, self.l2_shares_reductions,
                ).as_array()),
                peak: peak.max(chain_secs),
                tie: units.sum(),
            }
        } else {
            let analytic = units.sum() + work.kernels * self.fixed_seconds;
            let (piece, peak) = calibrated_pair(analytic, peak, self.scale);
            PricePair {
                pieces: Pieces::Fused([piece]),
                peak,
                tie: 0.0,
            }
        }
    }

    pub(crate) fn price(&self, work: &Work, target: &PricedTarget, extra: f64) -> MultiLevelCost {
        let chain_secs = if self.schedule == PriceSchedule::Walk {
            chained(work, target.spec())
        } else {
            0.0
        };
        let pair = self.evaluate(&work.scalars(), work.span, chain_secs);
        MultiLevelCost {
            levels: vec![
                Level::new(pair.pieces.slice().to_vec(), pair.peak, extra),
                Level::new(vec![pair.tie], 0.0, 0.0),
            ],
        }
    }
}

enum Pieces {
    Fused([f64; 1]),
    Walk([f64; 9]),
}

impl Pieces {
    fn slice(&self) -> &[f64] {
        match self {
            Self::Fused(p) => p,
            Self::Walk(p) => p,
        }
    }
}

struct PricePair {
    pieces: Pieces,
    peak: f64,
    tie: f64,
}

impl PricePair {
    fn write(&self, extra: &ExactSum, out: &mut [ExactSum]) {
        if let Some(v) = out.first_mut() {
            *v = whole_value(self.pieces.slice().iter().copied(), self.peak, extra);
        }
        if let Some(v) = out.get_mut(1) {
            *v = exactly(self.tie);
        }
    }
}

/// Unified schedule-aware monotonicity & lower-bound certifiability shared across both B&B
/// evaluators (`RegionRawWorkEvaluator`, `ChunkCriticalPathEvaluator`) and both MILP session
/// constructors (`MilpSession::new_region`, `MilpSession::new_chunk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleCertifiability {
    /// Whether B&B subset pruning and exact MILP dual lower bounds are sound for this schedule.
    pub monotone_and_certifiable: bool,
    /// Under `Walk`, whether every chain & target latency lies in the monotone `max_chain` domain
    /// (`chained(parallel_chains(S)) == max_{c in S} waited(c)`). Always `true` for `Fused`/`Carry`.
    pub chains_fast_monotone: bool,
}

fn assess_schedule_certifiability<'a>(
    target: &TargetSpec,
    prepared: &ResolvedObjective,
    works: impl IntoIterator<Item = (&'a Work, f64)>,
    mut out_chain_secs: Option<&mut Vec<f64>>,
) -> ScheduleCertifiability {
    let is_walk = prepared.schedule == PriceSchedule::Walk;
    let mut scalars_ok = prepared.seconds_monotone;
    let mut chains_fast_monotone = !is_walk || latencies_are_finite_nonneg(target);
    for (w, extra) in works {
        if !scalar_work_is_monotone_and_certifiable(w, extra) {
            scalars_ok = false;
        }
        if is_walk {
            if !w.chains.iter().all(chain_is_monotone_and_certifiable) {
                chains_fast_monotone = false;
            }
            let cs = if w.chains.is_empty() {
                0.0
            } else {
                chained(w, target)
            };
            if cs.is_nan() || cs < 0.0 {
                chains_fast_monotone = false;
            }
            if let Some(ref mut dst) = out_chain_secs {
                dst.push(cs);
            }
        }
    }
    ScheduleCertifiability {
        monotone_and_certifiable: scalars_ok && (!is_walk || chains_fast_monotone),
        chains_fast_monotone,
    }
}

/// Evaluates schedule-aware monotonicity and lower-bound certifiability once for `(target, schedule)`:
/// - `Fused` and `Carry` never price `Work.chains`, so only scalar eligibility and target rates apply.
/// - `Walk` additionally requires finite non-negative target chain latencies and monotone chains.
pub fn schedule_certifiability<'a>(
    target: &PricedTarget,
    schedule: PriceSchedule,
    works: impl IntoIterator<Item = (&'a Work, f64)>,
) -> ScheduleCertifiability {
    let prepared = ResolvedObjective::new(target, schedule);
    assess_schedule_certifiability(target.spec(), &prepared, works, None)
}

/// The first error a solve's pricing callbacks met. A callback that cannot return one records it
/// here and prices its candidate unpayable; the solve's caller returns it once the solve ends.
#[derive(Default)]
pub struct PricingFailure(std::cell::Cell<Option<FactsError>>);

impl PricingFailure {
    /// Records `e`, unless an earlier failure is recorded.
    pub fn record(&self, e: FactsError) {
        let first = self.0.take().unwrap_or(e);
        self.0.set(Some(first));
    }

    /// `cost`, or an unpayable one where pricing failed (the failure recorded).
    pub fn cost(&self, cost: Result<ExactCost, FactsError>) -> ExactCost {
        cost.unwrap_or_else(|e| {
            self.record(e);
            ExactCost::unpayable()
        })
    }

    /// The failure recorded so far, if any (taken).
    pub fn checked(&self) -> Result<(), FactsError> {
        self.0.take().map_or(Ok(()), Err)
    }
}

/// A candidate's latency chains, priced once per evaluation: on a walk whose node chains bound
/// their merge (a fast walk), each node's own chain seconds; on any other walk, the chosen nodes'
/// chains merged in parallel, node by node in ascending id, and priced on the target, a merge that
/// fails recorded and the candidate unpayable; off a walk, none.
struct ChainPricer {
    node_secs: Vec<f64>,
    fast_walk: bool,
    slow_target: Option<TargetSpec>,
    merged: Vec<Chain>,
    sorted: Vec<usize>,
    failed: PricingFailure,
}

impl ChainPricer {
    /// The pricer of `works` (each node's work and extra) on `target` under `prepared`, and
    /// whether the schedule's costs are monotone and certifiable (so pruning is sound).
    fn new<'w>(
        target: &TargetSpec,
        prepared: &ResolvedObjective,
        works: impl IntoIterator<Item = (&'w Work, f64)>,
    ) -> (Self, bool) {
        let is_walk = prepared.schedule == PriceSchedule::Walk;
        let mut node_secs = Vec::new();
        let cert = assess_schedule_certifiability(
            target,
            prepared,
            works,
            is_walk.then_some(&mut node_secs),
        );
        let pricer = Self {
            node_secs,
            fast_walk: is_walk && cert.chains_fast_monotone,
            slow_target: (is_walk && !cert.chains_fast_monotone).then(|| target.clone()),
            merged: Vec::new(),
            sorted: Vec::new(),
            failed: PricingFailure::default(),
        };
        (pricer, cert.monotone_and_certifiable)
    }

    /// Node `nid`'s own chain seconds on a fast walk, else none.
    fn node_secs(&self, nid: usize) -> f64 {
        if self.fast_walk {
            self.node_secs.get(nid).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }

    /// The chosen nodes' chain seconds: `fast` (what their `node_secs` gave) unless the walk's
    /// chains must be merged, `chains_of(nid)` node `nid`'s chains.
    fn secs<'w>(
        &mut self,
        chosen: &[usize],
        fast: f64,
        chains_of: impl Fn(usize) -> Option<&'w [Chain]>,
    ) -> f64 {
        let Some(target) = &self.slow_target else {
            return fast;
        };
        self.sorted.clear();
        self.sorted.extend_from_slice(chosen);
        self.sorted.sort_unstable();
        self.sorted.dedup();
        self.merged.clear();
        for &nid in &self.sorted {
            if let Some(chains) = chains_of(nid)
                && !chains.is_empty()
            {
                match parallel_chains(&self.merged, chains) {
                    Ok(chains) => self.merged = chains,
                    Err(e) => {
                        self.failed.record(e);
                        return f64::INFINITY;
                    }
                }
            }
        }
        eval_canonical_chains_secs(target, &mut self.merged)
    }

    /// The first merge of chains an evaluation could not make (that candidate priced at +∞).
    fn failure(&self) -> Result<(), FactsError> {
        self.failed.checked()
    }
}

/// Zero-allocation production B&B objective evaluator for `Region` e-graphs (`Fused`, `Walk`,
/// and `Carry` schedules). Precomputes hardware rates and per-node chain latencies once and
/// reuses caller-owned `ExactWorkAcc` scratch across every candidate evaluation.
pub struct RegionRawWorkEvaluator<'a> {
    prepared: ResolvedObjective,
    node_works: &'a [(Work, bool, f64)],
    chains: ChainPricer,
    can_prune: bool,
    main_acc: ExactWorkAcc,
    seq_acc: ExactWorkAcc,
}

impl<'a> RegionRawWorkEvaluator<'a> {
    /// The evaluator of `node_works` under `spec`. A candidate whose chains merge into no list
    /// prices at +∞, its failure kept for `failure`.
    pub fn new(spec: &RegionPriceSpec, node_works: &'a [(Work, bool, f64)]) -> Self {
        let prepared = ResolvedObjective::new(&spec.target, spec.schedule);
        let (chains, can_prune) = ChainPricer::new(
            spec.target.spec(),
            &prepared,
            node_works.iter().map(|(w, _, ex)| (w, *ex)),
        );
        Self {
            prepared,
            node_works,
            chains,
            can_prune,
            main_acc: ExactWorkAcc::default(),
            seq_acc: ExactWorkAcc::default(),
        }
    }

    /// The first merge of chains an evaluation could not make (that candidate priced at +∞).
    pub fn failure(&self) -> Result<(), FactsError> {
        self.chains.failure()
    }

    pub const fn can_prune(&self) -> bool {
        self.can_prune
    }

    /// Evaluates the chosen nodes' level values, exactly, into `out_vals`: those of the price
    /// `RegionPriceSpec::sum_nodes_to_cost` gives them (`ExactCost::value_at`). Uses
    /// zero-allocation per-node chain max when `chains_fast_monotone` is proved, and falls back to
    /// exact canonical `parallel_chains` + `chained` in ascending node order otherwise.
    pub fn eval_into(&mut self, chosen_nodes: &[usize], out_vals: &mut [ExactSum]) {
        let carry_mode = self.prepared.schedule == PriceSchedule::Carry;
        self.main_acc.reset();
        if carry_mode {
            self.seq_acc.reset();
        }
        for &nid in chosen_nodes {
            if let Some((done, reads_state, extra)) = self.node_works.get(nid) {
                let cs = self.chains.node_secs(nid);
                if carry_mode && *reads_state {
                    self.seq_acc.add_work(done, *extra, 0.0, true, true);
                } else {
                    self.main_acc.add_work(done, *extra, cs, false, true);
                }
            }
        }
        let main_out = if carry_mode {
            let (sw, span, _, extra) = self.seq_acc.finish_scalars();
            self.prepared.evaluate(&sw, span, 0.0).write(&extra, out_vals);
            out_vals.get_mut(2..).unwrap_or_default()
        } else {
            out_vals
        };
        let (sw, span, fast, extra) = self.main_acc.finish_scalars();
        let works = self.node_works;
        let chain = self.chains.secs(chosen_nodes, fast, |nid| {
            works.get(nid).map(|(w, _, _)| w.chains.as_slice())
        });
        self.prepared.evaluate(&sw, span, chain).write(&extra, main_out);
    }
}

/// Zero-allocation production B&B objective evaluator for `Chunk` e-graphs using the ONE unified
/// dependency-chain critical-path span objective (identical across greedy, B&B, MILP, and reported
/// `critical_work`).
pub struct ChunkCriticalPathEvaluator<'a> {
    graph: &'a ExtractGraph,
    prepared: ResolvedObjective,
    node_works: &'a [(Work, f64)],
    chains: ChainPricer,
    can_prune: bool,
    acc: ExactWorkAcc,
    span_dp: Vec<f64>,
    seen_epoch: Vec<u32>,
    epoch: u32,
    dfs_cls: Vec<usize>,
    dfs_child_idx: Vec<usize>,
    dfs_max_child: Vec<f64>,
}

impl<'a> ChunkCriticalPathEvaluator<'a> {
    /// The evaluator of `node_works` under `spec`. A candidate whose chains merge into no list
    /// prices at +∞, its failure kept for `failure`.
    pub fn new(
        graph: &'a ExtractGraph,
        spec: &ChunkPriceSpec,
        node_works: &'a [(Work, f64)],
    ) -> Self {
        let eff_schedule = spec.effective_schedule();
        let prepared = ResolvedObjective::new(&spec.target, eff_schedule);
        let (chains, can_prune) = ChainPricer::new(
            spec.target.spec(),
            &prepared,
            node_works.iter().map(|(w, ex)| (w, *ex)),
        );
        let n_cls = graph.num_classes();
        Self {
            graph,
            prepared,
            node_works,
            chains,
            can_prune,
            acc: ExactWorkAcc::default(),
            span_dp: vec![0.0; n_cls],
            seen_epoch: vec![0u32; n_cls],
            epoch: 0,
            dfs_cls: vec![0usize; n_cls],
            dfs_child_idx: vec![0usize; n_cls],
            dfs_max_child: vec![0.0f64; n_cls],
        }
    }

    pub const fn can_prune(&self) -> bool {
        self.can_prune
    }

    /// The first merge of chains an evaluation could not make (that candidate priced at +∞).
    pub fn failure(&self) -> Result<(), FactsError> {
        self.chains.failure()
    }

    /// Computes exact partial longest-chain `span(root_cls)` over `chosen_by_cls` (with unchosen
    /// children contributing `0.0`, preserving subset monotonicity `span(partial) <= span(full)`)
    /// using a strictly `V`-bounded class/child-cursor stack with zero heap allocations.
    fn compute_critical_span(&mut self, chosen_by_cls: &[usize], root_cls: usize) -> f64 {
        if root_cls >= chosen_by_cls.len() || chosen_by_cls[root_cls] == UNCHOSEN {
            return 0.0;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        let epoch = self.epoch;
        let n_cls = self.dfs_cls.len();
        if n_cls == 0 || root_cls >= n_cls {
            return 0.0;
        }
        let mut sp = 1usize;
        self.dfs_cls[0] = root_cls;
        self.dfs_child_idx[0] = 0;
        self.dfs_max_child[0] = 0.0;
        while sp > 0 {
            let top = sp - 1;
            let cls = self.dfs_cls[top];
            if self.seen_epoch[cls] == epoch {
                sp -= 1;
                continue;
            }
            let nid = chosen_by_cls[cls];
            if nid == UNCHOSEN {
                sp -= 1;
                continue;
            }
            let children = &self.graph.nodes()[nid].unique_children;
            let ci = self.dfs_child_idx[top];
            if ci < children.len() {
                let ch_cls = children[ci];
                if ch_cls < chosen_by_cls.len()
                    && ch_cls < n_cls
                    && chosen_by_cls[ch_cls] != UNCHOSEN
                {
                    if self.seen_epoch[ch_cls] == epoch {
                        let s = self.span_dp[ch_cls];
                        if s.is_nan() || s > self.dfs_max_child[top] {
                            self.dfs_max_child[top] = s;
                        }
                        self.dfs_child_idx[top] = ci + 1;
                    } else if sp < n_cls {
                        // Leave `dfs_child_idx[top] == ci` so when `ch_cls` finishes and sets
                        // `seen_epoch[ch_cls] == epoch`, the parent immediately reads `span_dp[ch_cls]`.
                        self.dfs_cls[sp] = ch_cls;
                        self.dfs_child_idx[sp] = 0;
                        self.dfs_max_child[sp] = 0.0;
                        sp += 1;
                    } else {
                        self.dfs_child_idx[top] = ci + 1;
                    }
                } else {
                    self.dfs_child_idx[top] = ci + 1;
                }
            } else {
                let own_span = self.node_works.get(nid).map_or(0.0, |p| p.0.span);
                self.span_dp[cls] = own_span + self.dfs_max_child[top];
                self.seen_epoch[cls] = epoch;
                sp -= 1;
            }
        }
        if self.seen_epoch[root_cls] == epoch {
            self.span_dp[root_cls]
        } else {
            0.0
        }
    }

    /// Evaluates the chosen DAG's dependency-aware chunk level values, exactly, into `out_vals`
    /// with zero per-candidate heap allocation: those of the price
    /// `ChunkPriceSpec::price_dag_work_and_cost` gives it (`ExactCost::value_at`).
    pub fn eval_into(
        &mut self,
        chosen_by_cls: &[usize],
        chosen_nodes: &[usize],
        root_cls: usize,
        out_vals: &mut [ExactSum],
    ) {
        self.acc.reset();
        for &nid in chosen_nodes {
            if let Some((done, extra)) = self.node_works.get(nid) {
                let cs = self.chains.node_secs(nid);
                self.acc.add_work(done, *extra, cs, false, false);
            }
        }
        let critical_span = self.compute_critical_span(chosen_by_cls, root_cls);
        let (sw, _, fast_chain_secs, extra) = self.acc.finish_scalars();
        let works = self.node_works;
        let chain_secs = self.chains.secs(chosen_nodes, fast_chain_secs, |nid| {
            works.get(nid).map(|(w, _)| w.chains.as_slice())
        });
        self.prepared.evaluate(&sw, critical_span, chain_secs).write(&extra, out_vals);
    }
}

const SUBNORMAL_SAFE_FLOOR: f64 = f64::MIN_POSITIVE * 64.0;

/// Steps a two-round IEEE-754 quotient `q_rne = fl(fl(amount / per_second) / unit)` down by
/// 4 ULPs (or to `f64::MAX.next_down()` on `+inf` overflow, or `0.0` in the subnormal/invalid
/// domain) so the returned bound strictly encloses BOTH `q_rne` AND exact real
/// `amount / (per_second * unit)`.
#[inline]
pub fn lower_div_step_down(step1_rne: f64, q_rne: f64) -> f64 {
    if !step1_rne.is_finite() || step1_rne < SUBNORMAL_SAFE_FLOOR {
        return 0.0;
    }
    if q_rne.is_infinite() && q_rne.is_sign_positive() {
        return f64::MAX.next_down();
    }
    if !q_rne.is_finite() || q_rne < SUBNORMAL_SAFE_FLOOR {
        return 0.0;
    }
    f64::from_bits(q_rne.to_bits() - 4)
}

/// Directed-downward sound lower bound enclosing BOTH the exact real quotient
/// `amount / (per_second * unit)` AND the two-round IEEE-754 operation
/// `fl(amount / per_second) / unit` executed by `rime_facts::work::units`.
///
/// Whenever `step1_rne = fl(amount / per_second)` and `q_rne = fl(step1_rne / unit)` are
/// finite normals (`>= 64 * f64::MIN_POSITIVE`), each IEEE-754 RNE division satisfies
/// `fl(x / y) <= (x / y) / (1 - 2^-53)`, so stepping `q_rne` down by 4 ULPs (`>= 2 * eps`)
/// strictly encloses BOTH `q_rne = fl(fl(amount / per_second) / unit)` AND the exact real
/// quotient `amount / (per_second * unit)`. If `q_rne` overflows to `+inf` from a finite
/// normal `step1_rne`, `f64::MAX.next_down()` strictly encloses both `+inf` and the exact
/// real quotient. Whenever `step1_rne` overflows, underflows to zero, or either quotient
/// enters the subnormal domain (`< 64 * f64::MIN_POSITIVE`), this returns `0.0`.
#[inline]
pub fn lower_div_real(amount: f64, per_second: f64, unit: f64) -> f64 {
    if amount <= 0.0
        || !amount.is_finite()
        || !per_second.is_finite()
        || per_second <= 0.0
        || !unit.is_finite()
        || unit <= 0.0
    {
        return 0.0;
    }
    let step1_rne = amount / per_second;
    if !step1_rne.is_finite() || step1_rne < SUBNORMAL_SAFE_FLOOR {
        return 0.0;
    }
    lower_div_step_down(step1_rne, step1_rne / unit)
}

/// Conservative downward margin (`<= exact * (1 - 32*eps)`) ensuring the sum of node-level MILP
/// lower bounds NEVER exceeds canonical `E_canon(y) / unit` (which divides summed raw work once
/// and sums at most 10 unit seconds in IEEE-754 RNE).
#[inline]
pub fn lower_bound_margin_down(v: f64) -> f64 {
    if v <= 0.0 || !v.is_finite() {
        return v;
    }
    (v * (1.0 - 32.0 * f64::EPSILON)).next_down().max(0.0)
}

/// Computes directed-downward sound lower-bound `UnitSeconds` divided once by `rate * unit`
/// directly from raw `Work` counters so MILP objective `L_lo(y) <= E_canon(y) / unit` holds for
/// EVERY feasible DAG `y` (eliminating `1/10 + 2/10 != 3/10` per-node upward rounding drift).
fn unit_seconds_scaled_lower(done: &Work, at: &Rates, unit: f64) -> UnitSeconds {
    let items = rime_facts::work::unit_items(&done.scalars(), 0.0, 0.0, at);
    let ranges = rime_facts::work::UNIT_ITEM_RANGES;
    let sum_scaled = |(from, to): (usize, usize)| -> f64 {
        let mut acc = ExactSum::new();
        for (offset, &(raw_amount, rate)) in items[from..to].iter().enumerate() {
            // The first `cuda` entry (`operations + conversions`) sums two counters; step down
            // 1 ULP when both are positive so the sum cannot exceed the exact real sum before
            // directed division.
            let amount = if from + offset == ranges[1].0
                && done.operations > 0.0
                && done.conversions > 0.0
            {
                raw_amount.next_down().max(0.0)
            } else {
                raw_amount
            };
            if let Some(ps) = rate
                && amount > 0.0
            {
                acc.add(lower_div_real(amount, ps.get(), unit));
            }
        }
        let s = acc.finish();
        if s > 0.0 && s.is_finite() {
            s.next_down().max(0.0)
        } else {
            s
        }
    };
    UnitSeconds {
        tensor: sum_scaled(ranges[0]),
        cuda: sum_scaled(ranges[1]),
        special: sum_scaled(ranges[2]),
        on_chip: sum_scaled(ranges[3]),
        device: sum_scaled(ranges[4]),
        integer: sum_scaled(ranges[5]),
        reductions: sum_scaled(ranges[6]),
        issue: sum_scaled(ranges[7]),
        unpriced: 0.0,
    }
}

/// Directed-downward sound lower-bound linear `(summed_pieces, peak, added)` coefficients for ONE
/// node's raw `Work` at level `depth`, scaled by `1 / unit`.
///
/// Guarantees that for every feasible DAG `y` with non-negative work counters (`issue_excess == 0`),
/// the MILP objective satisfies `L_lo(y) <= E_canon(y)[depth] / unit`, enabling mathematically
/// sound lower-bound certification of global optimality against canonical raw-work pricing.
/// When `include_span == false` (Chunk mode), `span` latency is omitted from per-node `peak`
/// because Chunk MILP models longest dependency-chain `span(root)` via explicit linear `t_c` vars.
#[allow(clippy::too_many_arguments)]
pub fn raw_work_milp_level(
    target: &PricedTarget,
    schedule: PriceSchedule,
    done: &Work,
    reads_state: bool,
    extra: f64,
    depth: usize,
    unit: f64,
    include_span: bool,
) -> (Vec<f64>, f64, f64) {
    let objective = ResolvedObjective::new(target, schedule);
    let eff_unit = if unit > 0.0 && unit.is_finite() {
        unit
    } else {
        1.0
    };
    let lower_sum = |vals: &[f64]| -> f64 {
        let mut acc = ExactSum::new();
        for &v in vals {
            acc.add(v);
        }
        let s = acc.finish();
        if s > 0.0 && s.is_finite() {
            lower_bound_margin_down(s.next_down().max(0.0))
        } else {
            s
        }
    };
    let lower_extra = |ex: f64| -> f64 {
        if eff_unit == 1.0 || !ex.is_finite() {
            ex
        } else if ex > 0.0 {
            lower_bound_margin_down(lower_div_real(ex, 1.0, eff_unit))
        } else if ex < 0.0 {
            (ex / eff_unit.next_down()).next_down()
        } else {
            0.0
        }
    };
    let fused_level = |w: &Work, ex: f64, sub_lvl: usize| -> (Vec<f64>, f64, f64) {
        if sub_lvl == 0 {
            let on_units = unit_seconds_scaled_lower(w, &objective.at, eff_unit);
            let mut sum = ExactSum::new();
            for v in on_units.as_array() {
                sum.add(v);
            }
            let fixed = objective.fixed_seconds;
            if w.kernels > 0.0 && fixed > 0.0 {
                let k_secs_lo = (w.kernels * fixed).next_down().max(0.0);
                sum.add(lower_div_real(k_secs_lo, 1.0, eff_unit));
            }
            // The same positive calibration multiplies the entire analytic piece
            // and the span. Penalties are already in seconds.
            let (piece, span) = calibrated_pair(
                lower_bound_margin_down(sum.finish().next_down().max(0.0)),
                if include_span { objective.step_lat.map_or(0.0, |lat| w.span * lat) } else { 0.0 },
                objective.scale,
            );
            // The first margin covers analytic aggregation. Reserve the second
            // for the calibrated multiplication, with zero below the normal range.
            let piece_lo = if piece < SUBNORMAL_SAFE_FLOOR {
                0.0
            } else {
                lower_bound_margin_down(piece.next_down())
            };
            let pk = lower_bound_margin_down(lower_div_real(span, 1.0, eff_unit));
            (vec![piece_lo], pk, lower_extra(ex))
        } else {
            (vec![0.0], 0.0, 0.0)
        }
    };
    match schedule {
        PriceSchedule::Fused => fused_level(done, extra, depth),
        PriceSchedule::Walk => {
            let on_units = unit_seconds_scaled_lower(done, &objective.at, eff_unit);
            if depth == 0 {
                let grouped_arr = grouped_for_flags(
                    on_units, objective.is_tpu, objective.l2_shares_reductions,
                ).as_array().map(lower_bound_margin_down);
                let raw_pk = if include_span {
                    path(done, target.spec())
                } else {
                    chained(done, target.spec())
                };
                let pk = if raw_pk > 0.0 {
                    lower_bound_margin_down(lower_div_real(raw_pk, 1.0, eff_unit))
                } else {
                    0.0
                };
                (grouped_arr.to_vec(), pk, lower_extra(extra))
            } else {
                (vec![lower_sum(&on_units.as_array())], 0.0, 0.0)
            }
        }
        PriceSchedule::Carry => {
            if depth < 2 {
                if reads_state {
                    let mut seq_w = done.clone();
                    if seq_w.span < 1.0 {
                        seq_w.span = 1.0;
                    }
                    fused_level(&seq_w, extra, depth)
                } else {
                    (vec![0.0], 0.0, 0.0)
                }
            } else if !reads_state {
                fused_level(done, extra, depth - 2)
            } else {
                (vec![0.0], 0.0, 0.0)
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves over ALL `f64` pairs `(step1_rne, q_rne)` (every IEEE-754 bit pattern including
    /// subnormals, `±0`, negatives, `±inf`, `NaN`, and `f64::MAX`) that `lower_div_step_down`
    /// returns a finite non-negative value, returns `0.0` whenever `step1_rne` is non-finite or
    /// `< SUBNORMAL_SAFE_FLOOR` (covering subnormal/zero step-1 underflow), strictly encloses
    /// two-round `q_rne = fl(fl(amount / rate) / unit)`, and whenever positive finite leaves an
    /// exact relative margin `q_rne - lb >= 2 * f64::EPSILON * q_rne` enclosing the exact real
    /// quotient `amount / (rate * unit)`.
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_lower_div_step_down_encloses_two_round_and_real_margin() {
        let step1_rne: f64 = kani::any();
        let q_rne: f64 = kani::any();

        let lb = lower_div_step_down(step1_rne, q_rne);
        assert!(lb.is_finite() && lb >= 0.0);
        if !step1_rne.is_finite() || step1_rne < SUBNORMAL_SAFE_FLOOR {
            assert_eq!(lb, 0.0);
        }
        if q_rne >= 0.0 {
            assert!(lb <= q_rne);
        }
        if lb > 0.0 && q_rne.is_finite() {
            assert!(lb < q_rne);
            assert!((q_rne - lb) >= (2.0 * f64::EPSILON) * q_rne);
        }
    }

    /// Proves directly on `lower_div_real(amount, rate, unit)` over ALL `f64` triples that it is
    /// panic-free, always returns a finite non-negative value, returns `0.0` on all invalid/non-
    /// positive/non-finite inputs, and returns `0.0` across the entire `amount <= MIN_POSITIVE,
    /// rate >= 1.0` subnormal-underflow domain (including `2^-1074 / 4.0`).
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_lower_div_real_domain_and_subnormal_sound() {
        let amount: f64 = kani::any();
        let rate: f64 = kani::any();
        let unit: f64 = kani::any();

        let lb = lower_div_real(amount, rate, unit);
        assert!(lb.is_finite() && lb >= 0.0);
        if amount <= 0.0
            || !amount.is_finite()
            || rate <= 0.0
            || !rate.is_finite()
            || unit <= 0.0
            || !unit.is_finite()
        {
            assert_eq!(lb, 0.0);
        }
        if amount >= 0.0 && amount <= f64::MIN_POSITIVE && rate.is_finite() && rate >= 1.0 {
            assert_eq!(lb, 0.0);
        }
    }

    /// Proves over ALL finite non-negative `waited: f64` and ALL `stages: u32 >= 1` that an
    /// uncopied chain's ring term `waited / (stages as f64)` never exceeds `waited` (and never
    /// divides by zero or produces `+inf`/`NaN`), so `waited.max(ring) == waited` and any chain
    /// with `waited_b >= waited_a` outlasting an uncopied chain preserves `waited(B) >= waited(A)`.
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_chain_uncopied_ring_bounded_by_waited() {
        let waited: f64 = kani::any();
        let stages: u32 = kani::any();
        kani::assume(waited.is_finite() && waited >= 0.0);
        kani::assume(stages >= 1);

        let ring = waited / (stages as f64);
        assert!(ring.is_finite() && ring >= 0.0 && ring <= waited);
        assert_eq!(waited.max(ring), waited);
    }
}
