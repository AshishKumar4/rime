//! Persistent grid-stride CTA-aggregated histogram for integer `Scatter(Add)` (`S32`/`U32`).
//!
//! Replaces `N` contended global `red.global.add.u32` updates with at most `blocks * bins`
//! per-CTA global updates by accumulating arbitrary integer values per thread in registers,
//! warp-reducing via butterfly shuffles, merging warps in dynamic shared memory, and committing
//! non-zero bin totals once per CTA. Bin capacity, launch grid, and crossover thresholds are
//! derived directly from the target's resident warps, 65,536-register SM file, SMEM budget, and
//! per-CTA atomic contention ratio.

use super::math::Bank;
use super::sort::SHARED;
use super::write::{Body, WARP};
use super::{BLOCK, Binary, CUDA_MAX_GRID_X, Loops, LoopsError, Node, Parallelism, Part, Ty};

/// Fixed per-thread 32-bit registers reserved for grid-stride loop counter, addresses, warp shuffle,
/// and SMEM staging alongside the per-bin accumulators.
const BASE_THREAD_REGS: u64 = 24;
/// Hardware register-allocation granularity per thread.
const REG_GRANULARITY: u64 = 8;

/// Hardware-derived persistent grid-stride CTA histogram plan for one [`Part`].
#[derive(Clone, Debug)]
pub(super) struct HistogramPlan {
    pub(super) bins: u64,
    pub(super) total_items: u64,
    pub(super) threads: u64,
    pub(super) smem_bytes: u64,
}

/// Plans CTA-aggregated histogram emission for `part` when `part` is a single-part non-folding
/// `S32`/`U32` non-unique `Scatter(Add)` with no in-place destination alias read, register and
/// shared-memory occupancy stay at least half of the SM's resident warps without spilling, and
/// per-CTA item density exceeds the warp-merge contention crossover (`items >= blocks * bins * warps`).
pub(super) fn plan(
    part: &Part,
    loops: &Loops,
    device: Parallelism,
    allow_cta: bool,
) -> Option<HistogramPlan> {
    if !allow_cta
        || loops.parts.len() != 1
        || part.fold.is_some()
        || u64::from(device.max_threads_per_block()) < BLOCK
    {
        return None;
    }
    let [store] = part.stores.as_slice() else {
        return None;
    };
    if store.unique || store.by != Some(Binary::Add) {
        return None;
    }
    let out_buf = &loops.outputs[store.output];
    let bins = out_buf.count;
    if !matches!(out_buf.ty, Ty::S32 | Ty::U32) || bins == 0 || bins > BLOCK {
        return None;
    }
    // Reject if any load reads an input aliased in-place to the destination histogram buffer.
    if part.nodes.iter().any(|node| {
        matches!(
            node,
            Node::Load { input, .. }
                if loops.in_place.iter().any(|&(out, inp)| out == store.output && inp == *input)
        )
    }) {
        return None;
    }
    let total_items = part.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if total_items == 0 {
        return None;
    }

    let warps = BLOCK / WARP;
    let sms = u64::from(device.multiprocessors().max(1));
    let resident_ctas_per_sm = (device.resident / BLOCK / sms)
        .min(u64::from(device.resident_blocks().max(1)))
        .max(1);
    let min_ctas_per_sm = resident_ctas_per_sm.div_ceil(2);

    // Derive register & per-SM shared-memory occupancy directly from `NvidiaTargetFacts` threaded
    // through `Parallelism` (`block_registers`, `thread_registers`, `smem_per_sm`,
    // `reserved_smem_per_cta`, and per-CTA opt-in `max_smem_bytes`).
    let regs_per_thread = bins
        .checked_add(BASE_THREAD_REGS)?
        .checked_next_multiple_of(REG_GRANULARITY)?;
    if regs_per_thread > u64::from(device.thread_registers()) {
        return None;
    }
    let cta_regs = regs_per_thread.checked_mul(BLOCK)?;
    let reg_ctas = u64::from(device.block_registers()) / cta_regs;
    let smem_bytes = warps.checked_mul(bins)?.checked_mul(4)?.checked_next_multiple_of(16)?;
    if smem_bytes == 0 || smem_bytes > u64::from(device.max_smem_bytes()) {
        return None;
    }
    let smem_per_cta = smem_bytes.checked_add(u64::from(device.reserved_smem_per_cta()))?;
    let smem_ctas = u64::from(device.smem_per_sm()) / smem_per_cta;
    let ctas_per_sm = resident_ctas_per_sm.min(reg_ctas).min(smem_ctas);
    if ctas_per_sm < min_ctas_per_sm {
        return None;
    }

    let max_blocks = sms.checked_mul(ctas_per_sm)?.min(u64::from(CUDA_MAX_GRID_X)).max(1);
    let blocks = total_items.div_ceil(BLOCK).min(max_blocks).max(1);
    let threads = blocks.checked_mul(BLOCK)?;

    // Contention crossover: require at least `warps` updates per `(CTA, bin)` so CTA aggregation
    // strictly amortizes warp-butterfly shuffles + CTA barrier + per-CTA atomic commits.
    let min_items = blocks.checked_mul(bins)?.checked_mul(warps)?;
    if total_items < min_items {
        return None;
    }

    Some(HistogramPlan { bins, total_items, threads, smem_bytes })
}

impl<'a> Body<'a> {
    /// Emits the persistent grid-stride CTA-aggregated histogram for `part`: accumulates arbitrary
    /// `S32`/`U32` updates per thread in registers, warp-reduces via butterfly shuffles, merges
    /// across warps in dynamic shared memory, and issues at most `bins` global `red.global.add.u32`
    /// operations per CTA (skipping zero-total bins).
    pub(super) fn emit_small_histogram(
        &mut self,
        part: &'a Part,
        plan: &HistogramPlan,
        step: &str,
        end: &str,
    ) -> Result<(), LoopsError> {
        let kept = part.dims.len();
        self.begin_histogram_part(part)?;

        let store = &part.stores[0];
        let mut accs = Vec::with_capacity(plan.bins as usize);
        for _ in 0..plan.bins {
            let reg = self.out.reg(Bank::B32);
            self.out.put(format!("mov.u32 {reg}, 0;"));
            accs.push(reg);
        }

        let idx = self.copy(self.bank(), step);
        let again = self.out.label();
        let done_loop = self.out.label();
        let bits = if self.wide { 64 } else { 32 };
        let stride = plan.threads;
        self.out.mark_label(again.as_ref());
        self.leave_unless_below(&idx, plan.total_items, &done_loop);
        let mut left = idx.clone();
        for dim in (0..kept).rev() {
            let extent = part.dims[dim].to_string();
            self.counters[dim] = if dim == 0 {
                left.clone()
            } else {
                self.index_op("rem", &[&left, &extent])
            };
            if dim > 0 {
                left = self.index_op("div", &[&left, &extent]);
            }
        }
        self.push_scope();
        let val = self.node(store.of, 0);
        let bin_wide = self.index_is_wide(&store.at);
        let bin = self.index_in(&store.at, 0, bin_wide);
        let guard = store.when.map(|when| self.node(when, 0));
        let cmp_op = if bin_wide { "setp.eq.u64" } else { "setp.eq.u32" };
        for (b, acc) in accs.iter().enumerate() {
            let b_lit = b.to_string();
            let mut hit = self.out.op(Bank::Pred, cmp_op, &[&bin, &b_lit]);
            if let Some(g) = &guard {
                hit = self.out.op(Bank::Pred, "and.pred", &[&hit, g]);
            }
            self.out.put(format!("@{hit} add.u32 {acc}, {acc}, {val};"));
        }
        self.pop_scope();
        self.out.put(format!("add.u{bits} {idx}, {idx}, {stride};"));
        self.out.branch(again.as_ref(), None);
        self.out.mark_label(done_loop.as_ref());

        // Every CTA thread participates in warp butterfly reductions and SMEM merge.
        for acc in &accs {
            for apart in [16u32, 8, 4, 2, 1] {
                let peer = self.shuffled(Bank::B32, acc, apart);
                self.out.put(format!("add.u32 {acc}, {acc}, {peer};"));
            }
        }
        let tid = self.out.reg(Bank::B32);
        self.out.put(format!("mov.u32 {tid}, %tid.x;"));
        let wlane = self.out.op(Bank::B32, "and.b32", &[&tid, "31"]);
        let wid = self.out.op(Bank::B32, "shr.u32", &[&tid, "5"]);
        let smem_base = self.out.op(Bank::B32, "mov.u32", &[SHARED]);
        let warp_stride = (plan.bins * 4).to_string();
        let w_slot = self.out.op(Bank::B32, "mad.lo.u32", &[&wid, &warp_stride, &smem_base]);
        let is_wlane0 = self.out.op(Bank::Pred, "setp.eq.u32", &[&wlane, "0"]);
        let skip_st = self.out.label();
        self.out.branch(skip_st.as_ref(), Some((is_wlane0.as_ref(), true)));
        for (b, acc) in accs.iter().enumerate() {
            self.store_smem(Bank::B32, &w_slot, (b as i64) * 4, acc);
        }
        self.out.mark_label(skip_st.as_ref());
        self.out.instruction(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true });

        let in_bins = self.out.op(Bank::Pred, "setp.lt.u32", &[&tid, &plan.bins.to_string()]);
        self.out.branch(end.as_ref(), Some((in_bins.as_ref(), true)));
        let bin_off = self.out.op(Bank::B32, "shl.b32", &[&tid, "2"]);
        let bin_smem = self.out.op(Bank::B32, "add.u32", &[&smem_base, &bin_off]);
        let total = self.load_smem(Bank::B32, &bin_smem, 0);
        for w in 1..(BLOCK / WARP) {
            let partial = self.load_smem(Bank::B32, &bin_smem, (w * plan.bins * 4) as i64);
            self.out.put(format!("add.u32 {total}, {total}, {partial};"));
        }
        let nz = self.out.op(Bank::Pred, "setp.ne.u32", &[&total, "0"]);
        self.out.branch(end.as_ref(), Some((nz.as_ref(), true)));
        let commit = self.out.label();
        self.out.mark_label(commit.as_ref());
        let out_off = self.out.op(Bank::B64, "mul.wide.u32", &[&tid, "4"]);
        let out_ptr = self.out.op(Bank::B64, "add.u64", &[&self.outputs[store.output], &out_off]);
        self.out.put(format!("red.global.add.u32 [{out_ptr}], {total};"));
        self.out.branch(end.as_ref(), None);
        Ok(())
    }
}
