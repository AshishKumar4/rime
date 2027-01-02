//! Writes loops out as statements.
//!
//! A thread is given one step, or a vector of them along one dimension, the part's *axis*: its innermost one, or that
//! of its fold where a fold's elements lie side by side. A number that does not depend on the axis is worked out once
//! for the vector, and one that a fold's counters do not change once for the fold.

use std::collections::{BTreeMap, HashMap};

use super::histogram::{self, HistogramPlan};
use super::index::{Atom, common as gcd_u64};
use super::math::{Bank, Writer};
use super::transpose::{self, TransposePlan};
use super::{Parallelism, StreamGrid};
use super::{
    Binary, Buffer, DynamicWorkGate, Fold, Index, Loops, LoopsError, LoopsLaunch, Node, Part,
    Phases, Store, Ty, Unary, reduction_for,
};
use crate::codegen::ir::PtxRegDecl;
use crate::codegen::legalize::NvidiaTargetFacts;

/// Bytes of the widest load and store.
pub(super) const VECTOR: u64 = 16;

pub(super) struct Written {
    pub(super) body: Result<Vec<crate::codegen::inst::PtxStmt>, String>,
    pub(super) registers: Vec<PtxRegDecl>,
    /// The names of the parameters: a pointer to each input, then to each output.
    pub(super) params: Vec<String>,
    /// How many threads it takes. Each has a number below this.
    pub(super) steps: u64,
    /// First and last participating threads of every cooperative fold.
    pub(super) fold_edges: Vec<u64>,
    /// The most turns a thread takes around a fold, which walks no memory of its own (`certify_kernel_turning`).
    pub(super) turns: u64,
    /// Dynamic shared memory bytes required by tiled transpose parts (0 when no part uses SMEM).
    pub(super) shared_bytes: u64,
}

/// How the steps of a part are shared out.
pub(super) struct Shares {
    /// The counter that vectors go along, and whether it is of the fold.
    pub(super) axis: Option<usize>,
    pub(super) folds: bool,
    /// Steps along it in one vector.
    pub(super) lanes: u64,
    /// Threads the part takes.
    pub(super) threads: u64,
    /// Cooperative thread group size per row (`1` = independent thread, `WARP` = 32-thread warp,
    /// `BLOCK` = 256-thread CTA using `block_smem` bytes of dynamic shared memory).
    pub(super) group: u64,
    /// Dynamic shared-memory bytes required by a CTA-wide block fold (`0` unless `group == BLOCK`).
    pub(super) block_smem: u64,
    /// Byte offset of the cross-warp broadcast slots inside `block_smem` (`0` unless `group == BLOCK`).
    pub(super) block_bcast_base: u64,
    /// Threads with complete, contiguous loads in the fold's prefetch window.
    pub(super) streaming: Option<StreamGrid>,
    /// Coalesced 2D tiled shared-memory transpose plan when active for this part.
    pub(super) tiled: Option<TransposePlan>,
    /// CTA-aggregated small-bin integer histogram plan when active for this part.
    pub(super) histogram: Option<HistogramPlan>,
}

impl Shares {
    /// One thread for each whole vector and one for each step left over.
    fn vectors(extent: u64, lanes: u64) -> u64 {
        extent / lanes + extent % lanes
    }

    fn along(&self, part: &Part) -> u64 {
        let extent = part.dims.last().copied().unwrap_or(1);
        if self.folds { extent } else { Self::vectors(extent, self.lanes) }
    }
}

/// Exact affine step `(stride, align)` of `atom` across an aligned block of `lanes` steps along
/// `axis` (`counters[axis] % lanes == 0`, `0 <= step < lanes`):
/// - `atom(step) == atom(0) + stride * step` without wrap, and
/// - `align == 0` (`atom(0) == 0` identically) or `atom(0) % align == 0`.
fn aligned_atom_step(
    atom: &Atom,
    axis: usize,
    lanes: u64,
    extents: &[u64],
    needs: &[Needs],
) -> Option<(i64, u64)> {
    match atom {
        Atom::Dim(dim) if *dim == axis => Some((1, lanes)),
        Atom::Dim(dim) => Some((0, if extents.get(*dim).copied() == Some(1) { 0 } else { 1 })),
        Atom::Start(node, _) => (!needs[*node].axis).then_some((0, 1)),
        Atom::Div(of, n) | Atom::Mod(of, n) => {
            if of.bounds(extents).0 < 0 {
                return None;
            }
            let (s, a) = aligned_step(of, axis, lanes, extents, needs)?;
            let is_div = matches!(atom, Atom::Div(..));
            if s == 0 {
                return Some((0, if is_div { 1 } else { gcd_u64(a, *n) }));
            }
            if s < 0 {
                return None;
            }
            let su = s as u64;
            if su.is_multiple_of(*n) {
                return Some(if is_div { ((su / *n) as i64, 1) } else { (0, gcd_u64(a, *n)) });
            }
            let span = su.checked_mul(lanes)?;
            if n.is_multiple_of(span) && a.is_multiple_of(span) {
                Some(if is_div { (0, 1) } else { (s, gcd_u64(a, *n)) })
            } else {
                None
            }
        }
    }
}

/// Exact affine step `(stride, align)` of `at` across an aligned block of `lanes` steps along `axis`.
fn aligned_step(
    at: &Index,
    axis: usize,
    lanes: u64,
    extents: &[u64],
    needs: &[Needs],
) -> Option<(i64, u64)> {
    let mut stride: i64 = 0;
    let mut align: u64 = at.constant.unsigned_abs();
    for (atom, by) in &at.terms {
        let (s, a) = aligned_atom_step(atom, axis, lanes, extents, needs)?;
        stride = stride.checked_add(s.checked_mul(*by)?)?;
        let term_align = a.checked_mul(by.unsigned_abs())?;
        align = gcd_u64(align, term_align);
    }
    Some((stride, align))
}

/// How far each step along `axis` moves `at`, if each moves it as far. `needs` is what the part's nodes depend on.
fn factor(at: &Index, axis: usize, needs: &[Needs]) -> Option<i64> {
    let moves = |atom: &Atom| matches!(atom, Atom::Start(node, _) if needs[*node].axis);
    if at.depends(&moves) { None } else { at.factor(axis) }
}

/// Whether the element at `at` moves by one with counter `axis`, and is the first of a vector of `per` wherever that
/// counter is a multiple of `per` (including aligned `Div`/`Mod` reshaped views when `per | divisor`).
fn is_vector(at: &Index, axis: usize, per: u64, extents: &[u64], needs: &[Needs]) -> bool {
    aligned_step(at, axis, per, extents, needs)
        .is_some_and(|(stride, align)| stride == 1 && align.is_multiple_of(per))
}

/// Largest power of two `<= n` (`0` when `n == 0`), valid across the full `u64` range.
const fn max_pow2_at_most(n: u64) -> u64 {
    if n == 0 {
        0
    } else {
        1u64 << (63 - n.leading_zeros())
    }
}

/// Which fold dimension a warp's 32 lanes share: the longest, breaking ties toward the innermost.
fn shared_fold_axis(dims: &[u64]) -> Option<usize> {
    dims.iter().enumerate().max_by_key(|(_, extent)| **extent).map(|(nth, _)| nth)
}

/// Largest power-of-two lane count `<= width` that keeps all `group` cooperative threads active
/// when `total >= group` (e.g. for `group = 32`: `4` at `D=128` BF16 -> 8B `v2.b32`, `2` at `D=64`
/// BF16 -> 4B `b32`, `8` at `D>=256` BF16 -> 16B `v4.b32`; for `group = 256`: `8` at `D>=2048`
/// BF16 -> 16B `v4.b32`, `4` at `D>=1024` F32 -> 16B `v4.b32`).
const fn group_balanced_lanes(width: u64, total: u64, group: u64) -> u64 {
    if total < group || total >= group.saturating_mul(width) {
        return width;
    }
    max_pow2_at_most(total / group)
}

/// Largest power-of-two aligned vector width `<= min(VECTOR / bytes, cap)` (at least 4 bytes)
/// for `at` along `axis`, or `None` when no 4/8/16-byte vector aligns.
fn best_vector_lanes(
    at: &Index,
    axis: usize,
    bytes: u64,
    cap: u64,
    extents: &[u64],
    needs: &[Needs],
) -> Option<u64> {
    let mut per = (VECTOR / bytes).min(cap);
    while per > 1 && per * bytes >= 4 {
        if is_vector(at, axis, per, extents, needs) {
            return Some(per);
        }
        per /= 2;
    }
    None
}

/// Maximum vector width (`<= 16` bytes, `>= 4` bytes, power-of-two, `<= extent`) along `axis`
/// across side-by-side `loads` and `stores`, capped by any alignment-limited store along `axis`,
/// or `1` when none vectorize.
fn aligned_vector_width<'a>(
    loads: impl Iterator<Item = (&'a Index, u64)>,
    stores: impl Iterator<Item = (&'a Index, u64)>,
    (axis, extent): (usize, u64),
    (extents, needs): (&[u64], &[Needs]),
) -> u64 {
    let cap = max_pow2_at_most(extent);
    let load_lanes = loads.filter_map(|(at, bytes)| best_vector_lanes(at, axis, bytes, cap, extents, needs));
    let mut store_cap = u64::MAX;
    let store_lanes = stores.filter_map(|(at, bytes)| {
        let per = best_vector_lanes(at, axis, bytes, cap, extents, needs)?;
        if per < VECTOR / bytes {
            store_cap = store_cap.min(per);
        }
        Some(per)
    });
    load_lanes.chain(store_lanes).max().unwrap_or(1).min(store_cap).max(1)
}

fn column_vector_width(
    part: &Part,
    (inputs, outputs): (&[Buffer], &[Buffer]),
    (axis, extent): (usize, u64),
    (extents, needs): (&[u64], &[Needs]),
) -> u64 {
    let loads = part.nodes.iter().filter_map(|node| match node {
        Node::Load { input, at } => Some((at, inputs[*input].ty.bytes())),
        _ => None,
    });
    let stores = part.stores.iter().map(|store| (&store.at, outputs[store.output].ty.bytes()));
    aligned_vector_width(loads, stores, (axis, extent), (extents, needs))
}

/// Whether `store` supports vectorized emission (4/8/16-byte) at `width` along `axis`.
fn store_vectorizes(
    store: &Store,
    outputs: &[Buffer],
    (axis, width): (usize, u64),
    (extents, needs): (&[u64], &[Needs]),
    (allow_by, sums, streaming): (bool, bool, bool),
) -> bool {
    let ty = outputs[store.output].ty;
    let per = (VECTOR / ty.bytes()).min(width);
    let alike = store.when.is_none_or(|when| !needs[when].axis);
    let has = if allow_by {
        store.unique
            || store.by.is_none_or(|by| {
                sums && by == Binary::Add
                    && ((ty == Ty::F32 && matches!(per, 2 | 4))
                        || (is_half(ty) && matches!(per, 2 | 4 | 8)))
            })
    } else {
        store.by.is_none()
    };
    alike
        && has
        && (streaming
            || (per > 1
                && per * ty.bytes() >= 4
                && (per * ty.bytes()).is_power_of_two()
                && is_vector(&store.at, axis, per, extents, needs)))
}

/// Whether every store of `part` supports vectorized emission (4/8/16-byte) at `width` along `axis`.
fn stores_vectorize(
    part: &Part,
    outputs: &[Buffer],
    (axis, width): (usize, u64),
    (extents, needs): (&[u64], &[Needs]),
    (sums, streaming): (bool, bool),
) -> bool {
    part.stores
        .iter()
        .all(|store| store_vectorizes(store, outputs, (axis, width), (extents, needs), (true, sums, streaming)))
}

/// Widest power-of-two column vector width `<= max_width` along `axis` that satisfies
/// `stores_vectorize` and keeps `outer * Shares::vectors(extent, width) >= min_threads`
/// (descending `width -> width/2 -> ... -> 2` instead of dropping straight to scalar `1`).
fn select_column_lanes(
    part: &Part,
    outputs: &[Buffer],
    (axis, extent, outer): (usize, u64, u64),
    (extents, max_width): (&[u64], u64),
    (sums, min_threads): (bool, u64),
) -> u64 {
    let mut width = max_width;
    while width > 1 {
        if min_threads == 0 || outer.saturating_mul(Shares::vectors(extent, width)) >= min_threads {
            let vec_needs = needs_of(part, Some(axis), Some(0), width);
            if stores_vectorize(part, outputs, (axis, width), (extents, &vec_needs), (sums, false)) {
                return width;
            }
        }
        width /= 2;
    }
    1
}

/// Exact column vector lane width that [`shares`] selects for a simplified `part`
/// (with `vectorize_non_folding = true`), returning `1` when any store forces scalar emission.
fn column_lanes(part: &Part, inputs: &[Buffer], outputs: &[Buffer]) -> u64 {
    let Some((&extent, prefix)) = part.dims.split_last() else {
        return 1;
    };
    let axis = prefix.len();
    let extents = part.extents();
    let raw_needs = needs_of(part, Some(axis), Some(0), 1);
    let width = column_vector_width(part, (inputs, outputs), (axis, extent), (&extents, &raw_needs));
    select_column_lanes(part, outputs, (axis, extent, 1), (&extents, width), (false, 0))
}

/// Roots evaluated during stage `stage` of `fold` (including stage-0 in-fold stores).
fn stage_roots(part: &Part, fold: &Fold, stage: std::ops::Range<usize>, fold_stores: &[bool]) -> Vec<usize> {
    let mut roots = fold.next[stage.clone()].to_vec();
    if stage.start == 0 {
        for (nth, store) in part.stores.iter().enumerate() {
            if fold_stores[nth] {
                roots.push(store.of);
                roots.extend(store.at.starts());
                if let Some(when) = store.when {
                    roots.push(when);
                }
            }
        }
    }
    roots
}

struct FoldAlongContext {
    extent: u64,
    along_fold: usize,
    extents: Vec<u64>,
    fold_stores: Vec<bool>,
    reached: Vec<bool>,
    raw_needs: Vec<Needs>,
}

fn fold_along_context(part: &Part) -> Option<FoldAlongContext> {
    let fold_spec = part.fold.as_ref()?;
    let &extent = fold_spec.dims.last()?;
    let along_fold = part.dims.len() + fold_spec.dims.len() - 1;
    let extents = part.extents();
    let fold_stores = part.fold_store_flags();
    let roots = stage_roots(part, fold_spec, 0..fold_spec.next.len(), &fold_stores);
    let reached = part.reached(&roots);
    let raw_needs = needs_of(part, Some(along_fold), Some(0), 1);
    Some(FoldAlongContext { extent, along_fold, extents, fold_stores, reached, raw_needs })
}

/// Raw aligned vector width (`1..=16`) along the innermost fold axis across live fold loads
/// and stage-0 in-fold stores, before cooperative group balancing.
fn raw_fold_along_width(part: &Part, inputs: &[Buffer], outputs: &[Buffer]) -> u64 {
    let Some(ctx) = fold_along_context(part) else {
        return 1;
    };
    let live_fold_loads = part.nodes.iter().enumerate().filter(|(nth, _)| ctx.reached[*nth]).filter_map(|(_, node)| match node {
        Node::Load { input, at } => Some((at, inputs[*input].ty.bytes())),
        _ => None,
    });
    let live_fold_stores = part
        .stores
        .iter()
        .enumerate()
        .filter(|&(nth, _)| ctx.fold_stores[nth])
        .map(|(_, store)| (&store.at, outputs[store.output].ty.bytes()));
    aligned_vector_width(
        live_fold_loads,
        live_fold_stores,
        (ctx.along_fold, ctx.extent),
        (&ctx.extents, &ctx.raw_needs),
    )
}

/// Shared-memory scratch `(total_bytes, bcast_base)` needed by a CTA-wide (`BLOCK` = 8-warp)
/// cooperative fold. Each stage writes up to `max_stage_len` 8-byte per-warp partials in
/// `[0, bcast_base)` and broadcasts the warp-0 result through the disjoint
/// `[bcast_base, bcast_base + max_stage_len * 8)` region so consecutive stages stay race-free
/// with two `bar.sync 0` barriers per stage.
fn block_fold_smem(part: &Part) -> Option<(u64, u64)> {
    let fold = part.fold.as_ref()?;
    if fold.joined.is_empty() || fold.dims.is_empty() {
        return None;
    }
    let stages = fold.stage_ranges().ok()?;
    let max_stage_len = stages.iter().map(|r| r.len()).max().unwrap_or(0) as u64;
    if max_stage_len == 0 {
        return None;
    }
    let warps_per_block = super::BLOCK / WARP;
    let bcast_base = max_stage_len.checked_mul(warps_per_block)?.checked_mul(8)?;
    let total = bcast_base.checked_add(max_stage_len.checked_mul(8)?)?.checked_next_multiple_of(16)?;
    Some((total, bcast_base))
}

/// Selects a CTA-wide (`BLOCK = 256` threads = 8 warps) cooperative fold when `allow_cta` is true
/// and the fold axis is wide enough that all 256 threads sustain full aligned vector width without
/// idle warps (`>= BLOCK * raw_width`, e.g. `>= 2048` BF16 / `>= 1024` F32, or `>= 1024` scalar)
/// while delivering either multi-pass `FoldCache` register reuse, higher SM occupancy, or wide-row
/// unsplit execution.
fn plan_block_fold(part: &Part, loops: &Loops, device: Parallelism, allow_cta: bool) -> Option<(u64, u64)> {
    if !allow_cta || u64::from(device.max_threads_per_block()) < super::BLOCK {
        return None;
    }
    let (smem_bytes, bcast_base) = block_fold_smem(part)?;
    if smem_bytes > u64::from(device.max_smem_bytes()) / 2 {
        return None;
    }
    let fold = part.fold.as_ref()?;
    let rows = part.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if rows == 0 || rows > u64::from(super::CUDA_MAX_GRID_X) || rows.checked_mul(super::BLOCK).is_none() {
        return None;
    }
    let shared_axis = shared_fold_axis(&fold.dims)?;
    let shared_extent = fold.dims[shared_axis];
    let fold_elems = fold.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let min_extent = if shared_axis == fold.dims.len() - 1 {
        let raw_width = raw_fold_along_width(part, &loops.inputs, &loops.outputs);
        if raw_width > 1 { super::BLOCK.saturating_mul(raw_width) } else { super::BLOCK * 4 }
    } else {
        super::BLOCK * 4
    };
    if shared_extent < min_extent {
        return None;
    }
    let multi_pass = !fold.then.is_empty() || fold.stage_count() > 1;
    let under_occupied = rows.saturating_mul(WARP) < device.resident;
    let wide_fold = fold_elems > 4096;
    (multi_pass || under_occupied || wide_fold).then_some((smem_bytes, bcast_base))
}

/// Aligned vector width and largest vectorized input/in-fold-store byte count along the
/// innermost fold axis of `part` (after cooperative group balancing and live-access recheck),
/// returning `(1, 0)` when scalar.
fn fold_along_width(part: &Part, inputs: &[Buffer], outputs: &[Buffer], group: Option<u64>) -> (u64, u64) {
    let (Some(fold_spec), Some(ctx)) = (part.fold.as_ref(), fold_along_context(part)) else {
        return (1, 0);
    };
    let live_fold_loads = || {
        part.nodes.iter().enumerate().filter(|(nth, _)| ctx.reached[*nth]).filter_map(|(_, node)| match node {
            Node::Load { input, at } => Some((at, &inputs[*input])),
            _ => None,
        })
    };
    let live_fold_stores = || {
        part.stores
            .iter()
            .enumerate()
            .filter(|&(nth, _)| ctx.fold_stores[nth])
            .map(|(_, store)| (&store.at, &outputs[store.output]))
    };
    let width = raw_fold_along_width(part, inputs, outputs);
    let width = if let Some(group) = group
        && shared_fold_axis(&fold_spec.dims) == Some(fold_spec.dims.len() - 1)
    {
        let balanced = group_balanced_lanes(width, ctx.extent, group);
        if ctx.extent.is_multiple_of(balanced) { balanced } else { width }
    } else {
        width
    };
    // Re-check live fold-load/store eligibility at the balanced lane cap (e.g. a 64-element `Pred`
    // warp fold balances to `lanes = 2`, where `2 * 1 B < 4 B` cannot emit any vector access).
    let cap = max_pow2_at_most(width);
    let whole = live_fold_loads()
        .chain(live_fold_stores())
        .filter(|(at, buffer)| {
            best_vector_lanes(at, ctx.along_fold, buffer.ty.bytes(), cap, &ctx.extents, &ctx.raw_needs).is_some()
        })
        .map(|(_, buffer)| buffer.count.saturating_mul(buffer.ty.bytes()))
        .max()
        .unwrap_or(0);
    if width > 1 && whole > 0 { (width, whole) } else { (1, 0) }
}

/// Target-independent vectorization and warp-utilization summary `(col_lanes, fold_lanes,
/// shared_warp_lanes)` for a simplified `part`, used by `Loops::share_same_grid_parts` to
/// guarantee merged parts never lose vector width or warp lane utilization.
pub(super) fn part_vector_profile(part: &Part, inputs: &[Buffer], outputs: &[Buffer]) -> (u64, u64, u64) {
    match &part.fold {
        None => (column_lanes(part, inputs, outputs), 1, 0),
        Some(fold) if !fold.joined.is_empty() => {
            let (along, _) = fold_along_width(part, inputs, outputs, Some(WARP));
            let shared = shared_fold_axis(&fold.dims).map_or(0, |ax| fold.dims[ax]).min(WARP);
            (1, along, shared)
        }
        Some(_) => {
            let (along, _) = fold_along_width(part, inputs, outputs, None);
            (column_lanes(part, inputs, outputs), along, 0)
        }
    }
}

/// How the steps of one part are shared out. A split fold's long pieces and
/// remainder share a grid, whose total number of active vectors is checked below.
/// When `vectorize_non_folding` is false (the whole `Loops` already fits in one
/// scalar block `<= BLOCK`), non-folding parts stay scalar to preserve full warp
/// parallelism and avoid sub-warp PTX unrolling.
fn shares(part: &Part, loops: &Loops, device: Parallelism, vectorize_non_folding: bool, allow_cta: bool) -> Shares {
    if allow_cta && let Some(plan) = transpose::plan(part, loops, device) {
        let threads = plan.total_tiles * super::BLOCK;
        return Shares {
            axis: None,
            folds: false,
            lanes: 1,
            threads,
            group: 1,
            block_smem: 0,
            block_bcast_base: 0,
            streaming: None,
            tiled: Some(plan),
            histogram: None,
        };
    }
    if let Some(plan) = histogram::plan(part, loops, device, allow_cta) {
        return Shares {
            axis: None,
            folds: false,
            lanes: 1,
            threads: plan.threads,
            group: 1,
            block_smem: 0,
            block_bcast_base: 0,
            streaming: None,
            tiled: None,
            histogram: Some(plan),
        };
    }
    let kept = part.dims.len();
    let extents = part.extents();
    let loads = || {
        part.nodes.iter().filter_map(|node| match node {
            Node::Load { input, at } => Some((at, &loops.inputs[*input])),
            _ => None,
        })
    };
    // The bytes of the largest input of which loads read whole vectors along `axis`.
    let widest = |axis: usize, extent: u64, needs: &[Needs]| {
        let cap = max_pow2_at_most(extent);
        let whole = loads().filter(|(at, buffer)| {
            best_vector_lanes(at, axis, buffer.ty.bytes(), cap, &extents, needs).is_some()
        });
        whole.map(|(_, buffer)| buffer.count.saturating_mul(buffer.ty.bytes())).max().unwrap_or(0)
    };
    let coop = part.fold.as_ref().is_some_and(|fold| !fold.joined.is_empty() && !fold.dims.is_empty());
    let (group, block_smem, block_bcast_base) = if coop {
        if let Some((smem, bcast)) = plan_block_fold(part, loops, device, allow_cta) {
            (super::BLOCK, smem, bcast)
        } else {
            (WARP, 0, 0)
        }
    } else {
        (1, 0, 0)
    };
    let fold = part.fold.as_ref().and_then(|fold| fold.dims.last()).copied();
    let has_fold_stores = part.fold_store_flags().into_iter().any(|f| f);
    let along_fold = kept + part.fold.as_ref().map_or(0, |fold| fold.dims.len()).saturating_sub(1);
    let outer: u64 = part.dims.iter().rev().skip(1).product();
    let columns = part.dims.split_last().filter(|_| !coop).and_then(|(&extent, prefix)| {
        let axis = prefix.len();
        let raw_needs = needs_of(part, Some(axis), Some(0), 1);
        let width = column_vector_width(part, (&loops.inputs, &loops.outputs), (axis, extent), (&extents, &raw_needs));
        let largest = widest(axis, extent, &raw_needs);
        let candidates = fold.filter(|&n| n >= AHEAD && !has_fold_stores).and_then(|_| {
            part.nodes.iter().enumerate().filter_map(|(nth, node)| {
                let Node::Load { input, at } = node else { return None };
                let buffer = loops.inputs[*input];
                let grid = device.stream_grid(buffer, extent)?;
                let bytes = buffer.count.checked_mul(buffer.ty.bytes())?;
                (raw_needs[nth].fold && bytes >= largest
                    && is_vector(at, axis, grid.lanes, &extents, &raw_needs) && at.factor(along_fold).is_some_and(|by| by != 0)
                    && part.fold.as_ref().is_some_and(|fold| part.reached(&fold.next)[nth])).then_some((bytes, grid))
            }).max_by_key(|(bytes, _)| *bytes)
        });
        let (largest, stream) = candidates.map_or((largest, None), |(bytes, grid)| (bytes, Some(grid)));
        if let Some(grid) = stream {
            let width = grid.lanes;
            let vec_needs = needs_of(part, Some(axis), Some(0), width);
            let whole = stores_vectorize(part, &loops.outputs, (axis, width), (&extents, &vec_needs), (device.sums, true));
            return whole.then_some((axis, width, largest, Some(grid)));
        }
        if part.fold.is_none() && !vectorize_non_folding {
            return None;
        }
        let min_threads = if part.fold.is_some() { device.resident } else { 0 };
        let chosen = select_column_lanes(
            part,
            &loops.outputs,
            (axis, extent, outer),
            (&extents, width),
            (device.sums, min_threads),
        );
        if chosen <= 1 {
            return None;
        }
        let vec_needs = needs_of(part, Some(axis), Some(0), chosen);
        let largest = widest(axis, chosen, &vec_needs);
        Some((axis, chosen, largest, None))
    });
    let along_it = fold.and_then(|_| {
        let (width, whole) = fold_along_width(part, &loops.inputs, &loops.outputs, (group > 1).then_some(group));
        (width > 1 && whole >= columns.map_or(0, |(_, _, bytes, _)| bytes)).then_some(width)
    });
    let (axis, lanes, folds, streaming) = if let Some(width) = along_it {
        (Some(along_fold), width, true, None)
    } else if let Some((axis, width, _, stream)) = columns {
        (Some(axis), width, false, stream)
    } else {
        (None, 1, false, None)
    };
    let mut found = Shares {
        axis,
        folds,
        lanes,
        threads: 0,
        group,
        block_smem,
        block_bcast_base,
        streaming,
        tiled: None,
        histogram: None,
    };
    found.threads = outer.saturating_mul(found.along(part)).saturating_mul(group);
    found
}

/// Threads of a warp.
pub(super) const WARP: u64 = 32;

/// Turns of a loop whose loads a thread puts in flight together, each turn's before it uses any.
pub(super) const AHEAD: u64 = 4;

/// A part whose cooperative thread group (`WARP` = 32 or `BLOCK` = 256) shares each step's fold.
struct Warp {
    /// Register holding this thread's index `0..group` within its cooperative group.
    lane: String,
    /// Cooperative thread group size (`WARP` = 32 or `BLOCK` = 256).
    group: u64,
    /// Broadcast scratch offset in dynamic SMEM (`max_stage_len * 64` when `group == BLOCK`, else `0`).
    bcast_base: u64,
}

pub(super) const fn is_half(ty: Ty) -> bool {
    matches!(ty, Ty::Bf16 | Ty::F16)
}

/// The registers that the bits of an element are in on their way from memory or to it.
pub(super) const fn moved_in(ty: Ty) -> Bank {
    match ty.bytes() {
        8 => Bank::B64,
        2 if is_half(ty) => Bank::B16,
        _ => Bank::B32,
    }
}

/// What a load or store of one element moves.
pub(super) const fn moved_as(ty: Ty) -> &'static str {
    match ty.bytes() {
        1 => "u8",
        2 if is_half(ty) => "b16",
        2 => "u16",
        4 => "b32",
        _ => "b64",
    }
}

/// What does not have to be worked out again.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Known {
    /// A node, for a step of the vector.
    Node(usize, u64),
    /// The bits of one that is a float of 16.
    Raw(usize, u64),
    /// An index atom, for a step of the vector, at narrow (`false` = `u32`) or wide (`true` = `u64`) width.
    Atom(Atom, u64, bool),
    /// The address of the element that a node loads, or a store stores, in the first step of the vector.
    Address(usize, bool),
    /// Shared `(operand, step, is_cos)` result for a paired `Sine`/`Cosine` on the same operand.
    SinCos(usize, u64, bool),
    /// Loop-invariant tensor row/slice base pointer `(base_reg, inv_index, elem_bytes)` hoisted
    /// before a fold or `then` loop.
    LoopBase(String, Index, u64),
}

fn atom_outer_only(atom: &Atom, outer_dims: usize, exclude_axis: Option<usize>) -> bool {
    match atom {
        Atom::Dim(d) => *d < outer_dims && exclude_axis != Some(*d),
        Atom::Start(..) => false,
        Atom::Div(inner, _) | Atom::Mod(inner, _) => {
            inner.terms.iter().all(|(a, _)| atom_outer_only(a, outer_dims, exclude_axis))
        }
    }
}

/// Splits `at` into `(inv, var)` where `inv` depends strictly on outer part dimensions
/// (`0..outer_dims`, excluding any vectorized outer column axis) and `var` holds the remaining
/// inner-loop terms and constant. Only splits when `at.constant >= 0` and all term factors are
/// positive so both halves remain non-negative under unsigned PTX arithmetic.
fn split_invariant_index(at: &Index, outer_dims: usize, exclude_axis: Option<usize>) -> Option<(Index, Index)> {
    if at.constant < 0 || at.terms.iter().any(|&(_, c)| c <= 0) {
        return None;
    }
    let mut inv_terms = Vec::new();
    let mut var_terms = Vec::new();
    for (atom, coeff) in &at.terms {
        if atom_outer_only(atom, outer_dims, exclude_axis) {
            inv_terms.push((atom.clone(), *coeff));
        } else {
            var_terms.push((atom.clone(), *coeff));
        }
    }
    if inv_terms.is_empty() || var_terms.is_empty() {
        return None;
    }
    Some((
        Index { terms: inv_terms, constant: 0 },
        Index { terms: var_terms, constant: at.constant },
    ))
}

/// Active unrolled-turn address sharing across an [`AHEAD`]-unrolled fold or `then` batch:
/// turn 0 records `(turn0_addr, stride_bytes_per_elem)` for linear accesses; turns `t >= 1`
/// reuse `turn0_addr` with immediate PTX byte offsets `[addr + off]`.
struct UnrollBatch {
    dim: usize,
    turn_offset: u64,
    addrs: HashMap<(usize, bool), (String, i64)>,
}

/// What a node depends on.
#[derive(Clone, Copy, Default)]
pub(super) struct Needs {
    axis: bool,
    /// The fold's counters, or what it holds.
    pub(super) fold: bool,
    /// The counters after its fold ([`Fold::then`]).
    pub(super) then: bool,
}

/// Per-thread 32-bit register budget reserved for register-resident warp-fold caching/preissue,
/// derived from the caller's target SM facts (`(block_registers / resident_threads) / 2`).
fn fold_reg_budget(facts: &NvidiaTargetFacts) -> u64 {
    u64::from(facts.block_registers / facts.resident_threads.max(1)) / 2
}

/// Live 16-bit half-register equivalents occupied by one loaded element of `ty` in `Body::load`:
/// `Bf16`/`F16` stay packed in `Bank::B16` (1 half-reg), 64-bit values take 2 32-bit regs
/// (4 half-regs), and all other types unpack into 1 32-bit/predicate register (2 half-regs).
pub(super) const fn live_half_regs(ty: Ty) -> u64 {
    match ty {
        Ty::Bf16 | Ty::F16 => 1,
        Ty::S64 | Ty::U64 | Ty::F64 => 4,
        _ => 2,
    }
}

/// Whether each node of `part` depends transitively on `Node::Held(h)` with `h >= min_held`
/// (including via `Atom::Start` in load/count indices), so pre-issuing it ahead of `fold_once`
/// would read an active stage accumulator updated by earlier turns.
fn depends_on_held_from(part: &Part, min_held: usize) -> Vec<bool> {
    let mut dep = vec![false; part.nodes.len()];
    for (nth, node) in part.nodes.iter().enumerate() {
        dep[nth] = matches!(*node, Node::Held(h) if h >= min_held)
            || operands(node).into_iter().any(|op| dep[op]);
    }
    dep
}

/// Live fold loads for `roots` eligible for pre-issue ahead of `fold_once` (excluding active-stage
/// `Node::Held`-dependent loads and loads whose predicate guard depends on an active `Node::Held`
/// accumulator updated by earlier turns).
fn fold_preissue_loads_for(
    part: &Part,
    roots: &[usize],
    held_dep: &[bool],
    masked_loads: &HashMap<usize, (usize, bool)>,
) -> Vec<usize> {
    let reached = part.reached(roots);
    let fold_counter_dep = part.turned_by(&|dim| part.zone(dim) == super::Zone::Fold);
    (0..part.nodes.len())
        .filter(|&nth| {
            reached[nth]
                && fold_counter_dep[nth]
                && !held_dep[nth]
                && matches!(part.nodes[nth], Node::Load { .. })
                && masked_loads.get(&nth).is_none_or(|&(pred, _)| !held_dep[pred])
        })
        .collect()
}

/// Live `then` loads eligible for pre-issue across unrolled epilogue turns.
fn then_preissue_loads(part: &Part, roots: &[usize], needs: &[Needs]) -> Vec<usize> {
    let reached = part.reached(roots);
    (0..part.nodes.len())
        .filter(|&nth| reached[nth] && needs[nth].then && matches!(part.nodes[nth], Node::Load { .. }))
        .collect()
}

/// Maps every `Node::Load` consumed exclusively through one branch of a `Node::Select(pred, a, b)`
/// (directly or through single-use `Convert`/`Bitcast`/`Unary` chains) to `(pred, invert)`, where
/// `pred` does not depend on any `Node::Held` accumulator or on a narrower loop zone (`Fold`/`Then`)
/// than the load itself. Single-use chain counts plus `Part::types`'s strict SSA ordering (`op < id`)
/// already guarantee `pred` cannot depend on `load_id` (nor form any cycle across multiple guards).
fn masked_load_guards(part: &Part, use_counts: &[u32]) -> HashMap<usize, (usize, bool)> {
    let fold_dep = part.turned_by(&|dim| part.zone(dim) == super::Zone::Fold);
    let then_dep = part.turned_by(&|dim| part.zone(dim) == super::Zone::Then);
    let held_dep = depends_on_held_from(part, 0);
    let trace_load = |mut cur: usize| -> Option<usize> {
        for _ in 0..part.nodes.len() {
            if use_counts[cur] != 1 {
                return None;
            }
            match &part.nodes[cur] {
                Node::Load { .. } => return Some(cur),
                Node::Convert(_, inner) | Node::Bitcast(_, inner) | Node::Unary(_, inner) => {
                    cur = *inner;
                }
                _ => return None,
            }
        }
        None
    };
    let mut guards = HashMap::new();
    for node in &part.nodes {
        let Node::Select(pred, yes, no) = *node else {
            continue;
        };
        if held_dep[pred] {
            continue;
        }
        for (branch, invert) in [(yes, false), (no, true)] {
            if let Some(load_id) = trace_load(branch)
                && (!fold_dep[pred] || fold_dep[load_id])
                && (!then_dep[pred] || then_dep[load_id])
            {
                guards.entry(load_id).or_insert((pred, invert));
            }
        }
    }
    guards
}

/// Groups `loads` into topological dependency levels (`level 0` = direct loads independent of
/// other pre-issued loads, `level 1` = indirect/gathered or predicate-guarded loads depending on
/// a level-0 load, etc.) via an iterative Kahn topological sweep over SSA operand edges plus
/// `masked_loads` guard edges so `unrolled_turns` bursts all direct index/weight/predicate loads
/// across every unrolled turn before issuing dependent gathered or predicated data loads.
fn load_levels(
    part: &Part,
    loads: &[usize],
    masked_loads: &HashMap<usize, (usize, bool)>,
) -> Vec<Vec<usize>> {
    let n = part.nodes.len();
    let mut in_loads = vec![false; n];
    for &nth in loads {
        in_loads[nth] = true;
    }
    let mut indeg = vec![0usize; n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (nth, node) in part.nodes.iter().enumerate() {
        for op in operands(node) {
            succs[op].push(nth);
            indeg[nth] += 1;
        }
        if let Some(&(guard_pred, _)) = masked_loads.get(&nth) {
            succs[guard_pred].push(nth);
            indeg[nth] += 1;
        }
    }
    let mut ready = std::collections::VecDeque::new();
    for (nth, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            ready.push_back(nth);
        }
    }
    let mut pred_max: Vec<Option<usize>> = vec![None; n];
    let mut load_depth: Vec<Option<usize>> = vec![None; n];
    while let Some(u) = ready.pop_front() {
        let out_depth = if in_loads[u] {
            Some(pred_max[u].map_or(0, |d| d + 1))
        } else {
            pred_max[u]
        };
        load_depth[u] = out_depth;
        for &v in &succs[u] {
            if let Some(d) = out_depth {
                pred_max[v] = Some(pred_max[v].map_or(d, |cur| cur.max(d)));
            }
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push_back(v);
            }
        }
    }
    let mut levels: Vec<Vec<usize>> = Vec::new();
    for &nth in loads {
        let lvl = load_depth[nth].unwrap_or(0);
        if levels.len() <= lvl {
            levels.resize_with(lvl + 1, Vec::new);
        }
        levels[lvl].push(nth);
    }
    levels
}

/// Whether [`Body::ahead_loop`] (`AHEAD` turns of `stride` each starting from `at_0 < stride`)
/// covers `[0, end)` completely on every thread so the scalar tail loop is unreachable.
fn ahead_loop_covers_all(stride: u64, end: u64) -> bool {
    stride > 0 && end > 0 && stride.checked_mul(AHEAD).is_some_and(|chunk| end.is_multiple_of(chunk))
}

/// Direct consumer counts per node in `part` (across node operands, stores, and fold roots),
/// computed once per part so `half_store_f32` checks single-consumer eligibility in O(1).
fn node_use_counts(part: &Part) -> Vec<u32> {
    let mut uses = vec![0u32; part.nodes.len()];
    let mut bump = |idx: usize| {
        if let Some(slot) = uses.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
    };
    for node in &part.nodes {
        for op in operands(node) {
            bump(op);
        }
    }
    for store in &part.stores {
        bump(store.of);
        if let Some(when) = store.when {
            bump(when);
        }
        for start in store.at.starts() {
            bump(start);
        }
    }
    if let Some(fold) = &part.fold {
        for &n in fold.inits.iter().chain(&fold.next).chain(&fold.joined) {
            bump(n);
        }
    }
    uses
}

/// Operands that feed both a live `Unary::Sine` and a live `Unary::Cosine` in `part`,
/// allowing both to share one range reduction and quarter polynomial via `Writer::sincos`.
fn paired_sincos(part: &Part, uses: &[u32]) -> Vec<bool> {
    let mut mask = vec![0u8; part.nodes.len()];
    for (nth, node) in part.nodes.iter().enumerate() {
        if uses[nth] == 0 {
            continue;
        }
        match node {
            Node::Unary(Unary::Sine, a) => mask[*a] |= 1,
            Node::Unary(Unary::Cosine, a) => mask[*a] |= 2,
            _ => {}
        }
    }
    mask.into_iter().map(|m| m == 3).collect()
}

/// Register cache carrying unrolled warp-fold loads (1-D or flattened multi-dim full-warp turns
/// plus optional partial-warp tail turn) from their first fold stage into later fold stages and/or
/// a matching unrolled `then` epilogue (e.g. 1-launch Softmax `max -> sum_exp -> div`, masked
/// Softmax caching both `x` from stage 0 and `mask` from stage 1, LayerNorm `mean -> var -> norm`,
/// or `[4, 64] <-> [256]`) so every reused input is read from HBM once within the SM's occupancy
/// register budget.
struct FoldCache {
    fold_first: usize,
    fold_len: usize,
    then_first: usize,
    then_len: usize,
    flat_extents: Vec<u64>,
    fold_map: Vec<Index>,
    then_map: Vec<Index>,
    full_turns: u64,
    tail_lanes: u64,
    turn: u64,
    /// Active fold stage (`Some(s)`), or `None` when replaying inside the `then` epilogue.
    stage_idx: Option<usize>,
    preissue_stages: Vec<bool>,
    preissue_then: bool,
    cached_half_regs: u64,
    /// First fold stage `s` where each cached `(input, canonical_index)` is recorded; every later
    /// stage (`> s`) and `then` (`stage_idx == None`) replays from `regs`.
    first_stage: HashMap<(usize, Index), usize>,
    regs: HashMap<(u64, usize, Index, u64), String>,
}

/// Maps each counter of `dims` onto a chained reverse div/rem expression over `flat_dim` so
/// `Index::joined` rejoins arbitrary N-D linear combinations (`2-D`, `3-D` `[2, 2, 64]`, etc.)
/// back to `Index::dim(flat_dim)`.
fn chained_unravel(flat_dim: usize, dims: &[u64], flat_extents: &[u64]) -> Vec<Index> {
    let mut map = vec![Index::default(); dims.len()];
    let mut cur = Index::dim(flat_dim);
    for (i, &d) in dims.iter().enumerate().rev() {
        if d <= 1 {
            map[i] = Index::constant(0);
        } else if i == 0 || dims[..i].iter().all(|&prev| prev <= 1) {
            map[i] = cur.clone().over(flat_extents);
        } else {
            map[i] = cur.clone().rem(d, flat_extents);
            cur = cur.div(d, flat_extents);
        }
    }
    map
}

fn canonicalize_flat_index(
    at: &Index,
    start: usize,
    len: usize,
    map: &[Index],
    flat_extents: &[u64],
) -> Index {
    at.with_dims(
        &|d| {
            if d >= start && d < start + len {
                map[d - start].clone()
            } else {
                Index::dim(d)
            }
        },
        flat_extents,
    )
    .over(flat_extents)
}

impl FoldCache {
    fn canonicalize(&self, at: &Index) -> Index {
        let (start, len, map) = match self.stage_idx {
            Some(_) => (self.fold_first, self.fold_len, &self.fold_map),
            None => (self.then_first, self.then_len, &self.then_map),
        };
        canonicalize_flat_index(at, start, len, map, &self.flat_extents)
    }

    fn records_in_stage(&self, stage: usize) -> bool {
        self.first_stage.values().any(|&s| s == stage)
    }
}

pub(super) struct Body<'a> {
    pub(super) out: Writer,
    fold_reg_budget: u64,
    thread_registers: u32,
    sums: bool,
    loops: &'a Loops,
    /// The base address of each input and output.
    pub(super) inputs: Vec<String>,
    pub(super) outputs: Vec<String>,
    /// Loaded registers for each runtime scalar parameter (`s0`, `s1`, ...).
    scalars: Vec<String>,
    /// Whether indices take 64 bits.
    pub(super) wide: bool,
    part: &'a Part,
    extents: Vec<u64>,
    types: Vec<Ty>,
    node_uses: Vec<u32>,
    sincos_paired: Vec<bool>,
    masked_loads: HashMap<usize, (usize, bool)>,
    fold_stores: Vec<bool>,
    needs: Vec<Needs>,
    axis: Option<usize>,
    lanes: u64,
    folds: bool,
    /// The registers of the counters. The axis' is where the vector starts.
    pub(super) counters: Vec<String>,
    /// Whether loads may be of whole vectors.
    vectors: bool,
    /// The column steps one thread owns, when the fold narrows the load.
    stream_lanes: Option<u64>,
    /// What is known here, and in what is around it.
    known: Vec<HashMap<Known, String>>,
    /// What the fold has come to, by what it holds and by step of the vector.
    held: Vec<Vec<String>>,
    /// What another thread's share of it has come to, by what it holds.
    beside: Vec<String>,
    warp: Option<Warp>,
    /// Buffer alignments required by the vector instructions actually
    /// emitted for this part, including those after a shared fold.
    alignment: BTreeMap<String, u64>,
    /// Deferred `(text_index, fallback_label)` placeholders patched in `Body::part` only when
    /// `alignment` is non-empty (dropped otherwise so no dead alignment guard is ever emitted).
    unaligned_branches: Vec<(usize, String)>,
    fold_cache: Option<FoldCache>,
    unroll: Option<UnrollBatch>,
}

/// `loops` for a target that adds vectors of floats to memory if `sums`.
/// The step each part of `shares` starts at, aligned to a whole CTA (`BLOCK`) for tiled SMEM
/// transposes and CTA-wide block folds or a warp (`WARP`) for warp-shared folds, and the total
/// steps of all parts.
pub(super) fn laid_out(shares: &[Shares]) -> Result<(Vec<u64>, u64), LoopsError> {
    let mut starts = Vec::with_capacity(shares.len());
    let mut steps = Some(0u64);
    for part in shares {
        let align = if part.tiled.is_some() || part.histogram.is_some() { super::BLOCK } else { part.group };
        let start = steps.and_then(|end| if align > 1 { end.checked_next_multiple_of(align) } else { Some(end) });
        starts.push(start.unwrap_or(0));
        steps = start.and_then(|start| start.checked_add(part.threads));
    }
    let steps = steps.filter(|steps| *steps < u64::MAX).ok_or(LoopsError::TooLarge)?;
    Ok((starts, steps))
}

pub(super) fn distribution(loops: &Loops, device: Parallelism, allow_cta: bool) -> Vec<Shares> {
    // Prefer scalar when the entire `Loops` already fits within one block (`<= BLOCK` threads),
    // retaining vector packing whenever scalar threads would exceed one block (including multipart
    // phases that pack into one block and multi-block layout loops below `device.resident`).
    let scalar_steps = loops.parts.iter().try_fold(0u64, |acc, part| {
        let warp = part.fold.as_ref().is_some_and(|fold| !fold.joined.is_empty() && !fold.dims.is_empty());
        let start = if warp { acc.checked_next_multiple_of(WARP)? } else { acc };
        let threads = part
            .dims
            .iter()
            .try_fold(1u64, |p, &d| p.checked_mul(d))?
            .checked_mul(if warp { WARP } else { 1 })?;
        start.checked_add(threads)
    });
    let vectorize_non_folding = scalar_steps.is_none_or(|steps| steps > super::BLOCK);
    let mut all: Vec<_> = loops
        .parts
        .iter()
        .map(|part| shares(part, loops, device, vectorize_non_folding, allow_cta))
        .collect();
    // If whole-CTA tiled transposes or block folds would exceed the CUDA X-grid ceiling, fall back
    // to non-CTA scheduling so CTA expansion never refuses a launch that standard loops can emit.
    if allow_cta
        && all.iter().any(|part| part.tiled.is_some() || part.histogram.is_some() || part.block_smem > 0)
        && !laid_out(&all)
            .is_ok_and(|(_, steps)| steps.div_ceil(super::BLOCK) <= u64::from(super::CUDA_MAX_GRID_X))
    {
        return distribution(loops, device, false);
    }
    // Split remainders share one grid with the longer pieces. Only
    // parts with the same issue window contribute to its coverage.
    let mut active = HashMap::new();
    for part in &all {
        if let Some(grid) = part.streaming {
            let threads = active.entry(grid).or_insert(0u64);
            *threads = threads.saturating_add(part.threads);
        }
    }
    for (part, chosen) in loops.parts.iter().zip(&mut all) {
        if let Some(grid) = chosen.streaming && active[&grid] < grid.threads {
            *chosen = shares(part, loops, Parallelism { stream: None, ..device }, vectorize_non_folding, allow_cta);
        }
    }
    all
}

/// Show that unconditional stores to fresh results partition each result
/// into contiguous intervals. A counter of stride S and extent N appends
/// N adjacent copies of an interval of length S, in either direction.
/// Sorting the strides permits transposes as well as row-major writes.
/// Arbitrary remainders, dynamic indices and overlapping intervals need
/// the ordinary sweep instead. In-place results were already initialized.
fn covers_results(loops: &Loops) -> bool {
    let mut intervals = vec![Vec::new(); loops.outputs.len()];
    for part in &loops.parts {
        let extents = part.extents();
        let fold_stores = part.fold_store_flags();
        for (nth, store) in part.stores.iter().enumerate() {
            if loops.in_place.iter().any(|&(result, _)| result == store.output) {
                continue;
            }
            let is_fold_store = fold_stores[nth];
            // Part::check has ruled out predicates and accumulation on
            // these outputs and checked every index against its bounds.
            let mut strides = Vec::new();
            for (atom, stride) in &store.at.terms {
                let Atom::Dim(dim) = *atom else { return false };
                if !is_fold_store && part.zone(dim) == super::Zone::Fold { return false; }
                if is_fold_store && part.zone(dim) == super::Zone::Then { return false; }
                if extents[dim] > 1 { strides.push((stride.unsigned_abs(), extents[dim])); }
            }
            strides.sort_unstable();
            let mut width = 1u64;
            for (stride, extent) in strides {
                if stride != width { return false; }
                width *= extent;
            }
            let (low, high) = store.at.bounds(&extents);
            intervals[store.output].push((low as u64, high as u64 + 1));
        }
    }
    for (i, spans) in intervals.iter_mut().enumerate() {
        if loops.in_place.iter().any(|&(result, _)| result == i) { continue; }
        spans.sort_unstable();
        let through = spans.iter().try_fold(0, |end, &(lo, hi)| (lo == end).then_some(hi));
        if through != Some(loops.outputs[i].count) { return false; }
    }
    true
}

pub(super) fn steps_in(loops: &Loops, device: Parallelism, allow_cta: bool) -> Result<u64, LoopsError> {
    Ok(laid_out(&distribution(loops, device, allow_cta))?.1)
}

/// Maximum increment added to a loop counter in one step (`AHEAD * BLOCK * VECTOR`), reserving
/// headroom below `u32::MAX` so 32-bit counter loops never wrap on their exit add.
const COUNTER_HEADROOM: u64 = AHEAD * super::BLOCK * VECTOR;

/// Whether any loop counter dimension or post-fold product of `part` requires 64-bit counter math.
fn part_counters_exceed_u32(part: &Part) -> bool {
    let limit = u64::from(u32::MAX) - COUNTER_HEADROOM;
    part.dims.iter().any(|&d| d > limit)
        || part.fold.as_ref().is_some_and(|fold| {
            fold.dims.iter().any(|&d| d > limit)
                || fold
                    .dims
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .is_none_or(|all| all > limit)
                || fold
                    .then
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .is_none_or(|all| all > limit)
        })
}

/// Upper bound on loop/combine iterations executed by one thread of `part` in a kernel of `steps`
/// threads (accounting for every fold stage, post-fold `then`, and non-unique atomic retries).
fn part_turns(part: &Part, shares: &Shares, steps: u64) -> u64 {
    if let Some(hist) = &shares.histogram {
        return hist.total_items.div_ceil(shares.threads.max(1)).saturating_add(1);
    }
    let product = |dims: &[u64]| dims.iter().fold(1u64, |all, dim| all.saturating_mul(*dim));
    let folds = part.fold.as_ref().map_or(0, |fold| {
        let then = if fold.then.is_empty() { 0 } else { product(&fold.then) };
        product(&fold.dims)
            .saturating_mul(fold.stage_count() as u64)
            .saturating_add(then)
    });
    let combined = part.stores.iter().filter(|store| store.by.is_some() && !store.unique).count() as u64;
    shares.lanes.saturating_mul(folds.saturating_add(combined.saturating_mul(steps)))
}

#[allow(dead_code)]
pub(super) fn write(loops: &Loops, facts: &NvidiaTargetFacts, device: Parallelism) -> Result<Written, LoopsError> {
    write_with_launch(loops, facts, device, LoopsLaunch::default(), None)
}

/// Project each issuing group back to its source schedule tile. A fold
/// shares one coordinate across its whole cooperative group. A vector
/// must stay inside a tile even when the source maps x to columns.
#[derive(Clone, Copy)]
struct Coordinate {
    threads: u64,
    period: u64,
    divisor: u64,
}

impl Coordinate {
    fn emit(self, out: &mut Writer, cta: &str) -> String {
        use crate::codegen::inst::{Axis, Imm, Operand, PtxInst, ScalarOp, SpecialReg};
        if self.period <= self.divisor {
            let zero = out.reg(Bank::B32);
            out.instruction(PtxInst::Scalar {
                op: ScalarOp::MovU32, dst: zero.as_str().into(), srcs: vec![Operand::Imm(Imm::Dec(0))],
            });
            return zero;
        }
        let mut emit = |bank, op, srcs| {
            let dst = out.reg(bank);
            out.instruction(PtxInst::Scalar { op, dst: dst.as_str().into(), srcs });
            Operand::Reg(dst.as_str().into())
        };
        let number = |n| Operand::Imm(Imm::Dec(n));
        let first = emit(Bank::B64, ScalarOp::MulWideU32, vec![Operand::Reg(cta.into()), number(self.threads)]);
        let tid = emit(Bank::B32, ScalarOp::MovU32, vec![Operand::Special(SpecialReg::Tid(Axis::X))]);
        let tid = emit(Bank::B64, ScalarOp::CvtU64U32, vec![tid]);
        let step = emit(Bank::B64, ScalarOp::AddU64, vec![first, tid]);
        let local = emit(Bank::B64, ScalarOp::RemU64, vec![step, number(self.period)]);
        let x = emit(Bank::B64, ScalarOp::DivU64, vec![local, number(self.divisor)]);
        let dst = out.reg(Bank::B32);
        out.instruction(PtxInst::Scalar { op: ScalarOp::CvtU32U64, dst: dst.as_str().into(), srcs: vec![x] });
        dst
    }
}

pub(super) fn write_with_launch(
    loops: &Loops,
    facts: &NvidiaTargetFacts,
    device: Parallelism,
    launch: LoopsLaunch,
    tile: Option<super::tiled::TileX>,
) -> Result<Written, LoopsError> {
    let mut scheduling = distribution(loops, device, true);
    let mut coordinate = None;
    if let Some(tile) = tile {
        let part = &loops.parts[0];
        let dim = part.dims.get(tile.axis).copied().unwrap_or(1);
        let share = &mut scheduling[0];
        if !share.folds && share.axis == Some(tile.axis)
            && (!tile.step.is_multiple_of(share.lanes) || !dim.is_multiple_of(share.lanes))
        {
            *share = shares(part, loops, device, false, true);
        }
        let lanes = if !share.folds && share.axis == Some(tile.axis) { share.lanes } else { 1 };
        let outer = part.dims[..tile.axis].iter().product::<u64>();
        let period = share.threads / outer;
        let divisor = (period / (dim / lanes)) * (tile.step.min(dim) / lanes);
        let block = super::threads(share.threads);
        if divisor != block || outer != 1 {
            coordinate = Some(Coordinate { threads: block, period, divisor });
        }
    }
    let shares = scheduling;
    let shared_bytes = shares
        .iter()
        .map(|s| {
            s.tiled
                .as_ref()
                .map_or(0, |plan| plan.smem_bytes)
                .max(s.block_smem)
                .max(s.histogram.as_ref().map_or(0, |plan| plan.smem_bytes))
        })
        .max()
        .unwrap_or(0);
    let (starts, steps) = laid_out(&shares)?;
    let threads = super::threads(steps);
    let max_step = steps.checked_next_multiple_of(threads);
    let wide = max_step.is_none_or(|m| m > u64::from(u32::MAX))
        || loops.parts.iter().any(part_counters_exceed_u32)
        || shares.iter().any(|s| {
            s.histogram
                .as_ref()
                .is_some_and(|h| h.total_items.checked_add(s.threads).is_none_or(|m| m > u64::from(u32::MAX)))
        });
    let (mut body, params) = Body::new_with_launch(
        loops,
        (loops.inputs.len(), loops.outputs.len()),
        &loops.scalars,
        wide,
        device.sums,
        facts,
        (launch, coordinate),
    );
    let (block, thread) = (body.out.reg(Bank::B32), body.out.reg(Bank::B32));
    body.out.put(format!("mov.u32 {block}, %ctaid.x;"));
    body.out.put(format!("mov.u32 {thread}, %tid.x;"));
    let step = if body.wide {
        let first = body.out.op(Bank::B64, "mul.wide.u32", &[&block, &threads.to_string()]);
        let thread = body.out.op(Bank::B64, "cvt.u64.u32", &[&thread]);
        body.out.op(Bank::B64, "add.u64", &[&first, &thread])
    } else {
        body.out.op(Bank::B32, "mad.lo.u32", &[&block, &threads.to_string(), &thread])
    };
    let end = body.out.label();
    body.leave_unless_below(&step, steps, &end);
    let mut done = 0;
    let mut fold_edges = Vec::new();
    for ((part, shares), first) in loops.parts.iter().zip(&shares).zip(starts) {
        if (shares.group > 1 || shares.tiled.is_some() || shares.histogram.is_some()) && shares.threads != 0 {
            fold_edges.extend([first, first + shares.threads - 1]);
        }
        let next = body.out.label();
        if first > done {
            // Those before the warp it starts at take no step.
            let before = body.below(&step, first);
            body.out.branch(end.as_ref(), Some((before.as_ref(), false)));
        }
        let last = first + shares.threads == steps;
        if !last {
            body.leave_unless_below(&step, first + shares.threads, &next);
        }
        let own = if first == 0 { step.clone() } else { body.index_op("sub", &[&step, &first.to_string()]) };
        body.part(part, shares, &own, &end)?;
        body.out.mark_label(next.as_ref());
        done = first + shares.threads;
    }
    body.out.mark_label(end.as_ref());
    if launch.uses_pdl {
        body.out.instruction(crate::codegen::inst::PtxInst::LaunchDependents);
    }
    body.out.instruction(crate::codegen::inst::PtxInst::Ret);
    let registers = body.out.registers();
    // A thread takes one step of one part, or a vector of them, each element at a time where they are not aligned: for
    // each, it folds all the part's fold dimensions and goes over those after the fold, and tries again to combine each
    // element into a place that other steps change, at most once for each step of the launch that does so before it
    // (`combine`).
    let turns = loops
        .parts
        .iter()
        .zip(&shares)
        .map(|(part, shares)| part_turns(part, shares, steps))
        .max()
        .unwrap_or(0);
    // A missed synchronizing site would normally cause a full sweep,
    // including its fresh-result coverage check. Only reach the site by
    // additional probes where that coverage follows from the write domains.
    if !fold_edges.is_empty() && !covers_results(loops) {
        fold_edges.clear();
    }
    Ok(Written { body: body.out.finish(), registers, params, steps, turns, fold_edges, shared_bytes })
}

/// The body of a kernel of one block that takes each of `phases` in turn, a barrier between them: each phase's parts
/// laid out from its first thread on, as `write` lays out those of one.
pub(super) fn write_phases(phases: &Phases, facts: &NvidiaTargetFacts, device: Parallelism) -> Result<Written, LoopsError> {
    let shares: Vec<_> = phases.phases.iter().map(|loops| distribution(loops, device, false)).collect();
    // Where each part's threads start in its phase, and how many the most of any phase takes.
    let mut starts: Vec<Vec<u64>> = Vec::with_capacity(shares.len());
    let mut steps = 0u64;
    for phase in &shares {
        let (own, end) = laid_out(phase)?;
        steps = steps.max(end);
        starts.push(own);
    }
    let wide = phases.phases.iter().flat_map(|loops| &loops.parts).any(part_counters_exceed_u32);
    let [given, stored] = phases.buffers();
    let all_scalars = phases.scalars();
    let first = &phases.phases[0];
    let (mut body, params) = Body::new(
        first,
        (given.len(), stored.len()),
        &all_scalars,
        wide,
        device.sums,
        facts,
    );
    let (kernel_inputs, kernel_outputs, kernel_scalars) = (body.inputs.clone(), body.outputs.clone(), body.scalars.clone());
    let thread = body.out.reg(Bank::B32);
    body.out.put(format!("mov.u32 {thread}, %tid.x;"));
    let step = if body.wide { body.out.op(Bank::B64, "cvt.u64.u32", &[&thread]) } else { thread };
    let mut given_at = 0usize;
    let mut scalar_at = 0usize;
    let slots = phases.slots();
    for (nth, ((loops, bound), (shares, starts))) in phases.phases.iter().zip(&phases.bound).zip(shares.iter().zip(&starts)).enumerate() {
        body.loops = loops;
        body.inputs = bound
            .iter()
            .map(|bound| match bound {
                Some((phase, output)) => kernel_outputs[slots[*phase][*output]].clone(),
                None => {
                    given_at += 1;
                    kernel_inputs[given_at - 1].clone()
                }
            })
            .collect();
        body.outputs = slots[nth].iter().map(|slot| kernel_outputs[*slot].clone()).collect();
        body.scalars = kernel_scalars[scalar_at..scalar_at + loops.scalars.len()].to_vec();
        scalar_at += loops.scalars.len();
        for ((part, shares), first) in loops.parts.iter().zip(shares).zip(starts) {
            // A thread takes the steps of at most one part of a phase, and goes on to the barrier after it.
            let next = body.out.label();
            if *first > 0 {
                let before = body.below(&step, *first);
                body.out.branch(next.as_ref(), Some((before.as_ref(), false)));
            }
            body.leave_unless_below(&step, first + shares.threads, &next);
            let own = if *first == 0 { step.clone() } else { body.index_op("sub", &[&step, &first.to_string()]) };
            body.part(part, shares, &own, &next)?;
            body.out.mark_label(next.as_ref());
        }
        if nth + 1 < phases.phases.len() {
            body.out.instruction(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true });
        }
    }
    body.out.instruction(crate::codegen::inst::PtxInst::Ret);
    let registers = body.out.registers();
    // A thread takes a part of each phase, the most turns of any of them.
    let turns = phases
        .phases
        .iter()
        .zip(&shares)
        .map(|(loops, shares)| {
            loops.parts.iter().zip(shares).map(|(part, shares)| part_turns(part, shares, steps)).max().unwrap_or(0)
        })
        .fold(0u64, u64::saturating_add);
    // All phases execute in one block.
    Ok(Written { body: body.out.finish(), registers, params, steps, turns, fold_edges: Vec::new(), shared_bytes: 0 })
}

impl<'a> Body<'a> {
    /// A body that has loaded the addresses of so many inputs and outputs, and their parameters' names. It computes
    /// numbers as `loops` do.
    pub(super) fn new(
        loops: &'a Loops,
        (inputs, outputs): (usize, usize),
        scalar_tys: &[Ty],
        wide: bool,
        sums: bool,
        facts: &NvidiaTargetFacts,
    ) -> (Self, Vec<String>) {
        Self::new_with_launch(
            loops,
            (inputs, outputs),
            scalar_tys,
            wide,
            sums,
            facts,
            (LoopsLaunch::default(), None),
        )
    }

    fn new_with_launch(
        loops: &'a Loops,
        (inputs, outputs): (usize, usize),
        scalar_tys: &[Ty],
        wide: bool,
        sums: bool,
        facts: &NvidiaTargetFacts,
        (launch, coordinate): (LoopsLaunch, Option<Coordinate>),
    ) -> (Self, Vec<String>) {
        let mut out = Writer::new(facts.target_sm);
        if launch.uses_pdl {
            out.instruction(crate::codegen::inst::PtxInst::DependencyWait);
        }
        let named = |kind: &str, count: usize| (0..count).map(|nth| format!("{kind}{nth}")).collect::<Vec<_>>();
        let (inputs, outputs) = (named("in", inputs), named("out", outputs));
        let scalar_names = named("s", scalar_tys.len());
        let mut params = [&inputs[..], &outputs[..], &scalar_names[..]].concat();
        if let Some(gate) = launch.dynamic_work {
            let dyn_name = match gate {
                DynamicWorkGate::Header(_) => "p_dyn_hdr",
                DynamicWorkGate::Word => "p_dyn_limit",
                DynamicWorkGate::Linear(_) => "p_dyn_extent",
            };
            params.push(dyn_name.to_owned());
            let cta = out.reg(Bank::B32);
            out.put(format!("mov.u32 {cta}, %ctaid.x;"));
            let cta = match coordinate {
                Some(index) => index.emit(&mut out, &cta),
                None => cta,
            };
            let raw_hdr = out.reg(Bank::B64);
            out.put(format!("ld.param.u64 {raw_hdr}, [{dyn_name}];"));
            let mut hdr = out.op(Bank::B64, "cvta.to.global.u64", &[&raw_hdr]);
            let active = match gate {
                DynamicWorkGate::Header(binding) => {
                    if binding.tile_limit_offset > 0 {
                        hdr = out.op(Bank::B64, "add.u64", &[&hdr, &binding.tile_limit_offset.to_string()]);
                    }
                    let limit = out.reg(Bank::B32);
                    out.put(format!("ld.global.u32 {limit}, [{hdr}];"));
                    let p = out.reg(Bank::Pred);
                    out.put(format!("setp.lt.u32 {p}, {cta}, {limit};"));
                    p
                }
                DynamicWorkGate::Word => {
                    let limit = out.reg(Bank::B32);
                    out.put(format!("ld.global.u32 {limit}, [{hdr}];"));
                    let p = out.reg(Bank::Pred);
                    out.put(format!("setp.lt.u32 {p}, {cta}, {limit};"));
                    p
                }
                DynamicWorkGate::Linear(g) => {
                    let raw_ext = out.reg(Bank::B32);
                    out.put(format!("ld.global.u32 {raw_ext}, [{hdr}];"));
                    let ext = out.op(Bank::B64, "cvt.u64.u32", &[&raw_ext]);
                    let rows = out.op(Bank::B64, "min.u64", &[&ext, &g.bound_0.to_string()]);
                    let active_threads = if g.dim0_lanes <= 1 {
                        let per_row = g.units_per_row * g.threads_per_group;
                        if per_row == 1 {
                            rows
                        } else {
                            out.op(Bank::B64, "mul.lo.u64", &[&rows, &per_row.to_string()])
                        }
                    } else {
                        let units = if g.units_per_row == 1 {
                            rows
                        } else {
                            out.op(Bank::B64, "mul.lo.u64", &[&rows, &g.units_per_row.to_string()])
                        };
                        let ceil_num = out.op(Bank::B64, "add.u64", &[&units, &(g.dim0_lanes - 1).to_string()]);
                        let groups = if g.dim0_lanes.is_power_of_two() {
                            out.op(
                                Bank::B64,
                                "shr.u64",
                                &[&ceil_num, &g.dim0_lanes.trailing_zeros().to_string()],
                            )
                        } else {
                            out.op(Bank::B64, "div.u64", &[&ceil_num, &g.dim0_lanes.to_string()])
                        };
                        if g.threads_per_group == 1 {
                            groups
                        } else {
                            out.op(Bank::B64, "mul.lo.u64", &[&groups, &g.threads_per_group.to_string()])
                        }
                    };
                    let cta64 = out.op(Bank::B64, "cvt.u64.u32", &[&cta]);
                    let cta_thread = if g.block_threads == 1 {
                        cta64
                    } else {
                        out.op(Bank::B64, "mul.lo.u64", &[&cta64, &g.block_threads.to_string()])
                    };
                    out.op(Bank::Pred, "setp.lt.u64", &[&cta_thread, &active_threads])
                }
            };
            let active_lbl = out.label();
            out.branch(active_lbl.as_ref(), Some((active.as_ref(), false)));
            if launch.uses_pdl {
                out.instruction(crate::codegen::inst::PtxInst::LaunchDependents);
            }
            out.instruction(crate::codegen::inst::PtxInst::Ret);
            out.mark_label(active_lbl.as_ref());
        }
        let mut pointer = |name: &String| {
            let at = out.reg(Bank::B64);
            out.put(format!("ld.param.u64 {at}, [{name}];"));
            out.op(Bank::B64, "cvta.to.global.u64", &[&at])
        };
        let inputs: Vec<String> = inputs.iter().map(&mut pointer).collect();
        let outputs: Vec<String> = outputs.iter().map(&mut pointer).collect();
        let scalars: Vec<String> = scalar_names
            .iter()
            .zip(scalar_tys)
            .map(|(name, ty)| {
                if ty.bytes() == 8 {
                    let reg = out.reg(Bank::B64);
                    out.put(format!("ld.param.u64 {reg}, [{name}];"));
                    reg
                } else {
                    let reg = out.reg(Bank::B32);
                    out.put(format!("ld.param.u32 {reg}, [{name}];"));
                    reg
                }
            })
            .collect();
        let body = Self {
            out,
            fold_reg_budget: fold_reg_budget(facts),
            thread_registers: facts.thread_registers,
            sums,
            loops,
            inputs,
            outputs,
            scalars,
            wide,
            part: &loops.parts[0],
            extents: Vec::new(),
            types: Vec::new(),
            node_uses: Vec::new(),
            sincos_paired: Vec::new(),
            masked_loads: HashMap::new(),
            fold_stores: Vec::new(),
            needs: Vec::new(),
            axis: None,
            lanes: 1,
            alignment: BTreeMap::new(),
            unaligned_branches: Vec::new(),
            fold_cache: None,
            unroll: None,
            folds: false,
            counters: Vec::new(),
            vectors: false,
            stream_lanes: None,
            known: Vec::new(),
            held: Vec::new(),
            beside: Vec::new(),
            warp: None,
        };
        (body, params)
    }

    /// The number that the loops, which are one step that stores one, make of inputs whose bits are in `given`.
    pub(super) fn number(&mut self, given: &[String]) -> Result<String, LoopsError> {
        let (loops, part) = (self.loops, &self.loops.parts[0]);
        self.part = part;
        self.extents = part.extents();
        self.types = part.types(&loops.inputs, &loops.scalars)?;
        self.node_uses = node_use_counts(part);
        self.masked_loads.clear();
        self.sincos_paired = paired_sincos(part, &self.node_uses);
        self.lanes = 1;
        self.needs = needs_of(part, None, Some(0), 1);
        self.known = vec![HashMap::new()];
        for (nth, node) in part.nodes.iter().enumerate() {
            if let Node::Load { input, .. } = node {
                let (ty, bits) = (loops.inputs[*input].ty, &given[*input]);
                if is_half(ty) {
                    self.know(Known::Raw(nth, 0), bits);
                } else {
                    let element = self.element(ty, bits, 0);
                    self.know(Known::Node(nth, 0), &element);
                }
            }
        }
        Ok(self.node(part.stores[0].of, 0))
    }

    /// The bank of indices.
    pub(super) const fn bank(&self) -> Bank {
        if self.wide { Bank::B64 } else { Bank::B32 }
    }

    /// An operation on indices.
    pub(super) fn index_op(&mut self, op: &str, args: &[&str]) -> String {
        let bits = if self.wide { 64 } else { 32 };
        self.out.op(self.bank(), &format!("{op}.u{bits}"), args)
    }

    pub(super) fn below(&mut self, at: &str, limit: u64) -> String {
        let bits = if self.wide { 64 } else { 32 };
        self.out.op(Bank::Pred, &format!("setp.lt.u{bits}"), &[at, &limit.to_string()])
    }

    pub(super) fn leave_unless_below(&mut self, at: &str, limit: u64, to: &str) {
        let inside = self.below(at, limit);
        self.out.branch(to.as_ref(), Some((inside.as_ref(), true)));
    }

    fn require_alignment(&mut self, base: &str, width: u64) {
        let aligned = self.alignment.entry(base.to_owned()).or_default();
        *aligned = (*aligned).max(width);
    }

    fn branch_if_unaligned(&mut self, scalars: &str) {
        self.unaligned_branches.push((self.out.position(), scalars.to_owned()));
    }

    /// Put the alignment predicate before the first use, once the actual
    /// vector instructions are known. A scalar operand cannot veto a
    /// naturally aligned load through a view of a different buffer.
    fn part(&mut self, part: &'a Part, shares: &Shares, step: &str, end: &str) -> Result<(), LoopsError> {
        let first = self.out.position();
        self.part_code(part, shares, step, end)?;
        let branches = std::mem::take(&mut self.unaligned_branches);
        let alignment = std::mem::take(&mut self.alignment);
        if !branches.is_empty() && !alignment.is_empty() {
            let predicate = self.out.reg(Bank::Pred);
            for (idx, target) in branches.into_iter().rev() {
                self.out.branch_at(idx, &target, Some((&predicate, false)));
            }
            let start = self.out.position();
            let mut by_width: BTreeMap<u64, String> = BTreeMap::new();
            for (base, width) in alignment {
                by_width
                    .entry(width)
                    .and_modify(|any| *any = self.out.op(Bank::B64, "or.b64", &[any, &base]))
                    .or_insert(base);
            }
            let mut bits: Option<String> = None;
            for (width, base) in by_width {
                let low = self.out.op(Bank::B32, "cvt.u32.u64", &[&base]);
                let low = self.out.op(Bank::B32, "and.b32", &[&low, &(width - 1).to_string()]);
                bits = Some(match bits {
                    None => low,
                    Some(previous) => self.out.op(Bank::B32, "or.b32", &[&previous, &low]),
                });
            }
            let bits = bits.expect("non-empty alignment produces alignment bitmask");
            self.out.put(format!("setp.ne.u32 {predicate}, {bits}, 0;"));
            self.out.move_before(start, first);
        }
        Ok(())
    }

    fn init_part_state(&mut self, part: &'a Part, detect_masked_loads: bool) -> Result<(), LoopsError> {
        self.part = part;
        self.extents = part.extents();
        self.types = part.types(&self.loops.inputs, &self.loops.scalars)?;
        self.node_uses = node_use_counts(part);
        self.sincos_paired = paired_sincos(part, &self.node_uses);
        self.masked_loads = if detect_masked_loads {
            masked_load_guards(part, &self.node_uses)
        } else {
            HashMap::new()
        };
        self.fold_stores = part.fold_store_flags();
        self.counters = vec![String::new(); self.extents.len()];
        self.known = vec![HashMap::new()];
        self.fold_cache = None;
        self.unroll = None;
        self.warp = None;
        Ok(())
    }

    pub(super) fn begin_histogram_part(&mut self, part: &'a Part) -> Result<(), LoopsError> {
        self.init_part_state(part, true)?;
        (self.axis, self.folds, self.lanes, self.vectors) = (None, false, 1, false);
        self.stream_lanes = None;
        self.needs = needs_of(part, None, None, 1);
        Ok(())
    }

    /// Writes what thread number `step` of a part does, which goes on at `end`.
    fn part_code(
        &mut self,
        part: &'a Part,
        shares: &Shares,
        step: &str,
        end: &str,
    ) -> Result<(), LoopsError> {
        if let Some(plan) = &shares.tiled {
            self.emit_transpose(part, plan, step, end)?;
            return Ok(());
        }
        if let Some(plan) = &shares.histogram {
            self.emit_small_histogram(part, plan, step, end)?;
            return Ok(());
        }
        let kept = part.dims.len();
        self.init_part_state(part, true)?;
        (self.axis, self.folds) = (shares.axis, shares.folds);
        self.stream_lanes = shares.streaming.map(|grid| grid.lanes);
        self.lanes = shares.lanes;
        self.needs = needs_of(part, shares.axis, Some(0), shares.lanes);
        let along = shares.along(part);
        let mut left = step.to_owned();
        if shares.group > 1 {
            let group = shares.group;
            let lane = self.index_op("rem", &[step, &group.to_string()]);
            left = self.index_op("div", &[step, &group.to_string()]);
            self.warp = Some(Warp { lane, group, bcast_base: shares.block_bcast_base });
        }
        for dim in (0..kept).rev() {
            let extent = if dim + 1 == kept { along } else { part.dims[dim] }.to_string();
            self.counters[dim] = if dim == 0 { left.clone() } else { self.index_op("rem", &[&left, &extent]) };
            if dim > 0 {
                left = self.index_op("div", &[&left, &extent]);
            }
        }
        let scalars = self.out.label();
        let go_on = format!("bra {end};");
        let lanes = shares.lanes;
        if let (true, Some(fold)) = (self.warp.is_some(), &part.fold) {
            if self.folds {
                self.shared_steps(fold, lanes, None);
                self.out.put(go_on);
                return Ok(());
            }
            // A multi-dim warp fold (e.g. `[8, 32] -> [256]`) can balance to `lanes == 1` on its
            // short inner axis in `fold_along_width`, yet still qualify for flattened multi-dim
            // `FoldCache` at `then_lanes > 1` using raw aligned fold width.
            if fold.dims.len() > 1
                && let Some((cache, cache_lanes)) = self.try_plan_fold_cache(fold, 1)
            {
                self.axis = Some(part.dims.len() + fold.dims.len() - 1);
                self.folds = true;
                self.shared_steps(fold, cache_lanes, Some((cache, cache_lanes)));
                self.out.put(go_on);
                return Ok(());
            }
        }
        if lanes == 1 || self.folds {
            if self.folds {
                self.branch_if_unaligned(&scalars);
                self.vectors = true;
                self.lanes = lanes;
                self.needs = needs_of(part, shares.axis, Some(0), lanes);
                self.steps(1, lanes);
                self.out.put(go_on.clone());
                self.out.mark_label(scalars.as_ref());
                self.known = vec![HashMap::new()];
            }
            self.vectors = false;
            self.lanes = 1;
            self.needs = needs_of(part, shares.axis, Some(0), 1);
            self.steps(1, 1);
            self.out.put(go_on);
            return Ok(());
        }
        // The first threads take a whole vector each, and those after them one step each of what is left.
        let (whole, rest) = (part.dims[kept - 1] / lanes, part.dims[kept - 1] % lanes);
        let own = self.counters[kept - 1].clone();
        let first = self.index_op("mul.lo", &[&own, &lanes.to_string()]);
        let is_whole = (rest > 0).then(|| self.below(&own, whole));
        if let Some(is_whole) = &is_whole {
            self.out.branch(scalars.as_ref(), Some((is_whole.as_ref(), true)));
        }
        self.branch_if_unaligned(&scalars);
        self.counters[kept - 1].clone_from(&first);
        let outside = self.known.clone();
        self.vectors = true;
        self.lanes = lanes;
        self.needs = needs_of(part, shares.axis, Some(0), lanes);
        self.steps(lanes, lanes);
        self.out.put(go_on.clone());

        self.out.mark_label(scalars.as_ref());
        self.known = outside;
        self.vectors = false;
        self.lanes = 1;
        self.needs = needs_of(part, shares.axis, Some(0), 1);
        let (first, last) = match &is_whole {
            None => (first.clone(), self.index_op("add", &[&first, &lanes.to_string()])),
            Some(is_whole) => {
                let select = if self.wide { "selp.b64" } else { "selp.b32" };
                let single = self.index_op("add", &[&own, &(whole * (lanes - 1)).to_string()]);
                let first = self.out.op(self.bank(), select, &[&first, &single, is_whole]);
                let count = self.out.op(self.bank(), select, &[&lanes.to_string(), "1", is_whole]);
                let last = self.index_op("add", &[&first, &count]);
                (first, last)
            }
        };
        let at = self.copy(self.bank(), &first);
        let again = self.out.label();
        self.out.mark_label(again.as_ref());
        self.counters[kept - 1].clone_from(&at);
        self.steps(1, 1);
        let bits = if self.wide { 64 } else { 32 };
        self.out.put(format!("add.u{bits} {at}, {at}, 1;"));
        let more = self.out.op(Bank::Pred, &format!("setp.lt.u{bits}"), &[&at, &last]);
        self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
        self.out.put(go_on);
        Ok(())
    }

    /// A register of its own with what `from` holds.
    pub(super) fn copy(&mut self, bank: Bank, from: &str) -> String {
        let to = self.out.reg(bank);
        self.set(bank, &to, from);
        to
    }

    pub(super) fn set(&mut self, bank: Bank, to: &str, from: &str) {
        let op = match bank {
            Bank::Pred => "mov.pred",
            Bank::B16 => "mov.b16",
            Bank::B32 => "mov.b32",
            Bank::B64 => "mov.b64",
        };
        self.out.put(format!("{op} {to}, {from};"));
    }

    /// Writes `count` steps along the part's own dimensions, with those of its fold in vectors of `lanes` where its
    /// axis is there.
    fn steps(&mut self, count: u64, lanes: u64) {
        let part = self.part;
        self.known.push(HashMap::new());
        if let Some(fold) = &part.fold {
            let stages = fold.stage_ranges().expect("validated fold stages");
            self.held = vec![Vec::new(); fold.inits.len()];
            for stage in stages {
                let (banks, sums) = self.fold_start(fold, stage.clone(), count);
                self.fold_turns(fold, stage.clone(), (&banks, &sums), count, lanes);
                self.fold_end(fold, stage, &banks, sums);
            }
            if self.folds {
                self.needs = needs_of(part, self.axis, None, self.lanes);
            }
        }
        self.stores(count, None);
        self.known.pop();
    }

    const fn coop_size(&self) -> u64 {
        match &self.warp {
            Some(warp) => warp.group,
            None => WARP,
        }
    }

    /// Live 16-bit half-register count occupied by one turn of `load` node `nth` under `needs` and `lanes`.
    fn load_half_regs(&self, nth: usize, needs: &[Needs], lanes: u64) -> u64 {
        let steps = if needs[nth].axis { lanes } else { 1 };
        steps.saturating_mul(live_half_regs(self.types[nth]))
    }

    /// Builds a [`FoldCache`] and its active vector width when stage 0 loads can be reused by
    /// later fold stages and/or a matching `then` epilogue (`1-D` or flattened multi-dim) within
    /// the SM's register budget.
    fn plan_fold_cache(
        &self,
        fold: &Fold,
        (then_roots, then_first): (&[usize], usize),
        (lanes, then_lanes): (u64, u64),
    ) -> Option<(FoldCache, u64)> {
        let part = self.part;
        let stages = fold.stage_ranges().ok()?;
        let has_then = !then_roots.is_empty() && !fold.then.is_empty();
        if !has_then && stages.len() <= 1 {
            return None;
        }
        let fold_len = fold.dims.len();
        let then_len = fold.then.len();
        if fold_len == 0 {
            return None;
        }
        let extent = fold.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
        if extent == 0 {
            return None;
        }
        if has_then {
            let then_extent = fold.then.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
            if then_extent != extent {
                return None;
            }
        }
        let fold_first = part.dims.len();
        let fold_axis = fold_first + fold_len - 1;
        if self.folds && self.axis != Some(fold_axis) {
            return None;
        }
        let fold_inner = *fold.dims.last()?;
        let group = self.coop_size();
        let target_lanes = if has_then {
            then_lanes
        } else if lanes > 1 {
            lanes
        } else if fold_len > 1 {
            group_balanced_lanes(raw_fold_along_width(part, &self.loops.inputs, &self.loops.outputs), extent, group)
        } else {
            return None;
        };
        if target_lanes <= 1 {
            return None;
        }
        let cache_lanes = if lanes > 1 && lanes == target_lanes {
            lanes
        } else if fold_len > 1 && target_lanes > lanes && fold_inner.is_multiple_of(target_lanes) {
            // For multi-dim folds (e.g. `[4, 64]`, `[8, 32]`), `fold_along_width` balances against
            // `fold_inner` alone whereas flattened `FoldCache` spreads all `extent` elements across
            // the cooperative group; upgrade `fold_lanes` when the live fold loads support it.
            if raw_fold_along_width(part, &self.loops.inputs, &self.loops.outputs) >= target_lanes {
                target_lanes
            } else {
                return None;
            }
        } else {
            return None;
        };
        if !fold_inner.is_multiple_of(cache_lanes) {
            return None;
        }
        if has_then && !fold.then.last()?.is_multiple_of(cache_lanes) {
            return None;
        }
        let whole = extent / cache_lanes;
        let full_turns = whole / group;
        let tail_lanes = whole % group;
        let total_turns = full_turns + u64::from(tail_lanes > 0);
        let reg_budget = self.fold_reg_budget;
        let mut mutated_in_place = vec![false; self.loops.inputs.len()];
        for &(out, inp) in &self.loops.in_place {
            if part.stores.iter().any(|s| s.output == out) {
                mutated_in_place[inp] = true;
            }
        }
        let mut flat_extents = Vec::with_capacity(fold_first + 1);
        flat_extents.extend_from_slice(&part.dims);
        flat_extents.push(extent);
        let fold_map = chained_unravel(fold_first, &fold.dims, &flat_extents);
        let then_map = if has_then {
            chained_unravel(fold_first, &fold.then, &flat_extents)
        } else {
            Vec::new()
        };
        let stage_plans: Vec<(Vec<Needs>, Vec<usize>)> = stages
            .iter()
            .map(|stage| {
                let needs = needs_of(part, Some(fold_axis), Some(stage.start), cache_lanes);
                let held_dep = depends_on_held_from(part, stage.start);
                let roots = stage_roots(part, fold, stage.clone(), &self.fold_stores);
                let loads = fold_preissue_loads_for(part, &roots, &held_dep, &self.masked_loads);
                (needs, loads)
            })
            .collect();
        let then_plan = has_then.then(|| {
            let then_axis = then_first + then_len - 1;
            let needs = needs_of(part, Some(then_axis), None, cache_lanes);
            let loads = then_preissue_loads(part, then_roots, &needs);
            (needs, loads)
        });
        // Track the first fold stage where each cacheable `(input, canon, axis)` load appears, and
        // promote any candidate reused by a later fold stage or `then` with its distinct reuse
        // pass count (`>= 2`).
        let mut seen_candidate: HashMap<(usize, Index, bool), (usize, u64)> = HashMap::new();
        let mut promoted: HashMap<(usize, Index), (usize, u64, u64, usize)> = HashMap::new();
        for (s, (stage_needs, stage_loads)) in stage_plans.iter().enumerate() {
            for &nth in stage_loads {
                if let Node::Load { input, at } = &part.nodes[nth]
                    && !self.masked_loads.contains_key(&nth)
                    && !mutated_in_place[*input]
                    && !at.depends(&|atom| matches!(atom, Atom::Start(..)))
                    && at.depends(&|atom| matches!(atom, Atom::Dim(d) if *d >= fold_first && *d < fold_first + fold_len))
                {
                    let canon = canonicalize_flat_index(at, fold_first, fold_len, &fold_map, &flat_extents);
                    let axis = stage_needs[nth].axis;
                    if let Some(&(first_s, per_turn)) = seen_candidate.get(&(*input, canon.clone(), axis)) {
                        if first_s < s {
                            promoted
                                .entry((*input, canon))
                                .and_modify(|(_, _, reuses, last_s)| {
                                    if *last_s != s {
                                        *reuses += 1;
                                        *last_s = s;
                                    }
                                })
                                .or_insert((first_s, per_turn, 2, s));
                        }
                    } else {
                        let per_turn = self.load_half_regs(nth, stage_needs, cache_lanes);
                        seen_candidate.insert((*input, canon, axis), (s, per_turn));
                    }
                }
            }
        }
        if let Some((then_needs, then_loads)) = &then_plan {
            let then_tag = stages.len();
            for &nth in then_loads {
                if let Node::Load { input, at } = &part.nodes[nth]
                    && !at.depends(&|atom| matches!(atom, Atom::Start(..)))
                {
                    let canon = canonicalize_flat_index(at, then_first, then_len, &then_map, &flat_extents);
                    if let Some(&(first_s, per_turn)) = seen_candidate.get(&(*input, canon.clone(), then_needs[nth].axis)) {
                        promoted
                            .entry((*input, canon))
                            .and_modify(|(_, _, reuses, last_s)| {
                                if *last_s != then_tag {
                                    *reuses += 1;
                                    *last_s = then_tag;
                                }
                            })
                            .or_insert((first_s, per_turn, 2, then_tag));
                    }
                }
            }
        }
        if promoted.is_empty() {
            return None;
        }
        // Prioritize per-row HBM matrix streams (indices depending on an outer row counter) and
        // largest total saved HBM bytes over small L1/L2-resident row-broadcast vectors (e.g.
        // LayerNorm `gamma`), breaking remaining ties deterministically by stage, reg cost, input,
        // and canonical `Index`.
        struct Candidate {
            key: (usize, Index),
            varies_by_row: bool,
            saved_bytes: u64,
            first_s: usize,
            cost: u64,
        }
        let mut ordered: Vec<Candidate> = promoted
            .into_iter()
            .map(|(key, (first_s, per_turn, reuses, _))| {
                let varies_by_row = key.1.depends(&|atom| matches!(atom, Atom::Dim(d) if *d < fold_first));
                let buf = self.loops.inputs[key.0];
                let saved_bytes = reuses
                    .saturating_sub(1)
                    .saturating_mul(buf.count.saturating_mul(buf.ty.bytes()));
                Candidate {
                    key,
                    varies_by_row,
                    saved_bytes,
                    first_s,
                    cost: total_turns.saturating_mul(per_turn),
                }
            })
            .collect();
        ordered.sort_by(|a, b| {
            (
                std::cmp::Reverse(a.varies_by_row),
                std::cmp::Reverse(a.saved_bytes),
                a.first_s,
                a.cost,
                a.key.0,
                &a.key.1,
            )
                .cmp(&(
                    std::cmp::Reverse(b.varies_by_row),
                    std::cmp::Reverse(b.saved_bytes),
                    b.first_s,
                    b.cost,
                    b.key.0,
                    &b.key.1,
                ))
        });
        let mut first_stage: HashMap<(usize, Index), usize> = HashMap::new();
        let mut stage_cached_half_regs = vec![0u64; stages.len()];
        let mut cached_half_regs = 0u64;
        for cand in ordered {
            let next_total = cached_half_regs.saturating_add(cand.cost);
            if next_total.div_ceil(2) <= reg_budget {
                cached_half_regs = next_total;
                stage_cached_half_regs[cand.first_s] = stage_cached_half_regs[cand.first_s].saturating_add(cand.cost);
                first_stage.insert(cand.key, cand.first_s);
            }
        }
        if first_stage.is_empty() {
            return None;
        }
        let mut preissue_stages = Vec::with_capacity(stages.len());
        let mut prior_cached = 0u64;
        for (s, (stage_needs, stage_loads)) in stage_plans.iter().enumerate() {
            let mut stage_issued = 0u64;
            for &nth in stage_loads {
                if let Node::Load { input, at } = &part.nodes[nth] {
                    let replayed = !at.depends(&|atom| matches!(atom, Atom::Start(..))) && {
                        let canon = canonicalize_flat_index(at, fold_first, fold_len, &fold_map, &flat_extents);
                        first_stage.get(&(*input, canon)).is_some_and(|&fs| fs < s)
                    };
                    if !replayed {
                        let per_turn = self.load_half_regs(nth, stage_needs, cache_lanes);
                        stage_issued = stage_issued.saturating_add(full_turns.saturating_mul(per_turn));
                    }
                }
            }
            let preissue = full_turns > 1
                && full_turns <= AHEAD
                && stage_issued > 0
                && prior_cached.saturating_add(stage_issued).div_ceil(2) <= reg_budget;
            preissue_stages.push(preissue);
            prior_cached = prior_cached.saturating_add(stage_cached_half_regs[s]);
        }
        let uncached_then_half_regs = if let Some((then_needs, then_loads)) = &then_plan {
            let mut uncached = 0u64;
            for &nth in then_loads {
                if let Node::Load { input, at } = &part.nodes[nth] {
                    let replayed = !at.depends(&|atom| matches!(atom, Atom::Start(..))) && {
                        let canon = canonicalize_flat_index(at, then_first, then_len, &then_map, &flat_extents);
                        first_stage.contains_key(&(*input, canon))
                    };
                    if !replayed {
                        let per_turn = self.load_half_regs(nth, then_needs, cache_lanes);
                        uncached = uncached.saturating_add(full_turns.saturating_mul(per_turn));
                    }
                }
            }
            uncached
        } else {
            0
        };
        let preissue_then = has_then
            && full_turns > 1
            && full_turns <= AHEAD
            && self.loops.in_place.is_empty()
            && cached_half_regs.saturating_add(uncached_then_half_regs).div_ceil(2) <= reg_budget;
        Some((
            FoldCache {
                fold_first,
                fold_len,
                then_first,
                then_len,
                flat_extents,
                fold_map,
                then_map,
                full_turns,
                tail_lanes,
                turn: 0,
                stage_idx: Some(0),
                preissue_stages,
                preissue_then,
                cached_half_regs,
                first_stage,
                regs: HashMap::new(),
            },
            cache_lanes,
        ))
    }

    /// Assigns `0` to cached registers recorded in `stage` (all turns when `only_turn` is `None`,
    /// or a single partial-warp tail turn on inactive lanes) to preserve strict CFG
    /// definite-assignment without clobbering earlier stages' live cached registers.
    fn zero_init_fold_cache(&mut self, cache: &FoldCache, only_turn: Option<u64>, stage: usize) {
        let mut regs: BTreeMap<&str, Bank> = BTreeMap::new();
        for ((turn, input, canon, _), reg) in &cache.regs {
            if only_turn.is_some_and(|want| *turn != want)
                || cache.first_stage.get(&(*input, canon.clone())) != Some(&stage)
            {
                continue;
            }
            let ty = self.loops.inputs[*input].ty;
            let bank = if is_half(ty) { Bank::B16 } else { Bank::of(ty) };
            regs.insert(reg.as_str(), bank);
        }
        let mut pred_zero: Option<String> = None;
        for (reg, bank) in regs {
            match bank {
                Bank::B16 => self.out.put(format!("mov.b16 {reg}, 0;")),
                Bank::B32 => self.out.put(format!("mov.b32 {reg}, 0;")),
                Bank::B64 => self.out.put(format!("mov.b64 {reg}, 0;")),
                Bank::Pred => {
                    let z = pred_zero.get_or_insert_with(|| self.out.op(Bank::B32, "mov.b32", &["0"]));
                    self.out.put(format!("setp.ne.u32 {reg}, {z}, 0;"));
                }
            }
        }
    }

    /// The step of a part whose warp shares its fold, along the fold's axis in vectors of `lanes` where the buffers are
    /// aligned to them and an element at a time where they are not. When the fold and `then` epilogue are matching
    /// full-warp vector passes (`1..=AHEAD` turns within the target SM's occupancy register budget), caches shared
    /// fold-loaded input registers directly into the aligned `then` pass while sharing one `fold_end` (`shfl.sync`).
    fn try_plan_fold_cache(&self, fold: &Fold, lanes: u64) -> Option<(FoldCache, u64)> {
        let part = self.part;
        let (_, then_first) = zones(part);
        let turns: Vec<bool> = part.stores.iter().map(|store| self.turns(store)).collect();
        let has_then = !fold.then.is_empty() && turns.contains(&true);
        if !has_then && fold.stage_count() <= 1 {
            return None;
        }
        let (then_roots, then_lanes) = if has_then {
            let ends = |(_, store): (usize, &Store)| [Some(store.of), store.when].into_iter().flatten();
            let roots: Vec<usize> = part.stores.iter().enumerate().filter(|(nth, _)| turns[*nth]).flat_map(ends).collect();
            let tl = self.then_lanes((&fold.then, then_first), &roots, &turns);
            (roots, tl)
        } else {
            (Vec::new(), lanes)
        };
        self.plan_fold_cache(fold, (&then_roots, then_first), (lanes, then_lanes))
    }

    fn shared_steps(&mut self, fold: &'a Fold, lanes: u64, preplanned: Option<(FoldCache, u64)>) {
        let part = self.part;
        let stages = fold.stage_ranges().expect("validated fold stages");
        self.known.push(HashMap::new());
        self.held = vec![Vec::new(); fold.inits.len()];
        let (fold_lanes, mut cache) = match preplanned.or_else(|| self.try_plan_fold_cache(fold, lanes)) {
            Some((cache, cache_lanes)) => (cache_lanes, Some(cache)),
            None => (lanes, None),
        };
        for (s, stage) in stages.iter().enumerate() {
            if let Some(c) = &mut cache {
                c.stage_idx = Some(s);
                c.turn = 0;
            }
            let (scalars, done) = (self.out.label(), self.out.label());
            // Keep `self.vectors = false` during `fold_start`/`before_loop` so hoisted invariants
            // never emit unguarded vector loads before the alignment branch, while sharing ONE
            // `fold_end` (`shfl.sync`) after `{done}:` so every warp shuffle executes on every launch.
            self.vectors = false;
            self.lanes = fold_lanes;
            let (banks, sums) = self.fold_start(fold, stage.clone(), 1);
            let before = self.known.clone();
            self.branch_if_unaligned(&scalars);
            self.vectors = true;
            self.lanes = fold_lanes;
            self.needs = needs_of(part, self.axis, Some(stage.start), fold_lanes);
            self.fold_cache = cache;
            self.fold_turns(fold, stage.clone(), (&banks, &sums), 1, fold_lanes);
            cache = self.fold_cache.take();
            self.out.branch(done.as_ref(), None);
            self.out.mark_label(scalars.as_ref());
            self.known.clone_from(&before);
            self.vectors = false;
            self.lanes = 1;
            self.needs = needs_of(part, self.axis, Some(stage.start), 1);
            self.fold_turns(fold, stage.clone(), (&banks, &sums), 1, 1);
            if let Some(c) = &cache
                && c.records_in_stage(s)
            {
                self.zero_init_fold_cache(c, None, s);
            }
            self.out.mark_label(done.as_ref());
            self.known = before;
            self.fold_end(fold, stage.clone(), &banks, sums);
        }
        self.needs = needs_of(part, self.axis, None, 1);
        if let Some(c) = &mut cache {
            c.stage_idx = None;
            c.turn = 0;
        }
        self.stores(1, cache);
        self.known.pop();
    }

    fn emit_stores_once(&mut self, turns: &[bool], count: u64, live_cached_half_regs: u64) {
        if turns.iter().all(|&t| t) {
            return;
        }
        let once = self.out.label();
        let before = self.known.clone();
        if let Some(Warp { lane, .. }) = &self.warp {
            let lane = lane.clone();
            let first = self.out.op(Bank::Pred, if self.wide { "setp.eq.u64" } else { "setp.eq.u32" }, &[&lane, "0"]);
            self.out.branch(once.as_ref(), Some((first.as_ref(), true)));
        }
        self.stores_once(turns, count, live_cached_half_regs);
        self.out.mark_label(once.as_ref());
        // What only the first thread of the warp worked out, the others have not.
        if self.warp.is_some() {
            self.known = before;
        }
    }

    fn hoist_loop_base(&mut self, base: &str, at: &Index, bytes: u64) {
        let outer_dims = self.part.dims.len();
        let exclude_axis = self.axis.filter(|&a| a < outer_dims);
        let Some((inv, _)) = split_invariant_index(at, outer_dims, exclude_axis) else {
            return;
        };
        let key = Known::LoopBase(base.to_owned(), inv.clone(), bytes);
        if self.find(&key).is_some() {
            return;
        }
        let wide = self.index_is_wide(&inv);
        let idx = self.index_in(&inv, 0, wide);
        let ptr = self.element_address_in(base, &idx, bytes, wide);
        self.know(key, &ptr);
    }

    fn hoist_then_invariant(&mut self, roots: &[usize], turns: &[bool], count: u64) {
        let part = self.part;
        let reached = part.reached(roots);
        for nth in 0..part.nodes.len() {
            if !reached[nth] {
                continue;
            }
            if !self.needs[nth].then {
                let steps = if self.needs[nth].axis { count } else { 1 };
                for step in 0..steps {
                    if is_half(self.types[nth]) { self.raw(nth, step) } else { self.node(nth, step) };
                }
            } else if let Node::Load { input, at } = &part.nodes[nth] {
                let base = self.inputs[*input].clone();
                self.hoist_loop_base(&base, at, self.types[nth].bytes());
            }
        }
        for (nth, store) in part.stores.iter().enumerate() {
            if turns[nth] {
                let base = self.outputs[store.output].clone();
                self.hoist_loop_base(&base, &store.at, self.loops.outputs[store.output].ty.bytes());
            }
        }
    }

    /// Stores what `count` steps along the part's own dimensions make, once its fold is over. Of a warp that shares it,
    /// the first thread does.
    fn stores(&mut self, count: u64, fold_cache: Option<FoldCache>) {
        let part = self.part;
        // Of those that store at each turn after the fold, the threads of a warp that shares it take every 32nd.
        let turns: Vec<bool> = part.stores.iter().map(|store| self.turns(store)).collect();
        let skip_once: Vec<bool> = turns
            .iter()
            .zip(&self.fold_stores)
            .map(|(&turn, &in_fold)| turn || in_fold)
            .collect();
        let has_turns = turns.contains(&true);
        let live_cached_half_regs = if has_turns {
            fold_cache.as_ref().map_or(0, |cache| cache.cached_half_regs)
        } else {
            0
        };
        self.emit_stores_once(&skip_once, count, live_cached_half_regs);
        if has_turns {
            self.after_fold(&turns, count, fold_cache);
        }
    }

    /// Whether `store` stores at each turn after the fold.
    fn turns(&self, store: &Store) -> bool {
        let of = |node: usize| self.needs[node].then;
        index_needs(&store.at, &self.needs, zones(self.part), None, 1, &self.extents).then
            || of(store.of)
            || store.when.is_some_and(of)
    }

    fn emit_then_stores(&mut self, turns: &[bool], (then, first): (&[u64], usize), at: &str, count: u64) {
        self.then_counters((then, first), at);
        self.known.push(HashMap::new());
        self.turn_stores(turns, count);
        self.known.pop();
    }

    /// The turns after the fold, over all of its dimensions as one, each with the stores of `turns` for `count` steps:
    /// what those take that is the same at each turn, worked out once before them.
    fn after_fold(&mut self, turns: &[bool], count: u64, fold_cache: Option<FoldCache>) {
        let part = self.part;
        let ends = |(_, store): (usize, &Store)| [Some(store.of), store.when].into_iter().flatten();
        let roots: Vec<usize> = part.stores.iter().enumerate().filter(|(nth, _)| turns[*nth]).flat_map(ends).collect();
        self.hoist_then_invariant(&roots, turns, count);
        let then = part.fold.as_ref().map_or(&[][..], |fold| &fold.then[..]);
        let (_, first) = zones(part);
        let all: u64 = then.iter().product();
        let (start, by) = match &self.warp {
            Some(Warp { lane, group, .. }) => (lane.clone(), *group),
            None => ("0".to_owned(), 1),
        };
        let done = self.out.label();
        let vectors = if count == 1 {
            let lanes = self.then_lanes((then, first), &roots, turns);
            self.warp.as_ref().map(|warp| (warp.lane.clone(), lanes)).filter(|&(_, l)| l > 1)
        } else {
            None
        };
        if let Some((lane, lanes)) = vectors {
            let scalars = self.out.label();
            self.branch_if_unaligned(&scalars);
            self.fold_cache = fold_cache;
            self.then_vectors(turns, &roots, (then, first), (&lane, lanes));
            self.fold_cache = None;
            self.out.branch(done.as_ref(), None);
            self.out.mark_label(scalars.as_ref());
        }
        let at = self.copy(self.bank(), &start);
        if self.warp.is_some() && all > 0 && all <= by {
            let past = (all < by).then(|| {
                let label = self.out.label();
                self.leave_unless_below(&at, all, &label);
                label
            });
            self.emit_then_stores(turns, (then, first), &at, count);
            if let Some(past) = past {
                self.out.mark_label(past.as_ref());
            }
        } else {
            // What a turn loads may be what an earlier one stores only where an output is the memory of an input.
            let covered = if self.loops.in_place.is_empty() {
                self.then_ahead(turns, (&roots, count), (then, first), (&at, by, all));
                ahead_loop_covers_all(by, all)
            } else {
                false
            };
            if !covered {
                let (again, past) = (self.out.label(), self.out.label());
                self.leave_unless_below(&at, all, &past);
                self.out.mark_label(again.as_ref());
                self.emit_then_stores(turns, (then, first), &at, count);
                let bits = if self.wide { 64 } else { 32 };
                self.out.put(format!("add.u{bits} {at}, {at}, {by};"));
                let more = self.below(&at, all);
                self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
                self.out.mark_label(past.as_ref());
            }
        }
        self.out.mark_label(done.as_ref());
    }

    /// The steps of a vector along the last dimension after the fold, of those of extents `then` from `first` on: the
    /// largest aligned 4/8/16-byte power-of-two width dividing `extent`, balanced to keep all 32 warp lanes active
    /// when `all >= WARP`; 1 where none fits every store.
    fn then_lanes(&self, (then, first): (&[u64], usize), roots: &[usize], turns: &[bool]) -> u64 {
        let Some(&extent) = then.last() else {
            return 1;
        };
        let part = self.part;
        let axis = first + then.len() - 1;
        let raw_needs = needs_of(part, Some(axis), None, 1);
        let reached = part.reached(roots);
        let loads = (part.nodes.iter().enumerate())
            .filter(|(nth, _)| reached[*nth])
            .filter_map(|(_, node)| match node {
                Node::Load { input, at } => Some((at, self.loops.inputs[*input].ty.bytes())),
                _ => None,
            });
        let stores: Vec<&Store> =
            (part.stores.iter().enumerate()).filter(|(nth, _)| turns[*nth]).map(|(_, store)| store).collect();
        let stored = stores.iter().map(|store| (&store.at, self.loops.outputs[store.output].ty.bytes()));
        let width = aligned_vector_width(loads, stored, (axis, extent), (&self.extents, &raw_needs));
        let all: u64 = then.iter().product();
        let mut lanes = group_balanced_lanes(width, all, self.coop_size());
        while lanes > 1 {
            if then.len() == 1 || extent.is_multiple_of(lanes) {
                let vec_needs = needs_of(part, Some(axis), None, lanes);
                if stores.iter().all(|store| {
                    store_vectorizes(
                        store,
                        &self.loops.outputs,
                        (axis, lanes),
                        (&self.extents, &vec_needs),
                        (true, self.sums, false),
                    )
                }) {
                    return lanes;
                }
            }
            lanes /= 2;
        }
        1
    }

    fn turn_offsets(&mut self, at: &str, stride: u64, count: u64) -> Vec<String> {
        (0..count)
            .map(|t| if t == 0 { at.to_owned() } else { self.index_op("add", &[at, &(t * stride).to_string()]) })
            .collect()
    }

    /// The turns after the fold of a warp that shares it, each thread, `lane` of it, a vector of `lanes` steps along the
    /// last dimension after it in each turn, every 32nd of them, [`AHEAD`] at a time while as many are left, and the
    /// first threads an element each of what is left. What the fold came to is one for all the vector's steps; what the
    /// loads move side by side they move at once, and each store puts its vector at once. Its buffers start on a
    /// vector's bytes.
    fn then_vectors(
        &mut self,
        turns: &[bool],
        roots: &[usize],
        (then, first): (&[u64], usize),
        (lane, lanes): (&str, u64),
    ) {
        let part = self.part;
        let around = (
            self.axis,
            self.lanes,
            std::mem::take(&mut self.needs),
            self.folds,
            self.vectors,
            self.known.clone(),
        );
        self.axis = Some(first + then.len() - 1);
        self.lanes = lanes;
        self.needs = needs_of(part, self.axis, None, lanes);
        // What the fold holds is one for all the steps (`needs_of`), and each store puts a vector at once.
        (self.folds, self.vectors) = (false, true);
        let group = self.coop_size();
        let all: u64 = then.iter().product();
        let (whole, rest) = (all / lanes, all % lanes);
        let start = self.index_op("mul.lo", &[lane, &lanes.to_string()]);
        let at = self.copy(self.bank(), &start);
        let cached = self
            .fold_cache
            .as_ref()
            .filter(|c| c.stage_idx.is_none() && rest == 0 && whole == c.full_turns * group + c.tail_lanes)
            .map(|c| (c.full_turns, c.tail_lanes, c.preissue_then));
        if let Some((full_turns, tail_lanes, preissue)) = cached {
            let stride = group * lanes;
            if full_turns == 1 {
                if let Some(cache) = &mut self.fold_cache {
                    cache.turn = 0;
                }
                self.emit_then_stores(turns, (then, first), &at, lanes);
            } else if full_turns > 1 {
                let ats = self.turn_offsets(&at, stride, full_turns);
                self.then_unrolled_turns(turns, (roots, lanes), (then, first), (&ats, stride), preissue);
            }
            if tail_lanes > 0 {
                let done_tail = self.out.label();
                self.leave_unless_below(lane, tail_lanes, &done_tail);
                if let Some(cache) = &mut self.fold_cache {
                    cache.turn = full_turns;
                }
                let tail_at = if full_turns == 0 {
                    at.clone()
                } else {
                    self.index_op("add", &[&at, &(full_turns * stride).to_string()])
                };
                self.emit_then_stores(turns, (then, first), &tail_at, lanes);
                self.out.mark_label(done_tail.as_ref());
            }
        } else if whole > 0 && whole <= group {
            let past = (whole < group).then(|| {
                let label = self.out.label();
                self.leave_unless_below(&at, whole * lanes, &label);
                label
            });
            self.emit_then_stores(turns, (then, first), &at, lanes);
            if let Some(past) = past {
                self.out.mark_label(past.as_ref());
            }
        } else {
            let stride = group * lanes;
            let covered = if self.loops.in_place.is_empty() {
                self.then_ahead(turns, (roots, lanes), (then, first), (&at, stride, whole * lanes));
                ahead_loop_covers_all(stride, whole * lanes)
            } else {
                false
            };
            if !covered {
                let (again, past) = (self.out.label(), self.out.label());
                self.leave_unless_below(&at, whole * lanes, &past);
                self.out.mark_label(again.as_ref());
                self.emit_then_stores(turns, (then, first), &at, lanes);
                let bits = if self.wide { 64 } else { 32 };
                self.out.put(format!("add.u{bits} {at}, {at}, {stride};"));
                let more = self.below(&at, whole * lanes);
                self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
                self.out.mark_label(past.as_ref());
            }
        }
        if rest > 0 {
            let past = self.out.label();
            self.leave_unless_below(lane, rest, &past);
            let at = self.index_op("add", &[lane, &(whole * lanes).to_string()]);
            self.vectors = false;
            self.lanes = 1;
            self.needs = needs_of(part, self.axis, None, 1);
            self.emit_then_stores(turns, (then, first), &at, 1);
            self.out.mark_label(past.as_ref());
        }
        let (axis, saved_lanes, needs, folds, vectors, known) = around;
        (self.axis, self.lanes, self.needs, self.folds, self.vectors, self.known) =
            (axis, saved_lanes, needs, folds, vectors, known);
    }

    /// Resets per-part codegen state for a scalar/tiled part without exposing internal field types.
    pub(super) fn begin_tiled_part(&mut self, part: &'a Part) -> Result<(), LoopsError> {
        self.init_part_state(part, false)?;
        (self.axis, self.folds, self.vectors, self.lanes) = (None, false, false, 1);
        self.stream_lanes = None;
        self.needs = needs_of(part, None, Some(0), 1);
        Ok(())
    }

    pub(super) fn push_scope(&mut self) {
        self.known.push(HashMap::new());
    }

    pub(super) fn pop_scope(&mut self) {
        self.known.pop();
    }

    /// Keep the old version of every aliased load used by this store group
    /// in the current iteration scope, including index and predicate inputs.
    fn preload_aliases(&mut self, active: impl Fn(&Self, usize) -> bool, count: u64) -> (Vec<bool>, u64) {
        let part = self.part;
        if self.loops.in_place.is_empty() {
            return (Vec::new(), 0);
        }
        let roots: Vec<_> = part.stores.iter().enumerate()
            .filter(|(nth, _)| active(self, *nth))
            .flat_map(|(_, store)| store.at.starts().into_iter().chain([store.of]).chain(store.when))
            .collect();
        let mut old = part.reached(&roots);
        let mut cost = 0;
        for (nth, (needed, node)) in old.iter_mut().zip(&part.nodes).enumerate() {
            *needed &= matches!(node, Node::Load { input, .. }
                if self.loops.in_place.iter().any(|(_, updated)| updated == input));
            if *needed {
                let steps = if self.needs[nth].axis { count } else { 1 };
                cost += steps * live_half_regs(self.types[nth]);
                for step in 0..steps {
                    if is_half(self.types[nth]) { self.raw(nth, step) } else { self.node(nth, step) };
                }
            }
        }
        (old, cost)
    }

    fn turn_stores(&mut self, turns: &[bool], count: u64) {
        self.preload_aliases(|_, nth| turns[nth], count);
        for (nth, store) in self.part.stores.iter().enumerate().filter(|(nth, _)| turns[*nth]) {
            self.store(nth, store, count);
        }
    }

    /// The stores that are once for each of `count` steps, those that are not of `turns`.
    /// `live_cached_half_regs` accounts for registers already held live across this block
    /// (`FoldCache` awaiting `after_fold` or tiled transpose SMEM-seeded loads).
    pub(super) fn stores_once(&mut self, turns: &[bool], count: u64, live_cached_half_regs: u64) {
        let part = self.part;
        let (preloaded, cost) = self.preload_aliases(|_, nth| !turns[nth], count);
        let mut used_half_regs = live_cached_half_regs.saturating_add(cost);
        // Opportunistic latency-hiding preloads: overlap unconditional non-`Start` global loads
        //    across multi-input compute (e.g. `silu(gate) * up`) and multi-store parts (where PTX
        //    pointer aliasing otherwise prevents `ptxas` from hoisting later stores' loads above
        //    earlier stores), strictly bounded by `fold_reg_budget` to preserve occupancy.
        let active_stores = turns.iter().filter(|&&t| !t).count();
        let uncond_roots: Vec<usize> = part
            .stores
            .iter()
            .enumerate()
            .filter(|&(nth, store)| !turns[nth] && store.when.is_none() && store.by.is_none())
            .flat_map(|(_, store)| store.at.starts().into_iter().chain([store.of]))
            .collect();
        if !uncond_roots.is_empty() {
            let reached = part.reached(&uncond_roots);
            let budget_half_regs = self.fold_reg_budget.saturating_mul(2);
            let candidates: Vec<usize> = part
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(nth, node)| {
                    if !reached[nth] || preloaded.get(nth) == Some(&true) || self.needs[nth].fold || self.needs[nth].then {
                        return None;
                    }
                    let Node::Load { at, .. } = node else {
                        return None;
                    };
                    if at.depends(&|atom| matches!(atom, Atom::Start(..))) {
                        return None;
                    }
                    let already = if is_half(self.types[nth]) {
                        self.find(&Known::Raw(nth, 0)).is_some()
                    } else {
                        self.find(&Known::Node(nth, 0)).is_some()
                    };
                    (!already).then_some(nth)
                })
                .collect();
            if candidates.len() > 1 || (candidates.len() == 1 && active_stores > 1) {
                for nth in candidates {
                    let steps = if self.needs[nth].axis { count } else { 1 };
                    let cost = steps.saturating_mul(live_half_regs(self.types[nth]));
                    if used_half_regs.saturating_add(cost) > budget_half_regs {
                        continue;
                    }
                    used_half_regs = used_half_regs.saturating_add(cost);
                    for step in 0..steps {
                        if is_half(self.types[nth]) { self.raw(nth, step) } else { self.node(nth, step) };
                    }
                }
            }
        }
        for (nth, store) in part.stores.iter().enumerate().filter(|(nth, _)| !turns[*nth]) {
            self.store(nth, store, count);
        }
    }

    // --- folds --------------------------------------------------------------------------------

    /// What stage `stage` of `fold` needs that no turn of it changes, and the registers of what it
    /// holds, by its bank and by step of the vector, with what it starts from.
    fn fold_start(&mut self, fold: &'a Fold, stage: std::ops::Range<usize>, count: u64) -> (Vec<Bank>, Vec<Vec<String>>) {
        if self.folds {
            self.needs = needs_of(self.part, self.axis, Some(stage.start), self.lanes);
        }
        let roots = stage_roots(self.part, fold, stage.clone(), &self.fold_stores);
        self.before_loop(&roots, stage.start, count);
        let banks: Vec<Bank> = fold.inits[stage.clone()].iter().map(|init| Bank::of(self.types[*init])).collect();
        let mut sums: Vec<Vec<String>> = Vec::with_capacity(banks.len());
        for (init, bank) in fold.inits[stage.clone()].iter().zip(&banks) {
            let each = (0..count).map(|step| {
                let init = self.node(*init, step);
                self.copy(*bank, &init)
            });
            sums.push(each.collect());
        }
        for (k, sum) in sums.iter().enumerate() {
            self.held[stage.start + k].clone_from(sum);
        }
        (banks, sums)
    }

    /// What stage `stage` of `fold` holds once its threads have joined their shares, where a warp's do.
    fn fold_end(&mut self, fold: &'a Fold, stage: std::ops::Range<usize>, banks: &[Bank], sums: Vec<Vec<String>>) {
        if self.warp.is_some() {
            self.join(fold, stage.clone(), banks, &sums);
        }
        for (k, sum) in sums.into_iter().enumerate() {
            self.held[stage.start + k] = sum;
        }
    }

    /// The counters of the dimensions after the fold, those from `first` on of extents `then`, where turn `at` of all
    /// of them as one is.
    fn then_counters(&mut self, (then, first): (&[u64], usize), at: &str) {
        let mut left = at.to_owned();
        for (nth, extent) in then.iter().enumerate().rev() {
            let extent = extent.to_string();
            self.counters[first + nth] = if nth == 0 { left.clone() } else { self.index_op("rem", &[&left, &extent]) };
            if nth > 0 {
                left = self.index_op("div", &[&left, &extent]);
            }
        }
    }

    /// Pre-issues `loads` for `count` steps into `turn_known`, keeping half-floats in compact
    /// `B16` registers until widened at use and reusing any earlier load levels cached in `turn_known`.
    fn preissue_loads(&mut self, loads: &[usize], count: u64, turn_known: HashMap<Known, String>) -> HashMap<Known, String> {
        self.known.push(turn_known);
        for &nth in loads {
            for step in 0..count {
                if is_half(self.types[nth]) {
                    self.raw(nth, step);
                } else {
                    self.node(nth, step);
                }
            }
        }
        self.known.pop().unwrap_or_default()
    }

    /// Runs `ats` turns either with all eligible loads pre-issued ahead of the turns (`loads`,
    /// grouped by dependency depth so indirect gathered loads burst after all direct index loads)
    /// or turn-by-turn, updating `fold_cache.turn` and sharing turn-0 linear base addresses via
    /// immediate PTX offsets across the batch when `unroll_stride` is provided.
    fn unrolled_turns<S, E>(
        &mut self,
        ats: &[String],
        unroll_stride: Option<(usize, u64)>,
        loads: Option<(&[usize], u64)>,
        mut set_turn: S,
        mut emit_turn: E,
    ) where
        S: FnMut(&mut Self, &String),
        E: FnMut(&mut Self),
    {
        let prev_unroll = self.unroll.take();
        self.unroll = unroll_stride.map(|(dim, _)| UnrollBatch { dim, turn_offset: 0, addrs: HashMap::new() });
        let stride = unroll_stride.map_or(0, |(_, s)| s);
        if let Some((loads, count)) = loads {
            let levels = load_levels(self.part, loads, &self.masked_loads);
            let mut loaded: Vec<HashMap<Known, String>> = vec![HashMap::new(); ats.len()];
            for level in &levels {
                for (t, (turn_at, turn_known)) in ats.iter().zip(&mut loaded).enumerate() {
                    if let Some(cache) = &mut self.fold_cache {
                        cache.turn = t as u64;
                    }
                    if let Some(u) = &mut self.unroll {
                        u.turn_offset = t as u64 * stride;
                    }
                    set_turn(self, turn_at);
                    let prev = std::mem::take(turn_known);
                    *turn_known = self.preissue_loads(level, count, prev);
                }
            }
            for (t, (turn_at, loaded_known)) in ats.iter().zip(loaded).enumerate() {
                if let Some(cache) = &mut self.fold_cache {
                    cache.turn = t as u64;
                }
                if let Some(u) = &mut self.unroll {
                    u.turn_offset = t as u64 * stride;
                }
                set_turn(self, turn_at);
                self.known.push(loaded_known);
                emit_turn(self);
                self.known.pop();
            }
        } else {
            for (t, turn_at) in ats.iter().enumerate() {
                if let Some(cache) = &mut self.fold_cache {
                    cache.turn = t as u64;
                }
                if let Some(u) = &mut self.unroll {
                    u.turn_offset = t as u64 * stride;
                }
                set_turn(self, turn_at);
                self.known.push(HashMap::new());
                emit_turn(self);
                self.known.pop();
            }
        }
        self.unroll = prev_unroll;
    }

    /// Shared unrolled `then` turn emitter used by both `then_ahead` and unrolled `FoldCache`.
    fn then_unrolled_turns(
        &mut self,
        turns: &[bool],
        (roots, count): (&[usize], u64),
        (then, first): (&[u64], usize),
        (ats, stride): (&[String], u64),
        preissue: bool,
    ) {
        let part = self.part;
        let loads = preissue.then(|| then_preissue_loads(part, roots, &self.needs));
        let unroll_stride = (then.len() == 1).then_some((first, stride));
        self.unrolled_turns(
            ats,
            unroll_stride,
            loads.as_deref().map(|l| (l, count)),
            |this, turn_at| this.then_counters((then, first), turn_at),
            |this| this.turn_stores(turns, count),
        );
    }

    /// Shared [`AHEAD`]-unrolled streaming loop driver for both [`Self::then_ahead`] and [`Self::turns_ahead`].
    fn ahead_loop(&mut self, at: &str, stride: u64, end: u64, mut body: impl FnMut(&mut Self, &[String])) {
        let Some(limit) = end.checked_sub(stride * (AHEAD - 1)).filter(|limit| *limit > 0) else {
            return;
        };
        let (again, past) = (self.out.label(), self.out.label());
        self.leave_unless_below(at, limit, &past);
        self.out.mark_label(again.as_ref());
        let ats: Vec<String> = (0..AHEAD)
            .map(|nth| if nth == 0 { at.to_owned() } else { self.index_op("add", &[at, &(nth * stride).to_string()]) })
            .collect();
        body(self, &ats);
        let bits = if self.wide { 64 } else { 32 };
        self.out.put(format!("add.u{bits} {at}, {at}, {};", AHEAD * stride));
        let more = self.below(at, limit);
        self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
        self.out.mark_label(past.as_ref());
    }

    /// Turns after the fold [`AHEAD`] at a time, while that many are left before `all`, from the counter `at` on by
    /// `by`, for `count` steps each: the loads of all of them first, so that they are in flight together, then the
    /// stores of `turns` of each in order. Its turns are each a load's wait otherwise, as a fold's are
    /// ([`Self::turns_ahead`]): a warp that goes over a row of few rows after its fold has nothing else to hide them
    /// behind.
    fn then_ahead(
        &mut self,
        turns: &[bool],
        (roots, count): (&[usize], u64),
        (then, first): (&[u64], usize),
        (at, by, all): (&str, u64, u64),
    ) {
        self.ahead_loop(at, by, all, |this, ats| {
            this.then_unrolled_turns(turns, (roots, count), (then, first), (ats, by), true);
        });
    }

    /// The turns of stage `stage` of `fold`, into `sums`, for `count` steps along the part's own
    /// dimensions, in vectors of `lanes` along its axis where that is the fold's.
    fn fold_turns(
        &mut self,
        fold: &'a Fold,
        stage: std::ops::Range<usize>,
        (banks, sums): (&[Bank], &[Vec<String>]),
        count: u64,
        lanes: u64,
    ) {
        let own = self.part.dims.len();
        for (k, sum) in sums.iter().enumerate() {
            self.held[stage.start + k].clone_from(sum);
        }
        let lane = self.warp.as_ref().map(|warp| warp.lane.clone());
        let group = self.coop_size();
        if self.folds
            && let Some(lane) = &lane
            && !fold.dims.is_empty()
        {
            let all: u64 = fold.dims.iter().product();
            let (whole, rest) = (all / lanes, all % lanes);
            let cached = self
                .fold_cache
                .as_ref()
                .and_then(|c| {
                    let s = c.stage_idx?;
                    (rest == 0 && whole == c.full_turns * group + c.tail_lanes)
                        .then(|| (s, c.records_in_stage(s), c.full_turns, c.tail_lanes, c.preissue_stages[s]))
                });
            if let Some((stage_idx, recording, full_turns, tail_lanes, preissue)) = cached {
                let start = self.index_op("mul.lo", &[lane, &lanes.to_string()]);
                let at = self.copy(self.bank(), &start);
                let stride = group * lanes;
                if full_turns == 1 {
                    if let Some(cache) = &mut self.fold_cache {
                        cache.turn = 0;
                    }
                    self.then_counters((&fold.dims, own), &at);
                    self.known.push(HashMap::new());
                    self.fold_once(fold, stage.clone(), banks, sums, lanes);
                    self.known.pop();
                } else if full_turns > 1 {
                    let ats = self.turn_offsets(&at, stride, full_turns);
                    self.fold_unrolled_turns(
                        (fold, stage.clone()),
                        (banks, sums),
                        own,
                        (&ats, stride),
                        (lanes, preissue),
                    );
                }
                if tail_lanes > 0 {
                    let done_tail = self.out.label();
                    let else_tail = recording.then(|| self.out.label());
                    self.leave_unless_below(lane, tail_lanes, else_tail.as_deref().unwrap_or(&done_tail));
                    if let Some(cache) = &mut self.fold_cache {
                        cache.turn = full_turns;
                    }
                    let tail_at = if full_turns == 0 {
                        at.clone()
                    } else {
                        self.index_op("add", &[&at, &(full_turns * stride).to_string()])
                    };
                    self.then_counters((&fold.dims, own), &tail_at);
                    self.known.push(HashMap::new());
                    self.fold_once(fold, stage.clone(), banks, sums, lanes);
                    self.known.pop();
                    if let Some(else_tail) = else_tail {
                        self.out.branch(done_tail.as_ref(), None);
                        self.out.mark_label(else_tail.as_ref());
                        if let Some(cache) = self.fold_cache.take() {
                            self.zero_init_fold_cache(&cache, Some(full_turns), stage_idx);
                            self.fold_cache = Some(cache);
                        }
                    }
                    self.out.mark_label(done_tail.as_ref());
                }
                return;
            }
        }
        // The threads of a warp share the longest of its dimensions, the last of those as long.
        let shared = lane.as_ref().and_then(|_| shared_fold_axis(&fold.dims));
        let bits = if self.wide { 64 } else { 32 };
        let mut open = Vec::new();
        let (last, outer) = match fold.dims.split_last() {
            Some((last, outer)) => (Some(*last), outer),
            None => (None, &[][..]),
        };
        for (nth, extent) in outer.iter().enumerate() {
            let (at, by, past) = match (&lane, shared == Some(nth)) {
                (Some(lane), true) => {
                    let at = self.copy(self.bank(), lane);
                    let past = self.out.label();
                    self.leave_unless_below(&at, *extent, &past);
                    (at, group, Some(past))
                }
                _ => (self.copy(self.bank(), "0"), 1, None),
            };
            let again = self.out.label();
            self.out.mark_label(again.as_ref());
            self.counters[own + nth].clone_from(&at);
            open.push((at, again, *extent, by, past));
        }
        match last {
            None => self.fold_once(fold, stage.clone(), banks, sums, count),
            Some(extent) => {
                let by = if self.folds { lanes } else { 1 };
                let (whole, rest) = (extent / by, extent % by);
                let steps = if self.folds { by } else { count };
                let axis = own + outer.len();
                match (&lane, shared == Some(outer.len())) {
                    (Some(lane), true) => {
                        // Each thread takes every `group`-th vector, and the first threads an element each of what is left.
                        let at = if by == 1 { lane.clone() } else { self.index_op("mul.lo", &[lane, &by.to_string()]) };
                        let at = self.copy(self.bank(), &at);
                        self.counters[axis].clone_from(&at);
                        if whole > 0 && whole <= group {
                            let past = (whole < group).then(|| {
                                let label = self.out.label();
                                self.leave_unless_below(&at, whole * by, &label);
                                label
                            });
                            self.fold_once(fold, stage.clone(), banks, sums, steps);
                            if let Some(past) = past {
                                self.out.mark_label(past.as_ref());
                            }
                        } else {
                            let stride = group * by;
                            let end = whole * by;
                            self.turns_ahead(fold, stage.clone(), (banks, sums), (&at, axis), (stride, end), steps);
                            self.counters[axis].clone_from(&at);
                            if !ahead_loop_covers_all(stride, end) {
                                let (again, past) = (self.out.label(), self.out.label());
                                self.leave_unless_below(&at, end, &past);
                                self.out.mark_label(again.as_ref());
                                self.fold_once(fold, stage.clone(), banks, sums, steps);
                                self.out.put(format!("add.u{bits} {at}, {at}, {stride};"));
                                let more = self.below(&at, end);
                                self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
                                self.out.mark_label(past.as_ref());
                            }
                        }
                        if rest > 0 {
                            let past = self.out.label();
                            self.leave_unless_below(lane, rest, &past);
                            let at = self.index_op("add", &[lane, &(whole * by).to_string()]);
                            self.counters[axis].clone_from(&at);
                            let (vectors, saved_lanes) = (
                                std::mem::replace(&mut self.vectors, false),
                                std::mem::replace(&mut self.lanes, 1),
                            );
                            let held_from = Some(if self.folds { stage.start } else { 0 });
                            let saved_needs =
                                std::mem::replace(&mut self.needs, needs_of(self.part, self.axis, held_from, 1));
                            self.fold_once(fold, stage.clone(), banks, sums, 1);
                            (self.vectors, self.lanes, self.needs) = (vectors, saved_lanes, saved_needs);
                            self.out.mark_label(past.as_ref());
                        }
                    }
                    _ => {
                        let at = self.copy(self.bank(), "0");
                        self.counters[axis].clone_from(&at);
                        // A thread that folds by itself, beside others that read beside it, waits for each turn's
                        // loads as a warp's thread does.
                        let end = whole * by;
                        self.turns_ahead(fold, stage.clone(), (banks, sums), (&at, axis), (by, end), steps);
                        self.counters[axis].clone_from(&at);
                        if !ahead_loop_covers_all(by, end) {
                            let (again, past) = (self.out.label(), self.out.label());
                            self.leave_unless_below(&at, end, &past);
                            self.out.mark_label(again.as_ref());
                            self.fold_once(fold, stage.clone(), banks, sums, steps);
                            self.out.put(format!("add.u{bits} {at}, {at}, {by};"));
                            let more = self.below(&at, end);
                            self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
                            self.out.mark_label(past.as_ref());
                        }
                        if rest > 0 {
                            // The counter is where the last vector ended.
                            self.vectors = false;
                            self.fold_once(fold, stage, banks, sums, rest);
                            self.vectors = true;
                        }
                    }
                }
            }
        }
        for (at, again, extent, by, past) in open.into_iter().rev() {
            self.out.put(format!("add.u{bits} {at}, {at}, {by};"));
            let more = self.below(&at, extent);
            self.out.branch(again.as_ref(), Some((more.as_ref(), false)));
            if let Some(past) = past {
                self.out.mark_label(past.as_ref());
            }
        }
    }

    /// Shared unrolled fold-turn emitter used by both `turns_ahead` (1-D axis) and flattened
    /// `FoldCache` (1-D or multi-dim `fold.dims` starting at `fold_first`).
    fn fold_unrolled_turns(
        &mut self,
        (fold, stage): (&'a Fold, std::ops::Range<usize>),
        (banks, sums): (&[Bank], &[Vec<String>]),
        axis_or_first: usize,
        (ats, stride): (&[String], u64),
        (steps, preissue): (u64, bool),
    ) {
        let part = self.part;
        let loads = preissue.then(|| {
            let held_dep = depends_on_held_from(part, stage.start);
            let roots = stage_roots(part, fold, stage.clone(), &self.fold_stores);
            fold_preissue_loads_for(part, &roots, &held_dep, &self.masked_loads)
        });
        let flatten = self.fold_cache.is_some() && fold.dims.len() > 1;
        let unroll_stride = (!flatten).then_some((axis_or_first, stride));
        self.unrolled_turns(
            ats,
            unroll_stride,
            loads.as_deref().map(|l| (l, steps)),
            |this, turn_at| {
                if flatten {
                    this.then_counters((&fold.dims, axis_or_first), turn_at);
                } else {
                    this.counters[axis_or_first].clone_from(turn_at);
                }
            },
            |this| this.fold_once(fold, stage.clone(), banks, sums, steps),
        );
    }

    /// Turns of stage `stage` of `fold` [`AHEAD`] at a time, while that many are left before `end`,
    /// from the counter `at` of dimension `axis` on by `stride`, for `steps` steps each.
    fn turns_ahead(
        &mut self,
        fold: &'a Fold,
        stage: std::ops::Range<usize>,
        (banks, sums): (&[Bank], &[Vec<String>]),
        (at, axis): (&str, usize),
        (stride, end): (u64, u64),
        steps: u64,
    ) {
        let held_dep = depends_on_held_from(self.part, stage.start);
        let roots = stage_roots(self.part, fold, stage.clone(), &self.fold_stores);
        let loads = fold_preissue_loads_for(self.part, &roots, &held_dep, &self.masked_loads);
        let preissue_half_regs = loads
            .iter()
            .map(|&nth| self.load_half_regs(nth, &self.needs, steps))
            .fold(0u64, u64::saturating_add)
            .saturating_mul(AHEAD);
        let accum_half_regs = fold.inits[..stage.end]
            .iter()
            .map(|&init| steps.saturating_mul(live_half_regs(self.types[init])))
            .fold(0u64, u64::saturating_add);
        let preissue =
            preissue_half_regs.saturating_add(accum_half_regs).div_ceil(2) <= u64::from(self.thread_registers) / 2;
        self.ahead_loop(at, stride, end, |this, ats| {
            this.fold_unrolled_turns((fold, stage.clone()), (banks, sums), axis, (ats, stride), (steps, preissue));
        });
    }

    /// Butterfly warp-shuffle reduction over `aparts` (`[16, 8, 4, 2, 1]` for a 32-thread warp,
    /// `[4, 2, 1]` for combining 8 warp partials inside warp 0).
    fn join_butterfly(
        &mut self,
        fold: &'a Fold,
        stage: std::ops::Range<usize>,
        banks: &[Bank],
        sums: &[Vec<String>],
        aparts: &[u32],
    ) {
        for &apart in aparts {
            let mut beside = vec![String::new(); fold.inits.len()];
            for (k, (sum, bank)) in sums.iter().zip(banks).enumerate() {
                beside[stage.start + k] = self.shuffled(*bank, &sum[0], apart);
                self.held[stage.start + k].clone_from(sum);
            }
            self.known.push(HashMap::new());
            self.beside = beside;
            let mut found: Vec<String> = fold.joined[stage.clone()].iter().map(|node| self.node(*node, 0)).collect();
            // One may have become what another was.
            let moved = |register: &String| sums.iter().flatten().any(|sum| sum == register);
            for ((found, sum), bank) in found.iter_mut().zip(sums).zip(banks) {
                if *found != sum[0] && moved(found) {
                    *found = self.copy(*bank, found);
                }
            }
            for ((found, sum), bank) in found.iter().zip(sums).zip(banks) {
                if *found != sum[0] {
                    self.set(*bank, &sum[0], found);
                }
            }
            self.known.pop();
        }
    }

    pub(super) fn store_smem(&mut self, bank: Bank, addr: &str, off: i64, reg: &str) {
        let dst = place(addr, off);
        match bank {
            Bank::B64 => self.out.put(format!("st.shared.b64 {dst}, {reg};")),
            Bank::B32 => self.out.put(format!("st.shared.b32 {dst}, {reg};")),
            Bank::B16 => self.out.put(format!("st.shared.b16 {dst}, {reg};")),
            Bank::Pred => {
                let word = self.out.op(Bank::B32, "selp.b32", &["1", "0", reg]);
                self.out.put(format!("st.shared.b32 {dst}, {word};"));
            }
        }
    }

    pub(super) fn load_smem(&mut self, bank: Bank, addr: &str, off: i64) -> String {
        let src = place(addr, off);
        match bank {
            Bank::B64 => self.out.op(Bank::B64, "ld.shared.b64", &[&src]),
            Bank::B32 => self.out.op(Bank::B32, "ld.shared.b32", &[&src]),
            Bank::B16 => self.out.op(Bank::B16, "ld.shared.b16", &[&src]),
            Bank::Pred => {
                let word = self.out.op(Bank::B32, "ld.shared.b32", &[&src]);
                self.out.op(Bank::Pred, "setp.ne.u32", &[&word, "0"])
            }
        }
    }

    /// Joins what the threads of the cooperative group (`WARP` or `BLOCK`) have folded in `stage`,
    /// writing the full reduced result into `sums` on every participating thread.
    fn join(&mut self, fold: &'a Fold, stage: std::ops::Range<usize>, banks: &[Bank], sums: &[Vec<String>]) {
        self.join_butterfly(fold, stage.clone(), banks, sums, &[16, 8, 4, 2, 1]);
        let Some((lane, bcast_base)) = self
            .warp
            .as_ref()
            .and_then(|w| (w.group == super::BLOCK).then(|| (w.lane.clone(), w.bcast_base)))
        else {
            return;
        };
        // Cross-warp CTA join across 8 warps via disjoint SMEM partial (`[0, bcast_base)`) and
        // broadcast (`[bcast_base, ...)`) slots separated by two `bar.sync 0` barriers.
        let lane32 = if self.wide { self.out.op(Bank::B32, "cvt.u32.u64", &[&lane]) } else { lane };
        let wlane = self.out.op(Bank::B32, "and.b32", &[&lane32, "31"]);
        let wid = self.out.op(Bank::B32, "shr.u32", &[&lane32, "5"]);
        let smem_base = self.out.op(Bank::B32, "mov.u32", &[super::sort::SHARED]);
        let w_slot = self.out.op(Bank::B32, "mad.lo.u32", &[&wid, "8", &smem_base]);
        let is_wlane0 = self.out.op(Bank::Pred, "setp.eq.u32", &[&wlane, "0"]);
        let skip_st = self.out.label();
        self.out.branch(skip_st.as_ref(), Some((is_wlane0.as_ref(), true)));
        for (k, (sum, bank)) in sums.iter().zip(banks).enumerate() {
            self.store_smem(*bank, &w_slot, (k as i64) * 64, &sum[0]);
        }
        self.out.mark_label(skip_st.as_ref());
        self.out.instruction(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true });

        let is_warp0 = self.out.op(Bank::Pred, "setp.eq.u32", &[&wid, "0"]);
        let skip_w0 = self.out.label();
        self.out.branch(skip_w0.as_ref(), Some((is_warp0.as_ref(), true)));
        let clamped = self.out.op(Bank::B32, "and.b32", &[&wlane, "7"]);
        let r_slot = self.out.op(Bank::B32, "mad.lo.u32", &[&clamped, "8", &smem_base]);
        let mut w0_sums: Vec<Vec<String>> = Vec::with_capacity(sums.len());
        for (k, bank) in banks.iter().enumerate() {
            w0_sums.push(vec![self.load_smem(*bank, &r_slot, (k as i64) * 64)]);
        }
        self.join_butterfly(fold, stage.clone(), banks, &w0_sums, &[4, 2, 1]);
        let skip_bcast = self.out.label();
        self.out.branch(skip_bcast.as_ref(), Some((is_wlane0.as_ref(), true)));
        for (k, (sum, bank)) in w0_sums.iter().zip(banks).enumerate() {
            self.store_smem(*bank, &smem_base, (bcast_base + (k as u64) * 8) as i64, &sum[0]);
        }
        self.out.mark_label(skip_bcast.as_ref());
        self.out.mark_label(skip_w0.as_ref());
        self.out.instruction(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true });

        for (k, (sum, bank)) in sums.iter().zip(banks).enumerate() {
            let val = self.load_smem(*bank, &smem_base, (bcast_base + (k as u64) * 8) as i64);
            self.set(*bank, &sum[0], &val);
            self.held[stage.start + k].clone_from(sum);
        }
    }

    /// What the thread `apart` from this one in its warp has in `from`, a register of `bank`.
    pub(super) fn shuffled(&mut self, bank: Bank, from: &str, apart: u32) -> String {
        let apart = apart.to_string();
        let shuffle = |out: &mut Writer, word: &str| {
            out.op(Bank::B32, "shfl.sync.bfly.b32", &[word, &apart, "31", "0xffffffff"])
        };
        match bank {
            Bank::B32 => shuffle(&mut self.out, from),
            Bank::B64 => {
                let (low, high) = (self.out.reg(Bank::B32), self.out.reg(Bank::B32));
                self.out.put(format!("mov.b64 {{{low}, {high}}}, {from};"));
                let (low, high) = (shuffle(&mut self.out, &low), shuffle(&mut self.out, &high));
                let out = self.out.reg(Bank::B64);
                self.out.put(format!("mov.b64 {out}, {{{low}, {high}}};"));
                out
            }
            Bank::B16 => {
                let word = self.out.op(Bank::B32, "cvt.u32.u16", &[from]);
                let word = shuffle(&mut self.out, &word);
                self.out.op(Bank::B16, "cvt.u16.u32", &[&word])
            }
            Bank::Pred => {
                let word = self.out.op(Bank::B32, "selp.b32", &["1", "0", from]);
                let word = shuffle(&mut self.out, &word);
                self.out.op(Bank::Pred, "setp.ne.u32", &[&word, "0"])
            }
        }
    }

    /// Folds what `count` steps of the axis find for stage `stage`, all into one where it is the
    /// fold's, else each into its own. What that comes to is in `sums` again.
    fn fold_once(
        &mut self,
        fold: &'a Fold,
        stage: std::ops::Range<usize>,
        banks: &[Bank],
        sums: &[Vec<String>],
        count: u64,
    ) {
        self.known.push(HashMap::new());
        let mut found: Vec<Vec<String>> = Vec::with_capacity(sums.len());
        if self.folds {
            for step in 0..count {
                let next: Vec<String> = fold.next[stage.clone()].iter().map(|next| self.node(*next, step)).collect();
                for (k, reg) in next.into_iter().enumerate() {
                    self.held[stage.start + k] = vec![reg];
                }
            }
            found.extend(self.held[stage.clone()].iter_mut().map(std::mem::take));
        } else {
            for next in &fold.next[stage.clone()] {
                found.push((0..count).map(|step| self.node(*next, step)).collect());
            }
        }
        if stage.start == 0 {
            self.preload_aliases(|this, nth| this.fold_stores[nth], count);
            for (nth, store) in self.part.stores.iter().enumerate() {
                if self.fold_stores[nth] {
                    self.store(nth, store, count);
                }
            }
        }
        // One may have become what another was.
        let moved = |register: &String| sums.iter().flatten().any(|sum| sum == register);
        for ((found, sums), bank) in found.iter_mut().zip(sums).zip(banks) {
            for (found, sum) in found.iter_mut().zip(sums) {
                if found != sum && moved(found) {
                    *found = self.copy(*bank, found);
                }
            }
        }
        for ((found, sums), bank) in found.iter().zip(sums).zip(banks) {
            for (found, sum) in found.iter().zip(sums).filter(|(found, sum)| found != sum) {
                self.set(*bank, sum, found);
            }
        }
        for (k, sum) in sums.iter().enumerate() {
            self.held[stage.start + k].clone_from(sum);
        }
        self.known.pop();
    }

    /// Works out what `next` needs that no turn of stage `stage_start..` changes (keeping
    /// half-floats compact in `Bank::B16`, hoisting completed earlier-stage `Held` expressions, and
    /// hoisting outer-dimension tensor base pointers before the fold loop).
    fn before_loop(&mut self, next: &[usize], stage_start: usize, count: u64) {
        let part = self.part;
        let fold_counter_dep = part.turned_by(&|dim| part.zone(dim) == super::Zone::Fold);
        let held_dep = depends_on_held_from(part, stage_start);
        let mut left = next.to_vec();
        let mut seen = vec![false; part.nodes.len()];
        while let Some(node) = left.pop() {
            if std::mem::replace(&mut seen[node], true) {
                continue;
            }
            if !fold_counter_dep[node] && !held_dep[node] {
                let steps = if self.needs[node].axis { count } else { 1 };
                for step in 0..steps {
                    if is_half(self.types[node]) { self.raw(node, step) } else { self.node(node, step) };
                }
                continue;
            }
            if let Node::Load { input, at } = &part.nodes[node] {
                let base = self.inputs[*input].clone();
                self.hoist_loop_base(&base, at, self.types[node].bytes());
            }
            left.extend(operands(&part.nodes[node]));
        }
        if stage_start == 0 {
            for (nth, store) in part.stores.iter().enumerate() {
                if self.fold_stores[nth] {
                    let base = self.outputs[store.output].clone();
                    self.hoist_loop_base(&base, &store.at, self.loops.outputs[store.output].ty.bytes());
                }
            }
        }
    }

    // --- memory -------------------------------------------------------------------------------

    /// Where element number `index` is of those of `bytes` bytes from `base` on.
    pub(super) fn element_address(&mut self, base: &str, index: &str, bytes: u64) -> String {
        self.element_address_in(base, index, bytes, self.wide)
    }

    fn element_address_in(&mut self, base: &str, index: &str, bytes: u64, wide: bool) -> String {
        if !wide {
            return self.out.op(Bank::B64, "mad.wide.u32", &[index, &bytes.to_string(), base]);
        }
        let offset = self.out.op(Bank::B64, "mul.lo.u64", &[index, &bytes.to_string()]);
        self.out.op(Bank::B64, "add.u64", &[base, &offset])
    }

    /// Where the element at `at` of the buffer at `base` is, in step `step` of the vector: a register, and how many
    /// bytes from there. Reuses hoisted outer-dimension `LoopBase` pointers and shares turn-0 linear
    /// addresses via immediate offsets across unrolled `AHEAD` turns.
    pub(super) fn address(&mut self, key: (usize, bool), at: &Index, (base, bytes): (&str, u64), step: u64) -> (String, i64) {
        let by = self.axis.map_or(Some(0), |axis| {
            if self.lanes > 1 {
                aligned_step(at, axis, self.lanes, &self.extents, &self.needs).map(|(stride, _)| stride)
            } else {
                factor(at, axis, &self.needs)
            }
        });
        if let Some(step_stride) = by
            && let Some(u) = &self.unroll
            && u.turn_offset > 0
            && let Some((turn0_addr, turn_stride_bytes)) = u.addrs.get(&key)
            && let Some(turn_bytes) = i64::try_from(u.turn_offset).ok().and_then(|t| t.checked_mul(*turn_stride_bytes))
            && let Some(step_bytes) = step_stride.checked_mul(step as i64).and_then(|e| e.checked_mul(bytes as i64))
            && let Some(total) = turn_bytes.checked_add(step_bytes)
            && i32::try_from(total).is_ok()
        {
            return (turn0_addr.clone(), total);
        }
        let known = by.is_some().then(|| self.find(&Known::Address(key.0, key.1))).flatten();
        let address = known.unwrap_or_else(|| {
            let outer_dims = self.part.dims.len();
            let exclude_axis = self.axis.filter(|&a| a < outer_dims);
            let address = if let Some((inv, var)) = split_invariant_index(at, outer_dims, exclude_axis)
                && let Some(inv_base) = self.find(&Known::LoopBase(base.to_owned(), inv, bytes))
            {
                let wide = self.index_is_wide(&var);
                let index = self.index_in(&var, if by.is_some() { 0 } else { step }, wide);
                self.element_address_in(&inv_base, &index, bytes, wide)
            } else {
                let wide = self.index_is_wide(at);
                let index = self.index_in(at, if by.is_some() { 0 } else { step }, wide);
                self.element_address_in(base, &index, bytes, wide)
            };
            if by.is_some() {
                self.know(Known::Address(key.0, key.1), &address);
                if let Some(u) = &mut self.unroll
                    && u.turn_offset == 0
                    && !at.depends(&|atom| {
                        matches!(atom, Atom::Start(node, _) if self.needs[*node].fold || self.needs[*node].then)
                    })
                    && let Some(c) = at.factor(u.dim)
                    && let Some(stride_bytes) = c.checked_mul(bytes as i64)
                {
                    u.addrs.insert(key, (address.clone(), stride_bytes));
                }
            }
            address
        });
        let offset = by.unwrap_or(0) * step as i64 * bytes as i64;
        // What an address adds to its register is a signed word of 32 bits (PTX ISA, "Addresses as Operands"); more
        // than that, as a step of a vector along a stride of gigabytes is, is added to the register first.
        if i32::try_from(offset).is_ok() {
            return (address, offset);
        }
        let op = if offset < 0 { "sub.u64" } else { "add.u64" };
        (self.out.op(Bank::B64, op, &[&address, &offset.unsigned_abs().to_string()]), 0)
    }

    fn fold_cache_entry(
        cache: &FoldCache,
        input: usize,
        at: &Index,
        step: u64,
    ) -> Option<((u64, usize, Index, u64), usize)> {
        if at.depends(&|atom| matches!(atom, Atom::Start(..))) {
            return None;
        }
        let canon = cache.canonicalize(at);
        let &first_s = cache.first_stage.get(&(input, canon.clone()))?;
        Some(((cache.turn, input, canon, step), first_s))
    }

    /// The register with an element, or with its bits where it is a float of 16.
    fn load(&mut self, node: usize, input: usize, at: &Index, step: u64) -> String {
        if let Some(cache) = &self.fold_cache
            && let Some((key, first_s)) = Self::fold_cache_entry(cache, input, at, step)
            && cache.stage_idx.is_none_or(|cur| cur >= first_s)
            && let Some(reg) = cache.regs.get(&key)
        {
            return reg.clone();
        }
        let ty = self.types[node];
        let base = self.inputs[input].clone();
        let max_per = self.lanes.min(self.stream_lanes.unwrap_or(VECTOR));
        let vec_per = if self.vectors {
            self.axis
                .and_then(|axis| best_vector_lanes(at, axis, ty.bytes(), max_per, &self.extents, &self.needs))
        } else {
            None
        };
        let fold_cached = self
            .fold_cache
            .as_ref()
            .is_some_and(|cache| Self::fold_cache_entry(cache, input, at, step).is_some());
        let mask_guard = |this: &mut Self, is_vec: bool| -> Option<String> {
            if fold_cached {
                return None;
            }
            let &(pred_node, invert) = this.masked_loads.get(&node)?;
            if (is_vec || !this.needs[node].axis) && this.needs[pred_node].axis {
                return None;
            }
            let pred_step = if this.needs[pred_node].axis { step } else { 0 };
            let pred_reg = this.node(pred_node, pred_step);
            Some(if invert { format!("@!{pred_reg}") } else { format!("@{pred_reg}") })
        };
        let Some(per) = vec_per else {
            let guard = mask_guard(self, false);
            let (address, offset) = self.address((node, false), at, (&base, ty.bytes()), step);
            let reg = self.load_element_masked(ty, &place(&address, offset), guard.as_deref());
            if let Some(cache) = &mut self.fold_cache
                && let Some((key, first_s)) = Self::fold_cache_entry(cache, input, at, step)
                && cache.stage_idx == Some(first_s)
            {
                cache.regs.insert(key, reg.clone());
            }
            return reg;
        };
        let first = step / per * per;
        let guard = mask_guard(self, true);
        let known = |step: u64| if is_half(ty) { Known::Raw(node, step) } else { Known::Node(node, step) };
        let (address, offset) = self.address((node, false), at, (&base, ty.bytes()), first);
        self.require_alignment(&base, per * ty.bytes());
        let elements = self.load_vector_masked(ty, &place(&address, offset), per, guard.as_deref());
        let found = elements[(step - first) as usize].clone();
        for (at_step, element) in (first..).zip(elements) {
            self.know(known(at_step), &element);
            if let Some(cache) = &mut self.fold_cache
                && let Some((key, first_s)) = Self::fold_cache_entry(cache, input, at, at_step)
                && cache.stage_idx == Some(first_s)
            {
                cache.regs.insert(key, element);
            }
        }
        found
    }

    fn load_element(&mut self, ty: Ty, from: &str) -> String {
        self.load_element_masked(ty, from, None)
    }

    fn load_element_masked(&mut self, ty: Ty, from: &str, guard: Option<&str>) -> String {
        let bank = moved_in(ty);
        let bits = if let Some(guard) = guard {
            let reg = self.out.reg(bank);
            let init = match bank {
                Bank::B64 => "mov.b64",
                Bank::B16 => "mov.b16",
                Bank::B32 | Bank::Pred => "mov.b32",
            };
            self.out.put(format!("{init} {reg}, 0;"));
            self.out.put(format!("{guard} ld.global.{} {reg}, {from};", moved_as(ty)));
            reg
        } else {
            self.out.op(bank, &format!("ld.global.{}", moved_as(ty)), &[from])
        };
        if is_half(ty) { bits } else { self.element(ty, &bits, 0) }
    }

    fn load_vector(&mut self, ty: Ty, from: &str, per: u64) -> Vec<String> {
        self.load_vector_masked(ty, from, per, None)
    }

    fn load_vector_masked(&mut self, ty: Ty, from: &str, per: u64, guard: Option<&str>) -> Vec<String> {
        let bank = if ty.bytes() == 8 { Bank::B64 } else { Bank::B32 };
        let bits = if ty.bytes() == 8 { 64 } else { 32 };
        let count = per * ty.bytes() * 8 / bits;
        let words: Vec<_> = (0..count).map(|_| self.out.reg(bank)).collect();
        if let Some(guard) = guard {
            for word in &words {
                self.out.put(format!("mov.b{bits} {word}, 0;"));
            }
            if count == 1 {
                self.out.put(format!("{guard} ld.global.b{bits} {}, {from};", words[0]));
            } else {
                self.out.put(format!("{guard} ld.global.v{count}.b{bits} {{{}}}, {from};", words.join(", ")));
            }
        } else if count == 1 {
            self.out.put(format!("ld.global.b{bits} {}, {from};", words[0]));
        } else {
            self.out.put(format!("ld.global.v{count}.b{bits} {{{}}}, {from};", words.join(", ")));
        }
        let in_word = per / words.len() as u64;
        let mut elements = Vec::with_capacity(per as usize);
        for word in &words {
            if is_half(ty) {
                let halves = [self.out.reg(Bank::B16), self.out.reg(Bank::B16)];
                self.out.put(format!("mov.b32 {{{}, {}}}, {word};", halves[0], halves[1]));
                elements.extend(halves);
            } else {
                elements.extend((0..in_word).map(|at| self.element(ty, word, at)));
            }
        }
        elements
    }

    /// Element `nth` of those that a word holds, which is not of floats of 16 bits.
    pub(super) fn element(&mut self, ty: Ty, word: &str, nth: u64) -> String {
        let bits = 8 * ty.bytes();
        if bits >= 32 {
            return word.to_owned();
        }
        let width = if ty == Ty::E2m1 { 4 } else { bits };
        let above = 32 - bits * nth - width;
        let high = if above > 0 { self.out.op(Bank::B32, "shl.b32", &[word, &above.to_string()]) } else { word.into() };
        let op = if ty.is_signed() { "shr.s32" } else { "shr.u32" };
        let own = self.out.op(Bank::B32, op, &[&high, &(32 - width).to_string()]);
        if ty == Ty::Pred { self.out.op(Bank::Pred, "setp.ne.u32", &[&own, "0"]) } else { own }
    }

    /// The bits of node `of`, an element of type `ty`, in the register it is stored from.
    fn bits(&mut self, ty: Ty, of: usize, step: u64) -> String {
        if is_half(ty) {
            return self.raw(of, step);
        }
        let val = self.node(of, step);
        if ty == Ty::Pred { self.out.op(Bank::B32, "selp.b32", &["1", "0", &val]) } else { val }
    }

    /// Whether `node` (of 16-bit float type) carries raw bits directly without F32 arithmetic, so
    /// signaling NaNs and bitcasts must bypass `cvt.rn.{bf16,f16}x2.f32` rounding.
    fn is_raw_half(&self, node: usize) -> bool {
        let ty = self.types[node];
        match &self.part.nodes[node] {
            Node::Load { .. }
            | Node::Const(_, _)
            | Node::Param(_)
            | Node::Select(_, _, _)
            | Node::Bitcast(_, _) => true,
            Node::Convert(_, a) => self.types[*a] == ty,
            _ => false,
        }
    }

    /// Unrounded F32 register for a 16-bit float `node` before narrowing to `ty`, avoiding a
    /// redundant `cvt.rn.{bf16,f16}.f32` + `cvt.f32.{bf16,f16}` round-trip when `node` is only
    /// narrowed straight into memory.
    fn half_store_f32(&mut self, node: usize, step: u64) -> String {
        let step = if self.needs[node].axis { step } else { 0 };
        if let Some(reg) = self.find(&Known::Node(node, step)) {
            return reg;
        }
        let ty = self.types[node];
        match &self.part.nodes[node] {
            Node::Convert(_, a) if self.types[*a] == Ty::F32 || (is_half(self.types[*a]) && self.types[*a] != ty) => {
                self.node(*a, step)
            }
            Node::Binary(op, a, b)
                if matches!(
                    op,
                    Binary::Add
                        | Binary::Subtract
                        | Binary::Multiply
                        | Binary::Divide
                        | Binary::Power
                        | Binary::Maximum
                        | Binary::Minimum
                ) && self.node_uses[node] <= 1 =>
            {
                self.emit_binary(*op, ty, false, *a, *b, step)
            }
            _ => self.node(node, step),
        }
    }

    fn store(&mut self, nth: usize, store: &'a Store, count: u64) {
        let Store { output, at, of, when, by, unique } = store;
        let ty = self.loops.outputs[*output].ty;
        let base = self.outputs[*output].clone();
        let exclusive = by.filter(|_| *unique);
        let atomic = by.filter(|_| !unique);
        // Emit 4-, 8-, or 16-byte vectorized stores (`b32`/`v2.b32`/`v4.b32`/`v2.b64`) whenever
        // `per` aligns cleanly; on `sm_90+`, atomic sums vectorize F32 (`v{2,4}.f32`) and
        // BF16/F16 (`{,v2.,v4.}{bf16,f16}x2`).
        let vec_per = if self.vectors && (!self.folds || self.fold_stores[nth]) {
            self.axis
                .and_then(|axis| best_vector_lanes(at, axis, ty.bytes(), count, &self.extents, &self.needs))
                .filter(|&per| {
                    atomic.is_none()
                        || (self.sums
                            && atomic == Some(Binary::Add)
                            && ((ty == Ty::F32 && matches!(per, 2 | 4))
                                || (is_half(ty) && matches!(per, 2 | 4 | 8))))
                })
        } else {
            None
        };
        let (vectors, per) = match vec_per {
            Some(per) => {
                self.require_alignment(&base, per * ty.bytes());
                (true, per)
            }
            None => (false, 1),
        };
        let tried = atomic.filter(|by| reduction_for(*by, ty, self.sums).is_none());
        let pack_half_pairs = vectors
            && is_half(ty)
            && (atomic.is_none() || (self.sums && atomic == Some(Binary::Add)))
            && (exclusive.is_some() || !self.is_raw_half(*of));
        let mut step = 0;
        while step < count {
            let elements = if vectors { per } else { 1 };
            let mut values = Vec::with_capacity(elements as usize);
            if pack_half_pairs && exclusive.is_none() {
                if !self.needs[*of].axis {
                    values.push(self.half_store_f32(*of, step));
                } else {
                    for s in step..step + elements {
                        values.push(self.half_store_f32(*of, s));
                    }
                }
            } else {
                for s in step..step + elements {
                    values.push(if exclusive.is_some() { self.node(*of, s) } else { self.bits(ty, *of, s) });
                }
            }
            let (address, offset) = self.address((nth, true), at, (&base, ty.bytes()), step);
            let to = place(&address, offset);
            let mut guard = when.map(|when| self.node(when, step));
            if let Some(by) = tried {
                self.combine(by, ty, (&to, &values[0]), guard.as_deref());
                step += elements;
                continue;
            }
            // An out-of-bounds window's clamped address can be another update's valid
            // destination. Skip the read too. Only private, uncached registers follow the branch.
            let mut done = None;
            if let Some(by) = exclusive {
                if let Some(predicate) = guard.take() {
                    let skip = self.out.label();
                    self.out.branch(skip.as_ref(), Some((predicate.as_ref(), true)));
                    done = Some(skip);
                }
                let old = if vectors { self.load_vector(ty, &to, per) } else { vec![self.load_element(ty, &to)] };
                let combine_ty = if is_half(ty) { Ty::F32 } else { ty };
                for (was, value) in old.into_iter().zip(&mut values) {
                    let was = if is_half(ty) { self.out.widen(ty, &was) } else { was };
                    let new = self.out.binary(by, combine_ty, &was, value);
                    *value = if pack_half_pairs {
                        new
                    } else if is_half(ty) {
                        self.out.narrow(ty, &new)
                    } else if ty == Ty::Pred {
                        self.out.op(Bank::B32, "selp.b32", &["1", "0", &new])
                    } else {
                        new
                    };
                }
            }
            let pack_words = |this: &mut Self, vals: &[String]| -> Vec<String> {
                if pack_half_pairs {
                    if exclusive.is_none() && !this.needs[*of].axis {
                        let word = this.out.narrow_pair(ty, &vals[0], &vals[0]);
                        vec![word; (elements / 2) as usize]
                    } else {
                        vals.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|[lo, hi]| this.out.narrow_pair(ty, lo, hi))
                            .collect()
                    }
                } else {
                    this.words(ty, vals)
                }
            };
            let statement = if let Some(op) = atomic.and_then(|by| reduction_for(by, ty, self.sums)) {
                if vectors && is_half(ty) {
                    let words = pack_words(self, &values);
                    let x2 = if ty == Ty::Bf16 { "bf16x2" } else { "f16x2" };
                    if words.len() == 1 {
                        format!("red.global.add.noftz.{x2} {to}, {};", words[0])
                    } else {
                        format!("red.global.add.noftz.v{}.{x2} {to}, {{{}}};", words.len(), words.join(", "))
                    }
                } else if vectors {
                    format!("red.global.add.v{per}.f32 {to}, {{{}}};", values.join(", "))
                } else {
                    format!("red.global.{} {to}, {};", op.text(), values[0])
                }
            } else if vectors {
                let words = pack_words(self, &values);
                let bits = if ty.bytes() == 8 { 64 } else { 32 };
                if words.len() == 1 {
                    format!("st.global.b{bits} {to}, {};", words[0])
                } else {
                    format!("st.global.v{}.b{bits} {to}, {{{}}};", words.len(), words.join(", "))
                }
            } else {
                format!("st.global.{} {to}, {};", moved_as(ty), values[0])
            };
            self.out.put(guard.map_or(statement.clone(), |guard| format!("@{guard} {statement}")));
            if let Some(skip) = done {
                self.out.mark_label(skip.as_ref());
            }
            step += elements;
        }
    }

    /// Has the element at `to` become what `by` makes of it and `val`, where `guard` is true. Others change it too, so it is
    /// put there only if what is there is still what it was made of, and else made again.
    fn combine(&mut self, by: Binary, ty: Ty, (to, val): (&str, &str), guard: Option<&str>) {
        let (bank, bits) = if ty.bytes() == 8 { (Bank::B64, 64) } else { (Bank::B32, 32) };
        let (again, done) = (self.out.label(), self.out.label());
        if let Some(guard) = guard {
            self.out.branch(done.as_ref(), Some((guard, true)));
        }
        let old = self.out.op(bank, &format!("ld.global.b{bits}"), &[to]);
        self.out.mark_label(again.as_ref());
        let new = self.out.binary(by, ty, &old, val);
        let found = self.out.op(bank, &format!("atom.global.cas.b{bits}"), &[to, &old, &new]);
        let other = self.out.op(Bank::Pred, &format!("setp.ne.u{bits}"), &[&found, &old]);
        self.set(bank, &old, &found);
        self.out.branch(again.as_ref(), Some((other.as_ref(), false)));
        self.out.mark_label(done.as_ref());
    }

    /// The words that hold `values` side by side.
    fn words(&mut self, ty: Ty, values: &[String]) -> Vec<String> {
        if is_half(ty) {
            let word = |halves: &[String]| self.out.op(Bank::B32, "mov.b32", &[&format!("{{{}}}", halves.join(", "))]);
            return values.chunks(2).map(word).collect();
        }
        let bits = 8 * ty.bytes();
        if bits >= 32 {
            return values.to_vec();
        }
        let mask = format!("{:#x}", (1u32 << bits) - 1);
        let word = |values: &[String]| {
            let mut word = self.out.op(Bank::B32, "and.b32", &[&values[0], &mask]);
            for (nth, val) in values.iter().enumerate().skip(1) {
                let own = self.out.op(Bank::B32, "and.b32", &[val, &mask]);
                let own = self.out.op(Bank::B32, "shl.b32", &[&own, &(bits * nth as u64).to_string()]);
                word = self.out.op(Bank::B32, "or.b32", &[&word, &own]);
            }
            word
        };
        values.chunks((32 / bits) as usize).map(word).collect()
    }

    // --- numbers ------------------------------------------------------------------------------

    fn find(&self, what: &Known) -> Option<String> {
        self.known.iter().rev().find_map(|known| known.get(what)).cloned()
    }

    fn know(&mut self, what: Known, register: &str) {
        if let Some(known) = self.known.last_mut() {
            known.insert(what, register.to_owned());
        }
    }

    pub(super) fn know_node(&mut self, node: usize, register: &str) {
        self.know(Known::Node(node, 0), register);
    }

    pub(super) fn know_raw(&mut self, node: usize, register: &str) {
        self.know(Known::Raw(node, 0), register);
    }

    /// The register that holds the bits of node `node`, a float of 16, in step `step` of the vector. Where it is only
    /// moved they are what they were: to be a float of 32 on the way would change what is no number.
    fn raw(&mut self, node: usize, step: u64) -> String {
        let step = if self.needs[node].axis { step } else { 0 };
        let known = Known::Raw(node, step);
        if let Some(register) = self.find(&known) {
            return register;
        }
        let ty = self.types[node];
        let register = match &self.part.nodes[node] {
            Node::Load { input, at } => self.load(node, *input, at, step),
            Node::Const(_, bits) => {
                let word = self.out.op(Bank::B32, "mov.b32", &[&(bits & 0xffff).to_string()]);
                self.out.op(Bank::B16, "cvt.u16.u32", &[&word])
            }
            Node::Param(idx) => {
                let word = self.scalars[*idx].clone();
                self.out.op(Bank::B16, "cvt.u16.u32", &[&word])
            }
            Node::Select(pred, a, b) => {
                let (pred, a, b) = (self.node(*pred, step), self.raw(*a, step), self.raw(*b, step));
                self.out.op(Bank::B16, "selp.u16", &[&a, &b, &pred])
            }
            Node::Convert(_, a) if self.types[*a] == ty => self.raw(*a, step),
            Node::Bitcast(_, a) if is_half(self.types[*a]) => self.raw(*a, step),
            Node::Bitcast(_, a) => {
                let word = self.node(*a, step);
                self.out.op(Bank::B16, "cvt.u16.u32", &[&word])
            }
            _ => {
                let val = self.half_store_f32(node, step);
                self.out.narrow(ty, &val)
            }
        };
        self.know(known, &register);
        register
    }

    fn emit_binary(&mut self, op: Binary, eval_ty: Ty, round: bool, a: usize, b: usize, step: u64) -> String {
        let const_b = match self.part.nodes[b] {
            Node::Const(rhs_ty, bits) => Some((rhs_ty, bits)),
            _ => None,
        };
        let a_reg = self.node(a, step);
        if let Some(rhs) = const_b
            && let Some(val) = self.out.binary_const(op, eval_ty, round, &a_reg, rhs)
        {
            val
        } else {
            let b_reg = self.node(b, step);
            self.out.binary_in(op, eval_ty, round, &a_reg, &b_reg)
        }
    }

    /// The register that holds node `node`, in step `step` of the vector.
    pub(super) fn node(&mut self, node: usize, step: u64) -> String {
        let step = if self.needs[node].axis { step } else { 0 };
        let known = Known::Node(node, step);
        if let Some(register) = self.find(&known) {
            return register;
        }
        let part = self.part;
        let ty = self.types[node];
        let register = match &part.nodes[node] {
            Node::Const(ty, bits) => self.out.constant(*ty, *bits),
            Node::Param(_) if is_half(ty) => {
                let bits = self.raw(node, step);
                self.out.widen(ty, &bits)
            }
            Node::Param(idx) => {
                let word = self.scalars[*idx].clone();
                match ty {
                    Ty::Pred => {
                        let low = self.out.op(Bank::B32, "and.b32", &[&word, "1"]);
                        self.out.op(Bank::Pred, "setp.ne.u32", &[&low, "0"])
                    }
                    Ty::S8 | Ty::S16 | Ty::U8 | Ty::U16 | Ty::E2m1 => self.element(ty, &word, 0),
                    Ty::S32 | Ty::U32 | Ty::F32 | Ty::S64 | Ty::U64 | Ty::F64 => word,
                    Ty::F16 | Ty::Bf16 => unreachable!("half-float params handled above"),
                }
            }
            Node::Count(at) => {
                let wide = self.index_is_wide(at);
                let at = self.index_in(at, step, wide);
                if wide { at } else { self.out.op(Bank::B64, "cvt.u64.u32", &[&at]) }
            }
            Node::Start { of, most } => self.start(*of, *most, step),
            Node::Load { .. } | Node::Bitcast(..) if is_half(ty) => {
                let bits = self.raw(node, step);
                self.out.widen(ty, &bits)
            }
            Node::Load { input, at } => self.load(node, *input, at, step),
            // Where the axis is the fold's there is one, which each step takes from the step before it.
            Node::Held(held) => self.held[*held][if self.folds { 0 } else { step as usize }].clone(),
            Node::Beside(held) => self.beside[*held].clone(),
            Node::Unary(op @ (Unary::Sine | Unary::Cosine), a) if self.sincos_paired[*a] => {
                let is_cos = *op == Unary::Cosine;
                if let Some(reg) = self.find(&Known::SinCos(*a, step, is_cos)) {
                    reg
                } else {
                    let of = self.types[*a];
                    let arg = self.node(*a, step);
                    let [sin, cos] = self.out.sincos(of, &arg);
                    self.know(Known::SinCos(*a, step, false), &sin);
                    self.know(Known::SinCos(*a, step, true), &cos);
                    if is_cos { cos } else { sin }
                }
            }
            Node::Unary(op, a) => {
                let of = self.types[*a];
                let a = self.node(*a, step);
                self.out.unary(*op, of, &a)
            }
            Node::Binary(op, a, b) => self.emit_binary(*op, ty, true, *a, *b, step),
            Node::Compare(op, a, b) => {
                let of = self.types[*a];
                let (a, b) = (self.node(*a, step), self.node(*b, step));
                self.out.compare(*op, of, &a, &b)
            }
            Node::Select(pred, a, b) => {
                let (pred, a, b) = (self.node(*pred, step), self.node(*a, step), self.node(*b, step));
                self.out.select(ty, &pred, &a, &b)
            }
            Node::Fma(a, b, c) => {
                let (a, b, c) = (self.node(*a, step), self.node(*b, step), self.node(*c, step));
                self.out.fma(ty, &a, &b, &c)
            }
            Node::Convert(to, a) => {
                let from = self.types[*a];
                let a = self.node(*a, step);
                self.out.convert(from, *to, &a)
            }
            Node::Bitcast(to, a) if is_half(self.types[*a]) => {
                let bits = self.raw(*a, step);
                self.out.unsigned(*to, &bits)
            }
            Node::Bitcast(to, a) => {
                let from = self.types[*a];
                let a = self.node(*a, step);
                self.out.bitcast(from, *to, &a)
            }
        };
        self.know(known, &register);
        register
    }

    fn start_is_wide(&self, most: u64) -> bool {
        self.wide || most > u64::from(u32::MAX)
    }

    pub(super) fn index_is_wide(&self, at: &Index) -> bool {
        self.wide || at.largest(&self.extents) > i128::from(u32::MAX)
    }

    fn index_op_in(&mut self, wide: bool, op: &str, args: &[&str]) -> String {
        let (bank, bits) = if wide { (Bank::B64, 64) } else { (Bank::B32, 32) };
        self.out.op(bank, &format!("{op}.u{bits}"), args)
    }

    /// Integer node `of`, moved to between 0 and `most`, as an index.
    fn start(&mut self, of: usize, most: u64, step: u64) -> String {
        let wide = self.start_is_wide(most);
        let ty = self.types[of];
        let val = self.node(of, step);
        let most = most.to_string();
        if ty.bytes() < 8 {
            // Of 32 bits or fewer, so `most` is too, or is more than any.
            let val = if ty.is_signed() { self.out.op(Bank::B32, "max.s32", &[&val, "0"]) } else { val };
            if wide {
                let val = self.out.op(Bank::B64, "cvt.u64.u32", &[&val]);
                return self.out.op(Bank::B64, "min.u64", &[&val, &most]);
            }
            return self.out.op(Bank::B32, "min.u32", &[&val, &most]);
        }
        let val = if ty.is_signed() { self.out.op(Bank::B64, "max.s64", &[&val, "0"]) } else { val };
        let val = self.out.op(Bank::B64, "min.u64", &[&val, &most]);
        if wide { val } else { self.out.op(Bank::B32, "cvt.u32.u64", &[&val]) }
    }

    /// A register with `at`, in step `step` of the vector, at `u64` (`wide`) or `u32` (`!wide`) width.
    pub(super) fn index_in(&mut self, at: &Index, step: u64, wide: bool) -> String {
        // What is taken away comes last, so that nothing on the way is below zero.
        let mut sum = (at.constant > 0).then(|| at.constant.to_string());
        let mut taken: Vec<(String, u64)> = at.constant.checked_neg().filter(|by| *by > 0)
            .map(|by| (by.to_string(), 1)).into_iter().collect();
        for (atom, by) in &at.terms {
            let own = self.atom_in(atom, step, wide);
            if *by < 0 {
                taken.push((own, by.unsigned_abs()));
                continue;
            }
            sum = Some(match (sum, *by) {
                (None, 1) => own,
                (None, by) => self.index_op_in(wide, "mul.lo", &[&own, &by.to_string()]),
                (Some(sum), 1) => self.index_op_in(wide, "add", &[&own, &sum]),
                (Some(sum), by) => self.index_op_in(wide, "mad.lo", &[&own, &by.to_string(), &sum]),
            });
        }
        let bank = if wide { Bank::B64 } else { Bank::B32 };
        let mut sum = match sum {
            Some(sum) if sum.starts_with('%') => sum,
            constant => self.copy(bank, &constant.unwrap_or_else(|| "0".into())),
        };
        for (own, by) in taken {
            let own = if by == 1 { own } else { self.index_op_in(wide, "mul.lo", &[&own, &by.to_string()]) };
            sum = self.index_op_in(wide, "sub", &[&sum, &own]);
        }
        sum
    }

    fn atom_in(&mut self, atom: &Atom, step: u64, wide: bool) -> String {
        let step = if atom_needs(atom, &self.needs, zones(self.part), self.axis, self.lanes, &self.extents).axis {
            step
        } else {
            0
        };
        let known = Known::Atom(atom.clone(), step, wide);
        if let Some(register) = self.find(&known) {
            return register;
        }
        let register = match atom {
            Atom::Dim(dim) if wide == self.wide && step == 0 => return self.counters[*dim].clone(),
            Atom::Dim(_) if wide && !self.wide => {
                let narrow = self.atom_in(atom, step, false);
                self.out.op(Bank::B64, "cvt.u64.u32", &[&narrow])
            }
            Atom::Dim(dim) => {
                let first = self.counters[*dim].clone();
                self.index_op_in(wide, "add", &[&first, &step.to_string()])
            }
            Atom::Start(node, _) => {
                let raw = self.node(*node, step);
                let raw_wide = match self.part.nodes[*node] {
                    Node::Start { most: own, .. } => self.start_is_wide(own),
                    _ => self.wide,
                };
                if wide == raw_wide {
                    return raw;
                }
                if wide {
                    self.out.op(Bank::B64, "cvt.u64.u32", &[&raw])
                } else {
                    self.out.op(Bank::B32, "cvt.u32.u64", &[&raw])
                }
            }
            Atom::Div(of, n) | Atom::Mod(of, n) => {
                if wide && !self.wide && of.largest(&self.extents) <= i128::from(u32::MAX) && *n <= u64::from(u32::MAX)
                {
                    let narrow = self.atom_in(atom, step, false);
                    self.out.op(Bank::B64, "cvt.u64.u32", &[&narrow])
                } else if step > 0
                    && self.lanes > 1
                    && let Some(axis) = self.axis
                    && let Some((s, _)) = aligned_atom_step(atom, axis, self.lanes, &self.extents, &self.needs)
                    && s > 0
                {
                    let base = self.atom_in(atom, 0, wide);
                    self.index_op_in(wide, "add", &[&base, &(s as u64 * step).to_string()])
                } else {
                    let of = self.index_in(of, step, wide);
                    self.index_op_in(wide, if matches!(atom, Atom::Div(..)) { "div" } else { "rem" }, &[&of, &n.to_string()])
                }
            }
        };
        self.know(known, &register);
        register
    }
}

pub(super) fn place(address: &str, offset: i64) -> String {
    if offset == 0 { format!("[{address}]") } else { format!("[{address} + {offset}]") }
}

/// The nodes that `node` is worked out from, those in its index included.
pub(super) fn operands(node: &Node) -> Vec<usize> {
    fn starts(at: &Index, into: &mut Vec<usize>) {
        for (atom, _) in &at.terms {
            match atom {
                Atom::Dim(_) => {}
                Atom::Start(node, _) => into.push(*node),
                Atom::Div(of, _) | Atom::Mod(of, _) => starts(of, into),
            }
        }
    }
    let mut found = Vec::new();
    match node {
        Node::Const(..) | Node::Param(_) | Node::Held(_) | Node::Beside(_) => {}
        Node::Count(at) | Node::Load { at, .. } => starts(at, &mut found),
        Node::Start { of: a, .. } | Node::Unary(_, a) | Node::Convert(_, a) | Node::Bitcast(_, a) => found.push(*a),
        Node::Binary(_, a, b) | Node::Compare(_, a, b) => found.extend([*a, *b]),
        Node::Select(a, b, c) | Node::Fma(a, b, c) => found.extend([*a, *b, *c]),
    }
    found
}

impl Needs {
    const fn or(self, other: Self) -> Self {
        Self { axis: self.axis || other.axis, fold: self.fold || other.fold, then: self.then || other.then }
    }
}

/// Where the counters of `part`'s fold start, and those after it.
fn zones(part: &Part) -> (usize, usize) {
    let kept = part.dims.len();
    (kept, kept + part.fold.as_ref().map_or(0, |fold| fold.dims.len()))
}

/// What each node of `part` depends on.
pub(super) fn needs(part: &Part, axis: Option<usize>) -> Vec<Needs> {
    needs_of(part, axis, Some(0), 1)
}

/// As [`needs`], where `Node::Held(h)` / `Node::Beside(h)` moves along `axis` when
/// `held_from.is_some_and(|start| h >= start)`: all `Held` move along an outer row axis
/// (`Some(0)`), only active/later stages move along a fold axis (`Some(stage.start)`), and none
/// move along a `then` axis (`None`). When `lanes > 1`, `Div`/`Mod` atoms whose exact aligned
/// stride across `lanes` steps along `axis` is zero are vector-invariant (`axis = false`) while
/// preserving `fold` and `then`.
fn needs_of(part: &Part, axis: Option<usize>, held_from: Option<usize>, lanes: u64) -> Vec<Needs> {
    let extents = part.extents();
    let zones = zones(part);
    let mut all: Vec<Needs> = Vec::with_capacity(part.nodes.len());
    for node in &part.nodes {
        let own = match *node {
            // Each step of the vector holds its own, or what the step before it left.
            Node::Held(h) | Node::Beside(h) => {
                Needs { axis: held_from.is_some_and(|start| h >= start), fold: true, then: false }
            }
            Node::Count(ref at) | Node::Load { ref at, .. } => {
                index_needs(at, &all, zones, axis, lanes, &extents)
            }
            _ => Needs::default(),
        };
        all.push(operands(node).into_iter().fold(own, |own, operand| own.or(all[operand])));
    }
    all
}

fn index_needs(
    at: &Index,
    nodes: &[Needs],
    zones: (usize, usize),
    axis: Option<usize>,
    lanes: u64,
    extents: &[u64],
) -> Needs {
    at.terms.iter().fold(Needs::default(), |all, (atom, _)| {
        all.or(atom_needs(atom, nodes, zones, axis, lanes, extents))
    })
}

/// What `atom` depends on, in a part whose fold's counters start at `kept` and those after it at `after`.
fn atom_needs(
    atom: &Atom,
    nodes: &[Needs],
    (kept, after): (usize, usize),
    axis: Option<usize>,
    lanes: u64,
    extents: &[u64],
) -> Needs {
    match atom {
        Atom::Dim(dim) => Needs { axis: Some(*dim) == axis, fold: (kept..after).contains(dim), then: *dim >= after },
        Atom::Start(node, _) => nodes[*node],
        Atom::Div(of, _) | Atom::Mod(of, _) => {
            let mut inner = index_needs(of, nodes, (kept, after), axis, lanes, extents);
            if inner.axis
                && lanes > 1
                && let Some(ax) = axis
                && aligned_atom_step(atom, ax, lanes, extents, nodes).is_some_and(|(s, _)| s == 0)
            {
                inner.axis = false;
            }
            inner
        }
    }
}
