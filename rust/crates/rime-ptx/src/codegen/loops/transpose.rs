//! Coalesced 2D tiled shared-memory transpose for non-folding [`Part`]s.
//!
//! When a part writes contiguously along its innermost dimension `c_dim` while one or more reached
//! loads read contiguously along an outer dimension `r_dim < c_dim` with a large cross-lane stride
//! along `c_dim`, staging those loads through bank-conflict-free `32 × 33` padded shared-memory
//! tiles turns strided scalar global reads into 100% coalesced 32-lane global reads and writes
//! while keeping arbitrary fused pointwise/cast/residual/multi-output expressions intact.

use std::collections::{HashMap, HashSet};

use super::index::Atom;
use super::math::Bank;
use super::sort::SHARED;
use super::write::{Body, is_half, live_half_regs, moved_as, moved_in, place};
use super::{BLOCK, CUDA_MAX_GRID_X, Index, Loops, LoopsError, Node, Parallelism, Part, Ty};

/// Tile width along both `r_dim` and `c_dim` (one warp wide).
pub(super) const TILE: u64 = 32;
/// Padded tile stride (`33` slots) eliminating shared-memory bank conflicts across both axes.
const TILE_STRIDE: u64 = TILE + 1;
/// Rows per unrolled load/store iteration (`256 / 32 = 8` warps per CTA).
const TILE_ROWS_PER_ITER: u64 = BLOCK / TILE;
/// Unrolled iterations per `32 × 32` tile (`32 / 8 = 4` elements per thread).
const TILE_ITERS: u64 = TILE / TILE_ROWS_PER_ITER;
/// One `32 × 33` plane of 4-byte-aligned slots (`4,224` B); 8-byte types use two conflict-free planes.
const PLANE_BYTES: u64 = TILE * TILE_STRIDE * 4;
/// Minimum extent along both `r_dim` and `c_dim` (and minimum cross-lane element stride along `c_dim`).
const MIN_SIDE: u64 = 16;

/// A distinct `(input, at)` transposed load staged through shared memory.
#[derive(Clone, Debug)]
pub(super) struct StagedLoad {
    /// Representative `Node::Load` index (used for `at` lookup and `Known::Address` keying).
    pub(super) node: usize,
    /// All reached `Node::Load` indices sharing `(input, canonical_at)`.
    pub(super) nodes: Vec<usize>,
    pub(super) input: usize,
    pub(super) ty: Ty,
    /// Byte offset of this tile's plane (or low 32-bit plane for 8-byte types) in `smem`.
    pub(super) smem_offset: u64,
}

/// Coalesced 2D tiled shared-memory execution plan for one [`Part`].
#[derive(Clone, Debug)]
pub(super) struct TransposePlan {
    pub(super) r_dim: usize,
    pub(super) c_dim: usize,
    pub(super) r_tiles: u64,
    pub(super) c_tiles: u64,
    pub(super) total_tiles: u64,
    pub(super) smem_bytes: u64,
    pub(super) staged: Vec<StagedLoad>,
}

/// Plans a bank-conflict-free `32 × 32` shared-memory transpose for `part` when its stores are
/// coalesced along the innermost axis `c_dim` and one or more reached loads are coalesced along an
/// outer axis `r_dim < c_dim` with cross-lane stride `>= MIN_SIDE` along `c_dim`.
pub(super) fn plan(part: &Part, loops: &Loops, device: Parallelism) -> Option<TransposePlan> {
    if part.fold.is_some()
        || part.stores.is_empty()
        || part.dims.len() < 2
        || u64::from(device.max_threads_per_block()) < BLOCK
    {
        return None;
    }
    let c_dim = part.dims.len() - 1;
    let c_extent = part.dims[c_dim];
    if c_extent < MIN_SIDE {
        return None;
    }
    let stores_coalesced = part.stores.iter().all(|store| {
        (store.by.is_none() || store.unique)
            && !store.at.depends(&|atom| matches!(atom, Atom::Start(..)))
            && store.at.factor(c_dim).is_some_and(|sc| sc.unsigned_abs() == 1)
    });
    if !stores_coalesced {
        return None;
    }
    let store_roots: Vec<usize> = part
        .stores
        .iter()
        .flat_map(|s| s.at.starts().into_iter().chain([s.of]).chain(s.when))
        .collect();
    let reached = part.reached(&store_roots);
    let extents = part.extents();
    let smem_budget = u64::from(device.max_smem_bytes()) / 2;
    let part_elems: u64 = part.dims.iter().fold(1u64, |acc, &e| acc.saturating_mul(e));
    let out_bytes: u64 = part
        .stores
        .iter()
        .map(|s| {
            let buf = loops.outputs[s.output];
            part_elems.min(buf.count).saturating_mul(buf.ty.bytes())
        })
        .fold(0u64, u64::saturating_add);

    let mut best: Option<(u64, TransposePlan)> = None;
    for r_dim in 0..c_dim {
        let r_extent = part.dims[r_dim];
        if r_extent < MIN_SIDE {
            continue;
        }
        let r_tiles = r_extent.div_ceil(TILE);
        let c_tiles = c_extent.div_ceil(TILE);
        let batch = part
            .dims
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != r_dim && d != c_dim)
            .try_fold(1u64, |acc, (_, &e)| acc.checked_mul(e))?;
        let Some(total_tiles) = batch.checked_mul(r_tiles).and_then(|n| n.checked_mul(c_tiles)) else {
            continue;
        };
        // Require at least 2 tiles (`>= 512 > BLOCK` threads) so tiny L1-resident or single-block
        // `Phases` kernels never take a shared-memory barrier, and stay within `CUDA_MAX_GRID_X`.
        if total_tiles < 2
            || total_tiles > u64::from(CUDA_MAX_GRID_X)
            || total_tiles.checked_mul(BLOCK).is_none()
        {
            continue;
        }

        let mut by_key: HashMap<(usize, Index), usize> = HashMap::new();
        let mut staged: Vec<StagedLoad> = Vec::new();
        let mut smem_cursor = 0u64;
        let mut staged_bytes = 0u64;
        let mut naive_staged_bytes = 0u64;
        let mut non_staged_bytes = 0u64;
        let mut seen_non_staged: HashSet<(usize, Index)> = HashSet::new();
        for (nth, node) in part.nodes.iter().enumerate() {
            if !reached[nth] {
                continue;
            }
            let Node::Load { input, at } = node else {
                continue;
            };
            let buf = loops.inputs[*input];
            let elem_bytes = buf.ty.bytes();
            let touched_elems = part
                .dims
                .iter()
                .enumerate()
                .filter(|&(d, _)| at.depends(&|atom| *atom == Atom::Dim(d)))
                .fold(1u64, |acc, (_, &e)| acc.saturating_mul(e))
                .min(buf.count);
            let touched_bytes = touched_elems.saturating_mul(elem_bytes);
            let sc = at.factor(c_dim).map(i64::unsigned_abs);
            let is_transposed = loops.in_place.iter().all(|&(_, inp)| inp != *input)
                && !at.depends(&|atom| matches!(atom, Atom::Start(..)))
                && at.factor(r_dim).is_some_and(|sr| sr.unsigned_abs() == 1)
                && sc.is_some_and(|s| s >= MIN_SIDE);
            let canon = at.over(&extents);
            if !is_transposed {
                if seen_non_staged.insert((*input, canon)) {
                    non_staged_bytes = non_staged_bytes.saturating_add(touched_bytes);
                }
                continue;
            }
            if let Some(&slot) = by_key.get(&(*input, canon.clone())) {
                staged[slot].nodes.push(nth);
            } else {
                let planes = if elem_bytes == 8 { 2 } else { 1 };
                let smem_offset = smem_cursor;
                smem_cursor = smem_cursor.saturating_add(planes * PLANE_BYTES);
                // Uncoalesced 32-lane warp reads at byte stride `s * elem_bytes` pull
                // `min(32, s * elem_bytes) / elem_bytes` 32 B L2 sectors per coalesced sector.
                let stride_bytes = sc.unwrap_or(MIN_SIDE).saturating_mul(elem_bytes);
                let sector_amp = stride_bytes.min(TILE).div_ceil(elem_bytes).max(1);
                staged_bytes = staged_bytes.saturating_add(touched_bytes);
                naive_staged_bytes = naive_staged_bytes.saturating_add(touched_bytes.saturating_mul(sector_amp));
                by_key.insert((*input, canon), staged.len());
                staged.push(StagedLoad {
                    node: nth,
                    nodes: vec![nth],
                    input: *input,
                    ty: buf.ty,
                    smem_offset,
                });
            }
        }
        if staged.is_empty() {
            continue;
        }
        // Only tile when L2 sector savings cut total memory traffic by at least 2× (avoids trading
        // 16 B vectorized main inputs for tiling a tiny L1-resident broadcast table).
        let tiled_total = staged_bytes.saturating_add(non_staged_bytes).saturating_add(out_bytes);
        let naive_total = naive_staged_bytes.saturating_add(non_staged_bytes).saturating_add(out_bytes);
        if naive_total < tiled_total.saturating_mul(2) {
            continue;
        }
        let smem_bytes = smem_cursor.next_multiple_of(128);
        if smem_bytes > smem_budget {
            continue;
        }
        let saved = naive_total.saturating_sub(tiled_total);
        let cand = TransposePlan { r_dim, c_dim, r_tiles, c_tiles, total_tiles, smem_bytes, staged };
        if best.as_ref().is_none_or(|(best_saved, _)| saved >= *best_saved) {
            best = Some((saved, cand));
        }
    }
    best.map(|(_, plan)| plan)
}

impl<'a> Body<'a> {
    /// Emits a bank-conflict-free `32 × 32` coalesced shared-memory transpose for `part`,
    /// pipelining all 4 global loads per staged input before shared-memory stores and reusing
    /// `Body::stores_once` for arbitrary fused post-transpose compute, in-place preloads, and
    /// coalesced global writes.
    pub(super) fn emit_transpose(
        &mut self,
        part: &'a Part,
        plan: &TransposePlan,
        step: &str,
        end: &str,
    ) -> Result<(), LoopsError> {
        self.begin_tiled_part(part)?;

        // `step` starts on a `BLOCK` (256) boundary for tiled parts, so `step >> 8` is the tile
        // index and `step & 255` is the CTA-local thread index (`tx = lane`, `ty = warp`).
        let tid32 = if self.wide { self.out.op(Bank::B32, "cvt.u32.u64", &[step]) } else { step.to_owned() };
        let tx32 = self.out.op(Bank::B32, "and.b32", &[&tid32, "31"]);
        let warp32 = self.out.op(Bank::B32, "shr.u32", &[&tid32, "5"]);
        let ty32 = self.out.op(Bank::B32, "and.b32", &[&warp32, "7"]);
        let tile = self.index_op("shr", &[step, "8"]);

        // Decompose `tile` across `[batch_dims..., r_tiles, c_tiles]`, eliding div/rem on unit
        // coordinates and on the outermost active coordinate.
        let mut coords: Vec<(Option<usize>, u64)> = part
            .dims
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != plan.r_dim && d != plan.c_dim)
            .map(|(d, &e)| (Some(d), e))
            .collect();
        let r_slot = coords.len();
        coords.push((None, plan.r_tiles));
        let c_slot = coords.len();
        coords.push((None, plan.c_tiles));

        let active_slots: Vec<usize> = coords
            .iter()
            .enumerate()
            .filter_map(|(idx, &(_, extent))| (extent > 1).then_some(idx))
            .collect();
        let mut coord_regs: Vec<Option<String>> = vec![None; coords.len()];
        let mut left = tile;
        for (pos, &slot) in active_slots.iter().enumerate().rev() {
            if pos == 0 {
                coord_regs[slot] = Some(left.clone());
            } else {
                let extent = coords[slot].1.to_string();
                coord_regs[slot] = Some(self.index_op("rem", &[&left, &extent]));
                left = self.index_op("div", &[&left, &extent]);
            }
        }
        for (slot, &(dim, _)) in coords.iter().enumerate() {
            if let Some(d) = dim {
                self.counters[d] = coord_regs[slot]
                    .clone()
                    .unwrap_or_else(|| self.copy(self.bank(), "0"));
            }
        }
        let shift_op = if self.wide { "shl.b64" } else { "shl.b32" };
        let r_base = coord_regs[r_slot].as_deref().map(|reg| self.out.op(self.bank(), shift_op, &[reg, "5"]));
        let c_base = coord_regs[c_slot].as_deref().map(|reg| self.out.op(self.bank(), shift_op, &[reg, "5"]));

        let tx_idx = if self.wide { self.out.op(Bank::B64, "cvt.u64.u32", &[&tx32]) } else { tx32.clone() };
        let ty_idx = if self.wide { self.out.op(Bank::B64, "cvt.u64.u32", &[&ty32]) } else { ty32.clone() };

        // Bank-conflict-free shared-memory base offsets (`32 × 33` 4-byte-strided slots).
        let smem_base = self.out.op(Bank::B32, "mov.u32", &[SHARED]);
        let row_idx = self.out.op(Bank::B32, "mad.lo.u32", &[&ty32, &TILE_STRIDE.to_string(), &tx32]);
        let saddr_r = self.out.op(Bank::B32, "mad.lo.u32", &[&row_idx, "4", &smem_base]);
        let col_idx = self.out.op(Bank::B32, "mad.lo.u32", &[&tx32, &TILE_STRIDE.to_string(), &ty32]);
        let saddr_c = self.out.op(Bank::B32, "mad.lo.u32", &[&col_idx, "4", &smem_base]);

        let r_extent = part.dims[plan.r_dim];
        let c_extent = part.dims[plan.c_dim];
        let r_need_guard = !r_extent.is_multiple_of(TILE);
        let c_need_guard = !c_extent.is_multiple_of(TILE);

        // Phase 1: coalesced pipelined global loads along `r_dim` -> conflict-free SMEM writes.
        let r_load = match &r_base {
            Some(base) => self.index_op("add", &[base, &tx_idx]),
            None => tx_idx.clone(),
        };
        let r_in_load = r_need_guard.then(|| self.below(&r_load, r_extent));
        self.counters[plan.r_dim] = r_load;

        let mut c_loads: Vec<String> = Vec::with_capacity(TILE_ITERS as usize);
        let mut load_preds: Vec<Option<String>> = Vec::with_capacity(TILE_ITERS as usize);
        for k in 0..TILE_ITERS {
            let sub_c = if k == 0 {
                ty_idx.clone()
            } else {
                self.index_op("add", &[&ty_idx, &(k * TILE_ROWS_PER_ITER).to_string()])
            };
            let c_load = match &c_base {
                Some(base) => self.index_op("add", &[base, &sub_c]),
                None => sub_c,
            };
            let c_in = c_need_guard.then(|| self.below(&c_load, c_extent));
            let pred = match (&r_in_load, &c_in) {
                (Some(r), Some(c)) => Some(self.out.op(Bank::Pred, "and.pred", &[r, c])),
                (Some(r), None) => Some(r.clone()),
                (None, Some(c)) => Some(c.clone()),
                (None, None) => None,
            };
            c_loads.push(c_load);
            load_preds.push(pred);
        }

        // Issue every global load across all 4 tile rows first for full memory-level parallelism.
        let mut loaded: Vec<Vec<String>> = plan
            .staged
            .iter()
            .map(|_| Vec::with_capacity(TILE_ITERS as usize))
            .collect();
        for (c_load, pred) in c_loads.iter().zip(&load_preds) {
            self.counters[plan.c_dim] = c_load.clone();
            self.push_scope();
            let guard = pred.as_deref().map_or(String::new(), |p| format!("@{p} "));
            for (s, st) in plan.staged.iter().enumerate() {
                let Node::Load { at, .. } = &part.nodes[st.node] else {
                    unreachable!("staged node is a Load");
                };
                let base = self.inputs[st.input].clone();
                let (addr, off) = self.address((st.node, false), at, (&base, st.ty.bytes()), 0);
                let from = place(&addr, off);
                let reg = self.out.reg(moved_in(st.ty));
                self.out.put(format!("{guard}ld.global.{} {reg}, {from};", moved_as(st.ty)));
                loaded[s].push(reg);
            }
            self.pop_scope();
        }

        // Store loaded tile rows into padded SMEM slots with constant immediate offsets.
        let row_step_bytes = TILE_ROWS_PER_ITER * TILE_STRIDE * 4;
        for (st, regs) in plan.staged.iter().zip(&loaded) {
            for (k, (reg, pred)) in regs.iter().zip(&load_preds).enumerate() {
                let guard = pred.as_deref().map_or(String::new(), |p| format!("@{p} "));
                let slot_off = (st.smem_offset + k as u64 * row_step_bytes) as i64;
                if st.ty.bytes() == 8 {
                    let lo = self.out.reg(Bank::B32);
                    let hi64 = self.out.reg(Bank::B64);
                    let hi = self.out.reg(Bank::B32);
                    self.out.put(format!("{guard}cvt.u32.u64 {lo}, {reg};"));
                    self.out.put(format!("{guard}shr.u64 {hi64}, {reg}, 32;"));
                    self.out.put(format!("{guard}cvt.u32.u64 {hi}, {hi64};"));
                    self.out.put(format!("{guard}st.shared.b32 {}, {lo};", place(&saddr_r, slot_off)));
                    self.out.put(format!(
                        "{guard}st.shared.b32 {}, {hi};",
                        place(&saddr_r, slot_off + PLANE_BYTES as i64)
                    ));
                } else {
                    self.out.put(format!("{guard}st.shared.{} {}, {reg};", moved_as(st.ty), place(&saddr_r, slot_off)));
                }
            }
        }

        self.out.put("bar.sync 0;".into());

        // Phase 2: conflict-free transposed SMEM reads -> fused compute -> coalesced global stores.
        let c_store = match &c_base {
            Some(base) => self.index_op("add", &[base, &tx_idx]),
            None => tx_idx,
        };
        let c_in_store = c_need_guard.then(|| self.below(&c_store, c_extent));
        self.counters[plan.c_dim] = c_store;

        let no_turns = vec![false; part.stores.len()];
        let seeded_half_regs: u64 = plan
            .staged
            .iter()
            .map(|st| live_half_regs(st.ty))
            .fold(0u64, u64::saturating_add);
        let col_step_bytes = TILE_ROWS_PER_ITER * 4;
        for k in 0..TILE_ITERS {
            let sub_r = if k == 0 {
                ty_idx.clone()
            } else {
                self.index_op("add", &[&ty_idx, &(k * TILE_ROWS_PER_ITER).to_string()])
            };
            let r_store = match &r_base {
                Some(base) => self.index_op("add", &[base, &sub_r]),
                None => sub_r,
            };
            let r_in = r_need_guard.then(|| self.below(&r_store, r_extent));
            let in_bounds = match (&r_in, &c_in_store) {
                (Some(r), Some(c)) => Some(self.out.op(Bank::Pred, "and.pred", &[r, c])),
                (Some(r), None) => Some(r.clone()),
                (None, Some(c)) => Some(c.clone()),
                (None, None) => None,
            };
            let skip = in_bounds.map(|pred| {
                let lbl = self.out.label();
                self.out.put(format!("@!{pred} bra {lbl};"));
                lbl
            });

            self.counters[plan.r_dim] = r_store;
            self.push_scope();
            for st in &plan.staged {
                let slot_off = (st.smem_offset + k * col_step_bytes) as i64;
                if st.ty.bytes() == 8 {
                    let lo = self.out.op(Bank::B32, "ld.shared.b32", &[&place(&saddr_c, slot_off)]);
                    let hi = self.out.op(Bank::B32, "ld.shared.b32", &[&place(&saddr_c, slot_off + PLANE_BYTES as i64)]);
                    let lo64 = self.out.op(Bank::B64, "cvt.u64.u32", &[&lo]);
                    let hi64 = self.out.op(Bank::B64, "cvt.u64.u32", &[&hi]);
                    let hi64 = self.out.op(Bank::B64, "shl.b64", &[&hi64, "32"]);
                    let val = self.out.op(Bank::B64, "or.b64", &[&lo64, &hi64]);
                    for &node in &st.nodes {
                        self.know_node(node, &val);
                    }
                } else {
                    let bits = self
                        .out
                        .op(moved_in(st.ty), &format!("ld.shared.{}", moved_as(st.ty)), &[&place(&saddr_c, slot_off)]);
                    if is_half(st.ty) {
                        for &node in &st.nodes {
                            self.know_raw(node, &bits);
                        }
                    } else {
                        let val = self.element(st.ty, &bits, 0);
                        for &node in &st.nodes {
                            self.know_node(node, &val);
                        }
                    }
                }
            }
            // Reuse `stores_once` so any `in_place` input read by a later store (e.g. two-output
            // `[x.T, old_y + x.T]` where output 0 aliases `y`) is preloaded before any store writes,
            // charging the already-seeded transposed tile registers against the preload budget.
            self.stores_once(&no_turns, 1, seeded_half_regs);
            self.pop_scope();
            if let Some(lbl) = skip {
                self.out.put(format!("{lbl}:"));
            }
        }
        self.out.put(format!("bra {end};"));
        Ok(())
    }
}
