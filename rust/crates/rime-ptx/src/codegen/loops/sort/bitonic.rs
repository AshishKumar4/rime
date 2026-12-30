//! Data-oblivious register and warp-shuffle bitonic sort for `keep == 1`, subgroup/warp
//! multi-run (`2 <= to <= 256`), and single-run CTA sort tiles.
//!
//! Recognizes standard single-tensor `<= 32`-bit strict total-order comparators (`Compare::Lt|Gt`
//! on integer/predicate tensors or IEEE 754 `totalOrder` float key transforms), packs
//! `(order_key << 16) | orig_idx` into one `u32` (for `<= 16`-bit keys) or `u64` (for `32`-bit
//! keys) with `!0` sentinels for out-of-bounds slots, sorts purely in registers and warp shuffles
//! up to 512 elements (0 barriers), performs fixed-address cross-warp exchanges only for
//! `j >= 32 * steps`, and gathers original payload tensors once at coalesced global writeout.

use super::super::math::Bank;
use super::super::write::{moved_as, moved_in, place};
use super::super::{BLOCK, Binary, Compare, Loops, Node, Ty};
use super::{Moved, OWN, Pass, SHARED, Sort, Sorter};
use crate::codegen::abi::CUDA_MAX_GRID_X;
use crate::codegen::legalize::NvidiaTargetFacts;

/// Order-preserving radix key extracted from a standard single-tensor comparator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyKind {
    /// Direct integer/predicate compare (`Compare::Lt|Gt` on `Pred/U8/S8/U16/S16/U32/S32`).
    DirectInt,
    /// IEEE 754 `totalOrder` compare (`flipped(bitcast(x))` emitted by `composed.rs:key()`).
    FloatTotalOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RadixKey {
    tensor: usize,
    ty: Ty,
    kind: KeyKind,
    descending: bool,
}

struct PackedLayout {
    wide: bool,
    bytes: u64,
    as_ty: &'static str,
    bank: Bank,
    sentinel: &'static str,
}

impl RadixKey {
    pub(super) const fn packed_bytes(self) -> u64 {
        if self.ty.bytes() <= 2 { 4 } else { 8 }
    }

    const fn is_packed_64(self) -> bool {
        self.ty.bytes() > 2
    }

    const fn packed_layout(self) -> PackedLayout {
        if self.is_packed_64() {
            PackedLayout {
                wide: true,
                bytes: 8,
                as_ty: "b64",
                bank: Bank::B64,
                sentinel: "0xffffffffffffffff",
            }
        } else {
            PackedLayout {
                wide: false,
                bytes: 4,
                as_ty: "b32",
                bank: Bank::B32,
                sentinel: "0xffffffff",
            }
        }
    }
}

/// Recognizes a standard single-tensor `<= 32`-bit strict total-order comparator (`Compare::Lt|Gt`
/// on an integer/predicate tensor or IEEE `totalOrder` float key transform) so sort passes can
/// run data-oblivious register/warp-shuffle bitonic sort or `keep == 1` reduction.
pub(super) fn match_radix_key(of: &[Ty], before: &Loops) -> Option<RadixKey> {
    let part = before.parts.first()?;
    let nodes = &part.nodes;
    let store_of = part.stores.first()?.of;
    let Node::Compare(op @ (Compare::Lt | Compare::Gt), lhs, rhs) = *nodes.get(store_of)? else {
        return None;
    };
    let zero_load = |idx: usize| -> Option<usize> {
        match nodes.get(idx)? {
            Node::Load { input, at } if at.terms.is_empty() && at.constant == 0 => Some(*input),
            _ => None,
        }
    };
    let match_key_expr = |idx: usize| -> Option<(usize, usize, KeyKind)> {
        if let Some(input) = zero_load(idx) {
            let tensor = input / 2;
            let ty = *of.get(tensor)?;
            if !ty.is_float() && ty != Ty::E2m1 && ty.bytes() <= 4 {
                return Some((tensor, input % 2, KeyKind::DirectInt));
            }
            return None;
        }
        // Match `composed.rs::key()` IEEE totalOrder: `xor(bits, and(ashr(bits, last), most))`
        // where `bits = Bitcast(signed_int, Load(input))`.
        let Node::Binary(Binary::Xor, xa, xb) = *nodes.get(idx)? else {
            return None;
        };
        for (bits_idx, turned_idx) in [(xa, xb), (xb, xa)] {
            let Node::Bitcast(int_ty, load_idx) = *nodes.get(bits_idx)? else {
                continue;
            };
            let Some(input) = zero_load(load_idx) else {
                continue;
            };
            let tensor = input / 2;
            let ty = *of.get(tensor)?;
            let expected_int = match ty {
                Ty::F16 | Ty::Bf16 => Ty::S16,
                Ty::F32 => Ty::S32,
                _ => continue,
            };
            if int_ty != expected_int {
                continue;
            }
            let last = ty.bytes() * 8 - 1;
            let most = (1u64 << last) - 1;
            let Node::Binary(Binary::And, aa, ab) = *nodes.get(turned_idx)? else {
                continue;
            };
            let is_bits_of_input = |n: usize| {
                n == bits_idx
                    || matches!(nodes.get(n), Some(Node::Bitcast(it, li)) if *it == int_ty && zero_load(*li) == Some(input))
            };
            let matched = [(aa, ab), (ab, aa)].into_iter().any(|(shr_idx, mask_idx)| {
                matches!(nodes.get(mask_idx), Some(Node::Const(ct, v)) if *ct == int_ty && *v == most)
                    && matches!(
                        nodes.get(shr_idx),
                        Some(Node::Binary(Binary::ShiftRightArithmetic, src, sh))
                            if is_bits_of_input(*src)
                                && matches!(nodes.get(*sh), Some(Node::Const(ct, v)) if *ct == int_ty && *v == last)
                    )
            });
            if matched {
                return Some((tensor, input % 2, KeyKind::FloatTotalOrder));
            }
        }
        None
    };
    let (t0, s0, k0) = match_key_expr(lhs)?;
    let (t1, s1, k1) = match_key_expr(rhs)?;
    if t0 != t1 || k0 != k1 || s0 == s1 {
        return None;
    }
    let swapped = s0 == 1;
    let descending = matches!(op, Compare::Gt) ^ swapped;
    Some(RadixKey { tensor: t0, ty: *of.get(t0)?, kind: k0, descending })
}

/// Dispatch mode for [`BitonicPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BitonicMode {
    KeepOne,
    Warp,
    /// Streaming warp-subgroup top-k tournament for `2 <= keep <= 32` and `to >= 32 * OWN`
    /// (`to <= 32768`): `<= 256` threads, `0 B` SMEM / `0` barriers for 1-warp runs, and at most
    /// `<= 2 KiB` SMEM / `1` `bar.sync` across multi-warp runs with `O(1)` PTX size.
    TopK,
    /// Single-run CTA bitonic sort; when `stage_payloads` is false (for top-k `keep <= to / 4` or
    /// heavy payloads exceeding SMEM), only packed `(key, orig_idx)` slots live in SMEM and only
    /// the `keep` winning elements are gathered from global memory.
    Block { stage_payloads: bool },
}

/// Execution plan for [`Sorter::bitonic_keep_one`], [`Sorter::bitonic_warp_sorted`], or
/// [`Sorter::bitonic_sorted`].
#[derive(Clone, Copy, Debug)]
pub(super) struct BitonicPlan {
    pub(super) rk: RadixKey,
    pub(super) tile: u64,
    pub(super) threads: u64,
    pub(super) smem_bytes: u64,
    pub(super) mode: BitonicMode,
}

/// Shared memory bytes required for single-run CTA bitonic sort (`tile * bytes` original tensors
/// plus `n * packed_bytes` packed `(key, orig_idx)` scratch for cross-warp merges & coalesced writeout).
pub(super) const fn bitonic_shared_bytes(tile: u64, bytes: u64, n: u64, packed_bytes: u64) -> u64 {
    let second = (tile * bytes).next_multiple_of(8);
    (second + n * packed_bytes).next_multiple_of(128)
}

/// Packs `runs` subgroup/warp runs (`group_lanes <= 32` lanes/run) into a CTA of `warps * 32`
/// threads: prefers up to `BLOCK / 32` warps for balanced occupancy, growing up to the hardware
/// `max_block_threads / 32` limit when needed so large grids still fit `CUDA_MAX_GRID_X`.
fn pack_subgroup_threads(runs: u64, group_lanes: u64, max_block_threads: u64, max_grid: u64) -> Option<u64> {
    let hw_max_warps = max_block_threads / 32;
    if hw_max_warps == 0 {
        return None;
    }
    let preferred_warps = hw_max_warps.min(BLOCK / 32);
    let runs_per_warp = 32 / group_lanes;
    let needed_warps = runs.div_ceil(runs_per_warp);
    let min_warps_for_grid = u128::from(runs).div_ceil(u128::from(max_grid) * u128::from(runs_per_warp));
    let warps = needed_warps
        .min(preferred_warps)
        .max(u64::try_from(min_warps_for_grid).ok()?)
        .max(1);
    if warps > hw_max_warps {
        return None;
    }
    let threads = warps * 32;
    let runs_per_block = threads / group_lanes;
    (runs.div_ceil(runs_per_block) <= max_grid).then_some(threads)
}

/// Maximum `to` run width handled by zero-SMEM subgroup/warp register bitonic sort.
pub(super) const WARP_MAX_TO: u64 = (32 * OWN) / 2;

/// Maximum `keep` supported by [`BitonicMode::TopK`].
pub(super) const TOP_K_MAX_KEEP: u64 = 32;

/// Maximum `to` run width handled by [`BitonicMode::TopK`] without requiring a legacy SMEM tile:
/// it streams `to / threads` chunks in a loop and can shrink to one warp (`0 B` SMEM), so any SM
/// with `max_threads_per_block >= 32` supports up to `32_768 < u16::MAX`.
pub(super) const fn top_k_max_to(facts: &NvidiaTargetFacts) -> Option<u64> {
    if facts.max_threads_per_block < 32 {
        None
    } else {
        Some((u16::MAX as u64).div_ceil(2))
    }
}

/// Maximum `to` run width handled by `BitonicMode::KeepOne` without requiring a legacy SMEM tile.
pub(super) fn keep_one_max_to(facts: &NvidiaTargetFacts) -> Option<u64> {
    let preferred_warps = (u64::from(facts.max_threads_per_block).min(BLOCK)) / 32;
    if preferred_warps == 0 {
        return None;
    }
    let max_warps = if u64::from(facts.max_smem_bytes) >= 128 {
        1u64 << preferred_warps.ilog2()
    } else {
        1
    };
    Some((max_warps * 32 * OWN).min((u16::MAX as u64).div_ceil(2)))
}

/// Key-only SMEM tile width for `BitonicMode::Block { stage_payloads: false }` when legacy
/// double-buffered `tile(bytes, facts)` overflows: prefers the largest `TILES`-CTA residency
/// tile when it can complete `(length, wanted)` without exceeding itself, otherwise grows to
/// the smallest legal width up to the hardware single-CTA ceiling (`fits(size, 1)`).
pub(super) fn block_tile_for(length: u64, wanted: u64, packed_bytes: u64, facts: &NvidiaTargetFacts) -> Option<u64> {
    let memory = u64::from(facts.max_smem_bytes);
    let max_threads = u64::from(facts.max_threads_per_block);
    let resident = u64::from(facts.resident_threads);
    let least = 32 * OWN;
    let fits = |n: u64, tiles: u64| {
        n < u16::MAX as u64
            && n / OWN <= max_threads
            && tiles * (n * packed_bytes).next_multiple_of(128) <= memory
            && tiles * (n / OWN) <= resident
    };
    let covers = |tile: u64| wanted <= tile && (length <= tile || wanted < tile);
    let sizes = || std::iter::successors(Some(least), |size| Some(2 * size));
    if let Some(preferred) = sizes().take_while(|&size| fits(size, super::TILES)).last()
        && covers(preferred)
    {
        return Some(preferred);
    }
    sizes().take_while(|&size| fits(size, 1)).find(|&size| covers(size))
}

/// Plans zero-SMEM `keep == 1`, zero-SMEM subgroup/warp register bitonic (`2 <= to < 32 * OWN`),
/// or single-run SMEM CTA bitonic sort (for any `from < to <= largest`, or any `to` fitting key-only
/// SMEM when legacy `largest` is `None`).
pub(super) fn plan_bitonic(
    sort: &Sort,
    largest: Option<u64>,
    runs: u64,
    bytes: u64,
    facts: &NvidiaTargetFacts,
) -> Option<BitonicPlan> {
    let Pass { to, keep, .. } = sort.pass;
    let rk = match_radix_key(&sort.of, &sort.before)?;
    let max_grid = u64::from(CUDA_MAX_GRID_X);
    let max_smem = u64::from(facts.max_smem_bytes);
    let max_block_threads = u64::from(facts.max_threads_per_block);
    let preferred_warps = (max_block_threads.min(BLOCK)) / 32;
    if preferred_warps == 0 {
        return None;
    }
    let max_keep_one_threads = (1u64 << preferred_warps.ilog2()) * 32;
    if keep == 1 && to < u16::MAX as u64 {
        if to < 32 {
            if let Some(threads) = pack_subgroup_threads(runs, to, max_block_threads, max_grid) {
                return Some(BitonicPlan { rk, tile: threads, threads, smem_bytes: 0, mode: BitonicMode::KeepOne });
            }
        } else if runs <= max_grid {
            let threads = (to / OWN).clamp(32, max_keep_one_threads);
            let warps = threads / 32;
            let smem_bytes = if warps <= 1 { 0 } else { (warps * rk.packed_bytes()).next_multiple_of(128) };
            if smem_bytes <= max_smem {
                return Some(BitonicPlan {
                    rk,
                    tile: to.max(threads),
                    threads,
                    smem_bytes,
                    mode: BitonicMode::KeepOne,
                });
            }
        }
    }
    // Zero-SMEM, zero-barrier subgroup/warp register bitonic sort for `2 <= to < 32 * OWN` (any
    // `from < to`, including initial 8..256-expert MoE `top_k` routing and Stage 2 `top_k` merges,
    // without requiring legacy SMEM `tile(bytes, facts)`).
    if (2..32 * OWN).contains(&to)
        && let Some(threads) = pack_subgroup_threads(runs, to.min(32), max_block_threads, max_grid)
    {
        return Some(BitonicPlan { rk, tile: threads, threads, smem_bytes: 0, mode: BitonicMode::Warp });
    }
    // Streaming warp-subgroup bitonic top-k tournament for `2 <= keep <= 32` and `to >= 32 * OWN`
    // (`to <= 32768`): cuts SMEM from 32-64 KiB down to 0-2 KiB, barriers from ~36 to 0-1, and
    // compare-exchanges by ~10x while staying <= 256 threads for full occupancy.
    if (2..=TOP_K_MAX_KEEP).contains(&keep)
        && to >= 32 * OWN
        && top_k_max_to(facts).is_some_and(|max_to| to <= max_to)
        && runs <= max_grid
    {
        let mut threads = (to / OWN).clamp(32, max_keep_one_threads);
        while threads > 32 && ((threads / 32) * keep * rk.packed_bytes()).next_multiple_of(128) > max_smem {
            threads /= 2;
        }
        let warps = threads / 32;
        let smem_bytes = if warps <= 1 { 0 } else { (warps * keep * rk.packed_bytes()).next_multiple_of(128) };
        if smem_bytes <= max_smem {
            return Some(BitonicPlan {
                rk,
                tile: to.max(threads),
                threads,
                smem_bytes,
                mode: BitonicMode::TopK,
            });
        }
    }
    if largest.is_some_and(|l| to > l) || !(to >= 32 * OWN || runs == 1) || runs > max_grid {
        return None;
    }
    let btile = to.max(32 * OWN);
    let bthreads = btile / OWN;
    let n = to.max(bthreads);
    if n >= u16::MAX as u64 || bthreads > max_block_threads {
        return None;
    }
    let staged_smem = bitonic_shared_bytes(btile, bytes, n, rk.packed_bytes());
    let direct_smem = (n * rk.packed_bytes()).next_multiple_of(128);
    let (stage_payloads, bsmem) = if keep > to / 4 && staged_smem <= max_smem {
        (true, staged_smem)
    } else if direct_smem <= max_smem {
        (false, direct_smem)
    } else {
        return None;
    };
    Some(BitonicPlan {
        rk,
        tile: btile,
        threads: bthreads,
        smem_bytes: bsmem,
        mode: BitonicMode::Block { stage_payloads },
    })
}

impl Sorter<'_> {
    /// Transforms raw loaded bits of `rk.tensor` (`<= 32` bits) into an order-preserving unsigned
    /// key in `Bank::B32`.
    fn radix_key(&mut self, rk: RadixKey, raw: &str) -> String {
        let desc = rk.descending;
        match (rk.ty, rk.kind) {
            (Ty::Pred, _) => {
                let nz = self.p("setp.ne.u32", &[raw, "0"]);
                self.select(if desc { "0" } else { "1" }, if desc { "1" } else { "0" }, &nz)
            }
            (Ty::U8, _) => if desc { self.v("xor.b32", &[raw, "0xff"]) } else { raw.to_owned() },
            (Ty::S8, _) => self.v("xor.b32", &[raw, if desc { "0x7f" } else { "0x80" }]),
            (Ty::U16, _) => if desc { self.v("xor.b32", &[raw, "0xffff"]) } else { raw.to_owned() },
            (Ty::S16, _) => self.v("xor.b32", &[raw, if desc { "0x7fff" } else { "0x8000" }]),
            (Ty::F16 | Ty::Bf16, KeyKind::FloatTotalOrder) => {
                let bits = self.v("cvt.u32.u16", &[raw]);
                let neg = self.p("setp.ge.u32", &[&bits, "0x8000"]);
                let mask = self.select(if desc { "0" } else { "0xffff" }, if desc { "0x7fff" } else { "0x8000" }, &neg);
                self.v("xor.b32", &[&bits, &mask])
            }
            (Ty::U32, _) => if desc { self.v("not.b32", &[raw]) } else { raw.to_owned() },
            (Ty::S32, _) => self.v("xor.b32", &[raw, if desc { "0x7fffffff" } else { "0x80000000" }]),
            (Ty::F32, KeyKind::FloatTotalOrder) => {
                let neg = self.p("setp.lt.s32", &[raw, "0"]);
                let mask = self.select(
                    if desc { "0" } else { "0xffffffff" },
                    if desc { "0x7fffffff" } else { "0x80000000" },
                    &neg,
                );
                self.v("xor.b32", &[raw, &mask])
            }
            _ => unreachable!("match_radix_key filtered unsupported types"),
        }
    }

    fn keep_lo_pred(&mut self, lane: &str, delta: u64, thread_asc: Option<&str>) -> String {
        let bit = self.v("and.b32", &[lane, &delta.to_string()]);
        let low_lane = self.p("setp.eq.u32", &[&bit, "0"]);
        match thread_asc {
            None => low_lane,
            Some(asc) => {
                let ne = self.p("xor.pred", &[&low_lane, asc]);
                self.p("not.pred", &[&ne])
            }
        }
    }

    fn unpack_orig_idx(&mut self, wide: bool, reg: &str) -> String {
        if !wide {
            self.v("and.b32", &[reg, "0xffff"])
        } else {
            let lo = self.v("cvt.u32.u64", &[reg]);
            self.v("and.b32", &[&lo, "0xffff"])
        }
    }

    fn emit_register_bitonic_step(
        &mut self,
        wide: bool,
        regs: &mut [String],
        (k, n, j): (u64, u64, u64),
        thread_asc: Option<&str>,
    ) {
        let steps = regs.len();
        for i in 0..steps {
            if (i as u64 & j) != 0 {
                continue;
            }
            let mate = i ^ j as usize;
            let (lo, hi) = self.min_max_packed(wide, &regs[i], &regs[mate]);
            if let Some(asc) = thread_asc {
                regs[i] = self.select_packed(wide, &lo, &hi, asc);
                regs[mate] = self.select_packed(wide, &hi, &lo, asc);
            } else {
                let const_asc = k == n || (i as u64 & k) == 0;
                if const_asc {
                    regs[i] = lo;
                    regs[mate] = hi;
                } else {
                    regs[i] = hi;
                    regs[mate] = lo;
                }
            }
        }
    }

    fn emit_warp_bitonic_step(
        &mut self,
        layout: &PackedLayout,
        regs: &mut [String],
        lane: &str,
        delta: u64,
        thread_asc: Option<&str>,
    ) {
        let keep_lo = self.keep_lo_pred(lane, delta, thread_asc);
        for reg in regs {
            let peer = self.body.shuffled(layout.bank, reg, delta as u32);
            let (lo, hi) = self.min_max_packed(layout.wide, reg, &peer);
            *reg = self.select_packed(layout.wide, &lo, &hi, &keep_lo);
        }
    }

    fn gather_store_winner(&mut self, wide: bool, packed: &str, run: &super::Run, to: u64, dst_idx: &str) {
        let last = self.v("sub.u32", &[&run.count, "1"]);
        let last = self.v("min.u32", &[&last, &(to - 1).to_string()]);
        let orig = self.unpack_orig_idx(wide, packed);
        let orig_safe = self.v("min.u32", &[&orig, &last]);
        let src_idx = self.somewhere(&run.first, &orig_safe);
        self.gather_store_all_tensors(&src_idx, dst_idx);
    }

    fn gather_store_all_tensors(&mut self, src_idx: &str, dst_idx: &str) {
        for tensor in 0..self.sort.of.len() {
            let (ty, in_base, out_base) = (
                self.sort.of[tensor],
                self.body.inputs[tensor].clone(),
                self.body.outputs[tensor].clone(),
            );
            let from = self.body.element_address(&in_base, src_idx, ty.bytes());
            let from = place(&from, 0);
            let elem = self.body.out.op(moved_in(ty), &format!("ld.global.{}", moved_as(ty)), &[&from]);
            let to_addr = self.body.element_address(&out_base, dst_idx, ty.bytes());
            let to_addr = place(&to_addr, 0);
            self.put(format!("st.global.{} {to_addr}, {elem};", moved_as(ty)));
        }
    }

    fn min_packed(&mut self, wide: bool, a: &str, b: &str) -> String {
        if !wide {
            self.v("min.u32", &[a, b])
        } else {
            self.body.out.op(Bank::B64, "min.u64", &[a, b])
        }
    }

    fn min_max_packed(&mut self, wide: bool, a: &str, b: &str) -> (String, String) {
        if !wide {
            (self.v("min.u32", &[a, b]), self.v("max.u32", &[a, b]))
        } else {
            (
                self.body.out.op(Bank::B64, "min.u64", &[a, b]),
                self.body.out.op(Bank::B64, "max.u64", &[a, b]),
            )
        }
    }

    fn select_packed(&mut self, wide: bool, yes: &str, no: &str, pred: &str) -> String {
        if !wide {
            self.select(yes, no, pred)
        } else {
            self.body.out.op(Bank::B64, "selp.b64", &[yes, no, pred])
        }
    }

    fn pack_key_idx(&mut self, wide: bool, key: &str, idx: &str, valid: &str, sentinel: &str) -> String {
        if !wide {
            let hi = self.v("shl.b32", &[key, "16"]);
            let val = self.v("or.b32", &[&hi, idx]);
            self.select(&val, sentinel, valid)
        } else {
            let k64 = self.body.out.op(Bank::B64, "cvt.u64.u32", &[key]);
            let hi = self.body.out.op(Bank::B64, "shl.b64", &[&k64, "16"]);
            let i64 = self.body.out.op(Bank::B64, "cvt.u64.u32", &[idx]);
            let val = self.body.out.op(Bank::B64, "or.b64", &[&hi, &i64]);
            self.select_packed(true, &val, sentinel, valid)
        }
    }

    fn load_packed_key(
        &mut self,
        rk: RadixKey,
        wide: bool,
        sentinel: &str,
        key_base: &str,
        run: &super::Run,
        idx: &str,
    ) -> String {
        let valid = self.p("setp.lt.u32", &[idx, &run.count]);
        let buf = self.somewhere(&run.first, idx);
        let from = self.body.element_address(key_base, &buf, rk.ty.bytes());
        let from = place(&from, 0);
        let raw = self.body.out.op(moved_in(rk.ty), &format!("ld.global.{}", moved_as(rk.ty)), &[&from]);
        let key = self.radix_key(rk, &raw);
        self.pack_key_idx(wide, &key, idx, &valid, sentinel)
    }

    /// O(N) stable argmin/argmax reduction for `keep == 1`: packs short runs (`to < 32`) into
    /// warp subgroups (0 SMEM, 0 barriers, exact `to` key loads per run), and for `to >= 32` scans
    /// only `rk.tensor` coalesced in registers with warp shuffles + at most one 128-byte SMEM
    /// barrier, loading/writing only the single winning element across all payload tensors.
    pub(super) fn bitonic_keep_one(&mut self, runs: u64, rk: RadixKey) -> u64 {
        let Pass { to, .. } = self.sort.pass;
        let PackedLayout { wide, bytes: packed_bytes, as_ty: packed_as, bank: packed_bank, sentinel } = rk.packed_layout();
        let block = self.index(&self.block.clone());
        let thread = self.thread.clone();
        let key_base = self.body.inputs[rk.tensor].clone();

        let (blocks, run, best, not_leader) = if to < 32 {
            let per_block = self.threads / to;
            let run_in_block = self.v("shr.u32", &[&thread, &to.trailing_zeros().to_string()]);
            let idx = self.v("and.b32", &[&thread, &(to - 1).to_string()]);
            let run_in_block_idx = self.index(&run_in_block);
            let run_num = self.body.index_op("mad.lo", &[&block, &per_block.to_string(), &run_in_block_idx]);
            let run = self.run(&run_num);
            let mut best = self.load_packed_key(rk, wide, sentinel, &key_base, &run, &idx);
            let mut delta = to / 2;
            while delta >= 1 {
                let peer = self.body.shuffled(packed_bank, &best, delta as u32);
                best = self.min_packed(wide, &best, &peer);
                delta /= 2;
            }
            let not_leader = self.p("setp.ne.u32", &[&idx, "0"]);
            (runs.div_ceil(per_block), run, best, not_leader)
        } else {
            let run = self.run(&block);
            let steps = to.div_ceil(self.threads);
            let mut best = String::new();
            for nth in 0..steps {
                let after = nth * self.threads;
                let idx = if after == 0 {
                    thread.clone()
                } else {
                    self.v("add.u32", &[&thread, &after.to_string()])
                };
                let packed = self.load_packed_key(rk, wide, sentinel, &key_base, &run, &idx);
                best = if nth == 0 { packed } else { self.min_packed(wide, &best, &packed) };
            }
            // Intra-warp butterfly min reduction (0 SMEM, 0 barriers).
            let mut delta = 16u64;
            while delta >= 1 {
                let peer = self.body.shuffled(packed_bank, &best, delta as u32);
                best = self.min_packed(wide, &best, &peer);
                delta /= 2;
            }
            // Cross-warp reduction via at most 1 barrier and 128 B SMEM.
            let warps = self.threads / 32;
            if warps > 1 {
                let lane = self.v("and.b32", &[&thread, "31"]);
                let warp = self.v("shr.u32", &[&thread, "5"]);
                let is_lane0 = self.p("setp.eq.u32", &[&lane, "0"]);
                let smem = self.v("mov.u32", &[SHARED]);
                let warp_off = self.v("mad.lo.u32", &[&warp, &packed_bytes.to_string(), &smem]);
                let warp_to = place(&warp_off, 0);
                self.put(format!("@{is_lane0} st.shared.{packed_as} {warp_to}, {best};"));
                self.barrier();
                let in_warps = self.p("setp.lt.u32", &[&lane, &warps.to_string()]);
                let safe_warp = self.v("min.u32", &[&lane, &(warps - 1).to_string()]);
                let read_off = self.v("mad.lo.u32", &[&safe_warp, &packed_bytes.to_string(), &smem]);
                let read_from = place(&read_off, 0);
                let loaded = self.body.out.op(packed_bank, &format!("ld.shared.{packed_as}"), &[&read_from]);
                best = self.select_packed(wide, &loaded, sentinel, &in_warps);
                let mut wdelta = warps / 2;
                while wdelta >= 1 {
                    let peer = self.body.shuffled(packed_bank, &best, wdelta as u32);
                    best = self.min_packed(wide, &best, &peer);
                    wdelta /= 2;
                }
            }
            let not_leader = self.p("setp.ne.u32", &[&thread, "0"]);
            (runs, run, best, not_leader)
        };

        // Run leader gathers only the single winning element across all payload tensors.
        let done = self.body.out.label();
        let empty = self.p("setp.eq.u32", &[&run.count, "0"]);
        let skip = self.p("or.pred", &[&not_leader, &empty]);
        self.put(format!("@{skip} bra {done};"));
        self.gather_store_winner(wide, &best, &run, to, &run.to);
        self.put(format!("{done}:"));
        blocks
    }

    /// Maps logical bitonic slot `idx` when incoming runs of length `from > 1` are already sorted
    /// ascending: reverses odd `from`-runs via `idx ^ (from - 1)` so every adjacent pair forms a
    /// length-`2 * from` bitonic sequence (including ties and partial-tail sentinels) and the
    /// bitonic network can start directly at `k = 2 * from` with zero wasted intra-run layers.
    fn bitonic_from_slot(&mut self, idx: &str, from: u64) -> String {
        if from <= 1 {
            return idx.to_owned();
        }
        let odd = self.v("and.b32", &[idx, &from.to_string()]);
        let is_odd = self.p("setp.ne.u32", &[&odd, "0"]);
        let flipped = self.v("xor.b32", &[idx, &(from - 1).to_string()]);
        self.select(&flipped, idx, &is_odd)
    }

    /// Zero-SMEM, zero-barrier multi-run subgroup/warp register bitonic sort for `2 <= to <= 256`:
    /// uses striped layout `pos = i * group_lanes + lane` so initial key loads, intra-warp
    /// `shfl.sync.bfly` stages, register compare-exchanges (compile-time constant direction with
    /// zero `selp` for `k >= group_lanes`), and `keep`-winner gather/stores are all coalesced.
    pub(super) fn bitonic_warp_sorted(&mut self, runs: u64, rk: RadixKey) -> u64 {
        let Pass { from, to, keep } = self.sort.pass;
        let layout = rk.packed_layout();
        let group_lanes = to.min(32);
        let steps = to / group_lanes;
        let runs_per_block = self.threads / group_lanes;
        let blocks = runs.div_ceil(runs_per_block);

        let thread = self.thread.clone();
        let block = self.index(&self.block.clone());
        let run_num = if runs_per_block == 1 {
            block
        } else {
            let run_in_block = self.v("shr.u32", &[&thread, &group_lanes.trailing_zeros().to_string()]);
            let run_in_block_idx = self.index(&run_in_block);
            self.body.index_op("mad.lo", &[&block, &runs_per_block.to_string(), &run_in_block_idx])
        };
        let lane = if runs_per_block == 1 && group_lanes == 32 {
            thread.clone()
        } else {
            self.v("and.b32", &[&thread, &(group_lanes - 1).to_string()])
        };
        let run = self.run(&run_num);
        let key_base = self.body.inputs[rk.tensor].clone();

        // Coalesced striped key load (`pos = i * group_lanes + lane`), reversing odd pre-sorted
        // `from`-runs when `from > 1`; `orig_idx` is the true input index so ties stay stable.
        let mut regs: Vec<String> = Vec::with_capacity(steps as usize);
        for i in 0..steps {
            let pos = if i == 0 {
                lane.clone()
            } else {
                self.v("add.u32", &[&lane, &(i * group_lanes).to_string()])
            };
            let idx = self.bitonic_from_slot(&pos, from);
            regs.push(self.load_packed_key(rk, layout.wide, layout.sentinel, &key_base, &run, &idx));
        }

        // Subgroup/warp bitonic sorting network (`0` SMEM, `0` barriers) in striped layout
        // `pos(lane, i) = i * group_lanes + lane`, starting at `k = max(2, 2 * from)`.
        let mut k = (2 * from).max(2);
        while k <= to {
            let thread_asc = if k < group_lanes {
                let bit = self.v("and.b32", &[&lane, &k.to_string()]);
                Some(self.p("setp.eq.u32", &[&bit, "0"]))
            } else {
                None
            };
            let mut j = k / 2;
            while j >= 1 {
                if j >= group_lanes {
                    self.emit_register_bitonic_step(
                        layout.wide,
                        &mut regs,
                        (k / group_lanes, steps, j / group_lanes),
                        None,
                    );
                } else if let Some(asc) = thread_asc.as_deref() {
                    self.emit_warp_bitonic_step(&layout, &mut regs, &lane, j, Some(asc));
                } else {
                    let bit = self.v("and.b32", &[&lane, &j.to_string()]);
                    let low_lane = self.p("setp.eq.u32", &[&bit, "0"]);
                    let reg_k = k / group_lanes;
                    for (i, reg) in regs.iter_mut().enumerate() {
                        let peer = self.body.shuffled(layout.bank, reg, j as u32);
                        let (lo, hi) = self.min_max_packed(layout.wide, reg, &peer);
                        let asc = k == to || (i as u64 & reg_k) == 0;
                        *reg = if asc {
                            self.select_packed(layout.wide, &lo, &hi, &low_lane)
                        } else {
                            self.select_packed(layout.wide, &hi, &lo, &low_lane)
                        };
                    }
                }
                j /= 2;
            }
            k *= 2;
        }

        // Coalesced parallel gather/store of the `keep` winners (`regs[i]` holds sorted rank
        // `i * group_lanes + lane`, so e.g. `top_k(8)` writes all 8 winners in 1 parallel step).
        let kept = self.v("min.u32", &[&run.count, &keep.to_string()]);
        let done = self.body.out.label();
        let skip = self.p("setp.ge.u32", &[&lane, &kept]);
        self.put(format!("@{skip} bra {done};"));
        let last = self.v("sub.u32", &[&run.count, "1"]);
        let last = self.v("min.u32", &[&last, &(to - 1).to_string()]);
        let write_iters = keep.div_ceil(group_lanes) as usize;
        for (i, reg) in regs.iter().take(write_iters).enumerate() {
            let pos = if i == 0 {
                lane.clone()
            } else {
                let pos = self.v("add.u32", &[&lane, &(i as u64 * group_lanes).to_string()]);
                let past = self.p("setp.ge.u32", &[&pos, &kept]);
                self.put(format!("@{past} bra {done};"));
                pos
            };
            let orig = self.unpack_orig_idx(layout.wide, reg);
            let orig_safe = self.v("min.u32", &[&orig, &last]);
            let src_idx = self.somewhere(&run.first, &orig_safe);
            let pos_idx = self.index(&pos);
            let dst_idx = self.body.index_op("add", &[&run.to, &pos_idx]);
            self.gather_store_all_tensors(&src_idx, &dst_idx);
        }
        self.put(format!("{done}:"));
        blocks
    }

    /// Merges a bitonic sequence of length `m` (power of two `<= 32`) inside each `m`-lane
    /// subgroup of a warp into sorted order (`asc == true` ascending, `false` descending).
    fn emit_subgroup_bitonic_merge(
        &mut self,
        layout: &PackedLayout,
        val: &mut String,
        lane: &str,
        m: u64,
        asc: bool,
    ) {
        let mut j = m / 2;
        while j >= 1 {
            if asc {
                self.emit_warp_bitonic_step(layout, std::slice::from_mut(val), lane, j, None);
            } else {
                let peer = self.body.shuffled(layout.bank, val, j as u32);
                let (lo, hi) = self.min_max_packed(layout.wide, val, &peer);
                let bit = self.v("and.b32", &[lane, &j.to_string()]);
                let low_lane = self.p("setp.eq.u32", &[&bit, "0"]);
                *val = self.select_packed(layout.wide, &hi, &lo, &low_lane);
            }
            j /= 2;
        }
    }

    /// Sorts `m` elements (power of two `<= 32`) independently inside each `m`-lane subgroup of a
    /// warp (`asc == true` ascending, `false` descending) using pure warp shuffles.
    fn emit_subgroup_bitonic_sort(
        &mut self,
        layout: &PackedLayout,
        val: &mut String,
        lane: &str,
        m: u64,
        asc: bool,
    ) {
        let mut k = 2u64;
        while k <= m {
            if k == m {
                self.emit_subgroup_bitonic_merge(layout, val, lane, k, asc);
            } else {
                let bit = self.v("and.b32", &[lane, &k.to_string()]);
                let sub_asc = self.p("setp.eq.u32", &[&bit, "0"]);
                let mut j = k / 2;
                while j >= 1 {
                    self.emit_warp_bitonic_step(layout, std::slice::from_mut(val), lane, j, Some(&sub_asc));
                    j /= 2;
                }
            }
            k *= 2;
        }
    }

    /// Folds `active_lanes / m` sorted-ascending `m`-lane subgroups (in lanes `0..active_lanes`)
    /// down to one sorted-ascending top-`m` in lanes `0..m`: `xor_mask = stride | (m - 1)` fetches
    /// the partner subgroup in reversed (descending) order in a single `shfl.sync.bfly`, forming a
    /// length-`2*m` bitonic sequence whose elementwise `min` retains all `m` winners.
    fn emit_subgroup_fold(
        &mut self,
        layout: &PackedLayout,
        best: &mut String,
        lane: &str,
        m: u64,
        active_lanes: u64,
    ) {
        let mut stride = m;
        while stride < active_lanes {
            let peer = self.body.shuffled(layout.bank, best, (stride | (m - 1)) as u32);
            *best = self.min_packed(layout.wide, best, &peer);
            self.emit_subgroup_bitonic_merge(layout, best, lane, m, true);
            stride *= 2;
        }
    }

    /// Streaming warp-subgroup bitonic top-k tournament for `2 <= keep <= 32` and `to >= 32 * OWN`:
    /// each `keep`-lane subgroup maintains its running top-`keep` across `chunks = to / threads`
    /// coalesced loads (`O(1)` PTX size via loop), folds intra-warp subgroups with zero barriers,
    /// performs at most one `<= 2 KiB` SMEM cross-warp reduction barrier when `warps > 1`, and
    /// gathers only the `keep` winning elements across all payload tensors in parallel.
    pub(super) fn bitonic_top_k(&mut self, runs: u64, rk: RadixKey) -> (u64, u64) {
        let Pass { to, keep, .. } = self.sort.pass;
        let layout = rk.packed_layout();
        let PackedLayout { wide, bytes: packed_bytes, as_ty: packed_as, bank: packed_bank, sentinel } = layout;
        let threads = self.threads;
        let warps = threads / 32;
        let chunks = to / threads;
        let m = keep;

        let block = self.index(&self.block.clone());
        let thread = self.thread.clone();
        let run = self.run(&block);
        let key_base = self.body.inputs[rk.tensor].clone();
        let (lane, warp) = if warps == 1 {
            (thread.clone(), None)
        } else {
            (self.v("and.b32", &[&thread, "31"]), Some(self.v("shr.u32", &[&thread, "5"])))
        };

        // Phase 1: stream `chunks` coalesced loads of `threads` elements, maintaining each
        // `m`-lane subgroup's exact running ascending top-`m` in a single packed register.
        // Stopping at CTA-uniform `base < run.count` skips dead sentinel chunks on partial runs.
        let mut best = self.load_packed_key(rk, wide, sentinel, &key_base, &run, &thread);
        self.emit_subgroup_bitonic_sort(&layout, &mut best, &lane, m, true);
        if chunks > 1 {
            let base = self.own(&threads.to_string());
            let loop_done = self.body.out.label();
            let enter = self.p("setp.lt.u32", &[&base, &run.count]);
            self.put(format!("@!{enter} bra {loop_done};"));
            let loop_lbl = self.body.out.label();
            self.put(format!("{loop_lbl}:"));
            let idx = self.v("add.u32", &[&thread, &base]);
            let mut cand = self.load_packed_key(rk, wide, sentinel, &key_base, &run, &idx);
            self.emit_subgroup_bitonic_sort(&layout, &mut cand, &lane, m, false);
            let mut merged = self.min_packed(wide, &best, &cand);
            self.emit_subgroup_bitonic_merge(&layout, &mut merged, &lane, m, true);
            self.body.set(packed_bank, &best, &merged);
            self.put(format!("add.u32 {base}, {base}, {threads};"));
            let more = self.p("setp.lt.u32", &[&base, &run.count]);
            self.put(format!("@{more} bra {loop_lbl};"));
            self.put(format!("{loop_done}:"));
        }

        // Phase 1b: fold all `32 / m` subgroups within each warp down to lanes `0..m`.
        self.emit_subgroup_fold(&layout, &mut best, &lane, m, 32);

        // Phase 2: cross-warp reduction across `warps > 1` using 1 barrier and `warps * m` SMEM slots.
        if let Some(warp_id) = warp.as_deref() {
            let smem = self.v("mov.u32", &[SHARED]);
            let slot = self.v("mad.lo.u32", &[warp_id, &m.to_string(), &lane]);
            let st_addr = self.v("mad.lo.u32", &[&slot, &packed_bytes.to_string(), &smem]);
            let st_to = place(&st_addr, 0);
            let in_m = self.p("setp.lt.u32", &[&lane, &m.to_string()]);
            self.put(format!("@{in_m} st.shared.{packed_as} {st_to}, {best};"));
            self.barrier();

            let total_slots = warps * m;
            let smem_chunks = total_slots.div_ceil(32);
            let active_lanes = total_slots.min(32);
            let l0 = if total_slots < 32 {
                self.v("min.u32", &[&lane, &(total_slots - 1).to_string()])
            } else {
                lane.clone()
            };
            let addr0 = self.v("mad.lo.u32", &[&l0, &packed_bytes.to_string(), &smem]);
            let from0 = place(&addr0, 0);
            best = self.body.out.op(packed_bank, &format!("ld.shared.{packed_as}"), &[&from0]);
            if smem_chunks > 1 {
                let rev_lane = self.v("xor.b32", &[&lane, &(m - 1).to_string()]);
                let rev_addr = self.v("mad.lo.u32", &[&rev_lane, &packed_bytes.to_string(), &smem]);
                for c in 1..smem_chunks {
                    let from = place(&rev_addr, (c * 32 * packed_bytes) as i64);
                    let cand = self.body.out.op(packed_bank, &format!("ld.shared.{packed_as}"), &[&from]);
                    best = self.min_packed(wide, &best, &cand);
                    self.emit_subgroup_bitonic_merge(&layout, &mut best, &lane, m, true);
                }
            }
            self.emit_subgroup_fold(&layout, &mut best, &lane, m, active_lanes);
        }

        // Phase 3: Warp 0 lanes `0..kept` gather and store only the `keep` winners in parallel.
        let kept = self.v("min.u32", &[&run.count, &keep.to_string()]);
        let outside = self.p("setp.ge.u32", &[&lane, &kept]);
        let skip = match warp.as_deref() {
            Some(warp_id) => {
                let not_w0 = self.p("setp.ne.u32", &[warp_id, "0"]);
                self.p("or.pred", &[&not_w0, &outside])
            }
            None => outside,
        };
        let done = self.body.out.label();
        self.put(format!("@{skip} bra {done};"));
        let lane_idx = self.index(&lane);
        let dst_idx = self.body.index_op("add", &[&run.to, &lane_idx]);
        self.gather_store_winner(wide, &best, &run, to, &dst_idx);
        self.put(format!("{done}:"));
        (runs, chunks)
    }

    /// Stable, 100% data-oblivious CTA bitonic sort for one run per block.
    /// When `stage_payloads` is false, skips `first_half` payload staging completely, loading only
    /// `rk.tensor` coalesced into `second_half` and gathering only the `keep` winners at writeout.
    pub(super) fn bitonic_sorted(&mut self, runs: u64, rk: RadixKey, stage_payloads: bool) -> u64 {
        let Pass { from, to, keep } = self.sort.pass;
        let layout = rk.packed_layout();
        let PackedLayout { wide, bytes: packed_bytes, as_ty: packed_as, bank: packed_bank, sentinel } = layout;
        let n = to.max(self.threads);
        let steps = n / self.threads;
        let first_half = self.v("mov.u32", &[SHARED]);
        let second_half = if stage_payloads {
            let second_off = (self.tile * self.sort.bytes()).next_multiple_of(8);
            self.v("add.u32", &[&first_half, &second_off.to_string()])
        } else {
            first_half.clone()
        };
        let block = self.index(&self.block.clone());
        let run = self.run(&block);
        let thread = self.thread.clone();
        let last = self.v("sub.u32", &[&run.count, "1"]);
        let max_slot = (to - 1).to_string();
        let last = self.v("min.u32", &[&last, &max_slot]);
        let own_base = self.v("mul.lo.u32", &[&thread, &steps.to_string()]);
        let own_smem_addr = self.v("mad.lo.u32", &[&own_base, &packed_bytes.to_string(), &second_half]);

        // Pack `(radix_key << 16) | orig_idx` into `steps` private registers; OOB slots get `!0`
        // (strictly greater than every valid entry since `orig_idx < count <= n < 0xffff`). When
        // `from > 1`, reverse odd `from`-runs into place so stage `k = 2 * from` starts directly.
        let mut regs: Vec<String> = Vec::with_capacity(steps as usize);
        if stage_payloads {
            // Coalesced global -> SMEM load of all tensors in `run` into `first_half[0..to]`.
            // Stage in bounded 4-element bursts when all tensors fit one `bring` group (<= 16 B)
            // so wide 64-bit `somewhere` + `element_address` pointers stay bounded under 64 regs.
            let load_steps = to.div_ceil(self.threads);
            let burst = if self.sort.bytes() <= 16 { 4 } else { load_steps.max(1) };
            let mut start = 0;
            while start < load_steps {
                let end = (start + burst).min(load_steps);
                let mut load_elements = Vec::with_capacity((end - start) as usize);
                for nth in start..end {
                    let after = nth * self.threads;
                    let at = self.v("add.u32", &[&thread, &after.to_string()]);
                    let buf = self.somewhere(&run.first, &at);
                    load_elements.push(Moved {
                        inside: (at, run.count.clone()),
                        buffer: (buf, 0),
                        shared: (thread.clone(), after),
                    });
                }
                self.bring(&first_half, &load_elements);
                start = end;
            }
            self.barrier();
            for i in 0..steps {
                let pos = if i == 0 { own_base.clone() } else { self.v("add.u32", &[&own_base, &i.to_string()]) };
                let idx = self.bitonic_from_slot(&pos, from);
                let valid = self.p("setp.lt.u32", &[&idx, &run.count]);
                let safe = self.v("min.u32", &[&idx, &last]);
                let from_smem = self.shared(&first_half, &safe, rk.tensor, 0);
                let raw = self.load(&from_smem, rk.tensor);
                let key = self.radix_key(rk, &raw);
                let packed = self.pack_key_idx(wide, &key, &idx, &valid, sentinel);
                regs.push(packed);
            }
        } else {
            // Key-only coalesced global load directly into `second_half` (placing odd `from`-runs
            // in reversed SMEM order when `from > 1`), then transpose into each thread's registers.
            let key_base = self.body.inputs[rk.tensor].clone();
            let init_smem = (from <= 1).then(|| self.v("mad.lo.u32", &[&thread, &packed_bytes.to_string(), &second_half]));
            for nth in 0..steps {
                let after = nth * self.threads;
                let idx = if after == 0 { thread.clone() } else { self.v("add.u32", &[&thread, &after.to_string()]) };
                let packed = self.load_packed_key(rk, wide, sentinel, &key_base, &run, &idx);
                let to_smem = if let Some(base) = init_smem.as_deref() {
                    place(base, (after * packed_bytes) as i64)
                } else {
                    let dst_slot = self.bitonic_from_slot(&idx, from);
                    let addr = self.v("mad.lo.u32", &[&dst_slot, &packed_bytes.to_string(), &second_half]);
                    place(&addr, 0)
                };
                self.put(format!("st.shared.{packed_as} {to_smem}, {packed};"));
            }
            self.barrier();
            for i in 0..steps {
                let from_smem = place(&own_smem_addr, (i * packed_bytes) as i64);
                regs.push(self.body.out.op(packed_bank, &format!("ld.shared.{packed_as}"), &[&from_smem]));
            }
        }

        // Bitonic sorting network over `n` elements (`k = max(2, 2 * from), ..., n`; `j = k/2, ..., 1`).
        let mut k = (2 * from).max(2);
        while k <= n {
            let thread_asc = if k >= steps && k < n {
                let bit = self.v("and.b32", &[&thread, &(k / steps).to_string()]);
                Some(self.p("setp.eq.u32", &[&bit, "0"]))
            } else {
                None
            };
            let mut j = k / 2;
            while j >= 1 {
                if j < steps {
                    self.emit_register_bitonic_step(wide, &mut regs, (k, n, j), thread_asc.as_deref());
                } else if j < 32 * steps {
                    self.emit_warp_bitonic_step(&layout, &mut regs, &thread, j / steps, thread_asc.as_deref());
                } else {
                    // Case 3: cross-warp exchange at fixed, data-oblivious SMEM addresses.
                    let delta = j / steps;
                    let partner_thread = self.v("xor.b32", &[&thread, &delta.to_string()]);
                    let partner_base = self.v("mul.lo.u32", &[&partner_thread, &steps.to_string()]);
                    let partner_addr = self.v("mad.lo.u32", &[&partner_base, &packed_bytes.to_string(), &second_half]);
                    for (i, reg) in regs.iter().enumerate() {
                        let to = place(&own_smem_addr, (i as u64 * packed_bytes) as i64);
                        self.put(format!("st.shared.{packed_as} {to}, {reg};"));
                    }
                    self.barrier();
                    let keep_lo = self.keep_lo_pred(&thread, delta, thread_asc.as_deref());
                    for (i, reg) in regs.iter_mut().enumerate() {
                        let from = place(&partner_addr, (i as u64 * packed_bytes) as i64);
                        let peer = self.body.out.op(packed_bank, &format!("ld.shared.{packed_as}"), &[&from]);
                        let (lo, hi) = self.min_max_packed(wide, reg, &peer);
                        *reg = self.select_packed(wide, &lo, &hi, &keep_lo);
                    }
                    self.barrier();
                }
                j /= 2;
            }
            k *= 2;
        }

        // For 1-warp (`n <= 32 * steps`) key-only runs where Case 3 did not execute a barrier,
        // fence before overwriting `second_half` with 4-byte `orig_idx` slots.
        if !stage_payloads && n <= 32 * steps {
            self.barrier();
        }
        // Write sorted `orig_idx` (`u16` zero-extended to `u32`, packed in low 16 bits of `regs`)
        // to `second_half` for unit-stride coalesced global writeout across all payload tensors.
        let own_idx_addr = self.v("mad.lo.u32", &[&own_base, "4", &second_half]);
        for (i, reg) in regs.iter().enumerate() {
            let orig = self.unpack_orig_idx(wide, reg);
            let to = place(&own_idx_addr, (i as u64 * 4) as i64);
            self.put(format!("st.shared.u32 {to}, {orig};"));
        }
        self.barrier();

        let kept = self.v("min.u32", &[&run.count, &keep.to_string()]);
        let store_steps = keep.div_ceil(self.threads);
        let own_t = self.index(&thread);
        let out_first = self.body.index_op("add", &[&run.to, &own_t]);
        let out_bases: Vec<String> = if stage_payloads && self.sort.of.len() <= 4 {
            (0..self.sort.of.len())
                .map(|tensor| {
                    let (ty, base) = (self.sort.of[tensor], self.body.outputs[tensor].clone());
                    self.body.element_address(&base, &out_first, ty.bytes())
                })
                .collect()
        } else {
            Vec::new()
        };
        let read_idx_base = self.v("mad.lo.u32", &[&thread, "4", &second_half]);
        for nth in 0..store_steps {
            let after = nth * self.threads;
            let at = self.v("add.u32", &[&thread, &after.to_string()]);
            let next = self.body.out.label();
            let outside = self.p("setp.ge.u32", &[&at, &kept]);
            self.put(format!("@{outside} bra {next};"));
            let idx_from = place(&read_idx_base, (after * 4) as i64);
            let orig = self.v("ld.shared.u32", &[&idx_from]);
            let orig_safe = self.v("min.u32", &[&orig, &last]);
            if stage_payloads {
                for tensor in 0..self.sort.of.len() {
                    let ty = self.sort.of[tensor];
                    let from = self.shared(&first_half, &orig_safe, tensor, 0);
                    let element = self.load(&from, tensor);
                    let to = if let Some(out_base) = out_bases.get(tensor) {
                        place(out_base, (after * ty.bytes()) as i64)
                    } else {
                        let base = self.body.outputs[tensor].clone();
                        let addr = self.body.element_address(&base, &out_first, ty.bytes());
                        place(&addr, (after * ty.bytes()) as i64)
                    };
                    self.put(format!("st.global.{} {to}, {element};", moved_as(ty)));
                }
            } else {
                let src_idx = self.somewhere(&run.first, &orig_safe);
                let dst_idx = if after == 0 {
                    out_first.clone()
                } else {
                    self.body.index_op("add", &[&out_first, &after.to_string()])
                };
                self.gather_store_all_tensors(&src_idx, &dst_idx);
            }
            self.put(format!("{next}:"));
        }
        runs
    }
}
