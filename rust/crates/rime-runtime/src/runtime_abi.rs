//! Formally verified (Verus unbounded SMT) memory-safety and race-freedom checks for
//! `rime-runtime`.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_runtime_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow
//! models, zero `external_body` functions, and zero `assume_specification` declarations.
//!
//! Owns:
//! 1. VMM granularity alignment and reservation/map/shrink address arithmetic
//!    (`align_up_granularity`, `workspace_map_address`, `workspace_unmap_offset`).
//! 2. Pinned 64-byte cache-line upload bump-slab allocation (`plan_slab_bump`).
//! 3. Host slice & GPU device-pointer offset bounds (`checked_slice_span`,
//!    `checked_device_offset`).
//! 4. Aligned CUDA graph memset parameter selection (`plan_fill_params`).
//! 5. CUDA graph dynamic replay overlap exclusion (`merge_sorted_nonempty_ranges`,
//!    `find_sorted_range_overlap`, `find_sorted_spans_write_overlap`), proving unbounded soundness
//!    and completeness of `Bindings`'s `O(log N)` fixed-buffer binary search and `O(N)`
//!    simultaneous-rebind write-conflict sweep.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

/// Pair of conflicting GPU buffer intervals detected during replay argument validation.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanOverlap {
    pub a: u64,
    pub a_bytes: u64,
    pub b: u64,
    pub b_bytes: u64,
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    /// Exact specification for minimal granularity alignment `ceil(bytes / granularity) * granularity`.
    pub open spec fn align_up_spec(bytes: nat, granularity: nat, out: nat) -> bool {
        granularity > 0
            && out >= bytes
            && out % granularity == 0
            && out - bytes < granularity
            && out <= usize::MAX as nat
    }

    /// Exact interval overlap predicate on half-open `[a, a + a_bytes)` and `[b, b + b_bytes)`,
    /// matching `rime_graph::overlap`.
    pub open spec fn intervals_overlap_spec(a: u64, a_bytes: u64, b: u64, b_bytes: u64) -> bool {
        a_bytes > 0
            && b_bytes > 0
            && (a as nat) < (b as nat) + (b_bytes as nat)
            && (b as nat) < (a as nat) + (a_bytes as nat)
    }

    /// Sorted nonempty half-open ranges `(start, end)` with `start < end` and non-decreasing starts.
    pub open spec fn ranges_sorted_nonempty(ranges: Seq<(u64, u64)>) -> bool {
        (forall|i: int| 0 <= i < ranges.len() ==> ranges[i].0 < ranges[i].1)
            && (forall|i: int, j: int| 0 <= i < j < ranges.len() ==> ranges[i].0 <= ranges[j].0)
    }

    /// Sorted, merged, pairwise-disjoint nonempty half-open ranges `(start, end)`.
    pub open spec fn ranges_sorted_disjoint(ranges: Seq<(u64, u64)>) -> bool {
        (forall|i: int| 0 <= i < ranges.len() ==> ranges[i].0 < ranges[i].1)
            && (forall|i: int, j: int| 0 <= i < j < ranges.len() ==> ranges[i].1 < ranges[j].0)
    }

    /// Whether `addr` falls inside at least one half-open range `(start, end)` of `ranges`.
    pub open spec fn addr_in_ranges(ranges: Seq<(u64, u64)>, addr: u64) -> bool {
        exists|i: int| 0 <= i < ranges.len() && ranges[i].0 <= addr && addr < ranges[i].1
    }

    /// Whether `addr` falls inside at least one range among `ranges[0..n]`.
    pub open spec fn addr_in_prefix(ranges: Seq<(u64, u64)>, n: int, addr: u64) -> bool {
        exists|k: int| 0 <= k < n && ranges[k].0 <= addr && addr < ranges[k].1
    }

    /// Sorted `(at, bytes, written)` spans that never wrap past `u64::MAX`.
    pub open spec fn spans_sorted_nonwrapping(spans: Seq<(u64, u64, bool)>) -> bool {
        (forall|i: int| 0 <= i < spans.len() ==> (spans[i].0 as nat) + (spans[i].1 as nat) <= u64::MAX as nat)
            && (forall|i: int, j: int| 0 <= i < j < spans.len() ==> spans[i].0 <= spans[j].0)
    }

    /// Whether distinct spans `i != j` have a write-read or write-write byte overlap.
    pub open spec fn spans_write_conflict_pair(spans: Seq<(u64, u64, bool)>, i: int, j: int) -> bool {
        0 <= i < spans.len()
            && 0 <= j < spans.len()
            && i != j
            && (spans[i].2 || spans[j].2)
            && intervals_overlap_spec(spans[i].0, spans[i].1, spans[j].0, spans[j].1)
    }

    /// Exact broadcast of `byte` across `element_size in {1, 2, 4}` lanes (endian-independent).
    pub open spec fn fill_value_spec(byte: u8, element_size: u32) -> u32 {
        if element_size == 4 {
            ((byte as nat) * 0x0101_0101nat) as u32
        } else if element_size == 2 {
            ((byte as nat) * 0x0101nat) as u32
        } else {
            byte as u32
        }
    }

    proof fn lemma_align_up_multiple(bytes: nat, g: nat)
        requires
            g > 0,
            bytes % g != 0,
        ensures
            ((bytes + (g - bytes % g)) as nat) % g == 0,
    {
        let bi: int = bytes as int;
        let gi: int = g as int;
        let q: int = bi / gi;
        let r: int = bi % gi;
        assert(bi == q * gi + r && 0 < r && r < gi) by (nonlinear_arith)
            requires
                gi > 0,
                bi >= 0,
                q == bi / gi,
                r == bi % gi,
                r != 0;
        assert(bi + (gi - r) == (q + 1) * gi) by (nonlinear_arith)
            requires
                bi == q * gi + r;
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q + 1, gi);
    }

    proof fn lemma_no_smaller_multiple(bytes: nat, g: nat, cand: nat)
        requires
            g > 0,
            bytes % g != 0,
            cand >= bytes,
            cand % g == 0,
        ensures
            cand >= bytes + (g - bytes % g),
    {
        let bi: int = bytes as int;
        let ci: int = cand as int;
        let gi: int = g as int;
        let q_b: int = bi / gi;
        let r_b: int = bi % gi;
        let q_c: int = ci / gi;
        assert(bi == q_b * gi + r_b && 0 < r_b && r_b < gi && ci == q_c * gi) by (nonlinear_arith)
            requires
                gi > 0,
                bi >= 0,
                ci >= 0,
                q_b == bi / gi,
                r_b == bi % gi,
                r_b != 0,
                q_c == ci / gi,
                ci % gi == 0;
        assert(q_c >= q_b + 1) by (nonlinear_arith)
            requires
                gi > 0,
                r_b > 0,
                q_c * gi >= q_b * gi + r_b;
        assert(ci >= bi + (gi - r_b)) by (nonlinear_arith)
            requires
                gi > 0,
                bi == q_b * gi + r_b,
                ci == q_c * gi,
                q_c >= q_b + 1;
    }

    pub proof fn lemma_align_up_unique(bytes: nat, g: nat, s1: nat, s2: nat)
        requires
            align_up_spec(bytes, g, s1),
            align_up_spec(bytes, g, s2),
        ensures
            s1 == s2,
    {
        let bi: int = bytes as int;
        let gi: int = g as int;
        let i1: int = s1 as int;
        let i2: int = s2 as int;
        let q1: int = i1 / gi;
        let q2: int = i2 / gi;
        assert(i1 == q1 * gi && i2 == q2 * gi) by (nonlinear_arith)
            requires
                gi > 0,
                q1 == i1 / gi,
                q2 == i2 / gi,
                i1 % gi == 0,
                i2 % gi == 0;
        assert(q1 == q2) by (nonlinear_arith)
            requires
                gi > 0,
                i1 == q1 * gi,
                i2 == q2 * gi,
                bi <= i1,
                i1 < bi + gi,
                bi <= i2,
                i2 < bi + gi;
    }

    proof fn lemma_aligned_sum_multiple(a: nat, b: nat, g: nat)
        requires
            g > 0,
            a % g == 0,
            b % g == 0,
        ensures
            (a + b) % g == 0,
    {
        let ai: int = a as int;
        let bi: int = b as int;
        let gi: int = g as int;
        let qa: int = ai / gi;
        let qb: int = bi / gi;
        assert(ai == qa * gi && bi == qb * gi) by (nonlinear_arith)
            requires
                gi > 0,
                qa == ai / gi,
                qb == bi / gi,
                ai % gi == 0,
                bi % gi == 0;
        assert(ai + bi == (qa + qb) * gi) by (nonlinear_arith)
            requires
                ai == qa * gi,
                bi == qb * gi;
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(qa + qb, gi);
    }

    proof fn lemma_addr_in_push(old_s: Seq<(u64, u64)>, elem: (u64, u64), addr: u64)
        ensures
            addr_in_ranges(old_s.push(elem), addr)
                <==> (addr_in_ranges(old_s, addr) || (elem.0 <= addr && addr < elem.1)),
    {
        let new_s = old_s.push(elem);
        if addr_in_ranges(new_s, addr) {
            let idx = choose|idx: int| 0 <= idx < new_s.len() && new_s[idx].0 <= addr && addr < new_s[idx].1;
            if idx < old_s.len() {
                assert(old_s[idx] == new_s[idx]);
                assert(addr_in_ranges(old_s, addr));
            } else {
                assert(new_s[idx] == elem);
            }
        }
        if addr_in_ranges(old_s, addr) {
            let idx = choose|idx: int| 0 <= idx < old_s.len() && old_s[idx].0 <= addr && addr < old_s[idx].1;
            assert(new_s[idx] == old_s[idx]);
            assert(addr_in_ranges(new_s, addr));
        }
        if elem.0 <= addr && addr < elem.1 {
            let idx = old_s.len() as int;
            assert(new_s[idx] == elem);
            assert(addr_in_ranges(new_s, addr));
        }
    }
}

/// Rounds `bytes` up to the smallest multiple of `granularity`, returning `None` when
/// `granularity == 0` or the rounded multiple would overflow `usize`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(out) => align_up_spec(bytes as nat, granularity as nat, out as nat),
            None => granularity == 0
                || forall|cand: nat| !align_up_spec(bytes as nat, granularity as nat, cand),
        }
))]
pub fn align_up_granularity(bytes: usize, granularity: usize) -> Option<usize> {
    if granularity == 0 {
        return None;
    }
    let rem = bytes % granularity;
    if rem == 0 {
        Some(bytes)
    } else {
        let add = granularity - rem;
        let out = bytes.checked_add(add);
        proof! {
            lemma_align_up_multiple(bytes as nat, granularity as nat);
            if out.is_none() {
                assert forall|cand: nat| !align_up_spec(bytes as nat, granularity as nat, cand) by {
                    if cand >= bytes as nat && cand % (granularity as nat) == 0 {
                        lemma_no_smaller_multiple(bytes as nat, granularity as nat, cand);
                    }
                };
            }
        }
        out
    }
}

/// Validates that a GPU byte range `[base + offset, base + offset + len)` does not wrap `u64::MAX`,
/// returning `Some(base + offset)`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(addr) => {
                addr as nat == (base as nat) + (offset as nat)
                    && (addr as nat) + (len as nat) <= u64::MAX as nat
            }
            None => (base as nat) + (offset as nat) + (len as nat) > u64::MAX as nat,
        }
))]
pub const fn checked_device_offset(base: u64, offset: u64, len: u64) -> Option<u64> {
    let Some(addr) = base.checked_add(offset) else {
        return None;
    };
    if addr.checked_add(len).is_none() {
        return None;
    }
    Some(addr)
}

/// Computes the GPU virtual address for mapping `add_bytes` at offset `mapped` inside a reserved
/// VMM range `[base, base + reserved)`, proving no reservation overrun and no `u64` wraparound.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(addr) => {
                (mapped as nat) + (add_bytes as nat) <= reserved as nat
                    && addr as nat == (base as nat) + (mapped as nat)
                    && (addr as nat) + (add_bytes as nat) <= u64::MAX as nat
            }
            None => {
                (mapped as nat) + (add_bytes as nat) > reserved as nat
                    || (base as nat) + (mapped as nat) + (add_bytes as nat) > u64::MAX as nat
            }
        }
))]
pub const fn workspace_map_address(
    base: u64,
    reserved: usize,
    mapped: usize,
    add_bytes: usize,
) -> Option<u64> {
    let Some(end) = mapped.checked_add(add_bytes) else {
        return None;
    };
    if end > reserved {
        return None;
    }
    checked_device_offset(base, mapped as u64, add_bytes as u64)
}

/// Computes `(new_mapped, unmap_addr)` when shrinking a trailing VMM piece of `piece_bytes` from
/// total `mapped` bytes while retaining `[0, keep)` for active leases.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some((new_mapped, addr)) => {
                piece_bytes <= mapped
                    && new_mapped == mapped - piece_bytes
                    && new_mapped >= keep
                    && addr as nat == (base as nat) + (new_mapped as nat)
                    && (addr as nat) + (piece_bytes as nat) <= u64::MAX as nat
            }
            None => {
                piece_bytes > mapped
                    || mapped - piece_bytes < keep
                    || (base as nat) + (mapped as nat) > u64::MAX as nat
            }
        }
))]
pub const fn workspace_unmap_offset(
    base: u64,
    mapped: usize,
    keep: usize,
    piece_bytes: usize,
) -> Option<(usize, u64)> {
    let Some(new_mapped) = mapped.checked_sub(piece_bytes) else {
        return None;
    };
    if new_mapped < keep {
        return None;
    }
    let Some(addr) = checked_device_offset(base, new_mapped as u64, piece_bytes as u64) else {
        return None;
    };
    Some((new_mapped, addr))
}

/// Plans one cache-line-aligned bump allocation `(start, next_offset)` inside a pinned upload slab
/// of `capacity` bytes. When `unique` is true (all prior slices retired), resets the cursor to `0`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        align > 0,
        unique || offset % align == 0,
    ensures
        match ret {
            Some((start, next_offset)) => {
                let eff = if unique { 0usize } else { offset };
                bytes > 0
                    && start == eff
                    && start % align == 0
                    && next_offset % align == 0
                    && (start as nat) + (bytes as nat) <= next_offset as nat
                    && next_offset <= capacity
                    && next_offset - start >= bytes
            }
            None => {
                let eff = if unique { 0usize } else { offset };
                bytes == 0
                    || forall|stride: nat| align_up_spec(bytes as nat, align as nat, stride)
                        ==> (eff as nat) + stride > capacity as nat
            }
        }
))]
pub fn plan_slab_bump(
    offset: usize,
    capacity: usize,
    bytes: usize,
    align: usize,
    unique: bool,
) -> Option<(usize, usize)> {
    if bytes == 0 {
        return None;
    }
    let start = if unique { 0 } else { offset };
    match align_up_granularity(bytes, align) {
        Some(stride) => match start.checked_add(stride) {
            Some(next_offset) if next_offset <= capacity => {
                proof! {
                    assert(start % align == 0);
                    assert(stride % align == 0);
                    lemma_aligned_sum_multiple(start as nat, stride as nat, align as nat);
                }
                Some((start, next_offset))
            }
            _ => {
                proof! {
                    assert forall|cand: nat| align_up_spec(bytes as nat, align as nat, cand)
                        implies (start as nat) + cand > capacity as nat
                    by {
                        lemma_align_up_unique(bytes as nat, align as nat, stride as nat, cand);
                    };
                }
                None
            }
        },
        None => None,
    }
}

/// Validates `[at, at + len) <= total` with zero overflow, returning `Some(at + len)`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(end) => (at as nat) + (len as nat) == end as nat && end <= total,
            None => (at as nat) + (len as nat) > total as nat,
        }
))]
pub const fn checked_slice_span(at: usize, len: usize, total: usize) -> Option<usize> {
    let Some(end) = at.checked_add(len) else {
        return None;
    };
    if end > total {
        return None;
    }
    Some(end)
}

/// Selects the widest aligned CUDA graph memset width `(element_size, width, value)` for filling
/// `bytes` bytes at `address` with `byte`.
// Verus models `%` directly and its bundled rustc predates stabilized `u64::is_multiple_of`.
#[allow(clippy::manual_is_multiple_of)]
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some((element_size, width, value)) => {
                let best: u32 = if address % 4 == 0 && bytes % 4 == 0 {
                    4u32
                } else if address % 2 == 0 && bytes % 2 == 0 {
                    2u32
                } else {
                    1u32
                };
                element_size == best
                    && (element_size == 1 || element_size == 2 || element_size == 4)
                    && address % (element_size as u64) == 0
                    && (width as nat) * (element_size as nat) == bytes as nat
                    && value == fill_value_spec(byte, element_size)
            }
            None => bytes > usize::MAX as u64,
        }
))]
pub const fn plan_fill_params(address: u64, byte: u8, bytes: u64) -> Option<(u32, usize, u32)> {
    let max_usize_u64 = usize::MAX as u64;
    let b = byte as u32;
    if address % 4 == 0 && bytes % 4 == 0 {
        let w = bytes / 4;
        if w > max_usize_u64 {
            return None;
        }
        Some((4, w as usize, b * 0x0101_0101u32))
    } else if address % 2 == 0 && bytes % 2 == 0 {
        let w = bytes / 2;
        if w > max_usize_u64 {
            return None;
        }
        Some((2, w as usize, b * 0x0101u32))
    } else {
        if bytes > max_usize_u64 {
            return None;
        }
        Some((1, bytes as usize, b))
    }
}

/// Exact overflow-free overlap check on `[a, a + a_bytes)` and `[b, b + b_bytes)`, matching
/// `rime_graph::overlap`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret <==> intervals_overlap_spec(a, a_bytes, b, b_bytes)
))]
pub const fn ranges_overlap_u64(a: u64, a_bytes: u64, b: u64, b_bytes: u64) -> bool {
    if a <= b {
        b_bytes > 0 && b - a < a_bytes
    } else {
        a_bytes > 0 && a - b < b_bytes
    }
}

/// Coalesces sorted nonempty half-open ranges `(start, end)` into strictly disjoint sorted ranges
/// covering the exact same set of GPU byte addresses.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        ranges_sorted_nonempty(sorted@),
    ensures
        ranges_sorted_disjoint(ret@),
        forall|addr: u64| addr_in_ranges(ret@, addr) <==> addr_in_ranges(sorted@, addr),
))]
pub fn merge_sorted_nonempty_ranges(sorted: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let n = sorted.len();
    let mut out: Vec<(u64, u64)> = Vec::new();
    if n == 0 {
        return out;
    }
    let (mut cur_start, mut cur_end) = sorted[0];
    let mut i: usize = 1;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            1 <= i <= n,
            n == sorted@.len(),
            ranges_sorted_nonempty(sorted@),
            ranges_sorted_disjoint(out@),
            cur_start < cur_end,
            out@.len() > 0 ==> out@[out@.len() - 1].1 < cur_start,
            i < n ==> cur_start <= sorted@[i as int].0,
            forall|addr: u64|
                (addr_in_ranges(out@, addr) || (cur_start <= addr && addr < cur_end))
                    <==> #[trigger] addr_in_prefix(sorted@, i as int, addr),
        decreases n - i,
    ))]
    while i < n {
        let (start, end) = sorted[i];
        if start <= cur_end {
            let prev_end = cur_end;
            cur_end = if end > prev_end { end } else { prev_end };
            proof! {
                assert forall|addr: u64|
                    (addr_in_ranges(out@, addr) || (cur_start <= addr && addr < cur_end))
                        <==> #[trigger] addr_in_prefix(sorted@, (i as int) + 1, addr)
                by {
                    let prev_in = addr_in_prefix(sorted@, i as int, addr);
                    assert(prev_in <==> (addr_in_ranges(out@, addr) || (cur_start <= addr && addr < prev_end)));
                    if addr_in_ranges(out@, addr) || (cur_start <= addr && addr < cur_end) {
                        if addr_in_ranges(out@, addr) || (cur_start <= addr && addr < prev_end) {
                            let k = choose|k: int| 0 <= k < i && sorted@[k].0 <= addr && addr < sorted@[k].1;
                            assert(0 <= k < (i as int) + 1 && sorted@[k].0 <= addr && addr < sorted@[k].1);
                        } else {
                            assert(sorted@[i as int].0 <= addr && addr < sorted@[i as int].1);
                        }
                    }
                    if addr_in_prefix(sorted@, (i as int) + 1, addr) {
                        let k = choose|k: int| 0 <= k < (i as int) + 1 && sorted@[k].0 <= addr && addr < sorted@[k].1;
                        if k < i as int {
                            assert(addr_in_prefix(sorted@, i as int, addr));
                        } else {
                            assert(cur_start <= start && start <= addr && addr < end && end <= cur_end);
                        }
                    }
                };
            }
        } else {
            let prev = (cur_start, cur_end);
            proof! {
                assert forall|addr: u64|
                    (addr_in_ranges(out@.push(prev), addr) || (start <= addr && addr < end))
                        <==> #[trigger] addr_in_prefix(sorted@, (i as int) + 1, addr)
                by {
                    lemma_addr_in_push(out@, prev, addr);
                    let prev_in = addr_in_prefix(sorted@, i as int, addr);
                    assert(prev_in <==> (addr_in_ranges(out@, addr) || (prev.0 <= addr && addr < prev.1)));
                    if addr_in_ranges(out@.push(prev), addr) || (start <= addr && addr < end) {
                        if start <= addr && addr < end {
                            assert(sorted@[i as int].0 <= addr && addr < sorted@[i as int].1);
                        } else {
                            let k = choose|k: int| 0 <= k < i && sorted@[k].0 <= addr && addr < sorted@[k].1;
                            assert(0 <= k < (i as int) + 1 && sorted@[k].0 <= addr && addr < sorted@[k].1);
                        }
                    }
                    if addr_in_prefix(sorted@, (i as int) + 1, addr) {
                        let k = choose|k: int| 0 <= k < (i as int) + 1 && sorted@[k].0 <= addr && addr < sorted@[k].1;
                        if k < i as int {
                            assert(addr_in_prefix(sorted@, i as int, addr));
                        } else {
                            assert(start <= addr && addr < end);
                        }
                    }
                };
            }
            out.push(prev);
            cur_start = start;
            cur_end = end;
        }
        i += 1;
    }
    let last = (cur_start, cur_end);
    proof! {
        assert forall|addr: u64|
            addr_in_ranges(out@.push(last), addr) <==> addr_in_ranges(sorted@, addr)
        by {
            lemma_addr_in_push(out@, last, addr);
            let fin_in = addr_in_prefix(sorted@, n as int, addr);
            assert(fin_in <==> (addr_in_ranges(out@, addr) || (last.0 <= addr && addr < last.1)));
            assert(fin_in <==> addr_in_ranges(sorted@, addr));
        };
    }
    out.push(last);
    out
}

/// Binary-searches sorted disjoint fixed buffer ranges for any overlap with `[at, at + bytes)`.
/// Proves both soundness (returned range overlaps) and completeness (`None` implies zero overlap
/// with every range in `ranges`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        ranges_sorted_disjoint(ranges@),
    ensures
        match ret {
            Some((s, e)) => exists|i: int|
                0 <= i < ranges@.len()
                    && ranges@[i] == (s, e)
                    && intervals_overlap_spec(at, bytes, s, (e - s) as u64),
            None => forall|i: int|
                0 <= i < ranges@.len()
                    ==> !intervals_overlap_spec(at, bytes, ranges@[i].0, (ranges@[i].1 - ranges@[i].0) as u64),
        }
))]
pub fn find_sorted_range_overlap(ranges: &[(u64, u64)], at: u64, bytes: u64) -> Option<(u64, u64)> {
    if bytes == 0 || ranges.is_empty() {
        return None;
    }
    let mut lo: usize = 0;
    let mut hi: usize = ranges.len();
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            lo <= hi <= ranges@.len(),
            ranges_sorted_disjoint(ranges@),
            forall|k: int| 0 <= k < lo ==> ranges@[k].1 <= at,
            forall|k: int| hi <= k < ranges@.len() ==> ranges@[k].1 > at,
        decreases hi - lo,
    ))]
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if ranges[mid].1 <= at {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < ranges.len() {
        let (s, e) = ranges[lo];
        if ranges_overlap_u64(at, bytes, s, e - s) {
            proof! {
                assert(ranges@[lo as int] == (s, e));
            }
            return Some((s, e));
        }
        proof! {
            assert(e > at);
            assert(s as nat >= (at as nat) + (bytes as nat));
            assert forall|i: int| 0 <= i < ranges@.len()
                implies !intervals_overlap_spec(at, bytes, ranges@[i].0, (ranges@[i].1 - ranges@[i].0) as u64)
            by {
                if i < lo as int {
                    assert(ranges@[i].1 <= at);
                } else if i > lo as int {
                    assert(ranges@[lo as int].1 < ranges@[i].0);
                }
            };
        }
    }
    None
}

/// Linear-time sweep over start-sorted `(at, bytes, written)` replay argument spans proving
/// complete soundness and completeness of write-read and write-write disjointness.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        spans_sorted_nonwrapping(spans@),
    ensures
        match ret {
            Some(ov) => exists|i: int, j: int|
                spans_write_conflict_pair(spans@, i, j)
                    && (spans@[i].0, spans@[i].1) == (ov.a, ov.a_bytes)
                    && (spans@[j].0, spans@[j].1) == (ov.b, ov.b_bytes),
            None => forall|i: int, j: int| !spans_write_conflict_pair(spans@, i, j),
        }
))]
pub fn find_sorted_spans_write_overlap(spans: &[(u64, u64, bool)]) -> Option<SpanOverlap> {
    let n = spans.len();
    let mut furthest_any: Option<usize> = None;
    let mut furthest_written: Option<usize> = None;
    let mut k: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            k <= n,
            n == spans@.len(),
            spans_sorted_nonwrapping(spans@),
            match furthest_any {
                Some(idx) => {
                    idx < k
                        && spans@[idx as int].1 > 0
                        && forall|j: int| 0 <= j < k && spans@[j].1 > 0
                            ==> (spans@[j].0 as nat) + (spans@[j].1 as nat)
                                <= (spans@[idx as int].0 as nat) + (spans@[idx as int].1 as nat)
                }
                None => forall|j: int| 0 <= j < k ==> spans@[j].1 == 0,
            },
            match furthest_written {
                Some(idx) => {
                    idx < k
                        && spans@[idx as int].1 > 0
                        && spans@[idx as int].2
                        && forall|j: int| 0 <= j < k && spans@[j].1 > 0 && spans@[j].2
                            ==> (spans@[j].0 as nat) + (spans@[j].1 as nat)
                                <= (spans@[idx as int].0 as nat) + (spans@[idx as int].1 as nat)
                }
                None => forall|j: int| 0 <= j < k ==> (spans@[j].1 == 0 || !spans@[j].2),
            },
            forall|i: int, j: int| 0 <= i < k && 0 <= j < k ==> !spans_write_conflict_pair(spans@, i, j),
        decreases n - k,
    ))]
    while k < n {
        let (at, bytes, written) = spans[k];
        if bytes > 0 {
            let check = if written { furthest_any } else { furthest_written };
            if let Some(other_idx) = check {
                let (other_at, other_bytes, _) = spans[other_idx];
                if ranges_overlap_u64(other_at, other_bytes, at, bytes) {
                    proof! {
                        assert(spans_write_conflict_pair(spans@, other_idx as int, k as int));
                    }
                    return Some(SpanOverlap { a: other_at, a_bytes: other_bytes, b: at, b_bytes: bytes });
                }
            }
            proof! {
                assert forall|j: int| 0 <= j < k
                    implies !spans_write_conflict_pair(spans@, j, k as int)
                        && !spans_write_conflict_pair(spans@, k as int, j)
                by {
                    if spans@[j].1 > 0 && (spans@[j].2 || written) {
                        assert(spans@[j].0 <= at);
                        if written {
                            let idx = furthest_any.unwrap();
                            assert((spans@[j].0 as nat) + (spans@[j].1 as nat)
                                <= (spans@[idx as int].0 as nat) + (spans@[idx as int].1 as nat));
                            assert((spans@[idx as int].0 as nat) + (spans@[idx as int].1 as nat) <= at as nat);
                        } else {
                            let idx = furthest_written.unwrap();
                            assert((spans@[j].0 as nat) + (spans@[j].1 as nat)
                                <= (spans@[idx as int].0 as nat) + (spans@[idx as int].1 as nat));
                            assert((spans@[idx as int].0 as nat) + (spans@[idx as int].1 as nat) <= at as nat);
                        }
                    }
                };
            }
            let end = at + bytes;
            let replace_any = match furthest_any {
                Some(idx) => {
                    let prev = spans[idx];
                    prev.0 + prev.1 < end
                }
                None => true,
            };
            if replace_any {
                furthest_any = Some(k);
            }
            if written {
                let replace_w = match furthest_written {
                    Some(idx) => {
                        let prev = spans[idx];
                        prev.0 + prev.1 < end
                    }
                    None => true,
                };
                if replace_w {
                    furthest_written = Some(k);
                }
            }
        }
        k += 1;
    }
    None
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    /// Exact byte size of one 4x-unrolled 16B `rime_ragged` pass (`4 * 16 * 256 = 16 KiB`).
    pub spec const SPEC_RAGGED_BYTES_PER_STRIPE: u64 = 16_384;
    pub spec const SPEC_CONTROL_DEVICE: u8 = 0;
    pub spec const SPEC_CONTROL_WRITTEN: u8 = 1;
    pub spec const SPEC_CONTROL_HOST: u8 = 2;

    pub open spec fn control_join_spec(a: u8, b: u8) -> u8 {
        if a >= b { a } else { b }
    }

    pub open spec fn control_loop_mode_spec(within: u8, dynamic_or_once_if: bool) -> u8 {
        if dynamic_or_once_if && within == SPEC_CONTROL_WRITTEN {
            SPEC_CONTROL_HOST
        } else {
            within
        }
    }

    pub open spec fn control_conditional_mode_spec(within: u8) -> u8 {
        if within == SPEC_CONTROL_WRITTEN {
            SPEC_CONTROL_HOST
        } else {
            within
        }
    }

    pub open spec fn peer_ragged_stripes_spec(max_bytes: u64, groups: u32, sms: u32, cap: u32) -> int {
        let work_raw: int = (max_bytes / 16_384u64) as int;
        let work: int = if work_raw > 1 { work_raw } else { 1 };
        let target_raw: int = if sms > u32::MAX / 4 { u32::MAX as int } else { (sms as int) * 4 };
        let target_ctas: int = if target_raw > 1 { target_raw } else { 1 };
        let denom: int = if groups > 1 { groups as int } else { 1 };
        let budget_raw: int = target_ctas / denom;
        let budget: int = if budget_raw > 1 { budget_raw } else { 1 };
        let bounded_work: int = if work < budget { work } else { budget };
        if bounded_work < cap as int { bounded_work } else { cap as int }
    }
}

/// Computes CTA stripe count for `rime_ragged` peer sends (`4 * 16 * 256 = 16 KiB` per stripe,
/// targeting `4 * sms` resident CTAs split across `groups`, bounded in `1..=cap`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        cap >= 1,
    ensures
        1 <= ret && ret <= cap,
        ret as int == peer_ragged_stripes_spec(max_bytes, groups, sms, cap),
))]
pub fn peer_ragged_stripes(max_bytes: u64, groups: u32, sms: u32, cap: u32) -> u32 {
    let work_raw: u64 = max_bytes / 16_384u64;
    let work: u64 = if work_raw > 1 { work_raw } else { 1 };
    let target_raw: u32 = if sms > u32::MAX / 4 { u32::MAX } else { sms * 4 };
    let target_ctas: u32 = if target_raw > 1 { target_raw } else { 1 };
    let denom: u32 = if groups > 1 { groups } else { 1 };
    let budget_raw: u32 = target_ctas / denom;
    let budget: u64 = if budget_raw > 1 { budget_raw as u64 } else { 1 };
    let bounded_work: u64 = if work < budget { work } else { budget };
    let cap64: u64 = cap as u64;
    let chosen: u64 = if bounded_work < cap64 { bounded_work } else { cap64 };
    chosen as u32
}

/// Exact number of 8-byte words in a leader `PeerTables` entry (`3 * ranks + 2`) without overflow.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(words) => words as nat == 3 * (ranks as nat) + 2 && words >= 2,
            None => 3 * (ranks as nat) + 2 > u64::MAX as nat,
        }
))]
pub const fn peer_table_words(ranks: u64) -> Option<u64> {
    let max_ranks: u64 = (u64::MAX - 2) / 3;
    if ranks > max_ranks {
        return None;
    }
    Some(3 * ranks + 2)
}

/// Exact byte offset of the trailing cancellation skip word inside a leader `PeerTables` entry
/// (`(3 * ranks + 1) * 8`), proving the entire `(3 * ranks + 2) * 8`-byte table fits in `u64`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(off) => {
                off as nat == (3 * (ranks as nat) + 1) * 8
                    && (off as nat) + 8 == (3 * (ranks as nat) + 2) * 8
                    && (off as nat) + 8 <= u64::MAX as nat
            }
            None => (3 * (ranks as nat) + 2) * 8 > u64::MAX as nat,
        }
))]
pub const fn peer_table_skip_offset(ranks: u64) -> Option<u64> {
    let max_ranks: u64 = (u64::MAX / 8 - 2) / 3;
    if ranks > max_ranks {
        return None;
    }
    Some((3 * ranks + 1) * 8)
}

/// Validates CUDA conditional node arm count (`CU_GRAPH_COND_TYPE_IF`: `1..=2`;
/// `CU_GRAPH_COND_TYPE_SWITCH`: `1..=u32::MAX`) before constructing a conditional graph node.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(n) => n as usize == arm_count && n >= 1 && (is_switch || n <= 2),
            None => arm_count == 0
                || (!is_switch && arm_count > 2)
                || arm_count > u32::MAX as usize,
        }
))]
pub const fn validate_conditional_arm_count(is_switch: bool, arm_count: usize) -> Option<u32> {
    if arm_count == 0 || arm_count > u32::MAX as usize {
        return None;
    }
    if !is_switch && arm_count > 2 {
        return None;
    }
    Some(arm_count as u32)
}

/// Returns whether a CUDA graph dependency edge qualifies for Hopper/Blackwell Programmatic
/// Dependent Launch (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret <==> (pdl_capable && consumer_pdl && wait_is_pdl_producer),
))]
pub const fn should_emit_pdl_edge(
    pdl_capable: bool,
    consumer_pdl: bool,
    wait_is_pdl_producer: bool,
) -> bool {
    pdl_capable && consumer_pdl && wait_is_pdl_producer
}

/// Validates that an optional `CUgraphEdgeData` slice has exact length `waits_len` before
/// `cuGraphAddNode_v2`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret <==> match edges_len {
            Some(n) => n == waits_len,
            None => true,
        },
))]
pub const fn validate_pdl_edge_slice(waits_len: usize, edges_len: Option<usize>) -> bool {
    match edges_len {
        Some(n) => n == waits_len,
        None => true,
    }
}

/// Monotone join on the CUDA graph `Control` lattice (`0 = Device < 1 = Written < 2 = Host`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        a <= SPEC_CONTROL_HOST && b <= SPEC_CONTROL_HOST,
    ensures
        ret == control_join_spec(a, b),
        ret <= SPEC_CONTROL_HOST && ret >= a && ret >= b,
))]
pub const fn control_join(a: u8, b: u8) -> u8 {
    if a >= b { a } else { b }
}

/// Monotone `Control` transfer across an enclosing loop (`Until::Zero` / `Until::OnceIf` promotes
/// `Written` to `Host`, while counted loops keep `Written` to unroll turns).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        within <= SPEC_CONTROL_HOST,
    ensures
        ret == control_loop_mode_spec(within, dynamic_or_once_if),
        ret <= SPEC_CONTROL_HOST && ret >= within,
))]
pub const fn control_loop_mode(within: u8, dynamic_or_once_if: bool) -> u8 {
    if dynamic_or_once_if && within == 1 {
        2
    } else {
        within
    }
}

/// Monotone `Control` transfer across an enclosing conditional (`IF`/`SWITCH` promotes `Written`
/// host/event captures to `Host` because CUDA forbids host/event nodes in conditional bodies).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    requires
        within <= SPEC_CONTROL_HOST,
    ensures
        ret == control_conditional_mode_spec(within),
        ret <= SPEC_CONTROL_HOST && ret >= within,
))]
pub const fn control_conditional_mode(within: u8) -> u8 {
    if within == 1 { 2 } else { within }
}

/// Exact byte layout `(stages_off, aux_off, total_bytes)` of the dynamically-sized tables beside
/// `DynamicWorkHeader` (`RowKv` 12-byte rows, then `u32` stage tile limits, then `u32` aux words).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret.0 as nat == (rows as nat) * 12,
        ret.1 as nat == (rows as nat) * 12 + (stages as nat) * 4,
        ret.2 as nat == (rows as nat) * 12 + (stages as nat) * 4 + (aux as nat) * 4,
        ret.0 % 4 == 0 && ret.1 % 4 == 0 && ret.2 % 4 == 0,
        ret.0 <= ret.1 && ret.1 <= ret.2,
))]
pub const fn dynamic_work_table_layout(rows: u32, stages: u32, aux: u32) -> (u64, u64, u64) {
    let stages_off: u64 = (rows as u64) * 12;
    let aux_off: u64 = stages_off + (stages as u64) * 4;
    let total: u64 = aux_off + (aux as u64) * 4;
    (stages_off, aux_off, total)
}

/// Checked byte offset of `stage_tiles[index]` inside the dynamic-work tables allocation.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(off) => {
                index < stages
                    && off as nat == (rows as nat) * 12 + (index as nat) * 4
                    && off % 4 == 0
                    && (off as nat) + 4 <= (rows as nat) * 12 + (stages as nat) * 4
                    && (off as nat) + 4 <= (rows as nat) * 12 + (stages as nat) * 4 + (aux as nat) * 4
            }
            None => index >= stages,
        }
))]
pub const fn dynamic_work_stage_offset(rows: u32, stages: u32, aux: u32, index: u32) -> Option<u64> {
    let _ = aux;
    if index >= stages {
        return None;
    }
    Some((rows as u64) * 12 + (index as u64) * 4)
}

/// Checked byte offset of `aux[index]` inside the dynamic-work tables allocation.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        match ret {
            Some(off) => {
                index < aux
                    && off as nat == (rows as nat) * 12 + (stages as nat) * 4 + (index as nat) * 4
                    && off % 4 == 0
                    && (off as nat) + 4 <= (rows as nat) * 12 + (stages as nat) * 4 + (aux as nat) * 4
            }
            None => index >= aux,
        }
))]
pub const fn dynamic_work_aux_offset(rows: u32, stages: u32, aux: u32, index: u32) -> Option<u64> {
    if index >= aux {
        return None;
    }
    Some((rows as u64) * 12 + (stages as u64) * 4 + (index as u64) * 4)
}

/// Validates that `(inputs, outputs, scalars)` fits `FormalKernelAbi` (`u8` arg/ret indices and
/// universal 4,096B CUDA `.param` space: `<= 512` 8-byte parameter slots).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(ret =>
    ensures
        ret <==> (inputs <= 255 && outputs <= 255
            && (inputs as nat) + (outputs as nat) + (scalars as nat) <= 512),
        ret ==> ((inputs as nat) + (outputs as nat) + (scalars as nat)) * 8 <= 4096,
))]
pub const fn fits_kernel_param_space(inputs: u32, outputs: u32, scalars: u32) -> bool {
    inputs <= 255
        && outputs <= 255
        && (inputs as u64) + (outputs as u64) + (scalars as u64) <= 512
}
