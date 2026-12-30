#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-runtime`'s production memory-safety and
//! CUDA-graph replay race-freedom boundary (`rust/crates/rime-runtime/src/runtime_abi.rs`).
//!
//! Includes `rust/crates/rime-runtime/src/runtime_abi.rs` directly via `#[path]` (zero shadow
//! model, zero `external_body`, zero `assume_specification`) and proves unboundedly:
//! 1. VMM granularity alignment (`align_up_granularity`) and reservation/map/shrink address
//!    bounds (`workspace_map_address`, `workspace_unmap_offset`).
//! 2. 64-byte cache-line upload bump-slab allocation disjointness and rewind safety
//!    (`plan_slab_bump`).
//! 3. Host slice & GPU pointer offset non-overflow (`checked_slice_span`,
//!    `checked_device_offset`) and aligned CUDA graph memset parameter exactness
//!    (`plan_fill_params`).
//! 4. End-to-end soundness and completeness of CUDA graph dynamic replay overlap exclusion:
//!    `merge_sorted_nonempty_ranges` -> `find_sorted_range_overlap` (`O(log N)` binary search
//!    against fixed buffers) and `find_sorted_spans_write_overlap` (`O(N)` sweep across
//!    simultaneous argument swaps).

#[path = "../crates/rime-runtime/src/runtime_abi.rs"]
pub mod runtime_abi;

use vstd::prelude::*;

use runtime_abi::*;

verus! {

/// Proves VMM granularity rounding, workspace reservation/map address bounds, and lease-safe
/// shrink offset computation for all inputs.
fn verify_vmm_workspace_bounds(
    base: u64,
    reserved: usize,
    mapped: usize,
    keep: usize,
    bytes: usize,
    granularity: usize,
) {
    let aligned = align_up_granularity(bytes, granularity);
    match aligned {
        Some(out) => {
            assert(granularity > 0);
            assert(out >= bytes && out % granularity == 0);
            assert(out - bytes < granularity);
        }
        None => {
            assert(
                granularity == 0
                    || forall|cand: nat| !align_up_spec(bytes as nat, granularity as nat, cand)
            );
        }
    }
    let zero_g = align_up_granularity(4096, 0);
    assert(zero_g.is_none());
    let ovf_g = align_up_granularity(usize::MAX, 2_097_152);
    assert(ovf_g.is_none());
    let exact_g = align_up_granularity(2_097_152, 2_097_152);
    proof {
        assert(align_up_spec(2_097_152nat, 2_097_152nat, 2_097_152nat));
        if let Some(v) = exact_g {
            lemma_align_up_unique(2_097_152nat, 2_097_152nat, v as nat, 2_097_152nat);
        }
    }
    assert(exact_g == Some(2_097_152usize));
    let round_g = align_up_granularity(1, 2_097_152);
    proof {
        assert(align_up_spec(1nat, 2_097_152nat, 2_097_152nat));
        if let Some(v) = round_g {
            lemma_align_up_unique(1nat, 2_097_152nat, v as nat, 2_097_152nat);
        }
    }
    assert(round_g == Some(2_097_152usize));

    let map_res = workspace_map_address(base, reserved, mapped, bytes);
    match map_res {
        Some(addr) => {
            assert((mapped as nat) + (bytes as nat) <= reserved as nat);
            assert(addr as nat == (base as nat) + (mapped as nat));
            assert((addr as nat) + (bytes as nat) <= u64::MAX as nat);
        }
        None => {
            assert(
                (mapped as nat) + (bytes as nat) > reserved as nat
                    || (base as nat) + (mapped as nat) + (bytes as nat) > u64::MAX as nat
            );
        }
    }
    let wrap_map = workspace_map_address(u64::MAX - 16, 4096, 8, 16);
    assert(wrap_map.is_none());

    let shrink_res = workspace_unmap_offset(base, mapped, keep, bytes);
    match shrink_res {
        Some((new_mapped, addr)) => {
            assert(bytes <= mapped && new_mapped == mapped - bytes && new_mapped >= keep);
            assert(addr as nat == (base as nat) + (new_mapped as nat));
            assert((addr as nat) + (bytes as nat) <= u64::MAX as nat);
        }
        None => {
            assert(
                bytes > mapped
                    || mapped - bytes < keep
                    || (base as nat) + (mapped as nat) > u64::MAX as nat
            );
        }
    }
}

/// Proves 64-byte cache-line upload bump-slab disjointness across back-to-back allocations and
/// safe reset on unique ownership, plus host-slice / device-offset / aligned-memset invariants.
fn verify_slab_bump_and_transfer_params(
    offset: usize,
    capacity: usize,
    bytes1: usize,
    bytes2: usize,
    unique: bool,
    at: usize,
    len: usize,
    total: usize,
    base: u64,
    dev_off: u64,
    dev_len: u64,
    fill_addr: u64,
    fill_byte: u8,
    fill_bytes: u64,
) {
    if unique || offset % 64 == 0 {
        if let Some((start1, next1)) = plan_slab_bump(offset, capacity, bytes1, 64, unique) {
            assert(start1 % 64 == 0 && next1 % 64 == 0);
            assert((start1 as nat) + (bytes1 as nat) <= next1 as nat && next1 <= capacity);
            if let Some((start2, next2)) = plan_slab_bump(next1, capacity, bytes2, 64, false) {
                assert(start2 == next1);
                assert((start1 as nat) + (bytes1 as nat) <= start2 as nat);
                assert((start2 as nat) + (bytes2 as nat) <= next2 as nat && next2 <= capacity);
            }
        }
    }
    let zero_bump = plan_slab_bump(0, 65_536, 0, 64, true);
    assert(zero_bump.is_none());

    let span = checked_slice_span(at, len, total);
    match span {
        Some(end) => assert((at as nat) + (len as nat) == end as nat && end <= total),
        None => assert((at as nat) + (len as nat) > total as nat),
    }

    let dev = checked_device_offset(base, dev_off, dev_len);
    match dev {
        Some(addr) => {
            assert(addr as nat == (base as nat) + (dev_off as nat));
            assert((addr as nat) + (dev_len as nat) <= u64::MAX as nat);
        }
        None => assert((base as nat) + (dev_off as nat) + (dev_len as nat) > u64::MAX as nat),
    }

    let fill = plan_fill_params(fill_addr, fill_byte, fill_bytes);
    match fill {
        Some((es, w, v)) => {
            assert(es == 1 || es == 2 || es == 4);
            assert(fill_addr % (es as u64) == 0);
            assert((w as nat) * (es as nat) == fill_bytes as nat);
            assert(v == fill_value_spec(fill_byte, es));
        }
        None => assert(fill_bytes > usize::MAX as u64),
    }
    let f4 = plan_fill_params(16, 0xA5, 8);
    assert(f4 == Some((4u32, 2usize, 0xA5A5_A5A5u32)));
    let f2 = plan_fill_params(14, 0xA5, 6);
    assert(f2 == Some((2u32, 3usize, 0xA5A5u32)));
    let f1 = plan_fill_params(21, 0xA5, 5);
    assert(f1 == Some((1u32, 5usize, 0xA5u32)));
}

/// Proves end-to-end soundness and completeness of fixed-buffer range merging + binary-search
/// overlap rejection and simultaneous replay argument write-conflict detection.
fn verify_graph_bindings_disjointness(
    raw_fixed: &[(u64, u64)],
    at: u64,
    bytes: u64,
    spans: &[(u64, u64, bool)],
)
    requires
        ranges_sorted_nonempty(raw_fixed@),
        spans_sorted_nonwrapping(spans@),
{
    let merged = merge_sorted_nonempty_ranges(raw_fixed);
    assert(ranges_sorted_disjoint(merged@));
    let hit = find_sorted_range_overlap(merged.as_slice(), at, bytes);
    match hit {
        Some((s, e)) => {
            assert(intervals_overlap_spec(at, bytes, s, (e - s) as u64));
            proof {
                let witness: u64 = if at >= s { at } else { s };
                assert(at <= witness && (witness as nat) < (at as nat) + (bytes as nat));
                assert(s <= witness && witness < e);
                assert(addr_in_ranges(merged@, witness));
                assert(addr_in_ranges(raw_fixed@, witness));
            }
        }
        None => {
            proof {
                assert forall|i: int| 0 <= i < raw_fixed@.len()
                    implies !intervals_overlap_spec(
                        at,
                        bytes,
                        raw_fixed@[i].0,
                        (raw_fixed@[i].1 - raw_fixed@[i].0) as u64,
                    )
                by {
                    if intervals_overlap_spec(
                        at,
                        bytes,
                        raw_fixed@[i].0,
                        (raw_fixed@[i].1 - raw_fixed@[i].0) as u64,
                    ) {
                        let s = raw_fixed@[i].0;
                        let witness: u64 = if at >= s { at } else { s };
                        assert(raw_fixed@[i].0 <= witness && witness < raw_fixed@[i].1);
                        assert(addr_in_ranges(raw_fixed@, witness));
                        assert(addr_in_ranges(merged@, witness));
                        let m = choose|m: int|
                            0 <= m < merged@.len() && merged@[m].0 <= witness && witness < merged@[m].1;
                        assert(intervals_overlap_spec(
                            at,
                            bytes,
                            merged@[m].0,
                            (merged@[m].1 - merged@[m].0) as u64,
                        ));
                    }
                };
            }
        }
    }

    let conflict = find_sorted_spans_write_overlap(spans);
    match conflict {
        Some(ov) => {
            assert(exists|i: int, j: int|
                spans_write_conflict_pair(spans@, i, j)
                    && (spans@[i].0, spans@[i].1) == (ov.a, ov.a_bytes)
                    && (spans@[j].0, spans@[j].1) == (ov.b, ov.b_bytes));
        }
        None => {
            assert(forall|i: int, j: int| !spans_write_conflict_pair(spans@, i, j));
        }
    }
}

fn main() {}

} // verus!
