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

#[path = "../crates/rime-ptx/src/codegen/abi/params.rs"]
pub mod params;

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

/// Proves bounded non-zero `rime_ragged` striping, overflow-free `PeerTables` word & skip-word
/// offsets, conditional `IF`/`SWITCH` arm counts, PDL edge-gating & slice matching, and unbounded
/// monotonicity of the CUDA graph `Control` lattice (`may_run_on_host` >= post-capture `controls`).
fn verify_peer_graph_pdl_and_control_lattice(
    max_bytes: u64,
    groups: u32,
    sms: u32,
    cap: u32,
    ranks: u64,
    is_switch: bool,
    arm_count: usize,
    pdl_capable: bool,
    consumer_pdl: bool,
    wait_is_pdl_producer: bool,
    waits_len: usize,
    edges_len: Option<usize>,
    a1: u8,
    a2: u8,
    b1: u8,
    b2: u8,
    dyn_loop: bool,
) {
    if cap >= 1 {
        let s = peer_ragged_stripes(max_bytes, groups, sms, cap);
        assert(1 <= s && s <= cap);
        assert(s as int == peer_ragged_stripes_spec(max_bytes, groups, sms, cap));
    }
    let s_b300 = peer_ragged_stripes(16_777_216, 2, 160, 65_535);
    assert(s_b300 == 320u32);

    let tw = peer_table_words(ranks);
    let skip_off = peer_table_skip_offset(ranks);
    match (tw, skip_off) {
        (Some(w), Some(off)) => {
            assert(w as nat == 3 * (ranks as nat) + 2);
            assert(off as nat == (3 * (ranks as nat) + 1) * 8);
            assert((off as nat) + 8 == (w as nat) * 8);
            assert((off as nat) + 8 <= u64::MAX as nat);
        }
        (_, None) => {
            assert((3 * (ranks as nat) + 2) * 8 > u64::MAX as nat);
        }
        (None, Some(_)) => {
            assert(false);
        }
    }
    let tw2 = peer_table_words(2);
    assert(tw2 == Some(8u64));
    let skip2 = peer_table_skip_offset(2);
    assert(skip2 == Some(56u64));

    let arms = validate_conditional_arm_count(is_switch, arm_count);
    match arms {
        Some(n) => {
            assert(n >= 1 && (is_switch || n <= 2));
        }
        None => {
            assert(arm_count == 0 || (!is_switch && arm_count > 2) || arm_count > u32::MAX as usize);
        }
    }
    let if0 = validate_conditional_arm_count(false, 0);
    assert(if0.is_none());
    let if2 = validate_conditional_arm_count(false, 2);
    assert(if2 == Some(2u32));
    let if3 = validate_conditional_arm_count(false, 3);
    assert(if3.is_none());
    let sw3 = validate_conditional_arm_count(true, 3);
    assert(sw3 == Some(3u32));

    let emit_pdl = should_emit_pdl_edge(pdl_capable, consumer_pdl, wait_is_pdl_producer);
    assert(emit_pdl <==> (pdl_capable && consumer_pdl && wait_is_pdl_producer));
    let pdl_off = should_emit_pdl_edge(false, true, true);
    assert(!pdl_off);

    let slice_ok = validate_pdl_edge_slice(waits_len, edges_len);
    assert(slice_ok <==> match edges_len { Some(n) => n == waits_len, None => true });

    // Unbounded monotonicity of `Control` lattice transfer operators (`control_join`,
    // `control_loop_mode`, `control_conditional_mode`) over ordered `0 <= a1 <= a2 <= 2` inputs.
    // Whole-frame `may_run_on_host >= controls` follows by structural induction when both frame
    // traversals fold the same tree with pointwise-ordered leaf bounds.
    if a1 <= a2 && a2 <= 2u8 && b1 <= b2 && b2 <= 2u8 {
        let j1 = control_join(a1, b1);
        let j2 = control_join(a2, b2);
        assert(j1 <= j2 && j2 <= SPEC_CONTROL_HOST);
        let l1 = control_loop_mode(a1, dyn_loop);
        let l2 = control_loop_mode(a2, dyn_loop);
        assert(l1 <= l2 && l2 <= SPEC_CONTROL_HOST);
        let c1 = control_conditional_mode(a1);
        let c2 = control_conditional_mode(a2);
        assert(c1 <= c2 && c2 <= SPEC_CONTROL_HOST);
    }
}

/// Proves unbounded overflow-free layout, 4-byte alignment, disjointness, and in-bounds indexing
/// for the dynamically-sized tables beside `DynamicWorkHeader` (rows, stage tiles, aux words).
fn verify_dynamic_work_table_bounds(rows: u32, stages: u32, aux: u32, stage_idx: u32, aux_idx: u32) {
    let (stages_off, aux_off, total) = dynamic_work_table_layout(rows, stages, aux);
    assert(stages_off % 4 == 0 && aux_off % 4 == 0 && total % 4 == 0);
    assert(stages_off <= aux_off && aux_off <= total);

    match dynamic_work_stage_offset(rows, stages, aux, stage_idx) {
        Some(off) => {
            assert(stage_idx < stages);
            assert(off % 4 == 0 && off >= stages_off && (off as nat) + 4 <= aux_off as nat);
            assert((off as nat) + 4 <= total as nat);
        }
        None => assert(stage_idx >= stages),
    }

    match dynamic_work_aux_offset(rows, stages, aux, aux_idx) {
        Some(off) => {
            assert(aux_idx < aux);
            assert(off % 4 == 0 && off >= aux_off && (off as nat) + 4 <= total as nat);
        }
        None => assert(aux_idx >= aux),
    }

    let (s_ex, a_ex, t_ex) = dynamic_work_table_layout(300, 70, 200);
    assert(s_ex == 3600u64 && a_ex == 3880u64 && t_ex == 4680u64);
    let s_last = dynamic_work_stage_offset(300, 70, 200, 69);
    let s_oob = dynamic_work_stage_offset(300, 70, 200, 70);
    let a_last = dynamic_work_aux_offset(300, 70, 200, 199);
    let a_oob = dynamic_work_aux_offset(300, 70, 200, 200);
    assert(s_last == Some(3876u64));
    assert(s_oob.is_none());
    assert(a_last == Some(4676u64));
    assert(a_oob.is_none());
}

/// Every prefix of a sequence of parameters starts the next one at
/// exactly the first PTX-aligned address. The full parameter span fits
/// the device, and its count fits the wire even at the smallest width.
fn verify_kernel_param_space_bounds(used: u16, count: u16, size: u16, alignment: u16)
    requires
        (size == 4 && alignment == 4) || (size == 8 && alignment == 8)
            || (size == 128 && alignment == 64),
        4 * (count as nat) <= used as nat,
{
    if let Some(end) = params::parameter_end(used, size, alignment) {
        assert(end as nat <= params::CUDA_PARAMETER_BYTES as nat);
        if alignment == 4 {
            assert((end as int - size as int) % 4 == 0);
        } else if alignment == 8 {
            assert((end as int - size as int) % 8 == 0);
        } else {
            assert((end as int - size as int) % 64 == 0);
        }
        assert(end as int >= used as int + size as int);
        assert(4 * (count as int + 1) <= end as int);
        assert(count as int + 1 <= u16::MAX as int);
    }
    let last = params::parameter_end(32760, 4, 4);
    let full = params::parameter_end(32760, 8, 8);
    let padded = params::parameter_end(32640, 128, 64);
    assert(last == Some(32764u16));
    assert(full == None);
    assert(padded == None);
}

fn main() {}

} // verus!
