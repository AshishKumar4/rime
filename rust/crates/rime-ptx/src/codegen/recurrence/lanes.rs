//! The lanes of a channel-parallel recurrence kernel (`conv1d`, `walk`): each thread `vec` adjacent channels,
//! moved a token at a time in one transfer, their fp32 values in named registers; and the plan of a kernel that
//! issues no product.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule,
};
use crate::codegen::ir::{MmaDType, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::recurrence::plan::RecurrencePlanError;
use crate::codegen::recurrence::{PlannedRecurrenceKernel, legalize_recurrence_request};
use crate::codegen::reduction::ReductionIoDType;

/// A shuffle of `src` to the lane `offset` across into `dst`, through the transfers' words.
pub(super) fn emit_exchange(body: &mut Vec<String>, src: &str, dst: &str, offset: u32) {
    body.push(format!("mov.b32 %b_shfl_in, {src};"));
    body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {offset}, 31, 0xffffffff;"));
    body.push(format!("mov.b32 {dst}, %b_shfl_out;"));
}

/// Sum `value` over each aligned power-of-two group of `lanes` in a warp, leaving the sum on every lane.
pub(super) fn emit_lane_sum(body: &mut Vec<String>, value: &str, tmp: &str, lanes: u32) {
    emit_strided_lane_sum(body, value, tmp, lanes, 1);
}

/// Sum lanes with equal column number in each group of `rows * columns` lanes.
pub(super) fn emit_strided_lane_sum(body: &mut Vec<String>, value: &str, tmp: &str, rows: u32, columns: u32) {
    let mut offset = rows / 2;
    while offset > 0 {
        emit_exchange(body, value, tmp, offset * columns);
        body.push(format!("add.f32 {value}, {value}, {tmp};"));
        offset /= 2;
    }
}

/// Inclusive upward Hillis-Steele warp prefix scan of `reg` over aligned sub-warps of `2 * max_delta`
/// lanes (`lane_reg` holds the lane index within the sub-warp, `0..2*max_delta`).
pub(super) fn emit_warp_scan_up_f32(
    body: &mut Vec<String>,
    reg: &str,
    tmp: &str,
    lane_reg: &str,
    max_delta: u32,
) {
    let mut delta = 1u32;
    while delta <= max_delta {
        body.push(format!("mov.b32 %b_shfl_in, {reg};"));
        body.push(format!("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff;"));
        body.push(format!("mov.b32 {tmp}, %b_shfl_out;"));
        body.push(format!("setp.ge.u32 %p_in, {lane_reg}, {delta};"));
        body.push(format!("@%p_in add.f32 {reg}, {reg}, {tmp};"));
        delta *= 2;
    }
}

/// Exclusive shift up by 1 within an aligned sub-warp (`lane_reg == 0` gets `0.0`).
pub(super) fn emit_warp_shift_up1_f32(body: &mut Vec<String>, src: &str, dst: &str, lane_reg: &str) {
    body.push(format!("mov.b32 %b_shfl_in, {src};"));
    body.push("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, 1, 0, 0xffffffff;".into());
    body.push(format!("mov.b32 {dst}, %b_shfl_out;"));
    body.push(format!("setp.eq.u32 %p_in, {lane_reg}, 0;"));
    body.push(format!("@%p_in mov.f32 {dst}, 0f00000000;"));
}

/// Sums 4 warps' `[4, 64]` FP32 partials stored at `scratch` into `dst` shifted by +1 token
/// (`dst = sum_w scratch[w, tid - 1]` for `1 <= tid < 64`, `0.0` at `tid == 0` and `tid >= 64`).
/// Leaves `%p_rowok = (tid < 64)` set for callers that write all 64 slots immediately after.
pub(super) fn emit_sum_4warps_shifted_64(body: &mut Vec<String>, scratch: &str, dst: &str) {
    body.push(format!("mov.f32 {dst}, 0f00000000;"));
    body.push("setp.ge.u32 %p_in, %r_tid, 1;".into());
    body.push("setp.lt.u32 %p_rowok, %r_tid, 64;".into());
    body.push("and.pred %p_in, %p_in, %p_rowok;".into());
    body.push("sub.u32 %r_idx, %r_tid, 1;".into());
    body.push("shl.b32 %r_soff, %r_idx, 2;".into());
    body.push(format!("add.u32 %r_saddr, {scratch}, %r_soff;"));
    for w in 0..4u32 {
        let off = w * 256;
        let src = if off == 0 { "[%r_saddr]".to_string() } else { format!("[%r_saddr + {off}]") };
        body.push(format!("@%p_in ld.shared.f32 %f_tmp, {src};"));
        body.push(format!("@%p_in add.f32 {dst}, {dst}, %f_tmp;"));
    }
}

/// `1 / ln(2)` (`std::f32::consts::LOG2_E`) as a PTX single-precision hex literal (`0x3FB8AA3B`).
pub(super) const LOG2_E_F32_HEX: &str = "0f3FB8AA3B";

/// Inclusive downward Hillis-Steele warp prefix scan of `reg` over aligned sub-warps of
/// `subwarp_size` lanes (`lane_reg` holds `0..subwarp_size`).
pub(super) fn emit_warp_scan_down_f32(
    body: &mut Vec<String>,
    reg: &str,
    tmp: &str,
    lane_reg: &str,
    subwarp_size: u32,
) {
    let mut delta = 1u32;
    while delta < subwarp_size {
        body.push(format!("mov.b32 %b_shfl_in, {reg};"));
        body.push(format!("shfl.sync.down.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
        body.push(format!("mov.b32 {tmp}, %b_shfl_out;"));
        body.push(format!("setp.lt.u32 %p_in, {lane_reg}, {};", subwarp_size - delta));
        body.push(format!("@%p_in add.f32 {reg}, {reg}, {tmp};"));
        delta *= 2;
    }
}

/// Exclusive shift down by 1 within an aligned `subwarp_size`-lane sub-warp (`lane_reg == subwarp_size - 1` gets `0.0`).
pub(super) fn emit_warp_shift_down1_f32(
    body: &mut Vec<String>,
    src: &str,
    dst: &str,
    lane_reg: &str,
    subwarp_size: u32,
) {
    body.push(format!("mov.b32 %b_shfl_in, {src};"));
    body.push("shfl.sync.down.b32 %b_shfl_out, %b_shfl_in, 1, 31, 0xffffffff;".into());
    body.push(format!("mov.b32 {dst}, %b_shfl_out;"));
    body.push(format!("setp.eq.u32 %p_in, {lane_reg}, {};", subwarp_size - 1));
    body.push(format!("@%p_in mov.f32 {dst}, 0f00000000;"));
}

/// Zero-subtraction pair span sums `span(col, q_row) = sum_{u in (col, q_row]} s[u]` for one
/// 8-column MMA group `g` (`col0 = dc_reg`, `col1 = dc_reg + 1`, walked `g = 7..=0` across 4
/// `clane`s): reads base-2 steps `s[0..64]` at `g_addr`, writes `span(col0, q_row)` to `out0`,
/// `span(col1, q_row)` to `out1`, and accumulates the group's masked sum into `run_reg`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_span_group_4_f32(
    body: &mut Vec<String>,
    g_addr: &str,
    q_row: &str,
    dc_reg: &str,
    run_reg: &str,
    out0: &str,
    out1: &str,
    scratch_pair: &str,
    update_run: bool,
) {
    body.push(format!("mad.lo.u32 %r_saddr, {dc_reg}, 4, {g_addr};"));
    body.push(format!("ld.shared.v2.f32 {{{out0}, {out1}}}, [%r_saddr];"));
    body.push(format!("setp.le.u32 %p_in, {dc_reg}, {q_row};"));
    body.push(format!("@!%p_in mov.f32 {out0}, 0f00000000;"));
    body.push(format!("add.u32 %r_idx, {dc_reg}, 1;"));
    body.push(format!("setp.le.u32 %p_in, %r_idx, {q_row};"));
    body.push(format!("@!%p_in mov.f32 {out1}, 0f00000000;"));
    body.push(format!("add.f32 {scratch_pair}, {out0}, {out1};"));
    emit_warp_scan_down_f32(body, scratch_pair, "%f_tmp", "%r_clane", 4);
    emit_warp_shift_down1_f32(body, scratch_pair, out0, "%r_clane", 4);
    body.push(format!("add.f32 {out0}, {run_reg}, {out0};"));
    body.push(format!("add.f32 %f_tmp, {out0}, {out1};"));
    body.push(format!("mov.f32 {out1}, {out0};"));
    body.push(format!("mov.f32 {out0}, %f_tmp;"));
    if update_run {
        body.push("and.b32 %r_idx, %r_lane, 0xfffffffc;".into());
        body.push(format!("mov.b32 %b_shfl_in, {scratch_pair};"));
        body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, %r_idx, 31, 0xffffffff;".into());
        body.push("mov.b32 %f_tmp, %b_shfl_out;".into());
        body.push(format!("add.f32 {run_reg}, {run_reg}, %f_tmp;"));
    }
}

/// Zero-subtraction pair span sums `span(lc + k, q_row) = sum_{u in (lc + k, q_row]} s[u]` for
/// `k in 0..4` across a 16-lane row sub-warp (`%r_lane & 15`, 16 quads = 64 columns), reading
/// base-2 steps `s[0..64]` from `g_addr`.
pub(super) fn emit_span_quad_16_f32(
    body: &mut Vec<String>,
    g_addr: &str,
    q_row: &str,
    lc_reg: &str,
    out: [&str; 4],
    scratch: &str,
) {
    body.push(format!("mad.lo.u32 %r_saddr, {lc_reg}, 4, {g_addr};"));
    body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr];", out.join(", ")));
    for (i, reg) in out.iter().enumerate() {
        if i == 0 {
            body.push(format!("setp.le.u32 %p_in, {lc_reg}, {q_row};"));
        } else {
            body.push(format!("add.u32 %r_idx, {lc_reg}, {i};"));
            body.push(format!("setp.le.u32 %p_in, %r_idx, {q_row};"));
        }
        body.push(format!("@!%p_in mov.f32 {reg}, 0f00000000;"));
    }
    body.push(format!("add.f32 {scratch}, {}, {};", out[0], out[1]));
    body.push(format!("add.f32 %f_tmp, {}, {};", out[2], out[3]));
    body.push(format!("add.f32 {scratch}, {scratch}, %f_tmp;"));
    body.push("and.b32 %r_soff, %r_lane, 15;".into());
    emit_warp_scan_down_f32(body, scratch, "%f_tmp", "%r_soff", 16);
    emit_warp_shift_down1_f32(body, scratch, scratch, "%r_soff", 16);
    body.push(format!("add.f32 %f_tmp, {scratch}, {};", out[3]));
    body.push(format!("mov.f32 {}, {scratch};", out[3]));
    body.push(format!("add.f32 {scratch}, %f_tmp, {};", out[2]));
    body.push(format!("mov.f32 {}, %f_tmp;", out[2]));
    body.push(format!("add.f32 %f_tmp, {scratch}, {};", out[1]));
    body.push(format!("mov.f32 {}, {scratch};", out[1]));
    body.push(format!("mov.f32 {}, %f_tmp;", out[0]));
}

/// Computes in-register 64-element inclusive prefix sums `(p_lo, p_hi)`, exclusive reverse suffix
/// sums `(s_lo, s_hi)`, and whole-chunk `total` across one 32-lane warp from base-2 steps `s[0..64]`
/// at `g_addr` with zero extra SMEM and zero CTA barriers.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_warp_prefix_suffix_64_f32(
    body: &mut Vec<String>,
    g_addr: &str,
    p_lo: &str,
    p_hi: &str,
    s_lo: &str,
    s_hi: &str,
    total: &str,
    scratch_top: &str,
) {
    body.push("shl.b32 %r_soff, %r_lane, 2;".into());
    body.push(format!("add.u32 %r_saddr, {g_addr}, %r_soff;"));
    body.push(format!("ld.shared.f32 {p_lo}, [%r_saddr];"));
    body.push(format!("ld.shared.f32 {p_hi}, [%r_saddr + 128];"));
    body.push(format!("mov.f32 {s_lo}, {p_lo};"));
    body.push(format!("mov.f32 {s_hi}, {p_hi};"));
    emit_warp_scan_up_f32(body, p_lo, "%f_tmp", "%r_lane", 16);
    emit_warp_scan_up_f32(body, p_hi, "%f_tmp", "%r_lane", 16);
    body.push(format!("mov.b32 %b_shfl_in, {p_lo};"));
    body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 31, 31, 0xffffffff;".into());
    body.push("mov.b32 %f_tmp, %b_shfl_out;".into());
    body.push(format!("add.f32 {p_hi}, {p_hi}, %f_tmp;"));
    body.push(format!("mov.b32 %b_shfl_in, {p_hi};"));
    body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 31, 31, 0xffffffff;".into());
    body.push(format!("mov.b32 {total}, %b_shfl_out;"));
    emit_warp_scan_down_f32(body, s_hi, "%f_tmp", "%r_lane", 32);
    body.push(format!("mov.b32 %b_shfl_in, {s_hi};"));
    body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 0, 31, 0xffffffff;".into());
    body.push(format!("mov.b32 {scratch_top}, %b_shfl_out;"));
    emit_warp_shift_down1_f32(body, s_hi, s_hi, "%r_lane", 32);
    emit_warp_scan_down_f32(body, s_lo, "%f_tmp", "%r_lane", 32);
    emit_warp_shift_down1_f32(body, s_lo, s_lo, "%r_lane", 32);
    body.push(format!("add.f32 {s_lo}, {s_lo}, {scratch_top};"));
}

/// Reads element `row_reg` (`0..64`, uniform across the warp) from warp-distributed 64-element
/// `(lo_reg, hi_reg)` registers into `dst_reg`.
pub(super) fn emit_warp_lookup_64_f32(
    body: &mut Vec<String>,
    row_reg: &str,
    lo_reg: &str,
    hi_reg: &str,
    dst_reg: &str,
) {
    body.push(format!("and.b32 %r_idx, {row_reg}, 31;"));
    body.push(format!("mov.b32 %b_shfl_in, {lo_reg};"));
    body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, %r_idx, 31, 0xffffffff;".into());
    body.push(format!("mov.b32 {dst_reg}, %b_shfl_out;"));
    body.push(format!("mov.b32 %b_shfl_in, {hi_reg};"));
    body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, %r_idx, 31, 0xffffffff;".into());
    body.push("mov.b32 %f_tmp, %b_shfl_out;".into());
    body.push(format!("setp.ge.u32 %p_in, {row_reg}, 32;"));
    body.push(format!("@%p_in mov.f32 {dst_reg}, %f_tmp;"));
}

/// Direction of a 64-element zero-subtraction scan within warp 0 (`emit_warp_scan_64_f32`).
#[derive(Clone, Copy)]
pub(super) enum ScanDir {
    ForwardIncl,
    ForwardExcl,
    ReverseIncl,
    ReverseExcl,
}

/// Loads 64 FP32 step exponents at `g_addr + g_off` into `(lo_reg, hi_reg)` across warp 0
/// (`%r_lane = 0..31` owns rows `lane` and `lane + 32`), optionally zeroing mid-chunk document-start
/// steps in registers and SMEM in place with ZERO CTA barriers.
pub(super) fn emit_warp_load_steps_64_f32(
    body: &mut Vec<String>,
    (g_addr, g_off): (&str, u32),
    zero_resets: bool,
    lo_reg: &str,
    hi_reg: &str,
) {
    body.push("shl.b32 %r_soff, %r_lane, 2;".into());
    body.push(format!("add.u32 %r_saddr, {g_addr}, %r_soff;"));
    if g_off > 0 {
        body.push(format!("add.u32 %r_saddr, %r_saddr, {g_off};"));
    }
    body.push(format!("ld.shared.f32 {lo_reg}, [%r_saddr];"));
    body.push(format!("ld.shared.f32 {hi_reg}, [%r_saddr + 128];"));
    if zero_resets {
        body.push("shr.u64 %rd_sd0, %rd_cstarts, %r_lane;".into());
        body.push("and.b64 %rd_sd0, %rd_sd0, 1;".into());
        body.push("setp.ne.u64 %p_doc, %rd_sd0, 0;".into());
        body.push(format!("@%p_doc mov.f32 {lo_reg}, 0f00000000;"));
        body.push(format!("@%p_doc st.shared.f32 [%r_saddr], {lo_reg};"));
        body.push("shr.u64 %rd_sd0, %rd_cstarts, 32;".into());
        body.push("shr.u64 %rd_sd0, %rd_sd0, %r_lane;".into());
        body.push("and.b64 %rd_sd0, %rd_sd0, 1;".into());
        body.push("setp.ne.u64 %p_doc, %rd_sd0, 0;".into());
        body.push(format!("@%p_doc mov.f32 {hi_reg}, 0f00000000;"));
        body.push(format!("@%p_doc st.shared.f32 [%r_saddr + 128], {hi_reg};"));
    }
}

/// Single-warp (`warp == 0`, threads `0..31`) zero-subtraction 64-element FP32 scan over
/// `(lo_reg = [0..31], hi_reg = [32..63])` with ZERO CTA barriers.
pub(super) fn emit_warp_scan_64_f32(
    body: &mut Vec<String>,
    dir: ScanDir,
    lo_reg: &str,
    hi_reg: &str,
    carry_reg: &str,
) {
    match dir {
        ScanDir::ForwardIncl | ScanDir::ForwardExcl => {
            emit_warp_scan_up_f32(body, lo_reg, "%f_tmp", "%r_lane", 16);
            emit_warp_scan_up_f32(body, hi_reg, "%f_tmp", "%r_lane", 16);
            body.push(format!("mov.b32 %b_shfl_in, {lo_reg};"));
            body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 31, 31, 0xffffffff;".into());
            body.push(format!("mov.b32 {carry_reg}, %b_shfl_out;"));
            if matches!(dir, ScanDir::ForwardExcl) {
                emit_warp_shift_up1_f32(body, lo_reg, lo_reg, "%r_lane");
                emit_warp_shift_up1_f32(body, hi_reg, hi_reg, "%r_lane");
            }
            body.push(format!("add.f32 {hi_reg}, {hi_reg}, {carry_reg};"));
        }
        ScanDir::ReverseIncl | ScanDir::ReverseExcl => {
            debug_assert_ne!(
                carry_reg, "%f_tmp",
                "carry_reg must be distinct from %f_tmp so reverse lower-half scan cannot clobber the cross-half carry"
            );
            emit_warp_scan_down_f32(body, hi_reg, "%f_tmp", "%r_lane", 32);
            body.push(format!("mov.b32 %b_shfl_in, {hi_reg};"));
            body.push("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 0, 31, 0xffffffff;".into());
            body.push(format!("mov.b32 {carry_reg}, %b_shfl_out;"));
            if matches!(dir, ScanDir::ReverseExcl) {
                emit_warp_shift_down1_f32(body, hi_reg, hi_reg, "%r_lane", 32);
            }
            emit_warp_scan_down_f32(body, lo_reg, "%f_tmp", "%r_lane", 32);
            if matches!(dir, ScanDir::ReverseExcl) {
                emit_warp_shift_down1_f32(body, lo_reg, lo_reg, "%r_lane", 32);
            }
            body.push(format!("add.f32 {lo_reg}, {lo_reg}, {carry_reg};"));
        }
    }
}

/// A normalized head's inverse length, into `dst`. The accurate form rounds the root and division separately.
pub(super) fn emit_inverse_norm(body: &mut Vec<String>, dst: &str, total: &str, eps_bits: u32, accurate: bool) {
    body.push(format!("add.f32 {dst}, {total}, 0f{eps_bits:08x};"));
    if accurate {
        body.push(format!("sqrt.rn.f32 {dst}, {dst};"));
        body.push(format!("div.rn.f32 {dst}, 0f3f800000, {dst};"));
    } else if f32::from_bits(eps_bits) >= f32::MIN_POSITIVE {
        // A normal positive epsilon bounds the sum of squares away from the subnormal range.
        body.push(format!("rsqrt.approx.ftz.f32 {dst}, {dst};"));
    } else {
        body.push(format!("rsqrt.approx.f32 {dst}, {dst};"));
    }
}

/// The words a load's 16-bit elements land in before they widen (`emit_lanes_load`): two elements a word.
pub(super) const TRANSFER: [&str; 4] = ["%b_v0", "%b_v1", "%b_v2", "%b_v3"];

/// Loads `dsts.len()` (1, 2, 4 or 8) adjacent `dtype` elements at `%rd_ptr` into fp32 `dsts` where `pred` holds,
/// zero where it does not, in one transfer (or two 16-byte transfers for 8 fp32 elements).
pub(super) fn emit_lanes_load(body: &mut Vec<String>, dsts: &[String], dtype: ReductionIoDType, pred: &str) {
    emit_lanes_fetch(body, &TRANSFER, dsts, dtype, pred);
    emit_lanes_widen(body, &TRANSFER, dsts, dtype);
}

/// Issues a 16-bit packed transfer of `count` elements (1, 2, 4, or 8) at `[%rd_ptr]` directly
/// into `words` (two elements per `.b32` word, zeroed where `pred` does not hold).
pub(super) fn emit_packed_lanes_fetch(body: &mut Vec<String>, words: &[&str], count: usize, pred: &str) {
    let held = &words[..count.div_ceil(2)];
    for word in held {
        body.push(format!("mov.b32 {word}, 0;"));
    }
    match held {
        [word] if count == 1 => {
            body.push(format!("@{pred} ld.global.b16 %h0, [%rd_ptr];"));
            body.push(format!("@{pred} mov.b32 {word}, {{%h0, %h0}};"));
        }
        [word] => body.push(format!("@{pred} ld.global.b32 {word}, [%rd_ptr];")),
        _ => body.push(format!("@{pred} ld.global.v{}.b32 {{{}}}, [%rd_ptr];", held.len(), held.join(", "))),
    }
}

/// Issues `emit_lanes_load`'s transfer without waiting on it: fp32 elements straight into `dsts`, 16-bit ones into
/// `words` (two a word, zero where `pred` does not hold), which `emit_lanes_widen` turns into `dsts` where they are
/// first read. Work issued between the two hides the transfer's latency; the words stay untouched until then.
pub(super) fn emit_lanes_fetch(
    body: &mut Vec<String>,
    words: &[&str],
    dsts: &[String],
    dtype: ReductionIoDType,
    pred: &str,
) {
    if dtype == ReductionIoDType::F32 {
        for dst in dsts {
            body.push(format!("mov.f32 {dst}, 0f00000000;"));
        }
        match dsts.len() {
            1 => body.push(format!("@{pred} ld.global.f32 {}, [%rd_ptr];", dsts[0])),
            2 => body.push(format!("@{pred} ld.global.v2.f32 {{{}, {}}}, [%rd_ptr];", dsts[0], dsts[1])),
            4 => body.push(format!(
                "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                dsts[0], dsts[1], dsts[2], dsts[3]
            )),
            _ => {
                body.push(format!(
                    "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                    dsts[0], dsts[1], dsts[2], dsts[3]
                ));
                body.push(format!(
                    "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr + 16];",
                    dsts[4], dsts[5], dsts[6], dsts[7]
                ));
            }
        }
        return;
    }
    emit_packed_lanes_fetch(body, words, dsts.len(), pred);
}

/// `dsts`, the fp32 values of the elements `emit_lanes_fetch` moved into `words`: a 16-bit word's two widened, an
/// fp32 transfer's already in place.
pub(super) fn emit_lanes_widen(body: &mut Vec<String>, words: &[&str], dsts: &[String], dtype: ReductionIoDType) {
    if dtype == ReductionIoDType::F32 {
        return;
    }
    for (word, pair) in words.iter().zip(dsts.chunks(2)) {
        emit_widened(body, word, &pair[0], pair.get(1), dtype);
    }
}

/// The fp32 values of a word of two 16-bit `dtype` elements, the low into `low` and the high into `high`
/// where given.
pub(super) fn emit_widened(body: &mut Vec<String>, word: &str, low: &str, high: Option<&String>, dtype: ReductionIoDType) {
    if dtype == ReductionIoDType::Bf16 {
        body.push(format!("shl.b32 %b_t, {word}, 16;"));
        body.push(format!("mov.b32 {low}, %b_t;"));
        if let Some(high) = high {
            body.push(format!("and.b32 %b_t, {word}, 0xffff0000;"));
            body.push(format!("mov.b32 {high}, %b_t;"));
        }
    } else {
        body.push(format!("mov.b32 {{%h0, %h1}}, {word};"));
        body.push(format!("cvt.f32.f16 {low}, %h0;"));
        if let Some(high) = high {
            body.push(format!("cvt.f32.f16 {high}, %h1;"));
        }
    }
}

/// Stores fp32 `srcs` (1, 2, 4 or 8) as adjacent `dtype` elements at `%rd_ptr` where `pred` holds, in one
/// transfer (or two 16-byte transfers for 8 fp32 elements), each rounded once to nearest.
pub(super) fn emit_lanes_store(body: &mut Vec<String>, srcs: &[String], dtype: ReductionIoDType, pred: &str) {
    let (narrow, pair) = match dtype {
        ReductionIoDType::F32 => {
            match srcs.len() {
                1 => body.push(format!("@{pred} st.global.f32 [%rd_ptr], {};", srcs[0])),
                2 => body.push(format!("@{pred} st.global.v2.f32 [%rd_ptr], {{{}, {}}};", srcs[0], srcs[1])),
                4 => body.push(format!(
                    "@{pred} st.global.v4.f32 [%rd_ptr], {{{}, {}, {}, {}}};",
                    srcs[0], srcs[1], srcs[2], srcs[3]
                )),
                _ => {
                    body.push(format!(
                        "@{pred} st.global.v4.f32 [%rd_ptr], {{{}, {}, {}, {}}};",
                        srcs[0], srcs[1], srcs[2], srcs[3]
                    ));
                    body.push(format!(
                        "@{pred} st.global.v4.f32 [%rd_ptr + 16], {{{}, {}, {}, {}}};",
                        srcs[4], srcs[5], srcs[6], srcs[7]
                    ));
                }
            }
            return;
        }
        ReductionIoDType::Bf16 => ("bf16", "bf16x2"),
        ReductionIoDType::F16 => ("f16", "f16x2"),
    };
    match srcs.len() {
        1 => {
            body.push(format!("cvt.rn.{narrow}.f32 %h0, {};", srcs[0]));
            body.push(format!("@{pred} st.global.b16 [%rd_ptr], %h0;"));
        }
        2 => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("@{pred} st.global.b32 [%rd_ptr], %b_v0;"));
        }
        4 => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v1, {}, {};", srcs[3], srcs[2]));
            body.push(format!("@{pred} st.global.v2.b32 [%rd_ptr], {{%b_v0, %b_v1}};"));
        }
        _ => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v1, {}, {};", srcs[3], srcs[2]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v2, {}, {};", srcs[5], srcs[4]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v3, {}, {};", srcs[7], srcs[6]));
            body.push(format!("@{pred} st.global.v4.b32 [%rd_ptr], {{%b_v0, %b_v1, %b_v2, %b_v3}};"));
        }
    }
}

/// `%rd_el`: element index `(%rd_row + tk) * stride + channel` for the first token of a turn.
pub(super) fn emit_turn_base_el(body: &mut Vec<String>, tk: &str, stride: u32, channel: &str) {
    body.push(format!("cvt.u64.u32 %rd_el, {tk};"));
    body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
    body.push(format!("mad.lo.u64 %rd_el, %rd_el, {stride}, {channel};"));
}

/// `%rd_ptr`: byte address `base + %rd_el * eb`.
pub(super) fn emit_el_ptr(body: &mut Vec<String>, base: &str, eb: u32) {
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, {base};"));
}

/// `%rd_ptr`: a `[B, T, stride]` tensor's element at the program's row (`%rd_row`, `b T`), token `t` (a u32
/// register) and `channel` (a u64 register), of `eb` bytes.
pub(super) fn emit_token_ptr(body: &mut Vec<String>, base: &str, t: &str, stride: u32, channel: &str, eb: u32) {
    emit_turn_base_el(body, t, stride, channel);
    emit_el_ptr(body, base, eb);
}

/// `%rd_ptr`: a `[B, T]` S32 mask's element at the program's row and token `t` (a u32 register).
pub(super) fn emit_mask_ptr(body: &mut Vec<String>, base: &str, t: &str) {
    body.push(format!("cvt.u64.u32 %rd_el, {t};"));
    body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, 4, {base};"));
}

/// A walk's per-channel register names, `{prefix}{v}_{index}` each of `vec` channels and `count` indices.
pub(super) fn lane_names(prefix: &str, vec: u32, count: u32) -> Vec<Vec<String>> {
    (0..vec).map(|v| (0..count).map(|i| format!("{prefix}{v}_{i}")).collect()).collect()
}

/// The `index`th name of each channel's (`lane_names`), a transfer's registers.
pub(super) fn at(names: &[Vec<String>], index: usize) -> Vec<String> {
    names.iter().map(|lane| lane[index].clone()).collect()
}

/// A lane kernel's register declarations: its own beside the transfers' 16-bit and word temporaries.
pub(super) fn lane_registers(pred: Vec<String>, u32_: Vec<String>, u64_: Vec<String>, f32_: Vec<String>) -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: pred },
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_v0", "%b_v1", "%b_v2", "%b_v3", "%b_t", "%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::Named { ty: PtxType::U32, names: u32_ },
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_ },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_ },
    ]
}

/// The thread's fp32 lanes `regs` stored to (`store`) or loaded from the scratch at `ptr`, in one transfer and
/// unguarded: a lane past the piece's last channel (zero) as much as a live one, so the program's stores cover
/// its rows whole.
pub(super) fn emit_scratch_lanes(body: &mut Vec<String>, store: bool, ptr: &str, regs: &[String]) {
    let (width, list) = match regs.len() {
        1 => (String::new(), regs[0].clone()),
        n => (format!(".v{n}"), format!("{{{}}}", regs.join(", "))),
    };
    if store {
        body.push(format!("st.global{width}.f32 [{ptr}], {list};"));
    } else {
        body.push(format!("ld.global{width}.f32 {list}, [{ptr}];"));
    }
}

/// A lane kernel's launch facts: its products' dtype, its threads, its shared memory and whether it waits on the
/// launch before (PDL).
#[derive(Debug, Clone, Copy)]
pub(super) struct LaneLaunch {
    pub(super) dtype: MmaDType,
    pub(super) threads: u32,
    pub(super) smem_bytes: u32,
    pub(super) uses_pdl: bool,
}

/// Builder for plain lane-kernel `PtxParam` lists and `FormalKernelAbi` tables.
#[derive(Default)]
pub(super) struct LaneAbiBuilder {
    pub(super) params: Vec<PtxParam>,
    pub(super) param_roles: Vec<FormalParamRole>,
    pub(super) scalar_rules: Vec<ScalarParamRule>,
    pub(super) arg_specs: Vec<FormalBufferSpec>,
    pub(super) ret_specs: Vec<FormalBufferSpec>,
    pub(super) allowed_aliases: Vec<AliasRule>,
}

impl LaneAbiBuilder {
    pub(super) fn arg(&mut self, name: &str, buf: FormalBufferSpec) -> u8 {
        let idx = self.arg_specs.len() as u8;
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        self.param_roles.push(FormalParamRole::DeviceArg(idx));
        self.scalar_rules.push(ScalarParamRule::Any);
        self.arg_specs.push(buf);
        idx
    }

    pub(super) fn ret(&mut self, name: &str, buf: FormalBufferSpec) -> u8 {
        let idx = self.ret_specs.len() as u8;
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        self.param_roles.push(FormalParamRole::DeviceRet(idx));
        self.scalar_rules.push(ScalarParamRule::Any);
        self.ret_specs.push(buf);
        idx
    }

    pub(super) fn scalar_u32(&mut self, name: &str, rule: ScalarParamRule) {
        self.params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        self.param_roles.push(FormalParamRole::ScalarU32);
        self.scalar_rules.push(rule);
    }

    pub(super) fn finish(
        self,
        threads: u32,
        grid_rules: [GridDimRule; 3],
        smem_bytes: u32,
    ) -> (Vec<PtxParam>, FormalKernelAbi) {
        let abi = FormalKernelAbi {
            param_roles: self.param_roles,
            scalar_rules: self.scalar_rules,
            arg_specs: self.arg_specs,
            ret_specs: self.ret_specs,
            scratch_specs: Vec::new(),
            allowed_aliases: self.allowed_aliases,
            zeroed_ret_indices: Vec::new(),
            required_block: [threads, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules,
            smem_bytes,
            subbyte_fp4: false,
            tma_expectations: Vec::new(),
            starts: Default::default(),
            ptx_blake3: [0u8; 32],
        };
        (self.params, abi)
    }
}

/// Legalizes a lane kernel of `launch`: its plan, no PTX emitted (`finalize_planned_recurrence_kernel` certifies
/// its body). It issues no product: its ISA request is the smallest tile's.
pub(super) fn plan_lane_kernel(
    target_sm: TargetSm,
    facts: NvidiaTargetFacts,
    launch: LaneLaunch,
    kernel_name: String,
    params: Vec<PtxParam>,
    formal_abi: FormalKernelAbi,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    let legalize_req = IsaRequest {
        target_sm,
        mma_dtype: launch.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: launch.smem_bytes,
        tmem_columns: 0,
        threads_per_block: launch.threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: launch.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm,
        isa_plan,
        launch_plan: None,
        tmem_columns: 0,
        threads_per_block: launch.threads,
        formal_abi,
        kernel_name,
        params,
    })
}
