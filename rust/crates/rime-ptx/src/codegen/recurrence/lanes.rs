//! The lanes of a channel-parallel recurrence kernel (`conv1d`, `walk`): each thread `vec` adjacent channels,
//! moved a token at a time in one transfer, their fp32 values in named registers; and the plan of a kernel that
//! issues no product.

use rime_facts::TargetSm;

use crate::codegen::abi::FormalKernelAbi;
use crate::codegen::ir::{MmaDType, PtxParam, PtxRegDecl, PtxType};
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

/// Direction of a 64-element zero-subtraction scan across warps 0 and 1 (`emit_scan_64_f32`).
#[derive(Clone, Copy)]
pub(super) enum ScanDir {
    ForwardExcl,
    ReverseIncl,
    ReverseExcl,
}

/// Zero-subtraction 64-element FP32 scan across threads `0..63` (warps 0 & 1 of a 128-thread CTA).
///
/// Reads `src_base[src_off + 4 * tid]` for `tid < 64`, places the scanned value in `dst_reg` on
/// threads `0..63` (`0.0` on `64..127`), and uses 4 bytes at `(carry_base, carry_off)` across one
/// CTA `bar.sync 0`. All 128 threads must enter uniformly.
pub(super) fn emit_scan_64_f32(
    body: &mut Vec<String>,
    dir: ScanDir,
    (src_base, src_off): (&str, u32),
    (carry_base, carry_off): (&str, u32),
    dst_reg: &str,
) {
    let reverse = !matches!(dir, ScanDir::ForwardExcl);
    let carry = if carry_off == 0 { format!("[{carry_base}]") } else { format!("[{carry_base} + {carry_off}]") };
    body.push("setp.lt.u32 %p_in, %r_tid, 64;".into());
    body.push(format!("mov.f32 {dst_reg}, 0f00000000;"));
    body.push("shl.b32 %r_soff, %r_tid, 2;".into());
    body.push(format!("add.u32 %r_saddr, {src_base}, %r_soff;"));
    let src = if src_off == 0 { "[%r_saddr]".to_string() } else { format!("[%r_saddr + {src_off}]") };
    body.push(format!("@%p_in ld.shared.f32 {dst_reg}, {src};"));
    if reverse {
        for delta in [1u32, 2, 4, 8, 16] {
            body.push(format!("mov.b32 %b_shfl_in, {dst_reg};"));
            body.push(format!("shfl.sync.down.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
            body.push("mov.b32 %f_tmp, %b_shfl_out;".into());
            body.push(format!("setp.lt.u32 %p_in, %r_lane, {};", 32 - delta));
            body.push(format!("@%p_in add.f32 {dst_reg}, {dst_reg}, %f_tmp;"));
        }
    } else {
        emit_warp_scan_up_f32(body, dst_reg, "%f_tmp", "%r_lane", 16);
    }
    let writer_tid = if reverse { 32 } else { 31 };
    body.push(format!("setp.eq.u32 %p_in, %r_tid, {writer_tid};"));
    body.push(format!("@%p_in st.shared.f32 {carry}, {dst_reg};"));
    match dir {
        ScanDir::ForwardExcl => emit_warp_shift_up1_f32(body, dst_reg, dst_reg, "%r_lane"),
        ScanDir::ReverseExcl => {
            body.push(format!("mov.b32 %b_shfl_in, {dst_reg};"));
            body.push("shfl.sync.down.b32 %b_shfl_out, %b_shfl_in, 1, 31, 0xffffffff;".into());
            body.push(format!("mov.b32 {dst_reg}, %b_shfl_out;"));
            body.push("setp.eq.u32 %p_in, %r_lane, 31;".into());
            body.push(format!("@%p_in mov.f32 {dst_reg}, 0f00000000;"));
        }
        ScanDir::ReverseIncl => {}
    }
    body.push("bar.sync 0;".into());
    let receiver_warp = if reverse { 0 } else { 1 };
    body.push(format!("setp.eq.u32 %p_in, %r_warp, {receiver_warp};"));
    body.push(format!("@%p_in ld.shared.f32 %f_tmp, {carry};"));
    body.push(format!("@%p_in add.f32 {dst_reg}, {dst_reg}, %f_tmp;"));
}

/// A normalized head's inverse length, in `%f_inv`. The accurate form rounds the root and division separately.
pub(super) fn emit_inverse_norm(body: &mut Vec<String>, total: &str, eps_bits: u32, accurate: bool) {
    body.push(format!("add.f32 %f_inv, {total}, 0f{eps_bits:08x};"));
    if accurate {
        body.push("sqrt.rn.f32 %f_inv, %f_inv;".into());
        body.push("div.rn.f32 %f_inv, 0f3f800000, %f_inv;".into());
    } else if f32::from_bits(eps_bits) >= f32::MIN_POSITIVE {
        // A normal positive epsilon bounds the sum of squares away from the subnormal range.
        body.push("rsqrt.approx.ftz.f32 %f_inv, %f_inv;".into());
    } else {
        body.push("rsqrt.approx.f32 %f_inv, %f_inv;".into());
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
    let held = &words[..dsts.len().div_ceil(2)];
    for word in held {
        body.push(format!("mov.b32 {word}, 0;"));
    }
    match held {
        [word] if dsts.len() == 1 => {
            body.push(format!("@{pred} ld.global.b16 %h0, [%rd_ptr];"));
            body.push(format!("@{pred} mov.b32 {word}, {{%h0, %h0}};"));
        }
        [word] => body.push(format!("@{pred} ld.global.b32 {word}, [%rd_ptr];")),
        _ => body.push(format!("@{pred} ld.global.v{}.b32 {{{}}}, [%rd_ptr];", held.len(), held.join(", "))),
    }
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
