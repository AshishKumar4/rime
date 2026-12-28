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

/// Issues raw global transfer(s) of `dsts.len()` (1, 2, 4 or 8) adjacent `dtype` elements at `%rd_ptr`
/// without widening: directly into `dsts` for F32, or into `raw[0..vec/2]` for 16-bit types so callers
/// can overlap HBM latency with independent ALU before calling `emit_lanes_unpack_raw`.
pub(super) fn emit_lanes_fetch_raw(
    body: &mut Vec<String>,
    raw: &[&str],
    dsts: &[String],
    dtype: ReductionIoDType,
    pred: &str,
) {
    match (dtype, dsts.len()) {
        (ReductionIoDType::F32, 1) => {
            body.push(format!("mov.f32 {}, 0f00000000;", dsts[0]));
            body.push(format!("@{pred} ld.global.f32 {}, [%rd_ptr];", dsts[0]));
        }
        (ReductionIoDType::F32, 2) => {
            for dst in dsts {
                body.push(format!("mov.f32 {dst}, 0f00000000;"));
            }
            body.push(format!("@{pred} ld.global.v2.f32 {{{}, {}}}, [%rd_ptr];", dsts[0], dsts[1]));
        }
        (ReductionIoDType::F32, 4) => {
            for dst in dsts {
                body.push(format!("mov.f32 {dst}, 0f00000000;"));
            }
            body.push(format!(
                "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                dsts[0], dsts[1], dsts[2], dsts[3]
            ));
        }
        (ReductionIoDType::F32, _) => {
            for dst in dsts {
                body.push(format!("mov.f32 {dst}, 0f00000000;"));
            }
            body.push(format!(
                "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                dsts[0], dsts[1], dsts[2], dsts[3]
            ));
            body.push(format!(
                "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr + 16];",
                dsts[4], dsts[5], dsts[6], dsts[7]
            ));
        }
        (_, 1) => {
            body.push(format!("mov.b32 {}, 0;", raw[0]));
            body.push(format!("@{pred} ld.global.b16 %h0, [%rd_ptr];"));
            body.push(format!("@{pred} mov.b32 {}, {{%h0, %h0}};", raw[0]));
        }
        (_, 2) => {
            body.push(format!("mov.b32 {}, 0;", raw[0]));
            body.push(format!("@{pred} ld.global.b32 {}, [%rd_ptr];", raw[0]));
        }
        (_, 4) => {
            body.push(format!("mov.b32 {}, 0; mov.b32 {}, 0;", raw[0], raw[1]));
            body.push(format!("@{pred} ld.global.v2.b32 {{{}, {}}}, [%rd_ptr];", raw[0], raw[1]));
        }
        _ => {
            body.push(format!(
                "mov.b32 {}, 0; mov.b32 {}, 0; mov.b32 {}, 0; mov.b32 {}, 0;",
                raw[0], raw[1], raw[2], raw[3]
            ));
            body.push(format!(
                "@{pred} ld.global.v4.b32 {{{}, {}, {}, {}}}, [%rd_ptr];",
                raw[0], raw[1], raw[2], raw[3]
            ));
        }
    }
}

/// Unpacks raw registers populated by `emit_lanes_fetch_raw` into fp32 `dsts` (no-op for F32).
pub(super) fn emit_lanes_unpack_raw(body: &mut Vec<String>, raw: &[&str], dsts: &[String], dtype: ReductionIoDType) {
    if dtype == ReductionIoDType::F32 {
        return;
    }
    match dsts.len() {
        1 => emit_widened(body, raw[0], &dsts[0], None, dtype),
        2 => emit_widened(body, raw[0], &dsts[0], Some(&dsts[1]), dtype),
        4 => {
            emit_widened(body, raw[0], &dsts[0], Some(&dsts[1]), dtype);
            emit_widened(body, raw[1], &dsts[2], Some(&dsts[3]), dtype);
        }
        _ => {
            emit_widened(body, raw[0], &dsts[0], Some(&dsts[1]), dtype);
            emit_widened(body, raw[1], &dsts[2], Some(&dsts[3]), dtype);
            emit_widened(body, raw[2], &dsts[4], Some(&dsts[5]), dtype);
            emit_widened(body, raw[3], &dsts[6], Some(&dsts[7]), dtype);
        }
    }
}

/// Loads `dsts.len()` (1, 2, 4 or 8) adjacent `dtype` elements at `%rd_ptr` into fp32 `dsts` where `pred` holds,
/// zero where it does not, in one transfer (or two 16-byte transfers for 8 fp32 elements).
pub(super) fn emit_lanes_load(body: &mut Vec<String>, dsts: &[String], dtype: ReductionIoDType, pred: &str) {
    const RAW: [&str; 4] = ["%b_v0", "%b_v1", "%b_v2", "%b_v3"];
    emit_lanes_fetch_raw(body, &RAW, dsts, dtype, pred);
    emit_lanes_unpack_raw(body, &RAW, dsts, dtype);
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

/// `%rd_ptr`: a `[B, T, stride]` tensor's element at the program's row (`%rd_row`, `b T`), token `t` (a u32
/// register) and `channel` (a u64 register), of `eb` bytes.
pub(super) fn emit_token_ptr(body: &mut Vec<String>, base: &str, t: &str, stride: u32, channel: &str, eb: u32) {
    body.push(format!("cvt.u64.u32 %rd_el, {t};"));
    body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
    body.push(format!("mad.lo.u64 %rd_el, %rd_el, {stride}, {channel};"));
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, {base};"));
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
