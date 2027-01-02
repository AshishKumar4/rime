//! Shared low-level PTX primitives for the Stage 4 `rows` family and `reduction.rs`.
//!
//! Single source of truth for 128-bit vectorized loads/stores (`v4.u32` / `v4.f32`), scalar
//! non-power-of-2 tail loads/stores, exact cast-site rounding, fast-vs-accurate activations,
//! warp/half-warp/CTA reductions, Blackwell 128×4 scale-tile addressing, and kernel finalization.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule, ScalarParamRule,
};
use crate::codegen::certify::{EmitError, certify_kernel_turning};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxRegDecl};
use crate::codegen::legalize::{
    IsaLegalityError, IsaRequest, LegalizedIsaPlan, NvidiaTargetFacts,
    legalize_nvidia_request_with_facts,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{GateActivation, RowSpecError};
use crate::codegen::tma::BufferDType;

/// Maps `ReductionIoDType` to canonical ABI `BufferDType`.
pub const fn io_to_buffer_dtype(io: ReductionIoDType) -> BufferDType {
    match io {
        ReductionIoDType::F32 => BufferDType::F32,
        ReductionIoDType::Bf16 => BufferDType::Bf16,
        ReductionIoDType::F16 => BufferDType::F16,
    }
}

/// Scalar load from global memory (`ptr_u64`) into `dst_f32` (uses `%uh0`, `%h0`, `%r_cvt`).
pub fn emit_scalar_load_to_f32(
    body: &mut Vec<String>,
    dst_f32: &str,
    ptr_u64: &str,
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!("ld.global.f32 {dst_f32}, [{ptr_u64}];"));
        }
        ReductionIoDType::Bf16 => {
            body.push(format!("ld.global.u16 %uh0, [{ptr_u64}];"));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_cvt"), imm(16)]));
            body.emit(Line::scalar(Alu::MovB32, dst_f32, [vreg_op("%r_cvt")]));
        }
        ReductionIoDType::F16 => {
            body.push(format!("ld.global.b16 %h0, [{ptr_u64}];"));
            body.emit(Line::scalar(Alu::CvtF32F16, dst_f32, [vreg_op("%h0")]));
        }
    }
}

/// Scalar store from `src_f32` to global memory (`ptr_u64`) (uses `%h0`).
pub fn emit_scalar_store_from_f32(
    body: &mut Vec<String>,
    ptr_u64: &str,
    src_f32: &str,
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!("st.global.f32 [{ptr_u64}], {src_f32};"));
        }
        ReductionIoDType::Bf16 => {
            body.emit(Line::scalar(Alu::CvtBf16F32, "%h0", [vreg_op(src_f32)]));
            body.push(format!("st.global.b16 [{ptr_u64}], %h0;"));
        }
        ReductionIoDType::F16 => {
            body.emit(Line::scalar(Alu::CvtF16F32, "%h0", [vreg_op(src_f32)]));
            body.push(format!("st.global.b16 [{ptr_u64}], %h0;"));
        }
    }
}

/// Jumps to `unaligned` unless the address `ptr_u64` is a multiple of 16. Overwrites `%r_low` and `%p_low`.
pub(crate) fn emit_branch_unless_vector_aligned(body: &mut Vec<String>, ptr_u64: &str, unaligned: &str) {
    body.push(format!("cvt.u32.u64 %r_low, {ptr_u64};"));
    body.emit(Line::scalar(Alu::AndB32, "%r_low", [vreg_op("%r_low"), imm(15)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_low", [vreg_op("%r_low"), imm(0)]));
    body.emit(Line::guarded("%p_low", false, Typed::Bra { target: unaligned.to_string() }));
}

fn emit_unpack_b32s_to_f32s(
    body: &mut Vec<String>,
    words: &[&str],
    dsts: &[&str],
    io_dtype: ReductionIoDType,
) {
    for (i, &w) in words.iter().enumerate() {
        let lo = dsts[i * 2];
        let hi = dsts[i * 2 + 1];
        match io_dtype {
            ReductionIoDType::Bf16 => {
                body.push(format!("shl.b32 %b_cvt, {w}, 16;"));
                body.emit(Line::scalar(Alu::MovB32, &lo, [vreg_op("%b_cvt")]));
                body.push(format!("and.b32 %b_cvt, {w}, 0xffff0000;"));
                body.emit(Line::scalar(Alu::MovB32, &hi, [vreg_op("%b_cvt")]));
            }
            ReductionIoDType::F16 => {
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: w.to_string().into() }));
                body.emit(Line::scalar(Alu::CvtF32F16, &lo, [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtF32F16, &hi, [vreg_op("%h1")]));
            }
            ReductionIoDType::F32 => unreachable!(),
        }
    }
}

fn emit_pack_f32s_to_b32s(
    body: &mut Vec<String>,
    words: &[&str],
    srcs: &[&str],
    io_dtype: ReductionIoDType,
) {
    for (i, &w) in words.iter().enumerate() {
        let lo = srcs[i * 2];
        let hi = srcs[i * 2 + 1];
        match io_dtype {
            ReductionIoDType::Bf16 => {
                body.push(format!("cvt.rn.bf16.f32 %h0, {lo};"));
                body.push(format!("cvt.rn.bf16.f32 %h1, {hi};"));
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: w.to_string().into(), srcs: vec!["%h0".into(), "%h1".into()] }));
            }
            ReductionIoDType::F16 => {
                body.push(format!("cvt.rn.f16.f32 %h0, {lo};"));
                body.push(format!("cvt.rn.f16.f32 %h1, {hi};"));
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: w.to_string().into(), srcs: vec!["%h0".into(), "%h1".into()] }));
            }
            ReductionIoDType::F32 => unreachable!(),
        }
    }
}

/// 128-bit coalesced global load into `4` (F32) or `8` (BF16/FP16) f32 registers.
/// Caller must ensure `ptr_u64` is 16-byte aligned.
pub fn emit_v4_global_load_to_f32(
    body: &mut Vec<String>,
    dsts: &[&str],
    ptr_u64: &str,
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!(
                "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{ptr_u64}];",
                dsts[0], dsts[1], dsts[2], dsts[3]
            ));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            body.push(format!(
                "ld.global.v4.b32 {{%b_vp0, %b_vp1, %b_vp2, %b_vp3}}, [{ptr_u64}];"
            ));
            emit_unpack_b32s_to_f32s(body, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"], dsts, io_dtype);
        }
    }
}

/// 128-bit coalesced global store from `4` (F32) or `8` (BF16/FP16) f32 registers.
/// Caller must ensure `ptr_u64` is 16-byte aligned.
pub fn emit_v4_global_store_from_f32(
    body: &mut Vec<String>,
    ptr_u64: &str,
    srcs: &[&str],
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!(
                "st.global.v4.f32 [{ptr_u64}], {{{}, {}, {}, {}}};",
                srcs[0], srcs[1], srcs[2], srcs[3]
            ));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            emit_pack_f32s_to_b32s(body, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"], srcs, io_dtype);
            body.push(format!(
                "st.global.v4.b32 [{ptr_u64}], {{%b_vp0, %b_vp1, %b_vp2, %b_vp3}};"
            ));
        }
    }
}

/// 64-bit coalesced global load into `2` (F32) or `4` (BF16/FP16) f32 registers.
/// Caller must ensure `ptr_u64` is 8-byte aligned.
pub fn emit_v2_global_load_to_f32(
    body: &mut Vec<String>,
    dsts: &[&str],
    ptr_u64: &str,
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!("ld.global.v2.f32 {{{}, {}}}, [{ptr_u64}];", dsts[0], dsts[1]));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            body.push(format!("ld.global.v2.b32 {{%b_vp0, %b_vp1}}, [{ptr_u64}];"));
            emit_unpack_b32s_to_f32s(body, &["%b_vp0", "%b_vp1"], dsts, io_dtype);
        }
    }
}

/// 64-bit coalesced global store from `2` (F32) or `4` (BF16/FP16) f32 registers.
/// Caller must ensure `ptr_u64` is 8-byte aligned.
pub fn emit_v2_global_store_from_f32(
    body: &mut Vec<String>,
    ptr_u64: &str,
    srcs: &[&str],
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!("st.global.v2.f32 [{ptr_u64}], {{{}, {}}};", srcs[0], srcs[1]));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            emit_pack_f32s_to_b32s(body, &["%b_vp0", "%b_vp1"], srcs, io_dtype);
            body.push(format!("st.global.v2.b32 [{ptr_u64}], {{%b_vp0, %b_vp1}};"));
        }
    }
}

/// 32-bit coalesced global load of `2` BF16/FP16 elements into `2` f32 registers.
/// Caller must ensure `ptr_u64` is 4-byte aligned.
pub fn emit_b32_global_load_to_f32(
    body: &mut Vec<String>,
    dsts: &[&str],
    ptr_u64: &str,
    io_dtype: ReductionIoDType,
) {
    debug_assert!(!matches!(io_dtype, ReductionIoDType::F32));
    body.push(format!("ld.global.b32 %b_vp0, [{ptr_u64}];"));
    emit_unpack_b32s_to_f32s(body, &["%b_vp0"], dsts, io_dtype);
}

/// 32-bit coalesced global store of `2` BF16/FP16 elements from `2` f32 registers.
/// Caller must ensure `ptr_u64` is 4-byte aligned.
pub fn emit_b32_global_store_from_f32(
    body: &mut Vec<String>,
    ptr_u64: &str,
    srcs: &[&str],
    io_dtype: ReductionIoDType,
) {
    debug_assert!(!matches!(io_dtype, ReductionIoDType::F32));
    emit_pack_f32s_to_b32s(body, &["%b_vp0"], srcs, io_dtype);
    body.push(format!("st.global.b32 [{ptr_u64}], %b_vp0;"));
}

/// ORs `ptr_reg` into `dst_reg` shifted so that `(dst_reg & 15) == 0` enforces `req_align`-byte
/// alignment (a power of two in `1..=16`). Uses `%rd_ptr` as scratch when `req_align < 16`.
pub(crate) fn emit_or_aligned_ptr(body: &mut Vec<String>, dst_reg: &str, ptr_reg: &str, req_align: u32) {
    debug_assert!(req_align.is_power_of_two() && req_align <= 16);
    if req_align <= 1 {
        return;
    }
    let shift = 16u32.trailing_zeros() - req_align.trailing_zeros();
    if shift == 0 {
        body.emit(Line::scalar(Alu::OrB64, dst_reg, [vreg_op(dst_reg), vreg_op(ptr_reg)]));
    } else {
        body.push(format!("shl.b64 %rd_ptr, {ptr_reg}, {shift};"));
        body.emit(Line::scalar(Alu::OrB64, dst_reg, [vreg_op(dst_reg), vreg_op("%rd_ptr")]));
    }
}

fn emit_matching_vec_addr(
    body: &mut Vec<String>,
    base_reg: &str,
    coff_reg: &str,
    ptr_reg: &str,
    io_dtype: ReductionIoDType,
    op_dtype: ReductionIoDType,
) {
    let io_b = io_dtype.element_bytes();
    let op_b = op_dtype.element_bytes();
    if op_b == io_b {
        body.push(format!("add.u64 {ptr_reg}, {base_reg}, {coff_reg};"));
    } else if op_b == 4 && io_b == 2 {
        body.emit(Line::scalar(Alu::ShlB64, ptr_reg, [vreg_op(coff_reg), imm(1)]));
        body.push(format!("add.u64 {ptr_reg}, {base_reg}, {ptr_reg};"));
    } else {
        debug_assert_eq!(op_b, 2);
        debug_assert_eq!(io_b, 4);
        body.emit(Line::scalar(Alu::ShrU64, ptr_reg, [vreg_op(coff_reg), imm(1)]));
        body.push(format!("add.u64 {ptr_reg}, {base_reg}, {ptr_reg};"));
    }
}

/// Coalesced vector global load of `regs.len()` elements of `op_dtype` at `base_reg + coff_reg * (op_bytes / io_bytes)`,
/// where `coff_reg` is the byte offset in `io_dtype` units. Handles all `2B`/`4B` `(io_dtype, op_dtype)` pairs
/// (`v4`, `2x v4`, or `v2`) using `ptr_reg` as address scratch. Caller must ensure `(regs.len() * op_bytes).min(16)`-byte base alignment.
pub(crate) fn emit_vec_global_load_matching(
    body: &mut Vec<String>,
    regs: &[&str],
    base_reg: &str,
    coff_reg: &str,
    ptr_reg: &str,
    io_dtype: ReductionIoDType,
    op_dtype: ReductionIoDType,
) {
    emit_matching_vec_addr(body, base_reg, coff_reg, ptr_reg, io_dtype, op_dtype);
    match regs.len() * (op_dtype.element_bytes() as usize) {
        32 => {
            emit_v4_global_load_to_f32(body, &regs[0..4], ptr_reg, op_dtype);
            body.emit(Line::scalar(Alu::AddU64, ptr_reg, [vreg_op(ptr_reg), imm(16)]));
            emit_v4_global_load_to_f32(body, &regs[4..8], ptr_reg, op_dtype);
        }
        16 => emit_v4_global_load_to_f32(body, regs, ptr_reg, op_dtype),
        8 => emit_v2_global_load_to_f32(body, regs, ptr_reg, op_dtype),
        other => unreachable!("unsupported matching vector load byte count: {other}"),
    }
}

/// Coalesced vector global store of `regs.len()` elements of `op_dtype` at `base_reg + coff_reg * (op_bytes / io_bytes)`,
/// where `coff_reg` is the byte offset in `io_dtype` units. Handles all `2B`/`4B` `(io_dtype, op_dtype)` pairs
/// (`v4`, `2x v4`, or `v2`) using `ptr_reg` as address scratch. Caller must ensure `(regs.len() * op_bytes).min(16)`-byte base alignment.
pub(crate) fn emit_vec_global_store_matching(
    body: &mut Vec<String>,
    base_reg: &str,
    coff_reg: &str,
    ptr_reg: &str,
    regs: &[&str],
    io_dtype: ReductionIoDType,
    op_dtype: ReductionIoDType,
) {
    emit_matching_vec_addr(body, base_reg, coff_reg, ptr_reg, io_dtype, op_dtype);
    match regs.len() * (op_dtype.element_bytes() as usize) {
        32 => {
            emit_v4_global_store_from_f32(body, ptr_reg, &regs[0..4], op_dtype);
            body.emit(Line::scalar(Alu::AddU64, ptr_reg, [vreg_op(ptr_reg), imm(16)]));
            emit_v4_global_store_from_f32(body, ptr_reg, &regs[4..8], op_dtype);
        }
        16 => emit_v4_global_store_from_f32(body, ptr_reg, regs, op_dtype),
        8 => emit_v2_global_store_from_f32(body, ptr_reg, regs, op_dtype),
        other => unreachable!("unsupported matching vector store byte count: {other}"),
    }
}

/// Registers of the results a store loop writes together.
pub(crate) const RESULTS: [&str; 8] =
    ["%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7"];

/// How many of a row's `count` results to store at once: 16 bytes of them if rows hold whole vectors, which then
/// all start at a multiple of 16 bytes, else one.
pub(crate) fn results_per_store(count: u32, io_dtype: ReductionIoDType) -> u32 {
    let vector = 16 / io_dtype.element_bytes();
    if count.is_multiple_of(vector) { vector } else { 1 }
}

/// Stores the first `results` of [`RESULTS`], as [`results_per_store`] chose, at `ptr_u64`.
pub(crate) fn emit_results_store(
    body: &mut Vec<String>,
    ptr_u64: &str,
    results: u32,
    io_dtype: ReductionIoDType,
) {
    if results == 1 {
        emit_scalar_store_from_f32(body, ptr_u64, RESULTS[0], io_dtype);
    } else {
        emit_v4_global_store_from_f32(body, ptr_u64, &RESULTS[..results as usize], io_dtype);
    }
}

/// 128-bit shared-memory load into `4` (F32) or `8` (BF16/FP16) f32 registers.
pub fn emit_v4_smem_load_to_f32(
    body: &mut Vec<String>,
    dsts: &[&str],
    saddr_u32: &str,
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{saddr_u32}];",
                dsts[0], dsts[1], dsts[2], dsts[3]
            ));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            body.push(format!(
                "ld.shared.v4.b32 {{%b_vp0, %b_vp1, %b_vp2, %b_vp3}}, [{saddr_u32}];"
            ));
            emit_unpack_b32s_to_f32s(body, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"], dsts, io_dtype);
        }
    }
}

/// 128-bit shared-memory store from `4` (F32) or `8` (BF16/FP16) f32 registers.
pub fn emit_v4_smem_store_from_f32(
    body: &mut Vec<String>,
    saddr_u32: &str,
    srcs: &[&str],
    io_dtype: ReductionIoDType,
) {
    match io_dtype {
        ReductionIoDType::F32 => {
            body.push(format!(
                "st.shared.v4.f32 [{saddr_u32}], {{{}, {}, {}, {}}};",
                srcs[0], srcs[1], srcs[2], srcs[3]
            ));
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            emit_pack_f32s_to_b32s(body, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"], srcs, io_dtype);
            body.push(format!(
                "st.shared.v4.b32 [{saddr_u32}], {{%b_vp0, %b_vp1, %b_vp2, %b_vp3}};"
            ));
        }
    }
}

/// Rounds `reg_f32` in place to `io_dtype` and widens back to `f32` (exact cast-site semantics).
pub fn emit_round_to_io_f32(body: &mut Vec<String>, reg_f32: &str, io_dtype: ReductionIoDType) {
    match io_dtype {
        ReductionIoDType::F32 => {}
        ReductionIoDType::Bf16 => {
            body.emit(Line::scalar(Alu::CvtBf16F32, "%h0", [vreg_op(reg_f32)]));
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_cvt"), imm(16)]));
            body.emit(Line::scalar(Alu::MovB32, reg_f32, [vreg_op("%r_cvt")]));
        }
        ReductionIoDType::F16 => {
            body.emit(Line::scalar(Alu::CvtF16F32, "%h0", [vreg_op(reg_f32)]));
            body.emit(Line::scalar(Alu::CvtF32F16, reg_f32, [vreg_op("%h0")]));
        }
    }
}

/// Emits `sigmoid(x)` or `silu(x)` into `act_out` and optionally its derivative into `slope_out`.
/// Uses `%f_sig_tmp`, `%f_one_m_sig`, `%p_sig_zero` as scratch; guards `x == -inf` / `x == +inf`
/// against `inf * 0` NaNs without zeroing finite subnormal results such as `x = -88.0`.
pub fn emit_gate_act_f32(
    body: &mut Vec<String>,
    x_reg: &str,
    act_out: &str,
    slope_out: Option<&str>,
    act: GateActivation,
    accurate: bool,
) {
    body.emit(Line::scalar(Alu::SetpEqF32, "%p_sig_zero", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
    body.emit(Line::scalar(Alu::NegF32, "%f_sig_tmp", [vreg_op(x_reg)]));
    body.emit(Line::scalar(Alu::MulF32, "%f_sig_tmp", [vreg_op("%f_sig_tmp"), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))])); // log2(e)
    if accurate {
        body.emit(Line::scalar(Alu::Ex2F32, "%f_sig_tmp", [vreg_op("%f_sig_tmp")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sig_tmp", [vreg_op("%f_sig_tmp"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
        body.emit(Line::scalar(Alu::DivF32, "%f_sig_tmp", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sig_tmp")]));
    } else {
        body.emit(Line::scalar(Alu::Ex2FtzF32, "%f_sig_tmp", [vreg_op("%f_sig_tmp")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sig_tmp", [vreg_op("%f_sig_tmp"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
        body.emit(Line::scalar(Alu::RcpFtzF32, "%f_sig_tmp", [vreg_op("%f_sig_tmp")]));
    }
    body.emit(Line::scalar(Alu::SelpF32, "%f_sig_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%f_sig_tmp"), vreg_op("%p_sig_zero")]));
    match act {
        GateActivation::Sigmoid => {
            body.emit(Line::scalar(Alu::MovF32, act_out, [vreg_op("%f_sig_tmp")]));
            if let Some(s_out) = slope_out {
                if accurate {
                    // Accurate `s(x) * s(-x)` avoids catastrophic `1 - s(x) == 0` cancellation for `x >= 16`.
                    body.emit(Line::scalar(Alu::SetpEqF32, "%p_sig_zero", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0x7f800000))]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_one_m_sig", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
                    body.emit(Line::scalar(Alu::Ex2F32, "%f_one_m_sig", [vreg_op("%f_one_m_sig")]));
                    body.emit(Line::scalar(Alu::AddF32, "%f_one_m_sig", [vreg_op("%f_one_m_sig"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
                    body.emit(Line::scalar(Alu::DivF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_one_m_sig")]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%f_one_m_sig"), vreg_op("%p_sig_zero")]));
                    body.emit(Line::scalar(Alu::MulF32, &s_out, [vreg_op("%f_sig_tmp"), vreg_op("%f_one_m_sig")]));
                } else {
                    body.emit(Line::scalar(Alu::SubF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sig_tmp")]));
                    body.emit(Line::scalar(Alu::MulF32, &s_out, [vreg_op("%f_sig_tmp"), vreg_op("%f_one_m_sig")]));
                }
            }
        }
        GateActivation::Silu => {
            body.emit(Line::scalar(Alu::MulF32, act_out, [vreg_op(x_reg), vreg_op("%f_sig_tmp")]));
            body.push(format!(
                "selp.f32 {act_out}, 0f00000000, {act_out}, %p_sig_zero;"
            ));
            if let Some(s_out) = slope_out {
                if accurate {
                    // Accurate `s(x) * (1 + x * s(-x))` with `±inf` guards preventing `inf * 0` NaN.
                    body.emit(Line::scalar(Alu::SetpEqF32, "%p_sig_zero", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0x7f800000))]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_one_m_sig", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
                    body.emit(Line::scalar(Alu::Ex2F32, "%f_one_m_sig", [vreg_op("%f_one_m_sig")]));
                    body.emit(Line::scalar(Alu::AddF32, "%f_one_m_sig", [vreg_op("%f_one_m_sig"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
                    body.emit(Line::scalar(Alu::DivF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_one_m_sig")]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%f_one_m_sig"), vreg_op("%p_sig_zero")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_one_m_sig", [vreg_op(x_reg), vreg_op("%f_one_m_sig")]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%f_one_m_sig"), vreg_op("%p_sig_zero")]));
                    body.emit(Line::scalar(Alu::AddF32, "%f_one_m_sig", [vreg_op("%f_one_m_sig"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
                    body.emit(Line::scalar(Alu::MulF32, &s_out, [vreg_op("%f_sig_tmp"), vreg_op("%f_one_m_sig")]));
                    body.emit(Line::scalar(Alu::SetpEqF32, "%p_sig_zero", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
                    body.push(format!(
                        "selp.f32 {s_out}, 0f00000000, {s_out}, %p_sig_zero;"
                    ));
                } else {
                    body.emit(Line::scalar(Alu::SubF32, "%f_one_m_sig", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_sig_tmp")]));
                    body.push(format!(
                        "fma.rn.f32 %f_one_m_sig, {x_reg}, %f_one_m_sig, 0f3f800000;"
                    ));
                    body.emit(Line::scalar(Alu::MulF32, &s_out, [vreg_op("%f_sig_tmp"), vreg_op("%f_one_m_sig")]));
                    body.push(format!(
                        "selp.f32 {s_out}, 0f00000000, {s_out}, %p_sig_zero;"
                    ));
                    body.emit(Line::scalar(Alu::SetpEqF32, "%p_sig_zero", [vreg_op(x_reg), ins::Operand::Imm(ins::Imm::F32(0x7f800000))]));
                    body.push(format!(
                        "selp.f32 {s_out}, 0f3f800000, {s_out}, %p_sig_zero;"
                    ));
                }
            }
        }
    }
}

/// The terms of `log1p`'s series in `z = s^2 <= 1/9` (`emit_log1p_unit_f32`) whose tail lies under a
/// quarter of fp32's epsilon.
const LOG1P_TERMS: usize = {
    let (mut terms, mut tail) = (1, 1.0 / 9.0);
    while tail / (2 * terms + 1) as f64 >= f32::EPSILON as f64 / 4.0 {
        terms += 1;
        tail /= 9.0;
    }
    terms
};

/// `lu = log1p(u)` (`log2(1 + u)` where `base2`) for `u in [0, 1]`, to a few ulps of its own size whatever
/// `u`: `2 atanh(s)`, `s = u / (2 + u)` at most a third, its odd series `2 s sum z^k / (2k + 1)` in
/// `z = s^2` to `LOG1P_TERMS` terms. `lg2.approx` is off by up to `2^-22` absolutely near one (CUDA's
/// `__log2f` bound), as many parts of `log2(1 + u)` as that is small: a softplus of `1e-3`, Mamba's step,
/// off by a part in 6000. `u` and `tmp` are overwritten; `u`, `lu` and `tmp` distinct registers.
pub(crate) fn emit_log1p_unit_f32(body: &mut Vec<String>, u: &str, lu: &str, tmp: &str, base2: bool) {
    let immediate = |value: f64| format!("0f{:08x}", (value as f32).to_bits());
    body.push(format!("add.f32 {tmp}, {u}, {};", immediate(2.0)));
    body.push(format!("div.approx.f32 {tmp}, {u}, {tmp};"));
    body.push(format!("mul.f32 {u}, {tmp}, {tmp};"));
    body.push(format!("mov.f32 {lu}, {};", immediate(1.0 / (2 * LOG1P_TERMS - 1) as f64)));
    for k in (0..LOG1P_TERMS - 1).rev() {
        body.push(format!("fma.rn.f32 {lu}, {lu}, {u}, {};", immediate(1.0 / (2 * k + 1) as f64)));
    }
    let twice = if base2 { 2.0 * std::f64::consts::LOG2_E } else { 2.0 };
    body.push(format!("mul.f32 {tmp}, {tmp}, {};", immediate(twice)));
    body.push(format!("mul.f32 {lu}, {lu}, {tmp};"));
}

/// Shared cancellation-safe `dst = max(src, 0) + log1p(exp(-|src|))` (or base-2 when `base2`), its log of
/// `1 + u` to its own size (`emit_log1p_unit_f32`).
///
/// `dst` may alias `src`; `scratch = [tmp_u, tmp_lu, tmp_du]` must be distinct from `src` and each other.
pub(crate) fn emit_softplus_f32(
    body: &mut Vec<String>,
    src: &str,
    dst: &str,
    scratch: [&str; 3],
    ex2: &str,
    base2: bool,
) {
    let [tmp_u, tmp_lu, tmp_du] = scratch;
    let neg_scale_bits = if base2 {
        (-1.0f32).to_bits()
    } else {
        (-std::f32::consts::LOG2_E).to_bits()
    };
    body.push(format!("abs.f32 {tmp_u}, {src};"));
    body.push(format!("mul.f32 {tmp_u}, {tmp_u}, 0f{neg_scale_bits:08x};"));
    body.push(format!("{ex2} {tmp_u}, {tmp_u};"));
    emit_log1p_unit_f32(body, tmp_u, tmp_lu, tmp_du, base2);
    body.push(format!("max.f32 {dst}, {src}, 0f00000000;"));
    body.push(format!("add.f32 {dst}, {dst}, {tmp_lu};"));
}

/// Reduction operator + neutral identity for warp/block f32 reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
    MaxNonNeg,
}

impl ReduceOp {
    pub const fn inst(self) -> &'static str {
        match self {
            Self::Sum => "add.f32",
            Self::Max | Self::MaxNonNeg => "max.f32",
        }
    }

    pub const fn identity_hex(self) -> &'static str {
        match self {
            Self::Sum | Self::MaxNonNeg => "0f00000000",
            Self::Max => "0fff800000",
        }
    }
}

/// Emits 32-lane warp-butterfly reduction (`shfl.sync.bfly.b32`) of `val_reg` into `out_reg`.
pub fn emit_warp_reduce_f32(
    body: &mut Vec<String>,
    val_reg: &str,
    out_reg: &str,
    op: ReduceOp,
) {
    let inst = op.inst();
    if out_reg != val_reg {
        body.emit(Line::scalar(Alu::MovF32, out_reg, [vreg_op(val_reg)]));
    }
    for delta in [16u32, 8, 4, 2, 1] {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(out_reg)]));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
        ));
        body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
        body.push(format!("{inst} {out_reg}, {out_reg}, %f_shfl;"));
    }
}

/// Emits unsigned 32-bit max reduction across 32 lanes (`deltas = 16..1`) or 16 lanes (`deltas = 8..1`).
/// Used by OCP MXFP8 (32-element block) and Blackwell NVFP4 (16-element block) to preserve NaN bit-order.
pub fn emit_subwarp_max_u32(
    body: &mut Vec<String>,
    val_reg: &str,
    out_reg: &str,
    half_warp: bool,
) {
    if out_reg != val_reg {
        body.emit(Line::scalar(Alu::MovU32, out_reg, [vreg_op(val_reg)]));
    }
    let deltas: &[u32] = if half_warp {
        &[8, 4, 2, 1]
    } else {
        &[16, 8, 4, 2, 1]
    };
    for &delta in deltas {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(out_reg)]));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
        ));
        body.emit(Line::scalar(Alu::MovB32, "%r_shfl_u", [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::MaxU32, out_reg, [vreg_op(out_reg), vreg_op("%r_shfl_u")]));
    }
}

/// Reduces the first `warps` lanes of a warp via butterfly shuffle (`delta < warp_pow2`) and
/// broadcasts lane 0's result to all 32 lanes (`shfl.sync.idx.b32`) when `warp_pow2 < 32`.
pub(crate) fn emit_warp_prefix_reduce_f32(
    body: &mut Vec<String>,
    val_reg: &str,
    out_reg: &str,
    op: ReduceOp,
    warps: u32,
) {
    let op_inst = op.inst();
    let warp_pow2 = warps.checked_next_power_of_two().unwrap_or(32);
    for delta in [16u32, 8, 4, 2, 1] {
        if delta < warp_pow2 {
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(val_reg)]));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
            body.push(format!("{op_inst} {val_reg}, {val_reg}, %f_shfl;"));
        }
    }
    if warp_pow2 < 32 {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(val_reg)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, out_reg, [vreg_op("%b_shfl_out")]));
    } else if out_reg != val_reg {
        body.emit(Line::scalar(Alu::MovF32, out_reg, [vreg_op(val_reg)]));
    }
}

/// Emits a single-barrier batched CTA-wide `op` reduction over `pairs = &[(val_reg, out_reg), ...]`
/// using contiguous SMEM slots `slot_offset + idx * warps * 4`. Preserves exact per-scalar
/// warp-butterfly + warp-0 prefix reduction order (bit-exact with sequential calls). When
/// `trailing_barrier` is false, callers must not overwrite those SMEM slots until another barrier.
pub fn emit_block_reduce_f32_batch(
    body: &mut Vec<String>,
    pairs: &[(&str, &str)],
    op: ReduceOp,
    warps: u32,
    slot_offset: u32,
    tag: &str,
    trailing_barrier: bool,
) {
    if pairs.is_empty() {
        return;
    }
    let identity_hex = op.identity_hex();
    for &(val_reg, out_reg) in pairs {
        emit_warp_reduce_f32(body, val_reg, out_reg, op);
    }
    if warps > 1 {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]));
        body.emit(Line::guarded("%p_lane0", true, Typed::Bra { target: format!("L_{tag}_skip_sstore") }));
        body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
        for (idx, &(_, out_reg)) in pairs.iter().enumerate() {
            let off = slot_offset + (idx as u32) * warps * 4;
            let addr = if off == 0 { "[%r_saddr]".to_owned() } else { format!("[%r_saddr + {off}]") };
            body.push(format!("st.shared.f32 {addr}, {out_reg};"));
        }
        body.emit(Line::Label(format!("L_{tag}_skip_sstore")));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        body.emit(Line::scalar(Alu::SetpLtU32, "%p_inw", [vreg_op("%r_lane"), imm(warps as u64)]));
        body.push(
            "selp.u32 %r_soff, %r_lane, 0, %p_inw; shl.b32 %r_soff, %r_soff, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;"
                .into(),
        );
        for (idx, &(_, out_reg)) in pairs.iter().enumerate() {
            let off = slot_offset + (idx as u32) * warps * 4;
            let addr = if off == 0 { "[%r_saddr]".to_owned() } else { format!("[%r_saddr + {off}]") };
            body.push(format!("mov.f32 %f_wacc, {identity_hex};"));
            body.push(format!("@%p_inw ld.shared.f32 %f_wacc, {addr};"));
            emit_warp_prefix_reduce_f32(body, "%f_wacc", out_reg, op, warps);
        }
        if trailing_barrier {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
    } else {
        // `shfl.sync` carries no SMEM ordering; emit `bar.warp.sync` so cross-lane SMEM
        // ownership changes (e.g. v4 staging -> scalar cvar/FP8 pass) are ordered on Volta+.
        body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    }
}

/// Emits a warp-level butterfly reduction followed by cross-warp reduction across all warps,
/// ending with a barrier so callers may reuse `slot_offset` immediately.
pub fn emit_block_reduce_f32(
    body: &mut Vec<String>,
    val_reg: &str,
    out_reg: &str,
    op: ReduceOp,
    warps: u32,
    slot_offset: u32,
    tag: &str,
) {
    emit_block_reduce_f32_batch(body, &[(val_reg, out_reg)], op, warps, slot_offset, tag, true);
}

/// One-barrier variant of `emit_block_reduce_f32` when the caller's next shared-memory write
/// targets a disjoint slot.
pub fn emit_block_reduce_f32_disjoint(
    body: &mut Vec<String>,
    val_reg: &str,
    out_reg: &str,
    op: ReduceOp,
    warps: u32,
    slot_offset: u32,
    tag: &str,
) {
    emit_block_reduce_f32_batch(body, &[(val_reg, out_reg)], op, warps, slot_offset, tag, false);
}


/// Single-source-of-truth OCP MXFP8 E8M0 block scale & inverse multiplier from unsigned magnitude
/// bit-peak `peak_u32` (shared by `rows::quantize` and `gemm::epilogue`).
#[allow(clippy::too_many_arguments)]
pub fn emit_mxfp8_scale_from_peak(
    body: &mut impl crate::codegen::inst::EmitPtx,
    peak_u32: &str,
    biased_u32: &str,
    tmp_u32: &str,
    inv_b_u32: &str,
    stored_u32: &str,
    inv_f32: &str,
    p_fin: &str,
    p_gt8: &str,
) {
    body.emit(Line::scalar(Alu::ShrU32, biased_u32, [vreg_op(peak_u32), imm(23)]));
    body.emit(Line::scalar(Alu::SetpNeU32, p_fin, [vreg_op(biased_u32), imm(255)]));
    body.emit(Line::scalar(Alu::SetpGtU32, p_gt8, [vreg_op(biased_u32), imm(8)]));
    body.emit(Line::scalar(Alu::SubU32, tmp_u32, [vreg_op(biased_u32), imm(8)]));
    body.emit(Line::scalar(Alu::SelpU32, stored_u32, [vreg_op(tmp_u32), imm(0), vreg_op(p_gt8)]));
    body.emit(Line::scalar(Alu::MinU32, stored_u32, [vreg_op(stored_u32), imm(254)]));
    body.emit(Line::scalar(Alu::SubU32, inv_b_u32, [imm(254), vreg_op(stored_u32)]));
    body.emit(Line::scalar(Alu::ShlB32, inv_b_u32, [vreg_op(inv_b_u32), imm(23)]));
    body.emit(Line::scalar(Alu::MovB32, inv_f32, [vreg_op(inv_b_u32)]));
    body.emit(Line::scalar(Alu::SelpU32, stored_u32, [vreg_op(stored_u32), imm(255), vreg_op(p_fin)]));
    body.emit(Line::scalar(Alu::SelpF32, inv_f32, [vreg_op(inv_f32), ins::Operand::Imm(ins::Imm::F32(1.0_f32.to_bits())), vreg_op(p_fin)]));
}

/// Single-source-of-truth Blackwell NVFP4 (`held * fp32(1/6)`) E4M3 block scale & positive-scale
/// predicate from unsigned magnitude bit-peak `peak_u32` (shared by `rows::quantize` and
/// `gemm::epilogue`).
///
/// Sets `stored_u32` (E4M3 byte in `0..=255`), `inv_f32 = held / max_pos(decoded_scale)`, and
/// `p_pos = (decoded_scale > 0.0)`. Callers MUST select `+0.0` (`0f00000000`) AFTER `mul.f32`
/// using `p_pos` so negative subnormals whose scale rounds to zero pack as `+0.0` (`0x00`),
/// never `-0.0` (`0x88`).
#[allow(clippy::too_many_arguments)]
pub fn emit_nvfp4_scale_from_peak(
    body: &mut Vec<String>,
    peak_u32: &str,
    tscale_f32: &str,
    stored_u32: &str,
    inv_f32: &str,
    p_pos: &str,
    f_enc: &str,
    f_held: &str,
    f_held6: &str,
    f_tmp: &str,
    f_dec: &str,
    f_den: &str,
    r_tmp: &str,
    b_f16x2: &str,
    p_i0: &str,
    p_i1: &str,
    p_inv: &str,
    accurate: bool,
) {
    let unit_tscale = tscale_f32 == "0f3f800000";
    if unit_tscale {
        body.emit(Line::scalar(Alu::SetpGtU32, p_inv, [vreg_op(peak_u32), ins::Operand::Imm(ins::Imm::Hex(0x7f800000))]));
        body.emit(Line::scalar(Alu::MovB32, f_tmp, [vreg_op(peak_u32)]));
        body.push(format!("mul.f32 {f_tmp}, {f_tmp}, 0f3e2aaaab;")); // peak * fp32(1/6)
    } else {
        if accurate {
            body.push(format!("div.rn.f32 {f_enc}, 0f3f800000, {tscale_f32};"));
        } else {
            body.push(format!("rcp.approx.ftz.f32 {f_enc}, {tscale_f32};"));
        }
        body.push(format!("mov.b32 {r_tmp}, {f_enc};"));
        body.push(format!("setp.gt.u32 {p_i0}, {r_tmp}, 0x7f800000;"));
        body.emit(Line::scalar(Alu::SetpGtU32, p_i1, [vreg_op(peak_u32), ins::Operand::Imm(ins::Imm::Hex(0x7f800000))]));
        body.push(format!("or.pred {p_inv}, {p_i0}, {p_i1};"));
        body.emit(Line::scalar(Alu::SetpEqU32, p_i0, [vreg_op(peak_u32), imm(0)]));
        body.push(format!("setp.eq.u32 {p_i1}, {r_tmp}, 0x7f800000;"));
        body.push(format!("and.pred {p_i0}, {p_i0}, {p_i1};"));
        body.push(format!("or.pred {p_inv}, {p_inv}, {p_i0};"));
        body.push(format!("min.f32 {f_held}, {f_enc}, 0f7f7fffff;"));
        body.push(format!("mul.rn.f32 {f_held6}, {f_held}, 0f3e2aaaab;")); // held * fp32(1/6)
        body.emit(Line::scalar(Alu::MovB32, f_tmp, [vreg_op(peak_u32)]));
        body.push(format!("mul.f32 {f_tmp}, {f_tmp}, {f_held6};"));
    }
    body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h0, {f_tmp}, {f_tmp};"));
    body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
    body.emit(Line::scalar(Alu::CvtU32U16, stored_u32, [vreg_op("%uh0")]));
    body.emit(Line::scalar(Alu::AndB32, stored_u32, [vreg_op(stored_u32), imm(255)]));
    body.push(format!("selp.u32 {stored_u32}, 127, {stored_u32}, {p_inv};"));
    body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op(stored_u32)]));
    body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%uh0")]));
    body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, b_f16x2, [vreg_op("%h0")]));
    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: b_f16x2.into() }));
    body.emit(Line::scalar(Alu::CvtF32F16, f_dec, [vreg_op("%h0")]));
    body.push(format!("setp.gt.f32 {p_pos}, {f_dec}, 0f00000000;"));
    body.push(format!("selp.f32 {f_den}, {f_dec}, 0f3f800000, {p_pos};"));
    if unit_tscale {
        if accurate {
            body.push(format!("div.rn.f32 {inv_f32}, 0f3f800000, {f_den};"));
        } else {
            body.push(format!("rcp.approx.ftz.f32 {inv_f32}, {f_den};"));
        }
    } else if accurate {
        body.push(format!("div.rn.f32 {inv_f32}, {f_held}, {f_den};"));
    } else {
        body.push(format!("rcp.approx.ftz.f32 {f_tmp}, {f_den};"));
        body.push(format!("mul.f32 {inv_f32}, {f_held}, {f_tmp};"));
    }
}

/// Emits one lane's accurate NVFP4 quotient (`quot_f32 = div.rn.f32(val, tscale)`) and peak entry
/// (`r_entry = where(|quot| > inf & isfinite(val), 0, |quot|)`) matching `bits.nvfp4_blocks`.
/// Captures `isfinite(val)` before writing `quot_f32` so `quot_f32 == val_f32` (in-place) is sound.
#[allow(clippy::too_many_arguments)]
pub fn emit_nvfp4_accurate_quotient_peak_entry(
    body: &mut Vec<String>,
    val_f32: &str,
    tscale_f32: &str,
    quot_f32: &str,
    r_abs: &str,
    r_entry: &str,
    r_tmp: &str,
    p_fin: &str,
    p_nan_q: &str,
    p_i1: &str,
) {
    body.push(format!("mov.b32 {r_tmp}, {val_f32}; and.b32 {r_tmp}, {r_tmp}, 0x7fffffff;"));
    body.push(format!("setp.lt.u32 {p_fin}, {r_tmp}, 0x7f800000;"));
    body.push(format!("div.rn.f32 {quot_f32}, {val_f32}, {tscale_f32};"));
    body.push(format!("mov.b32 {r_abs}, {quot_f32}; and.b32 {r_abs}, {r_abs}, 0x7fffffff;"));
    body.push(format!("setp.gt.u32 {p_nan_q}, {r_abs}, 0x7f800000;"));
    body.push(format!("and.pred {p_i1}, {p_nan_q}, {p_fin};"));
    body.push(format!("selp.u32 {r_entry}, 0, {r_abs}, {p_i1};"));
}

/// Emits accurate NVFP4 least-E4M3FN block scale (`stored_u32`, `dec_f32`, `den_f32`, `p_pos`) from
/// an already-reduced block quotient `peak_u32` and `tscale_f32` (`bits.nvfp4_blocks` + `_scale_ceiling`).
#[allow(clippy::too_many_arguments)]
pub fn emit_nvfp4_accurate_scale_from_peak(
    body: &mut Vec<String>,
    peak_u32: &str,
    tscale_f32: &str,
    stored_u32: &str,
    dec_f32: &str,
    den_f32: &str,
    f_tmp: &str,
    f_held6: &str,
    r_st_bits: &str,
    r_tmp: &str,
    b_f16x2: &str,
    p_i0: &str,
    p_i1: &str,
    p_inv: &str,
    p_pos: &str,
) {
    body.push(format!("mov.b32 {r_tmp}, {tscale_f32};"));
    body.push(format!("setp.gt.u32 {p_inv}, {r_tmp}, 0x7f800000;"));
    body.emit(Line::scalar(Alu::SetpEqU32, p_i0, [vreg_op(peak_u32), imm(0)]));
    body.push(format!("setp.eq.u32 {p_i1}, {r_tmp}, 0;"));
    body.push(format!("and.pred {p_i0}, {p_i0}, {p_i1};"));
    body.push(format!("or.pred {p_inv}, {p_inv}, {p_i0};"));
    body.emit(Line::scalar(Alu::MovB32, f_tmp, [vreg_op(peak_u32)]));
    body.push(format!("mul.rn.f32 {f_tmp}, {f_tmp}, 0f3e2aaaab;"));
    body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %h0, {f_tmp}, {f_tmp};"));
    body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
    body.push(format!("cvt.u32.u16 {stored_u32}, %uh0; and.b32 {stored_u32}, {stored_u32}, 255;"));
    body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, b_f16x2, [vreg_op("%h0")]));
    body.push(format!("mov.b32 {{%h0, %h1}}, {b_f16x2}; cvt.f32.f16 {dec_f32}, %h0;"));
    body.emit(Line::scalar(Alu::MulRnF32, f_held6, [vreg_op(dec_f32), ins::Operand::Imm(ins::Imm::F32(0x40c00000))]));
    body.push(format!("mov.b32 {r_st_bits}, {f_held6}; max.u32 {r_st_bits}, {r_st_bits}, 3;"));
    body.push(format!("setp.lt.u32 {p_i0}, {r_st_bits}, {peak_u32};"));
    body.push(format!("add.u32 {r_tmp}, {stored_u32}, 1; min.u32 {r_tmp}, {r_tmp}, 126;"));
    body.push(format!("selp.u32 {stored_u32}, {r_tmp}, {stored_u32}, {p_i0};"));
    body.emit(Line::scalar(Alu::SetpGtU32, p_i1, [vreg_op(peak_u32), ins::Operand::Imm(ins::Imm::Hex(0x7f800000))]));
    body.push(format!("selp.u32 {stored_u32}, 127, {stored_u32}, {p_i1};"));
    body.push(format!("selp.u32 {stored_u32}, 127, {stored_u32}, {p_inv};"));
    body.push(format!("cvt.u16.u32 %uh0, {stored_u32}; mov.b16 %h0, %uh0;"));
    body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, b_f16x2, [vreg_op("%h0")]));
    body.push(format!("mov.b32 {{%h0, %h1}}, {b_f16x2}; cvt.f32.f16 {dec_f32}, %h0;"));
    body.emit(Line::scalar(Alu::SetpGtF32, p_pos, [vreg_op(dec_f32), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.push(format!("selp.f32 {den_f32}, {dec_f32}, 0f3f800000, {p_pos};"));
}

/// Emits one lane's accurate NVFP4 scaled value (`div.rn.f32(where(pos, where(nan_q, +inf, quot), 0), den)`).
#[allow(clippy::too_many_arguments)]
pub fn emit_nvfp4_accurate_scale_lane(
    body: &mut Vec<String>,
    quot_f32: &str,
    den_f32: &str,
    p_pos: &str,
    sc_f32: &str,
    r_abs: &str,
    p_nan_q: &str,
) {
    body.push(format!("mov.b32 {r_abs}, {quot_f32}; and.b32 {r_abs}, {r_abs}, 0x7fffffff;"));
    body.push(format!("setp.gt.u32 {p_nan_q}, {r_abs}, 0x7f800000;"));
    body.push(format!("selp.f32 {sc_f32}, 0f7f800000, {quot_f32}, {p_nan_q};"));
    body.push(format!("selp.f32 {sc_f32}, {sc_f32}, 0f00000000, {p_pos};"));
    body.emit(Line::scalar(Alu::DivF32, sc_f32, [vreg_op(sc_f32), vreg_op(den_f32)]));
}

/// Emits accurate NVFP4 block scale (`stored_u32`, `dec_f32`) and scaled value (`sc_f32`) for a
/// 16-lane subwarp matching `bits.nvfp4_blocks` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn emit_nvfp4_accurate_block(
    body: &mut Vec<String>,
    val_f32: &str,
    tscale_f32: &str,
    stored_u32: &str,
    dec_f32: &str,
    sc_f32: &str,
    f_quot: &str,
    f_tmp: &str,
    f_held6: &str,
    f_den: &str,
    r_abs: &str,
    r_peak_in: &str,
    peak_u32: &str,
    r_st_bits: &str,
    r_tmp: &str,
    b_f16x2: &str,
    p_fin: &str,
    p_nan_q: &str,
    p_i0: &str,
    p_i1: &str,
    p_inv: &str,
    p_pos: &str,
) {
    emit_nvfp4_accurate_quotient_peak_entry(
        body, val_f32, tscale_f32, f_quot, r_abs, r_peak_in, r_tmp, p_fin, p_nan_q, p_i1,
    );
    emit_subwarp_max_u32(body, r_peak_in, peak_u32, true);
    emit_nvfp4_accurate_scale_from_peak(
        body, peak_u32, tscale_f32, stored_u32, dec_f32, f_den, f_tmp, f_held6, r_st_bits, r_tmp,
        b_f16x2, p_i0, p_i1, p_inv, p_pos,
    );
    emit_nvfp4_accurate_scale_lane(body, f_quot, f_den, p_pos, sc_f32, r_abs, p_nan_q);
}

/// Maps any IEEE-754 FP32 value `src_f32` to a strictly order-preserving `u32` rank key in
/// `dst_u32` matching `lax.top_k` total order:
/// - empty sentinel: `0x00000000` (strictly below every valid float!)
/// - `-inf` -> `0x007FFFFF`, negative finite -> `0x00800000..=0x7FFFFFFE`
/// - `-0.0` & `+0.0` (canonicalized) -> `0x80000000`
/// - positive finite -> `0x80000001..=0xFF7FFFFF`, `+inf` -> `0xFF800000`
/// - any `NaN` -> `0xFFFFFFFF` (strictly above `+inf`, retaining original value on reload).
///
/// Uses scratch registers `%f_ok_c`, `%r_ok_pos`, `%r_ok_neg`, `%p_ok_nan`, `%p_ok_sign`.
pub fn emit_f32_order_key_u32(body: &mut Vec<String>, dst_u32: &str, src_f32: &str) {
    body.emit(Line::scalar(Alu::AddF32, "%f_ok_c", [vreg_op(src_f32), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::SetpNanF32, "%p_ok_nan", [vreg_op("%f_ok_c"), vreg_op("%f_ok_c")]));
    body.emit(Line::scalar(Alu::MovB32, dst_u32, [vreg_op("%f_ok_c")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_ok_sign", [vreg_op(dst_u32), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::XorB32, "%r_ok_pos", [vreg_op(dst_u32), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::XorB32, "%r_ok_neg", [vreg_op(dst_u32), ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::SelpU32, dst_u32, [vreg_op("%r_ok_neg"), vreg_op("%r_ok_pos"), vreg_op("%p_ok_sign")]));
    body.emit(Line::scalar(Alu::SelpU32, dst_u32, [ins::Operand::Imm(ins::Imm::Hex(0xffffffff)), vreg_op(dst_u32), vreg_op("%p_ok_nan")]));
}

fn emit_warp_argmax_inner(
    body: &mut Vec<String>,
    key_idx: (&str, &str),
    peer_key_idx: (&str, &str),
    payload: Option<(&str, &str)>,
    deltas: &[u32],
    broadcast_lane0: bool,
) {
    let (key_reg, idx_reg) = key_idx;
    let (peer_key_reg, peer_idx_reg) = peer_key_idx;
    for &delta in deltas {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&key_reg)]));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
        ));
        body.emit(Line::scalar(Alu::MovB32, &peer_key_reg, [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&idx_reg)]));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
        ));
        body.emit(Line::scalar(Alu::MovB32, &peer_idx_reg, [vreg_op("%b_shfl_out")]));
        if let Some((val_reg, peer_val_reg)) = payload {
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&val_reg)]));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.emit(Line::scalar(Alu::MovB32, &peer_val_reg, [vreg_op("%b_shfl_out")]));
        }
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op(&peer_key_reg), vreg_op(&key_reg)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op(&peer_key_reg), vreg_op(&key_reg)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op(&peer_idx_reg), vreg_op(&idx_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SelpU32, &key_reg, [vreg_op(&peer_key_reg), vreg_op(&key_reg), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::SelpU32, &idx_reg, [vreg_op(&peer_idx_reg), vreg_op(&idx_reg), vreg_op("%p_gt")]));
        if let Some((val_reg, peer_val_reg)) = payload {
            body.emit(Line::scalar(Alu::SelpF32, &val_reg, [vreg_op(&peer_val_reg), vreg_op(&val_reg), vreg_op("%p_gt")]));
        }
    }
    if broadcast_lane0 {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&key_reg)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, &key_reg, [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&idx_reg)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, &idx_reg, [vreg_op("%b_shfl_out")]));
        if let Some((val_reg, _)) = payload {
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&val_reg)]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, &val_reg, [vreg_op("%b_shfl_out")]));
        }
    }
}

/// Emits 5-step warp butterfly argmax over `(key_reg: u32, idx_reg: u32)` with deterministic
/// lowest-index tie breaking (`(k1 > k2) || (k1 == k2 && i1 < i2)`).
/// Uses scratch `%b_shfl_in`, `%b_shfl_out`, `%p_gt`, `%p_eq`, `%p_lti`.
pub fn emit_warp_argmax_key_idx(
    body: &mut Vec<String>,
    key_reg: &str,
    idx_reg: &str,
    peer_key_reg: &str,
    peer_idx_reg: &str,
) {
    emit_warp_argmax_inner(
        body,
        (key_reg, idx_reg),
        (peer_key_reg, peer_idx_reg),
        None,
        &[16, 8, 4, 2, 1],
        false,
    );
}

/// Emits warp butterfly argmax over `(key_reg: u32, idx_reg: u32, val_reg: f32)` across the given
/// power-of-two butterfly `deltas`, carrying the winning float payload alongside `(key, idx)`.
/// When `broadcast_lane0` is true (e.g. `deltas` covers only `0..warp_pow2 < 32`), broadcasts lane
/// 0's winning triple to all 32 lanes via `shfl.sync.idx.b32`.
pub fn emit_warp_argmax_key_idx_val(
    body: &mut Vec<String>,
    cur: (&str, &str, &str),
    peer: (&str, &str, &str),
    deltas: &[u32],
    broadcast_lane0: bool,
) {
    emit_warp_argmax_inner(
        body,
        (cur.0, cur.1),
        (peer.0, peer.1),
        Some((cur.2, peer.2)),
        deltas,
        broadcast_lane0,
    );
}

/// Selects the ISA legalization dtype for a multi-buffer `rows` kernel: promotes to `Bf16`
/// whenever any participating buffer dtype is `Bf16` so target BF16 legality is checked.
pub fn row_legalize_dtype(
    primary: ReductionIoDType,
    others: &[ReductionIoDType],
) -> ReductionIoDType {
    if matches!(primary, ReductionIoDType::Bf16)
        || others.iter().any(|d| matches!(d, ReductionIoDType::Bf16))
    {
        ReductionIoDType::Bf16
    } else {
        primary
    }
}

/// Named fields for [`plain_row_abi`], preventing positional swaps between same-typed ABI fields.
pub struct PlainRowAbi {
    pub param_roles: Vec<FormalParamRole>,
    pub scalar_rules: Vec<ScalarParamRule>,
    pub arg_specs: Vec<FormalBufferSpec>,
    pub ret_specs: Vec<FormalBufferSpec>,
    pub threads_per_block: u32,
    pub grid_rules: [GridDimRule; 3],
    pub smem_bytes: u32,
}

/// Builds the standard non-TMA, single-CTA-cluster [`FormalKernelAbi`] shared across Stage 4
/// `rows` kernels (zero scratch buffers, no aliases or pre-zeroed returns unless the caller sets
/// them).
pub fn plain_row_abi(abi: PlainRowAbi) -> FormalKernelAbi {
    FormalKernelAbi {
        param_roles: abi.param_roles,
        scalar_rules: abi.scalar_rules,
        arg_specs: abi.arg_specs,
        ret_specs: abi.ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [abi.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: abi.grid_rules,
        smem_bytes: abi.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    }
}

/// Emission-free ISA plan, launch shape, PTX parameter signature, and formal launch ABI shared
/// by Stage 4 `rows` plan-only admission and compile-time PTX emission.
#[derive(Debug, Clone)]
pub struct PlannedRowKernel {
    pub(crate) domain: RowDomain,
    pub target_sm: TargetSm,
    pub isa_plan: LegalizedIsaPlan,
    pub threads_per_block: u32,
    pub min_cta_per_sm: u32,
    pub params: Vec<PtxParam>,
    pub formal_abi: FormalKernelAbi,
}

/// Hardware-derived `.minnctapersm` residency target for a `target_regs`-register row kernel with
/// `threads` threads/CTA and `smem_bytes` dynamic SMEM, bounded by registers, resident threads,
/// per-SM shared memory (including per-CTA reservation), and resident block slots.
pub(crate) const fn row_target_min_cta_per_sm(
    threads: u32,
    smem_bytes: u32,
    target_regs: u32,
    base_min_cta: u32,
    facts: NvidiaTargetFacts,
) -> u32 {
    if threads == 0 || target_regs == 0 {
        return base_min_cta;
    }
    let cta_regs = (threads as u64) * (target_regs as u64);
    let by_regs = ((facts.block_registers as u64) / cta_regs) as u32;
    let by_threads = facts.resident_threads / threads;
    let cta_smem = (smem_bytes as u64) + (facts.reserved_smem_per_cta as u64);
    let by_smem = match (facts.smem_per_sm as u64).checked_div(cta_smem) {
        Some(n) => n as u32,
        None => facts.resident_blocks,
    };
    let mut target = if by_regs < by_threads { by_regs } else { by_threads };
    if by_smem < target {
        target = by_smem;
    }
    if facts.resident_blocks < target {
        target = facts.resident_blocks;
    }
    if target > base_min_cta { target } else { base_min_cta }
}

/// Legalizes a Stage 4 `rows` ISA request against caller-supplied `facts` without emitting PTX.
pub fn legalize_row_request(
    target_sm: TargetSm,
    io_dtype: ReductionIoDType,
    smem_bytes: u32,
    threads_per_block: u32,
    uses_pdl: bool,
    facts: NvidiaTargetFacts,
) -> Result<LegalizedIsaPlan, RowSpecError> {
    if facts.target_sm != target_sm {
        return Err(RowSpecError::Legalize(IsaLegalityError::CatalogFactUnavailable));
    }
    let legalize_req = IsaRequest {
        target_sm,
        mma_dtype: io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl,
    };
    legalize_nvidia_request_with_facts(legalize_req, facts).map_err(RowSpecError::Legalize)
}

/// Logical row ownership is part of a row launch, including when
/// physical CTAs iterate a capacity-sized buffer in several passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowDomain {
    /// A fixed launch with no row extent (for example a scratch copy).
    Fixed,
    /// The argument determining the row count and its grid axis.
    Rows { operand: usize, axis: rime_schedule::tile_graph::GridAxis },
    /// A grid-stride loop over rows, with one accumulator per result partition.
    Partitions { operand: usize, rows_arg: u8, result: u8 },
}

/// Builds a [`PlannedRowKernel`] from a validated launch geometry and its lockstep PTX params
/// and [`FormalKernelAbi`], running ISA legalization against `facts` without generating PTX text
/// or auditing.
pub fn plan_row_kernel(
    target_sm: TargetSm,
    io_dtype: ReductionIoDType,
    min_cta_per_sm: u32,
    uses_pdl: bool,
    facts: NvidiaTargetFacts,
    (params, formal_abi): (Vec<PtxParam>, FormalKernelAbi),
    domain: RowDomain,
) -> Result<PlannedRowKernel, RowSpecError> {
    let [threads_per_block, 1, 1] = formal_abi.required_block else {
        return Err(RowSpecError::InvalidChainConfig);
    };
    let binds = |operand: usize, arg, dim| {
        formal_abi.param_roles.get(operand) == Some(&FormalParamRole::ScalarU32)
            && formal_abi.scalar_rules.get(operand) == Some(&ScalarParamRule::EqArgDim { arg, dim })
    };
    let valid = match domain {
        RowDomain::Fixed => formal_abi.grid_rules.iter().all(|dim| matches!(dim, GridDimRule::Fixed(_))),
        RowDomain::Rows { operand, axis } => match formal_abi.grid_rules[axis.index()] {
            GridDimRule::EqArgDim { arg, dim }
            | GridDimRule::CeilDivArgDim { arg, dim, .. }
            | GridDimRule::CeilDivArgDimClamped { arg, dim, .. } => binds(operand, arg, dim),
            GridDimRule::EqRetDim { .. } | GridDimRule::Fixed(_) => false,
        },
        RowDomain::Partitions { operand, rows_arg, result } => {
            binds(operand, rows_arg, 0) && formal_abi.grid_rules[0] == GridDimRule::EqRetDim { ret: result, dim: 0 }
        }
    };
    if !valid {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let isa_plan = legalize_row_request(
        target_sm,
        io_dtype,
        formal_abi.smem_bytes,
        threads_per_block,
        uses_pdl,
        facts,
    )?;
    Ok(PlannedRowKernel {
        domain, target_sm,
        isa_plan,
        threads_per_block,
        min_cta_per_sm,
        params,
        formal_abi,
    })
}

/// Shared row-kernel exit epilogue (`L_exit:`, optional PDL launch-dependents, `ret;`).
pub(crate) fn emit_row_exit(body: &mut Vec<String>, uses_pdl: bool) {
    body.emit(Line::Label("L_exit".into()));
    crate::codegen::cute::schedule::builder::emit_pdl_barrier_exit(body, uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));
}

/// Certifies an assembled `rows` kernel body using the [`PlannedRowKernel`] built by its
/// corresponding `plan_*_with_facts` planner.
#[allow(clippy::too_many_arguments)]
pub fn finalize_planned_row_kernel(
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    planned: PlannedRowKernel,
    kernel_name: String,
    extern_shared_sym: Option<String>,
    reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    finalize_planned_row_kernel_turning(
        emitter,
        facts,
        planned,
        kernel_name,
        extern_shared_sym,
        reg_decls,
        body,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_planned_row_kernel_turning(
    emitter: Emitter,
    facts: NvidiaTargetFacts,
    planned: PlannedRowKernel,
    kernel_name: String,
    extern_shared_sym: Option<String>,
    reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
    turns: u64,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    if facts.target_sm != planned.target_sm {
        return Err(RowSpecError::Legalize(IsaLegalityError::CatalogFactUnavailable).into());
    }
    let mut kernel = block_kernel(
        kernel_name, planned.params, [planned.threads_per_block, 1, 1],
        (Some(planned.min_cta_per_sm), None), extern_shared_sym,
        reg_decls, body.into(),
    );
    kernel.body.samples.extent_operand = match planned.domain {
        RowDomain::Fixed => None,
        RowDomain::Rows { operand, axis } => Some((operand, axis)),
        RowDomain::Partitions { operand, .. } => Some((operand, rime_schedule::tile_graph::GridAxis::X)),
    };
    certify_kernel_turning(emitter, facts, planned.isa_plan, 0, kernel, planned.formal_abi, turns)
}
