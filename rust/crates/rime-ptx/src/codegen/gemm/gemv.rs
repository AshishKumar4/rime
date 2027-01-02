//! Stage 4 Skinny-M / Decode Split-K GEMV & Routed-Expert Vector Decode Direct PTX Emitters
//! (`sm_80`..`sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Two warps a block, no shared memory, split along K where that is faster (`plan::gemv_resident` blocks a
//! multiprocessor at once), and one of two ways to multiply (`plan::gemv_rows`):
//! - The tensor cores (a dense W of the rows' type, bf16/f16): a block's 16 or 32 rows times its 64 columns (32 of a
//!   gated pair) by `mma.sync.aligned.m16n8k16`, W's fragments loaded straight from global in 16-byte words, so each
//!   of W's loads feeds every row ([`emit_tensor_gemv`]).
//! - The FMA lanes (a row a block: each row's own expert's W `[G, N, K]` with `routes[M]`, f32 rows, W made from MX FP8
//!   or NVFP4 codes or through its program): 16 columns a block, each thread's four columns' 16-byte W words loaded
//!   at once and reduced across its K-lanes by one warp butterfly; a gated pair's halves 8 K-lanes × 2 columns.
//!   Routed rows take zero-copy `src_row = m / slots`, a dropped route (`expert >= G`) sums nothing.
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::{self, MmaSyncScale};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    GemmAbiBuilder, PlannedGemmKernel, emit_epilogue_elem_f32, emit_epilogue_store_f32,
    emit_gelu_f32, emit_load_global_ptr, emit_load_global_ptrs, emit_load_u32_params, gemm_buf,
    gemm_buf_1d, gemm_buf_2d, gemm_buf_3d, legalize_gemm_aux_request,
};
use crate::codegen::gemm::hooked::{Element, Extents, Hooked, Hooks, Role, Stored};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan,
    GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmScaleMode, PARTS_MERGED_AT_ONCE, derive_gemm_plan,
    gemv_registers, gemv_resident,
};
use crate::codegen::gemm::staging::emit_read_lanes;
use crate::codegen::hooks::Extent;
use crate::codegen::ir::{
    GeneratedKernel, PtxRegDecl, PtxType,
};
use crate::codegen::legalize::{IsaRequest, ProductPath, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    emit_branch_unless_vector_aligned, emit_gate_act_f32, emit_round_to_io_f32, emit_scalar_load_to_f32,
    emit_v4_global_store_from_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Complete specification for Stage 4 skinny-M / routed-vector Split-K GEMV and merge kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitKGemvSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: GemmPlanRequest,
    /// When true, rounds FP32 dot sums to `io_dtype` (BF16/F16) before gated activation
    /// (`SwigluPacked`/`GegluPacked`), preserving exact reference compute-dtype rounding points.
    pub round_pre_act: bool,
}

fn gemv_output_mask(out: GemmOutputDType) -> u16 {
    match out {
        GemmOutputDType::F32 => dtype_bit(BufferDType::F32),
        GemmOutputDType::Bf16 => dtype_bit(BufferDType::Bf16),
        GemmOutputDType::F16 => dtype_bit(BufferDType::F16),
        GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8 => {
            dtype_bit(BufferDType::F8E4M3Fn) | dtype_bit(BufferDType::U8)
        }
        GemmOutputDType::NvFp4 => dtype_bit(BufferDType::U8),
    }
}

/// FMAs `vec_elems` (`8` BF16/F16 or `4` F32) elements of the 16 bytes of W in `w` (loaded beforehand, so a thread's
/// loads of all its columns are in flight at once) by X's in `%b_x0..3` into FP32 accumulator `acc_reg`.
fn emit_v4_dot_acc(body: &mut Vec<String>, io_dtype: ReductionIoDType, w: &[String], acc_reg: &str) {
    match io_dtype {
        ReductionIoDType::Bf16 => {
            for (i, word) in w.iter().enumerate() {
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op(&format!("%b_x{i}")), imm(16)]));
                body.emit(Line::scalar(Alu::MovB32, "%f_x0", [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(&format!("%b_x{i}")), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
                body.emit(Line::scalar(Alu::MovB32, "%f_x1", [vreg_op("%r_tmp")]));
                body.push(format!("shl.b32 %r_tmp, {word}, 16;"));
                body.emit(Line::scalar(Alu::MovB32, "%f_w0", [vreg_op("%r_tmp")]));
                body.push(format!("and.b32 %r_tmp, {word}, 0xFFFF0000;"));
                body.emit(Line::scalar(Alu::MovB32, "%f_w1", [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op("%f_x0"), vreg_op("%f_w0"), vreg_op(acc_reg)]));
                body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op("%f_x1"), vreg_op("%f_w1"), vreg_op(acc_reg)]));
            }
        }
        ReductionIoDType::F16 => {
            for (i, word) in w.iter().enumerate() {
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_x{i}").into() }));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_x0", [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_x1", [vreg_op("%h1")]));
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: word.to_string().into() }));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h1")]));
                body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op("%f_x0"), vreg_op("%f_w0"), vreg_op(acc_reg)]));
                body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op("%f_x1"), vreg_op("%f_w1"), vreg_op(acc_reg)]));
            }
        }
        ReductionIoDType::F32 => {
            for (i, word) in w.iter().enumerate() {
                body.emit(Line::scalar(Alu::MovB32, "%f_x0", [vreg_op(&format!("%b_x{i}"))]));
                body.push(format!("mov.b32 %f_w0, {word};"));
                body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op("%f_x0"), vreg_op("%f_w0"), vreg_op(acc_reg)]));
            }
        }
    }
}

/// Align the encoded fraction with FP32's. This preserves both normal
/// and subnormal significands. An exact power of two then restores the
/// exponent bias. The multiply must preserve subnormals and signed zero.
fn expand_code(body: &mut Vec<String>, code: &str, out: &str, bits: u32, fraction: u32) {
    let sign = 1u32 << (bits - 1);
    let bias = (sign >> (fraction + 1)) - 1;
    let factor = (127 + 127 - bias) << 23;
    body.emit(Line::scalar(Alu::AndB32, "%r_nmag", [vreg_op(code), imm((sign - 1) as u64)]));
    body.push(format!("and.b32 %r_nsgn, {code}, {sign};"));
    body.emit(Line::scalar(Alu::ShlB32, "%r_nsgn", [vreg_op("%r_nsgn"), imm((32 - bits) as u64)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_nbits", [vreg_op("%r_nmag"), imm((23 - fraction) as u64)]));
    body.emit(Line::scalar(Alu::OrB32, "%r_nbits", [vreg_op("%r_nbits"), vreg_op("%r_nsgn")]));
    body.emit(Line::scalar(Alu::MovB32, out, [vreg_op("%r_nbits")]));
    body.emit(Line::scalar(Alu::MulRnF32, out, [vreg_op(out), ins::Operand::Imm(ins::Imm::F32(factor))]));
}

/// E4M3FN reserves its largest magnitude for NaN of either sign.
pub(crate) fn emit_e4m3_byte_to_f32(body: &mut Vec<String>, byte_u32: &str, dst_f32: &str) {
    expand_code(body, byte_u32, dst_f32, 8, 3);
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_n0", [vreg_op("%r_nmag"), imm(127)]));
    body.emit(Line::scalar(Alu::SelpF32, dst_f32, [ins::Operand::Imm(ins::Imm::F32(0x7FC00000)), vreg_op(dst_f32), vreg_op("%p_n0")]));
}

/// Decodes one OCP MXFP8 UE8M0 scale byte in `byte_u32` (`0..=255`) into exact FP32 `dst_f32`,
/// mapping `0xFF` to canonical quiet NaN (`0x7FC0_0000`) to match hardware UE8M0 semantics.
pub(crate) fn emit_ue8m0_byte_to_f32(body: &mut Vec<String>, byte_u32: &str, dst_f32: &str) {
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_n0", [vreg_op(byte_u32), imm(0)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_nbits", [vreg_op(byte_u32), imm(23)]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_nbits", [ins::Operand::Imm(ins::Imm::Hex(0x00400000)), vreg_op("%r_nbits"), vreg_op("%p_n0")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_n0", [vreg_op(byte_u32), imm(255)]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_nbits", [ins::Operand::Imm(ins::Imm::Hex(0x7fc00000)), vreg_op("%r_nbits"), vreg_op("%p_n0")]));
    body.emit(Line::scalar(Alu::MovB32, dst_f32, [vreg_op("%r_nbits")]));
}

/// Decodes one 4-bit E2M1 nibble in `nib_u32` (`0..=15`) into exact FP32 `dst_f32` without
/// branches or lookup tables (`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`).
pub(crate) fn emit_e2m1_nib_to_f32(body: &mut Vec<String>, nib_u32: &str, dst_f32: &str) {
    expand_code(body, nib_u32, dst_f32, 4, 1);
}

/// Loads 8 contiguous activation elements (`BF16`/`F16`/`F32`) from `x_ptr_reg` into `%f_x0..%f_x7`.
fn emit_load_8_x_f32(body: &mut Vec<String>, io_dtype: ReductionIoDType, x_ptr_reg: &str) {
    match io_dtype {
        ReductionIoDType::Bf16 => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_x0".into(), "%b_x1".into(), "%b_x2".into(), "%b_x3".into()], addr: ins::Addr { base: vreg_op(x_ptr_reg), offset: 0 } }));
            for i in 0..4usize {
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op(&format!("%b_x{i}")), imm(16)]));
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_x{}", i * 2), [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(&format!("%b_x{i}")), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_x{}", i * 2 + 1), [vreg_op("%r_tmp")]));
            }
        }
        ReductionIoDType::F16 => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_x0".into(), "%b_x1".into(), "%b_x2".into(), "%b_x3".into()], addr: ins::Addr { base: vreg_op(x_ptr_reg), offset: 0 } }));
            for i in 0..4usize {
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_x{i}").into() }));
                body.emit(Line::scalar(Alu::CvtF32F16, &format!("%f_x{}", i * 2), [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtF32F16, &format!("%f_x{}", i * 2 + 1), [vreg_op("%h1")]));
            }
        }
        ReductionIoDType::F32 => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_x0".into(), "%b_x1".into(), "%b_x2".into(), "%b_x3".into()], addr: ins::Addr { base: vreg_op(x_ptr_reg), offset: 0 } }));
            for i in 0..4usize {
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_x{i}"), [vreg_op(&format!("%b_x{i}"))]));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_x0".into(), "%b_x1".into(), "%b_x2".into(), "%b_x3".into()], addr: ins::Addr { base: vreg_op(x_ptr_reg), offset: 16 } }));
            for i in 0..4usize {
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_x{}", i + 4), [vreg_op(&format!("%b_x{i}"))]));
            }
        }
    }
}

/// Decodes 4 MXFP8 E4M3FN weight bytes packed in `.b32` register `wreg` to FP32 and FMAs against
/// `%f_x{base}..%f_x{base+3}` into `acc_reg`.
fn emit_mxfp8_word_dot_acc(
    body: &mut Vec<String>,
    wreg: &str,
    base: usize,
    acc_reg: &str,
    use_hw_e4m3_cvt: bool,
) {
    if use_hw_e4m3_cvt {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: wreg.into() }));
        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h0")]));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h2".into()], src: "%b_qf16x2".into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h2")]));
        body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{base}")), vreg_op("%f_w0"), vreg_op(acc_reg)]));
        body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{}", base + 1)), vreg_op("%f_w1"), vreg_op(acc_reg)]));
        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h1")]));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h2".into()], src: "%b_qf16x2".into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h2")]));
        body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{}", base + 2)), vreg_op("%f_w0"), vreg_op(acc_reg)]));
        body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{}", base + 3)), vreg_op("%f_w1"), vreg_op(acc_reg)]));
    } else {
        body.emit(Line::scalar(Alu::MovB32, "%r_w4", [vreg_op(wreg)]));
        for bi in 0..4usize {
            if bi == 0 {
                body.emit(Line::scalar(Alu::AndB32, "%r_sb", [vreg_op("%r_w4"), ins::Operand::Imm(ins::Imm::Hex(0xFF))]));
            } else {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sb", [vreg_op("%r_w4"), imm((bi * 8) as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_sb", [vreg_op("%r_sb"), ins::Operand::Imm(ins::Imm::Hex(0xFF))]));
            }
            emit_e4m3_byte_to_f32(body, "%r_sb", "%f_w0");
            body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{}", base + bi)), vreg_op("%f_w0"), vreg_op(acc_reg)]));
        }
    }
}

/// Decodes 8 packed NVFP4 E2M1 nibbles in `.b32` register `wreg` to FP32 (using hardware Blackwell
/// `cvt.rn.f16x2.e2m1x2` when `use_hw_e2m1_cvt` is true) and FMAs against `%f_x0..%f_x7` into `acc_reg`.
fn emit_nvfp4_word_dot_acc(
    body: &mut Vec<String>,
    wreg: &str,
    acc_reg: &str,
    use_hw_e2m1_cvt: bool,
) {
    if use_hw_e2m1_cvt {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%b8_w0".into(), "%b8_w1".into(), "%b8_w2".into(), "%b8_w3".into()], src: wreg.into() }));
        for bi in 0..4usize {
            body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%b_qf16x2", [vreg_op(&format!("%b8_w{bi}"))]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf16x2".into() }));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h1")]));
            body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{}", bi * 2)), vreg_op("%f_w0"), vreg_op(acc_reg)]));
            body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{}", bi * 2 + 1)), vreg_op("%f_w1"), vreg_op(acc_reg)]));
        }
    } else {
        body.emit(Line::scalar(Alu::MovB32, "%r_w4", [vreg_op(wreg)]));
        for ni in 0..8usize {
            if ni == 0 {
                body.emit(Line::scalar(Alu::AndB32, "%r_sb", [vreg_op("%r_w4"), imm(15)]));
            } else {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sb", [vreg_op("%r_w4"), imm((ni * 4) as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_sb", [vreg_op("%r_sb"), imm(15)]));
            }
            emit_e2m1_nib_to_f32(body, "%r_sb", "%f_w0");
            body.emit(Line::scalar(Alu::FmaF32, acc_reg, [vreg_op(&format!("%f_x{ni}")), vreg_op("%f_w0"), vreg_op(acc_reg)]));
        }
    }
}

/// Decodes one E4M3FN byte in `byte_u32` (`0..=255`) into exact FP32 `dst_f32`, using hardware
/// `cvt.rn.f16x2.e4m3x2` on `sm_89+` (`use_hw_e4m3_cvt`) or software bit-extraction on `sm_80`/`sm_86`.
fn emit_e4m3_scale_byte_to_f32(
    body: &mut Vec<String>,
    byte_u32: &str,
    dst_f32: &str,
    use_hw_e4m3_cvt: bool,
) {
    if use_hw_e4m3_cvt {
        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op(byte_u32)]));
        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%uh0")]));
        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h0")]));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf16x2".into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, dst_f32, [vreg_op("%h0")]));
    } else {
        emit_e4m3_byte_to_f32(body, byte_u32, dst_f32);
    }
}

/// Emits Stage 4 skinny-M / decode Split-K GEMV (`emit_splitk_gemv_ptx`) across `sm_80`..`sm_120a`.
///
/// Grid: `(ceil(out_n / tile_n), ceil(M_out / tile_m), splits)`, block: `(64, 1, 1)` (`num_warps = 2`, `smem = 0`).
/// When `splits == 1`, fuses gated SwiGLU/GeGLU + bias + residual + direct narrow-dtype store in
/// one launch; when `splits > 1`, emits FP32 partials consumed by [`emit_splitk_gemv_merge_ptx`].
pub fn emit_splitk_gemv_ptx(spec: SplitKGemvSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_splitk_gemv_ptx_with_facts(spec, facts)
}

fn gemv_uses_hw_e4m3_cvt(scale_mode: GemmScaleMode, facts: NvidiaTargetFacts) -> bool {
    matches!(scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8)
        && facts.supports_fp8
}

/// Plans Stage 4 skinny-M / decode Split-K GEMV under explicit [`NvidiaTargetFacts`] without
/// emitting PTX or running `audit_protocol`.
pub fn plan_splitk_gemv_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    plan_splitk_gemv_hooked(spec, facts, Hooks::default())
}

/// [`plan_splitk_gemv_with_facts`], W read through its program where `hooks` names one (`hooked::Read`: W as it
/// lies, its elements or packed codes, each made the product's element), its sides the kernel's last arguments.
/// A GEMV runs W's program alone: one at A or at its output is declined, as one the product does not fit.
pub fn plan_splitk_gemv_hooked(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    if !matches!(spec.req.kind, GemmKernelKind::SplitKGemv) || facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if hooks.epilogue.is_some() || hooks.a.is_some() {
        return Err(GemmPlanError::ProgramUnfit);
    }
    hooks.admitted(spec.req, spec.round_pre_act, facts)?;
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(GemmPlanError::UnsupportedDTypeOnTarget);
    }
    // W read through its program makes each element on the FMA lanes, a row a block, where no tile is asked for.
    let req = match hooks.b {
        Some(_) if spec.req.requested_tile_m == 0 => GemmPlanRequest { requested_tile_m: 1, ..spec.req },
        _ => spec.req,
    };
    let plan: GemmLaunchPlan = derive_gemm_plan(req, facts)?;
    let rows = plan.tile_m;
    if rows > 1 && hooks.b.is_some() {
        return Err(GemmPlanError::ProgramUnfit);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let fused_epilogue = splits == 1;
    let block_k = plan.tile_k;
    let block_n = plan.tile_n;
    let threads = plan.threads_per_block;

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        // `mma.sync` is the native product of the families that have no other; elsewhere it is an ordinary instruction.
        uses_mma: rows > 1
            && matches!(facts.family, ProductPath::MmaSync(_)),
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let is_mxfp8_w =
        matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8);
    let is_nvfp4_w =
        matches!(req.scale_mode, GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::WeightOnlyNvFp4);
    let is_quant_w = is_mxfp8_w || is_nvfp4_w;
    let use_hw_e4m3_cvt = gemv_uses_hw_e4m3_cvt(req.scale_mode, facts);
    let use_hw_e4m3_scale = is_nvfp4_w && facts.supports_fp8;
    let use_hw_e2m1_cvt = is_nvfp4_w && facts.supports_fp4;
    let isa_plan = legalize_gemm_aux_request(
        legalize_req,
        facts,
        if use_hw_e2m1_cvt {
            crate::codegen::ir::MmaDType::NvFp4
        } else if use_hw_e4m3_cvt || use_hw_e4m3_scale {
            crate::codegen::ir::MmaDType::F8E4M3
        } else {
            req.dtype
        },
        req.output_dtype,
    )?;

    let spec_key = format!(
        "rime_gemv_{}{}_{}_{}_bk{}_sp{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if is_quant_w {
            format!("_{}", req.scale_mode.tag())
        } else {
            String::new()
        },
        req.output_dtype.tag(),
        req.epilogue.tag(),
        block_k,
        splits,
        if rows > 1 { format!("_r{rows}") } else { String::new() },
        if has_routes { "_rout" } else { "_dense" },
        if spec.round_pre_act { "_rpa" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        hooks.tag(),
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_gemv_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let in_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_mask = gemv_output_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let u8_mask = dtype_bit(BufferDType::U8);
    let fp8_u8_mask = dtype_bit(BufferDType::F8E4M3Fn) | u8_mask;
    let e8m0_u8_mask = dtype_bit(BufferDType::F8E8M0Fnu) | u8_mask;
    let d_any = DimConstraint::AnyPos;
    let x_k_rule = if let Some(planned) = hooks.packed_depth(req) {
        // A packed W's K is the planned one (`Hooks::packed_depth`).
        planned
    } else if is_mxfp8_w {
        DimConstraint::MultipleOf(32)
    } else if is_nvfp4_w {
        DimConstraint::MultipleOf(16)
    } else if rows > 1 {
        // The tensor cores' lanes read X and W in whole 16-byte words.
        DimConstraint::MultipleOf(8)
    } else {
        d_any
    };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    // W read through its program lies as it is stored: its own type's elements, or packed words along K.
    let w_k_rule = match hooks.b {
        Some(read) => read.stored.depth_rule(0, 1).ok_or(GemmPlanError::ProgramUnfit)?,
        None if is_nvfp4_w => DimConstraint::DivArgDim { arg: 0, dim: 1, div: 2 },
        None => eq_k,
    };
    let (w_mask, w_same_dtype) = if let Some(read) = hooks.b {
        (read.stored.buffer_mask(), None)
    } else if is_mxfp8_w {
        (fp8_u8_mask, None)
    } else if is_nvfp4_w {
        (u8_mask, None)
    } else {
        (in_mask, Some(0))
    };
    let w_n_dim: u8 = if has_routes { 1 } else { 0 };
    let eq_n = DimConstraint::EqArgDim { arg: 1, dim: w_n_dim };
    let out_n_dim = if paired {
        DimConstraint::DivArgDim { arg: 1, dim: w_n_dim, div: 2 }
    } else {
        eq_n
    };

    let mut ab = GemmAbiBuilder::new(14);
    ab.push_device_arg("p_x", gemm_buf_2d(in_mask, d_any, x_k_rule));
    let w_spec = if has_routes {
        FormalBufferSpec { same_dtype_as_arg: w_same_dtype, ..gemm_buf_3d(w_mask, d_any, d_any, w_k_rule) }
    } else {
        FormalBufferSpec { same_dtype_as_arg: w_same_dtype, ..gemm_buf_2d(w_mask, d_any, w_k_rule) }
    };
    ab.push_device_arg("p_w", w_spec);
    if has_routes {
        ab.push_device_arg("p_routes", gemm_buf_1d(s32_mask, DimConstraint::MultipleOfArgDim { arg: 0, dim: 0 }));
    }
    if is_quant_w {
        let sf_div: u16 = if is_nvfp4_w { 16 } else { 32 };
        let sf_mask = if is_nvfp4_w { fp8_u8_mask } else { e8m0_u8_mask };
        let sf_k = DimConstraint::DivArgDim { arg: 0, dim: 1, div: sf_div };
        let sf_spec = if has_routes {
            gemm_buf_3d(sf_mask, DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n, sf_k)
        } else {
            gemm_buf_2d(sf_mask, eq_n, sf_k)
        };
        ab.push_device_arg("p_wsf", sf_spec);
    }
    let m_out_arg: u8 = if has_routes { 2 } else { 0 };
    let eq_m_out = DimConstraint::EqArgDim { arg: m_out_arg, dim: 0 };
    if fused_epilogue && req.epilogue.has_bias() {
        let b_spec = if has_routes {
            gemm_buf_2d(f32_mask, DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n)
        } else {
            gemm_buf_1d(f32_mask, eq_n)
        };
        ab.push_device_arg("p_bias", b_spec);
    }
    if fused_epilogue && req.epilogue.has_residual() {
        ab.push_device_arg("p_residual", gemm_buf_2d(out_mask, eq_m_out, out_n_dim));
    }
    if fused_epilogue && req.accumulate {
        ab.push_acc_in(gemm_buf_2d(out_mask, eq_m_out, out_n_dim), false);
    }
    let ret_spec = if splits == 1 {
        gemm_buf_2d(out_mask, eq_m_out, out_n_dim)
    } else if paired {
        gemm_buf(f32_mask, 4, [eq_m_out, DimConstraint::Fixed(splits.into()), DimConstraint::Fixed(2), out_n_dim, d_any])
    } else {
        gemm_buf_3d(f32_mask, eq_m_out, DimConstraint::Fixed(splits.into()), out_n_dim)
    };
    ab.push_ret("p_out", ret_spec);
    ab.push_scalar_u32s(&[
        ("p_m_src", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_m_out", ScalarParamRule::EqArgDim { arg: m_out_arg, dim: 0 }),
        ("p_n", ScalarParamRule::EqArgDim { arg: 1, dim: w_n_dim }),
        ("p_k", ScalarParamRule::EqArgDim { arg: 0, dim: 1 }),
        ("p_groups", if has_routes { ScalarParamRule::EqArgDim { arg: 1, dim: 0 } } else { ScalarParamRule::Fixed(1) }),
    ]);
    if is_nvfp4_w {
        ab.push_scalar_f32("p_w_tscale", ScalarParamRule::Any);
    }
    if let Some(read) = hooks.b {
        let groups = if has_routes { DimConstraint::EqArgDim { arg: 1, dim: 0 } } else { d_any };
        let extents = Extents { rows: Extent::of(1, w_n_dim), cols: Extent::of(0, 1), groups };
        Hooked::of(read.program, Role::B).declare(&mut ab.declared(), extents)?;
    }

    let grid_n_div = if paired { block_n * 2 } else { block_n };
    let grid = [
        GridDimRule::CeilDivArgDim { arg: 1, dim: w_n_dim, div: grid_n_div, mul: 1 },
        if rows > 1 {
            GridDimRule::CeilDivArgDim { arg: m_out_arg, dim: 0, div: rows, mul: 1 }
        } else {
            GridDimRule::EqArgDim { arg: m_out_arg, dim: 0 }
        },
        GridDimRule::Fixed(splits),
    ];
    Ok(PlannedGemmKernel::auxiliary(spec.target_sm, isa_plan, plan, kernel_name, ab.build_abi(threads, grid, 0)))
}

/// Emits Stage 4 skinny-M / decode Split-K GEMV under explicit [`NvidiaTargetFacts`].
pub fn emit_splitk_gemv_ptx_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    emit_splitk_gemv_ptx_hooked(spec, facts, Hooks::default())
}

/// [`emit_splitk_gemv_ptx_with_facts`], W read through its program where `hooks` names one
/// ([`plan_splitk_gemv_hooked`]): each thread's depths of W loaded as W lies, run through the program at their
/// row and depth, and multiplied as the product's elements, as a tensor core multiplies them.
pub fn emit_splitk_gemv_ptx_hooked(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_splitk_gemv_hooked(spec, facts, hooks)?;
    let read = hooks.b;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    if plan.tile_m > 1 {
        return emit_tensor_gemv(spec, facts, planned, plan);
    }
    let req = spec.req;
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let fused_epilogue = splits == 1;
    let block_k = plan.tile_k;
    let block_n = plan.tile_n; // 16
    let threads = plan.threads_per_block; // 64
    let elem_bytes = spec.io_dtype.element_bytes();
    let vec_elems = 16 / elem_bytes; // 8 for BF16/F16, 4 for F32
    let k_lanes: u32 = if paired { 8 } else { 16 };
    let cols_per_thread: u32 = if paired { 2 } else { 4 };
    let vec_step_k = k_lanes * vec_elems; // 128 unpaired BF16, 64 paired BF16
    let is_mxfp8_w =
        matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::WeightOnlyMxFp8);
    let is_nvfp4_w =
        matches!(req.scale_mode, GemmScaleMode::BlockScaledNvFp4 | GemmScaleMode::WeightOnlyNvFp4);
    let is_quant_w = is_mxfp8_w || is_nvfp4_w;
    let use_hw_e4m3_cvt = gemv_uses_hw_e4m3_cvt(req.scale_mode, facts);
    let use_hw_e4m3_scale = is_nvfp4_w && facts.supports_fp8;
    let use_hw_e2m1_cvt = is_nvfp4_w && facts.supports_fp4;

    let mut body = Vec::with_capacity(288);
    body.push("// Stage 4 Skinny-M / Routed-Vector Split-K GEMV (LDG.E.128, 2 warps, 0 SMEM, 0 spills)".into());
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(&mut body, &[("%rd_x", "p_x"), ("%rd_w", "p_w")]);
    if has_routes {
        emit_load_global_ptr(&mut body, "%rd_routes", "p_routes");
    }
    if is_quant_w {
        emit_load_global_ptr(&mut body, "%rd_wsf", "p_wsf");
    }
    if is_nvfp4_w {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_wtscale".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_w_tscale".into()), offset: 0 } }));
    }
    if fused_epilogue && req.epilogue.has_bias() {
        emit_load_global_ptr(&mut body, "%rd_bias", "p_bias");
    }
    if fused_epilogue && req.epilogue.has_residual() {
        emit_load_global_ptr(&mut body, "%rd_res", "p_residual");
    }
    if fused_epilogue && req.accumulate {
        emit_load_global_ptr(&mut body, "%rd_acc_in", "p_acc_in");
    }
    emit_load_global_ptr(&mut body, "%rd_out", "p_out");
    emit_load_u32_params(
        &mut body,
        &[("%r_M_src", "p_m_src"), ("%r_M_out", "p_m_out"), ("%r_N", "p_n"), ("%r_K", "p_k"), ("%r_G", "p_groups")],
    );
    hooks.loads(&mut body);

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_nt", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_m", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_m"), vreg_op("%r_M_out")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));

    if paired {
        body.emit(Line::scalar(Alu::ShrU32, "%r_ldo", [vreg_op("%r_N"), imm(1)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_kl", [vreg_op("%r_tid"), imm(7)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_nl", [vreg_op("%r_tid"), imm(3)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_ldo", [vreg_op("%r_N")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_kl", [vreg_op("%r_tid"), imm(15)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_nl", [vreg_op("%r_tid"), imm(4)]));
    }
    body.emit(Line::scalar(Alu::MulLoU32, "%r_cbase", [vreg_op("%r_nt"), imm(block_n as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase", [vreg_op("%r_nl"), imm(cols_per_thread as u64), vreg_op("%r_cbase")]));

    // Resolve source token row and active expert bank (dropped routes `expert >= G` skip K-loop).
    body.emit(Line::scalar(Alu::MovU32, "%r_exp", [imm(0)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_dropped", [vreg_op("%r_tid"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))])); // false
    if has_routes {
        // Shared launch ABI guarantees `M_out = slots * M_src` with integral `slots >= 1`, so
        // `0 <= src_row = m / slots < M_src` for every `m < M_out`.
        body.emit(Line::scalar(Alu::DivU32, "%r_slots", [vreg_op("%r_M_out"), vreg_op("%r_M_src")]));
        body.emit(Line::scalar(Alu::DivU32, "%r_src_row", [vreg_op("%r_m"), vreg_op("%r_slots")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_m"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_routes"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_exp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_dropped", [vreg_op("%r_exp"), vreg_op("%r_G")]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [vreg_op("%r_m")]));
    }

    emit_part_bounds(&mut body, block_k, splits);
    body.emit(Line::scalar(Alu::SelpU32, "%r_ke", [vreg_op("%r_ks"), vreg_op("%r_ke"), vreg_op("%p_dropped")]));

    // Base pointers for `X[src_row, 0]` and `W[exp, 0, 0]` (+ optional `WSF` & `bias[exp, 0]`).
    body.emit(Line::scalar(Alu::MulLoU32, "%r_kbytes", [vreg_op("%r_K"), imm(elem_bytes as u64)]));
    if is_mxfp8_w {
        body.emit(Line::scalar(Alu::MovU32, "%r_wkbytes", [vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_wsfbytes", [vreg_op("%r_K"), imm(5)]));
    } else if is_nvfp4_w {
        body.emit(Line::scalar(Alu::ShrU32, "%r_wkbytes", [vreg_op("%r_K"), imm(1)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_wsfbytes", [vreg_op("%r_K"), imm(4)]));
    } else if let Some(read) = read {
        read.emit_row_bytes(&mut body, "%r_K", "%r_wkbytes");
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_wkbytes", [vreg_op("%r_kbytes")]));
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_src_row"), vreg_op("%r_kbytes")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_xrow", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
    if has_routes {
        body.emit(Line::scalar(Alu::SelpU32, "%r_exp_safe", [imm(0), vreg_op("%r_exp"), vreg_op("%p_dropped")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_w_stride", [vreg_op("%r_N"), vreg_op("%r_wkbytes")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_exp_safe")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_w_stride")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_wg", [vreg_op("%rd_w"), vreg_op("%rd_off")]));
        if is_quant_w {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_wsf_stride", [vreg_op("%r_N"), vreg_op("%r_wsfbytes")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_exp_safe")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_wsf_stride")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_wsfg", [vreg_op("%rd_wsf"), vreg_op("%rd_off")]));
        }
        if fused_epilogue && req.epilogue.has_bias() {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_exp_safe"), vreg_op("%r_N")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_bias", [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
        }
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_wg", [vreg_op("%rd_w")]));
        if is_quant_w {
            body.emit(Line::scalar(Alu::MovU64, "%rd_wsfg", [vreg_op("%rd_wsf")]));
        }
    }

    // Precompute column valid predicates & W (+ WSF) row pointers once outside the K-loop.
    for c in 0..cols_per_thread {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_g{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        if paired {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_u{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_cbase"), imm(c as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_c{c}"), [vreg_op("%r_col"), vreg_op("%r_ldo")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_col"), imm(0), vreg_op(&format!("%p_c{c}"))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), vreg_op("%r_wkbytes")]));
        body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wg{c}"), [vreg_op("%rd_wg"), vreg_op("%rd_off")]));
        if is_quant_w {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), vreg_op("%r_wsfbytes")]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wsfg{c}"), [vreg_op("%rd_wsfg"), vreg_op("%rd_off")]));
        }
        if paired {
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), vreg_op("%r_wkbytes")]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wu{c}"), [vreg_op("%rd_wg"), vreg_op("%rd_off")]));
            if is_quant_w {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), vreg_op("%r_wsfbytes")]));
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wsfu{c}"), [vreg_op("%rd_wsfg"), vreg_op("%rd_off")]));
            }
        }
    }

    if is_quant_w {
        // Weight-quantized block-scaled K-loop (`MXFP8`: 32 elems/blk = 2 × 16B `v4.b32`,
        // `NVFP4`: 16 elems/blk = 8B `v2.b32`). Every column's vector weight load is issued in
        // flight together before the first decode/FMA to saturate HBM bandwidth (`k_lanes=16`
        // accesses contiguous 128B/256B cache lines per column).
        let (blk_shift, blk_elems, w_bytes_per_blk) = if is_nvfp4_w {
            (4u32, 16u32, 8u32)
        } else {
            (5u32, 32u32, 32u32)
        };
        let rows_of_w: Vec<(String, String)> = (0..cols_per_thread)
            .flat_map(|c| {
                let gate = (format!("%rd_wg{c}"), format!("%f_bg{c}"));
                let up = paired.then(|| (format!("%rd_wu{c}"), format!("%f_bu{c}")));
                std::iter::once(gate).chain(up)
            })
            .collect();
        body.emit(Line::scalar(Alu::ShrU32, "%r_kb", [vreg_op("%r_ks"), imm(blk_shift as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_kb_end", [vreg_op("%r_ke"), imm(blk_shift as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kb", [vreg_op("%r_kb"), vreg_op("%r_kl")]));
        body.emit(Line::Label("L_QBLK_LOOP".into()));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kb"), vreg_op("%r_kb_end")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_REDUCE".into() }));
        for c in 0..cols_per_thread {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_bg{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            if paired {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_bu{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        }
        body.emit(Line::scalar(Alu::MulLoU32, "%r_k", [vreg_op("%r_kb"), imm(blk_elems as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_k"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_woff", [vreg_op("%r_kb"), imm(w_bytes_per_blk as u64)]));
        if is_nvfp4_w {
            for (at, (row, _)) in rows_of_w.iter().enumerate() {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&row), vreg_op("%rd_woff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("%b_wv{}", at * 2).into(), format!("%b_wv{}", at * 2 + 1).into()], addr: ins::Addr::from("%rd_ptr") }));
            }
            for half in 0..2usize {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_xrow"), vreg_op("%rd_koff")]));
                if half > 0 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm((half * 8 * elem_bytes as usize) as u64)]));
                }
                emit_load_8_x_f32(&mut body, spec.io_dtype, "%rd_ptr");
                for (at, (_, acc)) in rows_of_w.iter().enumerate() {
                    emit_nvfp4_word_dot_acc(&mut body, &format!("%b_wv{}", at * 2 + half), acc, use_hw_e2m1_cvt);
                }
            }
        } else {
            for half in 0..2usize {
                for (at, (row, _)) in rows_of_w.iter().enumerate() {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&row), vreg_op("%rd_woff")]));
                    let off = if half == 0 { "" } else { " + 16" };
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("%b_wv{}", at * 4).into(), format!("%b_wv{}", at * 4 + 1).into(), format!("%b_wv{}", at * 4 + 2).into(), format!("%b_wv{}", at * 4 + 3).into()], addr: ins::Addr::from(format!("%rd_ptr{off}").as_str()) }));
                }
                for sub in 0..2usize {
                    let x_off = (half * 16 + sub * 8) * elem_bytes as usize;
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_xrow"), vreg_op("%rd_koff")]));
                    if x_off > 0 {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(x_off as u64)]));
                    }
                    emit_load_8_x_f32(&mut body, spec.io_dtype, "%rd_ptr");
                    for (at, (_, acc)) in rows_of_w.iter().enumerate() {
                        emit_mxfp8_word_dot_acc(&mut body, &format!("%b_wv{}", at * 4 + sub * 2), 0, acc, use_hw_e4m3_cvt);
                        emit_mxfp8_word_dot_acc(&mut body, &format!("%b_wv{}", at * 4 + sub * 2 + 1), 4, acc, use_hw_e4m3_cvt);
                    }
                }
            }
        }

        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_kboff", [vreg_op("%r_kb")]));
        for c in 0..cols_per_thread {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_wsfg{c}")), vreg_op("%rd_kboff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_sb".into()], addr: ins::Addr::from("%rd_ptr") }));
            if is_nvfp4_w {
                emit_e4m3_scale_byte_to_f32(&mut body, "%r_sb", "%f_wsc", use_hw_e4m3_scale);
            } else {
                emit_ue8m0_byte_to_f32(&mut body, "%r_sb", "%f_wsc");
            }
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_g{c}"), [vreg_op(&format!("%f_bg{c}")), vreg_op("%f_wsc"), vreg_op(&format!("%f_g{c}"))]));
            if paired {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_wsfu{c}")), vreg_op("%rd_kboff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_sb".into()], addr: ins::Addr::from("%rd_ptr") }));
                if is_nvfp4_w {
                    emit_e4m3_scale_byte_to_f32(&mut body, "%r_sb", "%f_wsc", use_hw_e4m3_scale);
                } else {
                    emit_ue8m0_byte_to_f32(&mut body, "%r_sb", "%f_wsc");
                }
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_u{c}"), [vreg_op(&format!("%f_bu{c}")), vreg_op("%f_wsc"), vreg_op(&format!("%f_u{c}"))]));
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_kb", [vreg_op("%r_kb"), imm(k_lanes as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_QBLK_LOOP".into() }));
    } else if let Some(read) = read {
        // W read through its program (`hooked::Read`): each thread's depths `k_lanes` apart, adjacent threads' at
        // adjacent depths (so at adjacent words of a packed W's streams), each element or its codes loaded as W
        // lies, made the product's element by the program at its row and depth, and multiplied by X's.
        let hooked = Hooked::of(read.program, Role::B);
        let lanes: Vec<String> = match read.stored {
            Stored::Elements(_) | Stored::SignedI8 => vec!["%f_w1".into()],
            Stored::Packed(packing) => (0..packing.planes().count()).map(|p| format!("%r_sg_code{p}")).collect(),
        };
        let lanes: Vec<&str> = lanes.iter().map(String::as_str).collect();
        let group = has_routes.then_some("%r_exp_safe");
        let weighed = |body: &mut Vec<String>, row: &str, acc: &str| {
            emit_read_lanes(body, read.stored, "%rd_wg", (row, "%r_K"), "%r_k", &lanes);
            let element = Element { row, col: "%r_k", stored: row, group, rows: "%r_N", cols: "%r_K" };
            let made = hooked.element(body, &lanes, element, req.accurate);
            body.push(format!("mov.f32 %f_w0, {made};"));
            emit_round_to_io_f32(body, "%f_w0", spec.io_dtype);
            body.emit(Line::scalar(Alu::FmaF32, acc, [vreg_op("%f_x0"), vreg_op("%f_w0"), vreg_op(acc)]));
        };
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_ks"), vreg_op("%r_kl")]));
        body.emit(Line::Label("L_READ_LOOP".into()));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), vreg_op("%r_ke")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_REDUCE".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_k"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_xrow"), vreg_op("%rd_koff")]));
        emit_scalar_load_to_f32(&mut body, "%f_x0", "%rd_ptr", spec.io_dtype);
        for c in 0..cols_per_thread {
            body.emit(Line::guarded(&format!("%p_c{c}"), true, Typed::Bra { target: format!("L_RC_{c}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_cbase"), imm(c as u64)]));
            weighed(&mut body, "%r_col", &format!("%f_g{c}"));
            if paired {
                body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), vreg_op("%r_ldo")]));
                weighed(&mut body, "%r_col", &format!("%f_u{c}"));
            }
            body.emit(Line::Label(format!("L_RC_{c}")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(k_lanes as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_READ_LOOP".into() }));
    } else {
        // 16 bytes at a time (`LDG.E.128`) where X, W and all their rows start at a multiple of 16 bytes: `[k_start,
        // k_vec_end)` so, and the rest one by one.
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_x")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_k", [vreg_op("%rd_w")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_kbytes")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_unaligned", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::guarded("%p_unaligned", false, Typed::Bra { target: "L_SCAL_LOOP_INIT".into() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_ke"), vreg_op("%r_ks")]));
        body.push(format!("and.b32 %r_tmp, %r_tmp, 0x{:08X};", !(vec_elems - 1)));
        body.emit(Line::scalar(Alu::AddU32, "%r_k_vec_end", [vreg_op("%r_ks"), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_ks")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_k", [vreg_op("%r_kl"), imm(vec_elems as u64), vreg_op("%r_k")]));
        body.emit(Line::Label("L_VEC_LOOP".into()));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), vreg_op("%r_k_vec_end")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_SCAL_TAIL_CHECK".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_k"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_xrow"), vreg_op("%rd_koff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_x0".into(), "%b_x1".into(), "%b_x2".into(), "%b_x3".into()], addr: ins::Addr::from("%rd_ptr") }));
        // Every column's W words in flight at once (a column past N reads row 0, its sum not stored), then the FMAs.
        let rows_of_w: Vec<(String, String)> = (0..cols_per_thread)
            .flat_map(|c| {
                let gate = (format!("%rd_wg{c}"), format!("%f_g{c}"));
                let up = paired.then(|| (format!("%rd_wu{c}"), format!("%f_u{c}")));
                std::iter::once(gate).chain(up)
            })
            .collect();
        let words = |at: usize| -> Vec<String> { (0..4).map(|i| format!("%b_wv{}", at * 4 + i)).collect() };
        for (at, (row, _)) in rows_of_w.iter().enumerate() {
            let w = words(at);
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row), vreg_op("%rd_koff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![ins::Reg::from(&w[0].to_string()[..]), ins::Reg::from(&w[1].to_string()[..]), ins::Reg::from(&w[2].to_string()[..]), ins::Reg::from(&w[3].to_string()[..])], addr: ins::Addr::from("%rd_ptr") }));
        }
        for (at, (_, acc)) in rows_of_w.iter().enumerate() {
            emit_v4_dot_acc(&mut body, spec.io_dtype, &words(at), acc);
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(vec_step_k as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_VEC_LOOP".into() }));

        // Scalar tail covers strictly `[k_vec_end, k_end)` with zero double-counting of vector lanes.
        body.emit(Line::Label("L_SCAL_TAIL_CHECK".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k_vec_end"), vreg_op("%r_kl")]));
        body.emit(Line::instruction(Typed::Bra { target: "L_SCAL_LOOP".into() }));

        body.emit(Line::Label("L_SCAL_LOOP_INIT".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_ks"), vreg_op("%r_kl")]));
        body.emit(Line::Label("L_SCAL_LOOP".into()));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), vreg_op("%r_ke")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_REDUCE".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_k"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_xrow"), vreg_op("%rd_koff")]));
        emit_scalar_load_to_f32(&mut body, "%f_x0", "%rd_ptr", spec.io_dtype);
        for c in 0..cols_per_thread {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_wg{c}")), vreg_op("%rd_koff")]));
            emit_scalar_load_to_f32(&mut body, "%f_w0", "%rd_ptr", spec.io_dtype);
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_g{c}"), [vreg_op("%f_x0"), vreg_op("%f_w0"), vreg_op(&format!("%f_g{c}"))]));
            if paired {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_wu{c}")), vreg_op("%rd_koff")]));
                emit_scalar_load_to_f32(&mut body, "%f_w0", "%rd_ptr", spec.io_dtype);
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_u{c}"), [vreg_op("%f_x0"), vreg_op("%f_w0"), vreg_op(&format!("%f_u{c}"))]));
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(k_lanes as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_SCAL_LOOP".into() }));
    }

    // ONE warp-butterfly reduction across `k_lanes` (all inside the same warp -> 0 SMEM, 0 bar.sync!).
    body.emit(Line::Label("L_REDUCE".into()));
    let deltas: &[u32] = if paired { &[4, 2, 1] } else { &[8, 4, 2, 1] };
    for c in 0..cols_per_thread {
        for &d in deltas {
            body.emit(Line::scalar(Alu::MovB32, "%b_si", [vreg_op(&format!("%f_g{c}"))]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_so".into(), src: "%b_si".into(), lane: imm(d as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, "%f_tmp", [vreg_op("%b_so")]));
            body.emit(Line::scalar(Alu::AddF32, &format!("%f_g{c}"), [vreg_op(&format!("%f_g{c}")), vreg_op("%f_tmp")]));
        }
        if paired {
            for &d in deltas {
                body.emit(Line::scalar(Alu::MovB32, "%b_si", [vreg_op(&format!("%f_u{c}"))]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_so".into(), src: "%b_si".into(), lane: imm(d as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_tmp", [vreg_op("%b_so")]));
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_u{c}"), [vreg_op(&format!("%f_u{c}")), vreg_op("%f_tmp")]));
            }
        }
    }

    // Only `k_lane == 0` writes the finalized output or split-K FP32 partials.
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_not_k0", [vreg_op("%r_kl"), imm(0)]));
    body.emit(Line::guarded("%p_not_k0", false, Typed::Bra { target: "L_EXIT".into() }));
    if is_nvfp4_w {
        for c in 0..cols_per_thread {
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_g{c}"), [vreg_op(&format!("%f_g{c}")), vreg_op("%f_wtscale")]));
            if paired {
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_u{c}"), [vreg_op(&format!("%f_u{c}")), vreg_op("%f_wtscale")]));
            }
        }
    }
    let bias_ptr = (fused_epilogue && req.epilogue.has_bias()).then_some("%rd_bias");
    let res_ptr = (fused_epilogue && req.epilogue.has_residual()).then_some("%rd_res");
    let acc_in_ptr = (fused_epilogue && req.accumulate).then_some("%rd_acc_in");

    let in_fours = !paired && (splits > 1 || matches!(req.output_dtype, GemmOutputDType::F32));
    for c in 0..cols_per_thread {
        body.emit(Line::guarded(&format!("%p_c{c}"), true, Typed::Bra { target: format!("L_ST_{c}") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_cbase"), imm(c as u64)]));
        if splits == 1 {
            if paired {
                emit_gated_store(&mut body, spec, &format!("%f_g{c}"), &format!("%f_u{c}"));
            } else {
                let reg = format!("%f_g{c}");
                if has_routes && req.epilogue.has_bias() {
                    body.emit(Line::guarded("%p_dropped", false, Typed::Bra { target: format!("L_SKIP_B_{c}") }));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_col"), imm(4)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_ep_off")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                    body.emit(Line::scalar(Alu::AddF32, &reg, [vreg_op(&reg), vreg_op("%f_ep_tmp")]));
                    body.emit(Line::Label(format!("L_SKIP_B_{c}")));
                }
                emit_epilogue_elem_f32(
                    &mut body,
                    &reg,
                    req.epilogue,
                    req.output_dtype,
                    req.accurate,
                    if has_routes { None } else { bias_ptr },
                    res_ptr,
                    acc_in_ptr,
                    "%r_m",
                    "%r_col",
                    "%r_ldo",
                );
                if !in_fours {
                    emit_epilogue_store_f32(
                        &mut body,
                        &reg,
                        req.output_dtype,
                        "%rd_out",
                        "%r_m",
                        "%r_col",
                        "%r_ldo",
                    );
                }
            }
        } else if paired {
            emit_part_at(&mut body, splits, "%r_m", "%r_col");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_g{c}"))], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_ldo"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_u{c}"))], addr: ins::Addr::from("%rd_ptr") }));
        }
        body.emit(Line::Label(format!("L_ST_{c}")));
    }

    if in_fours {
        body.emit(Line::guarded("%p_c0", true, Typed::Bra { target: "L_EXIT".into() }));
        emit_part_at(&mut body, splits, "%r_m", "%r_cbase");
        body.emit(Line::guarded("%p_c3", true, Typed::Bra { target: "L_ONE_BY_ONE".into() }));
        emit_branch_unless_vector_aligned(&mut body, "%rd_ptr", "L_ONE_BY_ONE");
        let four = ["%f_g0", "%f_g1", "%f_g2", "%f_g3"];
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &four, ReductionIoDType::F32);
        body.emit(Line::instruction(Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::Label("L_ONE_BY_ONE".into()));
        for c in 0..cols_per_thread {
            body.emit(Line::guarded(&format!("%p_c{c}"), false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_g{c}"))], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: (4 * c) as i64 } }));
        }
    }

    body.emit(Line::Label("L_EXIT".into()));
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));

    let mut pred_names: Vec<String> = vec![
        "%p_oob".into(),
        "%p_dropped".into(),
        "%p_unaligned".into(),
        "%p_kdone".into(),
        "%p_not_k0".into(),
        "%p_sig_zero".into(),
        "%p_sub_done".into(),
        "%p_n0".into(),
        "%p_low".into(),
    ];
    let mut u64_names: Vec<String> = vec![
        "%rd_x".into(),
        "%rd_w".into(),
        "%rd_wsf".into(),
        "%rd_routes".into(),
        "%rd_bias".into(),
        "%rd_res".into(),
        "%rd_acc_in".into(),
        "%rd_out".into(),
        "%rd_xrow".into(),
        "%rd_wg".into(),
        "%rd_wsfg".into(),
        "%rd_w_stride".into(),
        "%rd_wsf_stride".into(),
        "%rd_off".into(),
        "%rd_koff".into(),
        "%rd_woff".into(),
        "%rd_kboff".into(),
        "%rd_ptr".into(),
        "%rd_ep_off".into(),
        "%rd_ep_ptr".into(),
    ];
    let mut f32_names: Vec<String> = vec![
        "%f_x0".into(),
        "%f_x1".into(),
        "%f_x2".into(),
        "%f_x3".into(),
        "%f_x4".into(),
        "%f_x5".into(),
        "%f_x6".into(),
        "%f_x7".into(),
        "%f_w0".into(),
        "%f_w1".into(),
        "%f_wsc".into(),
        "%f_wtscale".into(),
        "%f_tmp".into(),
        "%f_ep_tmp".into(),
        "%f_ep_tmp2".into(),
        "%f_sig_tmp".into(),
        "%f_one_m_sig".into(),
        "%f_hk_x2".into(),
        "%f_hk_t0".into(),
        "%f_hk_t1".into(),
        "%f_hk_sig".into(),
    ];
    for c in 0..cols_per_thread {
        pred_names.push(format!("%p_c{c}"));
        u64_names.push(format!("%rd_wg{c}"));
        u64_names.push(format!("%rd_wsfg{c}"));
        f32_names.push(format!("%f_g{c}"));
        f32_names.push(format!("%f_bg{c}"));
        if paired {
            u64_names.push(format!("%rd_wu{c}"));
            u64_names.push(format!("%rd_wsfu{c}"));
            f32_names.push(format!("%f_u{c}"));
            f32_names.push(format!("%f_bu{c}"));
        }
    }

    let mut reg_decls = vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: pred_names },
        PtxRegDecl::bank(PtxType::B32, "%b_wv", cols_per_thread * if paired { 8 } else { 4 }),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_x0", "%b_x1", "%b_x2", "%b_x3", "%b_w0", "%b_w1", "%b_w2", "%b_w3",
                "%b_si", "%b_so", "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M_src", "%r_M_out", "%r_N", "%r_K", "%r_G", "%r_ldo", "%r_tid", "%r_m",
                "%r_nt", "%r_sp", "%r_kl", "%r_nl", "%r_low", "%r_cbase", "%r_col", "%r_exp", "%r_exp_safe",
                "%r_slots", "%r_src_row", "%r_ksteps", "%r_ks", "%r_ke", "%r_k_vec_end",
                "%r_kbytes", "%r_wkbytes", "%r_wsfbytes", "%r_k", "%r_kb", "%r_kb_end", "%r_sub",
                "%r_w4", "%r_sb", "%r_nmag", "%r_nsgn", "%r_nbits", "%r_tmp",
                "%r_cvt",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_names },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];
    if use_hw_e2m1_cvt {
        reg_decls.push(PtxRegDecl::named(PtxType::B8, &["%b8_w0", "%b8_w1", "%b8_w2", "%b8_w3"]));
    }
    if read.is_some() {
        // Where W's elements or codes lie in its rows (`staging::emit_read_lanes`), and a packed W's codes.
        reg_decls.extend([
            PtxRegDecl::named(PtxType::U32, &["%r_sg_gw", "%r_sg_in", "%r_sg_wi", "%r_sg_sh"]),
            PtxRegDecl::bank(PtxType::U32, "%r_sg_code", 2),
            PtxRegDecl::named(PtxType::U64, &["%rd_sg_off", "%rd_sg_at"]),
        ]);
    }

    let resident = gemv_resident(facts, threads, gemv_registers(1, block_k, req.scale_mode));
    let kernel = block_kernel(
        planned.kernel_name, planned.params, [threads, 1, 1],
        (Some(resident), None), None,
        reg_decls, body.into(),
    );
    certify_kernel(Emitter::SplitKGemv, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

/// The tensor cores' vector product ([`gemv_rows`] above 1, a dense W of the rows' own type): each warp's four m16n8
/// fragments of W (a gated pair's two of gates beside their two of ups), loaded straight from W in 16-byte words,
/// multiply all of the block's 16 or 32 rows (`mma.sync.aligned.m16n8k16`, FP32 sums), so each of W's loads feeds every
/// row. Lane `q` of a quad reads the 8-element words at `8q` and `32 + 8q` of each 64-element run of K, of its W row
/// and its X rows alike, as the fragments' depths in that order: each of X's elements meets its own of W's once. A word
/// past the part's end is zeros in both; rows past M and columns past N read row 0 and are not stored (a launch has one
/// of each). One part's sums take the epilogue; more parts' FP32 sums are each part's, `[M, splits, N]` (a gated pair
/// `[M, splits, 2, N/2]`), for [`emit_splitk_gemv_merge_ptx`]. X and W start at 16-byte boundaries, as its ABI
/// states (`BufferStarts`) and XLA lays every buffer out.
fn emit_tensor_gemv(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
    planned: PlannedGemmKernel,
    plan: GemmLaunchPlan,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let req = spec.req;
    let paired = req.epilogue.is_gated_packed();
    let rows = plan.tile_m;
    let fragments = rows / 16;
    let runs = plan.tile_k / 64;
    let splits = plan.splits;
    let fused = splits == 1;
    let warp_n = plan.tile_n / 2;
    let atoms: u32 = 4;
    let out_atoms: u32 = if paired { 2 } else { 4 };
    let eb = spec.io_dtype.element_bytes();
    let x_word = |s: u32, i: u32, h: u32, w: u32| format!("%b_xa{}", ((s * fragments + i) * 2 + h) * 8 + w);
    let w_word = |s: u32, a: u32, w: u32| format!("%b_wb{}", (s * atoms + a) * 8 + w);
    let sum = |i: u32, a: u32, r: u32| format!("%f_c{}", (i * atoms + a) * 4 + r);

    let mut body: Vec<String> = Vec::with_capacity(512);
    body.push("// Skinny-M GEMV on the tensor cores: mma.sync m16n8k16 fragments straight from global, 0 SMEM".into());
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    for (reg, param) in [("%rd_x", "p_x"), ("%rd_w", "p_w"), ("%rd_out", "p_out")] {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
    }
    let bias_ptr = (fused && req.epilogue.has_bias()).then_some("%rd_bias");
    let res_ptr = (fused && req.epilogue.has_residual()).then_some("%rd_res");
    let acc_in_ptr = (fused && req.accumulate).then_some("%rd_acc_in");
    for (reg, param) in [(bias_ptr, "p_bias"), (res_ptr, "p_residual"), (acc_in_ptr, "p_acc_in")] {
        if let Some(reg) = reg {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
        }
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M_out".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m_out".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_n".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_K".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_k".into()), offset: 0 } }));
    body.push(if paired { "shr.u32 %r_ldo, %r_N, 1;" } else { "mov.u32 %r_ldo, %r_N;" }.into());

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_g", [vreg_op("%r_lane"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_q8", [vreg_op("%r_lane"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_q8", [vreg_op("%r_q8"), imm(3)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_nt", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_mt", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_cbase", [vreg_op("%r_nt"), imm(plan.tile_n as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase", [vreg_op("%r_warp"), imm(warp_n as u64), vreg_op("%r_cbase")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_mbase", [vreg_op("%r_mt"), imm(rows as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_kbytes", [vreg_op("%r_K"), imm(eb as u64)]));
    emit_part_bounds(&mut body, plan.tile_k, splits);

    // Each lane's rows of X (`g` and `g + 8` of each m16 fragment) and its row of W of each fragment (column `g`).
    for i in 0..fragments {
        for h in 0..2 {
            let at = i * 2 + h;
            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_mbase"), imm((i * 16 + h * 8) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_g")]));
            body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_xr{at}"), [vreg_op("%r_row"), vreg_op("%r_M_out")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_row", [vreg_op("%r_row"), imm(0), vreg_op(&format!("%p_xr{at}"))]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), vreg_op("%r_kbytes")]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_xr{at}"), [vreg_op("%rd_x"), vreg_op("%rd_off")]));
        }
    }
    for a in 0..atoms {
        let (column, up) = if paired && a >= 2 { ((a - 2) * 8, true) } else { (a * 8, false) };
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_cbase"), vreg_op(&column)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), vreg_op("%r_g")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_st", [vreg_op("%r_col"), vreg_op("%r_ldo")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_col", [vreg_op("%r_col"), imm(0), vreg_op("%p_st")]));
        if up {
            body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), vreg_op("%r_ldo")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_col"), vreg_op("%r_kbytes")]));
        body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wr{a}"), [vreg_op("%rd_w"), vreg_op("%rd_off")]));
    }
    for i in 0..fragments {
        for a in 0..atoms {
            for r in 0..4 {
                body.emit(Line::scalar(Alu::MovF32, &sum(i, a, r), [ins::Operand::Imm(ins::Imm::F32(0))]));
            }
        }
    }

    // A step's runs: every lane's words loaded, then the fragments multiplied. X and W start at 16-byte
    // boundaries, as the kernel's ABI states of each buffer it reads in 16-byte words (`BufferStarts`).
    body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_ks")]));
    let half_bytes = 32 * eb;
    body.emit(Line::Label("L_TC_LOOP".into()));
    body.emit(Line::instruction(Typed::NoUnroll));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), vreg_op("%r_ke")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_TC_SUMS".into() }));
    for s in 0..runs {
        body.emit(Line::scalar(Alu::AddU32, "%r_kq", [vreg_op("%r_k"), imm((s * 64) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kq", [vreg_op("%r_kq"), vreg_op("%r_q8")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k0", [vreg_op("%r_kq"), vreg_op("%r_ke")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_kq"), imm(32)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k1", [vreg_op("%r_tmp"), vreg_op("%r_ke")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_kq"), imm(eb as u64)]));
        let load = |body: &mut Vec<String>, words: [String; 8], base: &str, row_ok: Option<String>| {
            for word in &words {
                body.emit(Line::scalar(Alu::MovB32, word, [imm(0)]));
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base), vreg_op("%rd_koff")]));
            for (half, k_ok) in [(0u32, "%p_k0"), (1, "%p_k1")] {
                let ok = match &row_ok {
                    Some(row_ok) => {
                        body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op(&row_ok), vreg_op(&k_ok)]));
                        "%p_ld"
                    }
                    None => k_ok,
                };
                let four = &words[half as usize * 4..half as usize * 4 + 4];
                body.emit(Line::guarded(ok, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![ins::Reg::from(&four[0].to_string()[..]), ins::Reg::from(&four[1].to_string()[..]), ins::Reg::from(&four[2].to_string()[..]), ins::Reg::from(&four[3].to_string()[..])], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: (half * half_bytes) as i64 } }));
            }
        };
        for i in 0..fragments {
            for h in 0..2 {
                let words = std::array::from_fn(|w| x_word(s, i, h, w as u32));
                load(&mut body, words, &format!("%rd_xr{}", i * 2 + h), Some(format!("%p_xr{}", i * 2 + h)));
            }
        }
        for a in 0..atoms {
            let words = std::array::from_fn(|w| w_word(s, a, w as u32));
            load(&mut body, words, &format!("%rd_wr{a}"), None);
        }
    }
    for s in 0..runs {
        for i in 0..fragments {
            for a in 0..atoms {
                let d_regs = [sum(i, a, 0), sum(i, a, 1), sum(i, a, 2), sum(i, a, 3)];
                let d_refs = [d_regs[0].as_str(), d_regs[1].as_str(), d_regs[2].as_str(), d_regs[3].as_str()];
                for j in 0..4 {
                    let (lo, hi) = (2 * j, 2 * j + 1);
                    let a_regs = [x_word(s, i, 0, lo), x_word(s, i, 1, lo), x_word(s, i, 0, hi), x_word(s, i, 1, hi)];
                    let b_regs = [w_word(s, a, lo), w_word(s, a, hi)];
                    let a_refs = [a_regs[0].as_str(), a_regs[1].as_str(), a_regs[2].as_str(), a_regs[3].as_str()];
                    let b_refs = [b_regs[0].as_str(), b_regs[1].as_str()];
                    cute::emit_mma_sync_atom(
                        &mut body,
                        req.dtype,
                        &d_refs,
                        &a_refs,
                        &b_refs,
                        &d_refs,
                        MmaSyncScale::None,
                    );
                }
            }
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(plan.tile_k as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_TC_LOOP".into() }));

    // Each sum's row and column: `c0, c1` row `g`, `c2, c3` row `g + 8`, columns `2q, 2q + 1` of the fragment.
    body.emit(Line::Label("L_TC_SUMS".into()));
    body.emit(Line::scalar(Alu::ShrU32, "%r_q8", [vreg_op("%r_q8"), imm(2)]));
    for i in 0..fragments {
        for a in 0..out_atoms {
            for r in 0..4 {
                let label = format!("L_TC_ST_{i}_{a}_{r}");
                body.emit(Line::scalar(Alu::AddU32, "%r_m", [vreg_op("%r_mbase"), imm((i * 16 + (r / 2) * 8) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_m", [vreg_op("%r_m"), vreg_op("%r_g")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_cbase"), imm((a * 8 + r % 2) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), vreg_op("%r_q8")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_st", [vreg_op("%r_m"), vreg_op("%r_M_out")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_ld", [vreg_op("%r_col"), vreg_op("%r_ldo")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_st", [vreg_op("%p_st"), vreg_op("%p_ld")]));
                body.emit(Line::guarded("%p_st", true, Typed::Bra { target: label.to_string() }));
                let gate = sum(i, a, r);
                if !fused {
                    emit_part_at(&mut body, splits, "%r_m", "%r_col");
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&gate)], addr: ins::Addr::from("%rd_ptr") }));
                    if paired {
                        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_ldo"), imm(4)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
                        body.push(format!("st.global.f32 [%rd_ptr], {};", sum(i, a + 2, r)));
                    }
                } else if paired {
                    emit_gated_store(&mut body, spec, &gate, &sum(i, a + 2, r));
                } else {
                    emit_epilogue_elem_f32(
                        &mut body,
                        &gate,
                        req.epilogue,
                        req.output_dtype,
                        req.accurate,
                        bias_ptr,
                        res_ptr,
                        acc_in_ptr,
                        "%r_m",
                        "%r_col",
                        "%r_ldo",
                    );
                    emit_epilogue_store_f32(&mut body, &gate, req.output_dtype, "%rd_out", "%r_m", "%r_col", "%r_ldo");
                }
                body.emit(Line::Label(label.to_string()));
            }
        }
    }
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));

    let row_lanes = fragments * 2;
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_kdone", "%p_low", "%p_k0", "%p_k1", "%p_ld", "%p_st", "%p_sig_zero"],
        ),
        PtxRegDecl::bank(PtxType::Pred, "%p_xr", row_lanes),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2"]),
        PtxRegDecl::bank(PtxType::B32, "%b_xa", runs * row_lanes * 8),
        PtxRegDecl::bank(PtxType::B32, "%b_wb", runs * atoms * 8),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M_out", "%r_N", "%r_K", "%r_ldo", "%r_tid", "%r_lane", "%r_warp", "%r_g", "%r_q8", "%r_nt",
                "%r_mt", "%r_sp", "%r_cbase", "%r_mbase", "%r_kbytes", "%r_ksteps", "%r_ks", "%r_ke", "%r_k", "%r_kq",
                "%r_row", "%r_col", "%r_m", "%r_tmp", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_w", "%rd_out", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_off", "%rd_koff", "%rd_ptr",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::U64, "%rd_xr", row_lanes),
        PtxRegDecl::bank(PtxType::U64, "%rd_wr", atoms),
        PtxRegDecl::bank(PtxType::F32, "%f_c", fragments * atoms * 4),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_tmp", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1",
                "%f_hk_sig",
            ],
        ),
    ];
    let resident = gemv_resident(facts, plan.threads_per_block, gemv_registers(rows, plan.tile_k, req.scale_mode));
    let kernel = block_kernel(
        planned.kernel_name, planned.params, [plan.threads_per_block, 1, 1],
        (Some(resident), None), None,
        reg_decls, body.into(),
    );
    certify_kernel(Emitter::SplitKGemv, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

/// The steps `[%r_ks, %r_ke)` of part `%r_sp` of `splits`, in elements, of `%r_K` in steps of `block_k`: the first
/// `ksteps % splits` parts take one more step than the others, the last ends at K.
fn emit_part_bounds(body: &mut Vec<String>, block_k: u32, splits: u32) {
    body.emit(Line::scalar(Alu::AddU32, "%r_ksteps", [vreg_op("%r_K"), imm((block_k - 1) as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_ksteps", [vreg_op("%r_ksteps"), imm(block_k as u64)]));
    if splits == 1 {
        body.emit(Line::scalar(Alu::MovU32, "%r_ks", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_ke", [vreg_op("%r_K")]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, "%r_tmp", [vreg_op("%r_ksteps"), imm(splits as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_ke", [vreg_op("%r_ksteps"), imm(splits as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_low", [vreg_op("%r_sp"), vreg_op("%r_ke")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_ke", [vreg_op("%r_sp"), vreg_op("%r_ke")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_ks", [vreg_op("%r_sp"), vreg_op("%r_tmp"), vreg_op("%r_ke")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ke", [vreg_op("%r_ks"), vreg_op("%r_tmp")]));
        body.emit(Line::guarded("%p_low", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_ke".into(), srcs: vec![vreg_op("%r_ke"), imm(1)] }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_ks", [vreg_op("%r_ks"), imm(block_k as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_ke", [vreg_op("%r_ke"), imm(block_k as u64)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_ks", [vreg_op("%r_ks"), vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_ke", [vreg_op("%r_ke"), vreg_op("%r_K")]));
    }
}

/// `%rd_ptr` at part `%r_sp`'s result for `row` and `column`: the `splits` parts lie side by side as FP32,
/// `[M_out, splits, N]` (a gated pair's halves `N/2` apart in each).
fn emit_part_at(body: &mut Vec<String>, splits: u32, row: &str, column: &str) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(row), imm(splits as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_sp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_N")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op(column)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out"), vreg_op("%rd_off")]));
}

/// A gated pair's output at `[%r_m, %r_col]`: its gate's activation (SiLU, or GELU) times its up, each rounded to the
/// rows' type first where `round_pre_act` asks, stored as the output's type.
fn emit_gated_store(body: &mut Vec<String>, spec: SplitKGemvSpec, gate: &str, up: &str) {
    let req = spec.req;
    if spec.round_pre_act {
        emit_round_to_io_f32(body, gate, spec.io_dtype);
        emit_round_to_io_f32(body, up, spec.io_dtype);
    }
    match req.epilogue {
        GemmEpilogue::GegluPacked => emit_gelu_f32(body, gate, "%f_ep_tmp", None, req.accurate),
        _ => emit_gate_act_f32(body, gate, "%f_ep_tmp", None, GateActivation::Silu, req.accurate),
    }
    if spec.round_pre_act {
        emit_round_to_io_f32(body, "%f_ep_tmp", spec.io_dtype);
    }
    body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op("%f_ep_tmp"), vreg_op(up)]));
    emit_epilogue_store_f32(body, "%f_ep_tmp", req.output_dtype, "%rd_out", "%r_m", "%r_col", "%r_ldo");
}

/// Emits the companion Split-K GEMV reduction + fused gated activation + direct narrow-dtype
/// store kernel (`emit_splitk_gemv_merge_ptx`) when `splits > 1`.
pub fn emit_splitk_gemv_merge_ptx(spec: SplitKGemvSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_splitk_gemv_merge_ptx_with_facts(spec, facts)
}

/// Plans the companion Split-K GEMV reduction kernel under explicit [`NvidiaTargetFacts`]
/// without emitting PTX or running `audit_protocol`.
pub fn plan_splitk_gemv_merge_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let merge_req = GemmPlanRequest {
        kind: GemmKernelKind::SplitKGemvMerge,
        ..spec.req
    };
    let plan = derive_gemm_plan(merge_req, facts)?;
    let req = merge_req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let threads = plan.threads_per_block; // 128

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_gemm_aux_request(legalize_req, facts, req.dtype, req.output_dtype)?;

    let spec_key = format!(
        "rime_gemv_merge_{}_{}_{}_sp{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        req.output_dtype.tag(),
        req.epilogue.tag(),
        splits,
        if has_routes { "_rout" } else { "_dense" },
        if spec.round_pre_act { "_rpa" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_gemv_merge_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let out_mask = gemv_output_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let out_n_dim_idx: u8 = if paired { 3 } else { 2 };
    let eq_out_n = DimConstraint::EqArgDim { arg: 0, dim: out_n_dim_idx };

    let mut ab = GemmAbiBuilder::new(10);
    let part_spec = if paired {
        gemm_buf(f32_mask, 4, [d_any, DimConstraint::Fixed(splits.into()), DimConstraint::Fixed(2), d_any, d_any])
    } else {
        gemm_buf_3d(f32_mask, d_any, DimConstraint::Fixed(splits.into()), d_any)
    };
    ab.push_device_arg("p_partials", part_spec);
    if has_routes && req.epilogue.has_bias() {
        ab.push_device_arg("p_routes", gemm_buf_1d(s32_mask, eq_m));
    }
    let bias_arg_idx = req.epilogue.has_bias().then(|| {
        let b_spec = if has_routes { gemm_buf_2d(f32_mask, d_any, eq_out_n) } else { gemm_buf_1d(f32_mask, eq_out_n) };
        ab.push_device_arg("p_bias", b_spec)
    });
    if req.epilogue.has_residual() {
        ab.push_device_arg("p_residual", gemm_buf_2d(out_mask, eq_m, eq_out_n));
    }
    if req.accumulate {
        ab.push_acc_in(gemm_buf_2d(out_mask, eq_m, eq_out_n), false);
    }
    ab.push_ret("p_out", gemm_buf_2d(out_mask, eq_m, eq_out_n));
    ab.push_scalar_u32s(&[
        ("p_m", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_out_n", ScalarParamRule::EqArgDim { arg: 0, dim: out_n_dim_idx }),
    ]);
    if has_routes && req.epilogue.has_bias() {
        ab.push_scalar_u32("p_groups", ScalarParamRule::EqArgDim { arg: bias_arg_idx.unwrap_or(2), dim: 0 });
    }
    let grid = [
        GridDimRule::CeilDivArgDim { arg: 0, dim: out_n_dim_idx, div: threads, mul: 1 },
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
    ];
    Ok(PlannedGemmKernel::auxiliary(spec.target_sm, isa_plan, plan, kernel_name, ab.build_abi(threads, grid, 0)))
}

/// Emits the companion Split-K GEMV reduction kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_splitk_gemv_merge_ptx_with_facts(
    spec: SplitKGemvSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_splitk_gemv_merge_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let req = GemmPlanRequest {
        kind: GemmKernelKind::SplitKGemvMerge,
        ..spec.req
    };
    let paired = req.epilogue.is_gated_packed();
    let has_routes = matches!(req.gather_mode, GemmGatherMode::GatheredRows) || req.groups > 1;
    let splits = plan.splits;
    let threads = plan.threads_per_block; // 128

    let mut body = Vec::with_capacity(144);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_part".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_partials".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_part", [vreg_op("%rd_part")]));
    if has_routes && req.epilogue.has_bias() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_routes".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_routes".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_routes", [vreg_op("%rd_routes")]));
    }
    if req.epilogue.has_bias() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_bias".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_bias".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_bias", [vreg_op("%rd_bias")]));
    }
    if req.epilogue.has_residual() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_res".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_residual".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_res", [vreg_op("%rd_res")]));
    }
    if req.accumulate {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_acc_in".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_acc_in".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_acc_in", [vreg_op("%rd_acc_in")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_out".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_out", [vreg_op("%rd_out")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_ldo".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_n".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_m", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_cx"), imm(threads as u64), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_m"), vreg_op("%r_M")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_col"), vreg_op("%r_ldo")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));

    if has_routes && req.epilogue.has_bias() {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_G".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_groups".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_m"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_routes"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_exp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_dropped", [vreg_op("%r_exp"), vreg_op("%r_G")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(0), vreg_op("%r_exp"), vreg_op("%p_dropped")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_bias", [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
    }

    body.emit(Line::scalar(Alu::MovF32, "%f_g", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if paired {
        body.emit(Line::scalar(Alu::MovF32, "%f_u", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    // An element's parts lie rows of `out_n` apart, or two for the halves of a gated one, and are added in their order.
    let halves = if paired { 2 } else { 1 };
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_m"), imm((splits * halves) as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_row", [vreg_op("%r_ldo")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_row")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_col")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_part"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_row", [vreg_op("%rd_row"), imm(2)]));
    let add_parts = |body: &mut Vec<String>, parts: u32| {
        for i in 0..parts * halves {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_v{i}").into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_row")]));
        }
        for i in 0..parts * halves {
            let sum = if paired && i % 2 == 1 { "%f_u" } else { "%f_g" };
            body.emit(Line::scalar(Alu::AddF32, sum, [vreg_op(sum), vreg_op(&format!("%f_v{i}"))]));
        }
    };
    if splits >= PARTS_MERGED_AT_ONCE {
        body.emit(Line::scalar(Alu::MovU32, "%r_sp", [imm(0)]));
        body.emit(Line::Label("L_SP".into()));
        add_parts(&mut body, PARTS_MERGED_AT_ONCE);
        body.emit(Line::scalar(Alu::AddU32, "%r_sp", [vreg_op("%r_sp"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_more", [vreg_op("%r_sp"), imm((splits / PARTS_MERGED_AT_ONCE) as u64)]));
        body.emit(Line::guarded("%p_more", false, Typed::Bra { target: "L_SP".into() }));
    }
    add_parts(&mut body, splits % PARTS_MERGED_AT_ONCE);

    if paired {
        if spec.round_pre_act {
            emit_round_to_io_f32(&mut body, "%f_g", spec.io_dtype);
            emit_round_to_io_f32(&mut body, "%f_u", spec.io_dtype);
        }
        match req.epilogue {
            GemmEpilogue::GegluPacked => {
                emit_gelu_f32(&mut body, "%f_g", "%f_ep_tmp", None, req.accurate);
            }
            _ => {
                emit_gate_act_f32(&mut body, "%f_g", "%f_ep_tmp", None, GateActivation::Silu, req.accurate);
            }
        }
        if spec.round_pre_act {
            emit_round_to_io_f32(&mut body, "%f_ep_tmp", spec.io_dtype);
        }
        body.emit(Line::scalar(Alu::MulF32, "%f_g", [vreg_op("%f_ep_tmp"), vreg_op("%f_u")]));
    } else {
        if has_routes && req.epilogue.has_bias() {
            body.emit(Line::guarded("%p_dropped", false, Typed::Bra { target: "L_SKIP_B".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_col"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_ep_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_g", [vreg_op("%f_g"), vreg_op("%f_ep_tmp")]));
            body.emit(Line::Label("L_SKIP_B".into()));
        }
        let bias_ptr = (!has_routes && req.epilogue.has_bias()).then_some("%rd_bias");
        let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
        let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
        emit_epilogue_elem_f32(
            &mut body,
            "%f_g",
            req.epilogue,
            req.output_dtype,
            req.accurate,
            bias_ptr,
            res_ptr,
            acc_in_ptr,
            "%r_m",
            "%r_col",
            "%r_ldo",
        );
    }
    emit_epilogue_store_f32(&mut body, "%f_g", req.output_dtype, "%rd_out", "%r_m", "%r_col", "%r_ldo");

    body.emit(Line::Label("L_EXIT".into()));
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_more", "%p_dropped", "%p_sig_zero"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_M", "%r_ldo", "%r_G", "%r_tid", "%r_cx", "%r_m", "%r_col", "%r_exp", "%r_sp", "%r_tmp", "%r_cvt"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_part", "%rd_routes", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_off", "%rd_ptr", "%rd_row", "%rd_ep_off", "%rd_ep_ptr"],
        ),
        PtxRegDecl::Named {
            ty: PtxType::F32,
            names: (0..halves * PARTS_MERGED_AT_ONCE).map(|i| format!("%f_v{i}")).collect(),
        },
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_g", "%f_u", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig",
                "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];

    let kernel = block_kernel(
        planned.kernel_name, planned.params, [threads, 1, 1],
        (Some(2), None), None,
        reg_decls, body.into(),
    );
    certify_kernel(
        Emitter::SplitKGemvMerge,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )
}
