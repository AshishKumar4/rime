//! Stage 4 Warp-Native Block-Scaled Quantization (`MxFp8` & `NvFp4`), MoE `TopKRouter`,
//! and Zero-Atomic Routed Gather (`GatherSum` & `GatherDot`) PTX emitters.

use crate::codegen::cute::schedule::builder::{emit_load_global_ptr, emit_load_global_ptrs};
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::block_scales::emit_place;
use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::emit::{ColumnWindow, col_vector_sides};
use crate::codegen::hooks::{Extent, Kind, Program};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up, checked_align_up,
};
use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    RowAbiTables, RowHookRole, RowHookSite, check_param_budget, declare_sides, emit_load_side_ptrs,
    emit_program_at, emit_program_preloaded_at, hooks_symbol_tag, validate_row_program,
};
use crate::codegen::rows::plan::{
    BLOCK_QUANT_DUAL_SMEM_BYTES, BlockQuantFormat, BlockQuantizeSpec, GateActivation,
    GatherRowKind, GatherRowSpec, RowLaunchPlan, RowSpecError, RouterSpec,
    validate_block_quant_spec, validate_gather_row_spec, validate_router_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, RESULTS, ReduceOp, emit_block_reduce_f32, emit_block_reduce_f32_disjoint,
    emit_f32_order_key_u32, emit_gate_act_f32, emit_mxfp8_scale_from_peak,
    emit_nvfp4_accurate_block, emit_nvfp4_accurate_quotient_peak_entry,
    emit_nvfp4_accurate_scale_from_peak, emit_nvfp4_accurate_scale_lane,
    emit_nvfp4_scale_from_peak, emit_or_aligned_ptr, emit_results_store,
    emit_round_to_io_f32, emit_row_exit, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_softplus_f32, emit_shifted_exp,
    emit_subwarp_max_u32, emit_vec_global_load_matching, emit_vec_global_store_matching,
    emit_warp_argmax_key_idx_val, emit_warp_reduce_f32, finalize_planned_row_kernel_turning, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
    results_per_store, row_legalize_dtype,
};
use crate::codegen::tma::BufferDType;

/// Emits warp-native block-scaled quantization kernel (`MxFp8` block=32 via 1 warp/block;
/// `NvFp4` block=16 via 1 half-warp/block with Blackwell `cvt.rn.satfinite.e2m1x2.f32`).
/// Supports row-major, transposed, single-read dual-orientation MXFP8 (`[32×32]` padded SMEM),
/// 3D `[B, R, D]` batching, `live` row masking, in-register `rounded_to`, Blackwell 128×4 tiled
/// scales, dynamic NVFP4 tensor scale, and fused gated SwiGLU+MXFP8.
pub fn emit_block_quantize_ptx(spec: BlockQuantizeSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_block_quantize_ptx_with_facts(spec, facts)
}

/// Extended options for [`emit_block_quantize_ptx_with_options`] without changing the
/// Aeneas-extracted [`BlockQuantizeSpec`] struct:
/// - `prologue`: arbitrary element program over `input_parts` packed input lanes (`1..=4`,
///   supporting both `transpose=false` and `transpose=true`, plus optional `kept_dtype` output),
/// - `decoded_dtype`: quantize-and-decode in registers (`mx_quantize.decoded_launch`), storing
///   decoded values in `x`'s non-transposed `[..., R, W]` layout,
/// - `scale_group_blocks`: `1` (OCP MXFP8 32-value block) or `4` (blockwise-128 FP8 power-of-2
///   scale `ceil_pow2(max(amax, 1e-4) / 448)` replicated across 4 adjacent MXFP8 blocks),
/// - `slices`: optional ordered residual NVFP4 term indices (e.g. `&[0, 1]` or `&[0, 1, 0]`):
///   reads each tile once, iteratively encodes + decodes + Dekker-subtracts up to `max(slices)`,
///   and writes all `slices.len()` copies either interleaved per 16-element block along K
///   (`slice_planes = false`) or stacked as contiguous row planes `[copies * across, along/2]`
///   and `[copies * across, along/16]` / `[copies * (across/128), along/64, 32, 16]` (`slice_planes = true`)
///   for single-kernel fused multi-slice Blackwell `tcgen05` residual GEMM.
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockQuantizeOptions<'a> {
    pub prologue: Option<&'a Program>,
    pub input_parts: u32,
    pub decoded_dtype: Option<ReductionIoDType>,
    pub kept_dtype: Option<ReductionIoDType>,
    pub scale_group_blocks: u32,
    pub slices: &'a [u8],
    pub slice_planes: bool,
    /// Per-row `amax / 1536` outer scale + 4/6 minimum-MAE block-scale selection, returning
    /// `(codes, scales, row_scales[rows])` (plus optional `kept`) in one CTA per row.
    pub per_row_46_mae: bool,
    /// Optional statically known output column width for `per_row_46_mae` single-pass SMEM caching
    /// (`0` = two-pass global fallback without SMEM cache).
    pub row_width_hint: u32,
    /// MXFP8 (`scale_group_blocks == 1`) power-of-two ceiling block scale
    /// `ceil_pow2(amax * fp32(1/448))` with min exponent `0` (`raw <= 2^-127`, no `1e-4` floor),
    /// saturation at `254` (`+inf` codes as `448`), and `255` on NaN (`inverse = 0`, NaN kept).
    pub ceil_pow2_scale: bool,
}

impl<'a> BlockQuantizeOptions<'a> {
    /// Whether `per_row_46_mae` runs 100% register-resident (1 thread per 16-element NVFP4 block,
    /// zero SMEM cache, zero Pass-2 shuffles) for concrete width `cols` and `threads`.
    pub const fn per_row_46_reg_resident_for_cols(self, cols: u32, threads: u32) -> bool {
        self.per_row_46_mae
            && cols > 0
            && cols.is_multiple_of(16)
            && cols <= threads.saturating_mul(16)
    }

    /// Whether the statically hinted `row_width_hint` fits the register-resident fast path.
    pub const fn per_row_46_reg_resident(self, threads: u32) -> bool {
        self.per_row_46_reg_resident_for_cols(self.row_width_hint, threads)
    }

    /// Cached column count held in SMEM across Pass 1 (row amax) and Pass 2 (4/6 MAE quantize)
    /// when `per_row_46_mae` is active (`0` when the register-resident fast path covers the hint
    /// or when falling back to a two-pass global walk). Shared by planning, PTX emission, and `cost.rs`.
    pub const fn per_row_46_cache_cols(
        self,
        threads: u32,
        facts: NvidiaTargetFacts,
    ) -> u32 {
        if !self.per_row_46_mae || self.row_width_hint == 0 || self.per_row_46_reg_resident(threads) {
            return 0;
        }
        let warp_smem = align_up((threads / 32) * 4, 16);
        let Some(raw) = self.row_width_hint.checked_mul(4) else {
            return 0;
        };
        let Some(cache_bytes) = checked_align_up(raw, 16) else {
            return 0;
        };
        let Some(total) = warp_smem.checked_add(cache_bytes) else {
            return 0;
        };
        if total <= facts.max_smem_bytes {
            self.row_width_hint
        } else {
            0
        }
    }

    /// Exact dynamic SMEM bytes required for `per_row_46_mae` (`warp_max` scratch + optional cache).
    pub const fn per_row_46_smem_bytes(
        self,
        threads: u32,
        facts: NvidiaTargetFacts,
    ) -> u32 {
        let warp_smem = align_up((threads / 32) * 4, 16);
        let cache_cols = self.per_row_46_cache_cols(threads, facts);
        if cache_cols > 0 {
            warp_smem + align_up(cache_cols * 4, 16)
        } else {
            warp_smem
        }
    }
    pub const fn effective_parts(self, spec: BlockQuantizeSpec) -> u32 {
        if spec.fused_gated_swiglu {
            2
        } else if self.input_parts > 0 {
            self.input_parts
        } else {
            1
        }
    }

    pub const fn effective_scale_group_blocks(self) -> u32 {
        if self.scale_group_blocks == 0 {
            1
        } else {
            self.scale_group_blocks
        }
    }

    pub const fn effective_slices(self) -> &'a [u8] {
        if self.slices.is_empty() {
            &[0]
        } else {
            self.slices
        }
    }

    pub const fn slice_copies(self) -> u32 {
        if self.slices.is_empty() {
            1
        } else {
            self.slices.len() as u32
        }
    }

    pub fn max_slice_term(self) -> u8 {
        self.slices.iter().copied().max().unwrap_or(0)
    }

    pub const fn has_slices(self) -> bool {
        !(self.slices.is_empty() || (self.slices.len() == 1 && self.slices[0] == 0))
    }

    pub const fn keeps_activation(self, spec: BlockQuantizeSpec) -> bool {
        spec.keep_activation || self.kept_dtype.is_some()
    }

    pub const fn effective_kept_dtype(self, spec: BlockQuantizeSpec) -> ReductionIoDType {
        match self.kept_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }

    pub const fn is_dual_compatible(self) -> bool {
        self.prologue.is_none()
            && self.input_parts <= 1
            && self.decoded_dtype.is_none()
            && self.kept_dtype.is_none()
            && self.scale_group_blocks <= 1
            && !self.has_slices()
            && !self.slice_planes
            && !self.per_row_46_mae
    }

    pub const fn is_default(self) -> bool {
        self.is_dual_compatible() && !self.ceil_pow2_scale
    }
}

/// Shared legality check for `per_row_46_mae` across PTX planning and `cost.rs`.
pub(crate) const fn block_quantize_per_row_46_legal(
    spec: BlockQuantizeSpec,
    group_blocks: u32,
    has_decoded: bool,
    has_slices: bool,
) -> bool {
    matches!(spec.format, BlockQuantFormat::NvFp4)
        && !spec.transpose
        && !spec.dual_orientation
        && !spec.batched
        && !spec.dynamic_tensor_scale
        && !spec.fused_gated_swiglu
        && !has_decoded
        && !has_slices
        && group_blocks == 1
}

/// Shared `BlockQuantize` entry header (`uses_pdl` wait + `p_x` + optional `p_live`).
fn emit_bq_entry_x_and_live(body: &mut ins::PtxBody, spec: BlockQuantizeSpec) {
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptr(body, "%rd_x0", "p_x");
    if spec.has_live {
        emit_load_global_ptr(body, "%rd_live", "p_live");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%r_live".into()], addr: ins::Addr::from("%rd_live") }));
        body.emit(Line::scalar(Alu::MaxS32, "%r_live", [vreg_op("%r_live"), imm(0)]));
    }
}

/// Shared `BlockQuantize` multi-part prologue lane loader from `x_base[row, p*cols + col]`.
fn emit_load_bq_prologue_lanes(
    body: &mut ins::PtxBody,
    x_base: &str,
    row_reg: &str,
    col_reg: &str,
    parts: u32,
    spec: BlockQuantizeSpec,
    lane_regs: &[&str],
) {
    let elem_bytes = spec.io_dtype.element_bytes();
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op(row_reg), vreg_op("%r_cols")]));
    if parts > 1 {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(parts as u64)]));
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(col_reg)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(x_base), vreg_op("%rd_off")]));
    if parts > 1 {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_pstep", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
    }
    for (p, &lreg) in lane_regs.iter().take(parts as usize).enumerate() {
        if p > 0 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_pstep")]));
        }
        emit_scalar_load_to_f32(body, lreg, "%rd_ptr", spec.io_dtype);
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(body, lreg, rt);
        }
    }
}

fn finalize_bq_kernel(
    facts: NvidiaTargetFacts,
    planned: PlannedRowKernel,
    kernel_name: String,
    has_smem: bool,
    reg_decls: Vec<PtxRegDecl>,
    body: ins::PtxBody,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    finalize_planned_row_kernel_turning(
        Emitter::BlockQuantize,
        facts,
        planned,
        kernel_name,
        has_smem.then(|| "smem_bq".into()),
        reg_decls,
        body,
        0,
    )
}

/// Emits MXFP8 block scale computation from `%r_peak` into `(%r_stored, %f_inv)`.
///
/// When `ceil_pow2_scale == false`, uses the OCP floor exponent (`biased - 8`).
/// When `ceil_pow2_scale == true`, computes `ceil_pow2(amax * fp32(1/448))` without an `amax`
/// floor: `e = 0` for `raw <= 2^-127` (`inverse = 2^127`), `e = 1..=254` (`inverse = 2^(127 - e)`,
/// using subnormal `2^-127` at `e = 254` so `+/-inf` saturates to `+/-448`), and `e = 255` on NaN
/// (`inverse = 0`, keeping NaN and zeroing finite lanes).
fn emit_mxfp8_scale_only(body: &mut ins::PtxBody, ceil_pow2_scale: bool) {
    if ceil_pow2_scale {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_fin", [vreg_op("%r_peak"), ins::Operand::Imm(ins::Imm::Hex(0x7f800000))]));
        body.emit(Line::scalar(Alu::MovB32, "%f_peak", [vreg_op("%r_peak")]));
        // `0f3b124925` = (1.0_f32 / 448.0_f32); `.rn` preserves subnormals in `(2^-127, 2^-126)`.
        body.emit(Line::scalar(Alu::MulRnF32, "%f_ratio", [vreg_op("%f_peak"), ins::Operand::Imm(ins::Imm::F32(0x3b124925))]));
        body.emit(Line::scalar(Alu::MovB32, "%r_biased", [vreg_op("%f_ratio")]));
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt8", [vreg_op("%r_biased"), ins::Operand::Imm(ins::Imm::Hex(0x00400000))]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_biased"), ins::Operand::Imm(ins::Imm::Hex(0x007fffff))]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0x7f800000))]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_stored", [vreg_op("%r_tmp"), imm(23)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_stored", [vreg_op("%r_stored"), imm(0), vreg_op("%p_gt8")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_stored", [vreg_op("%r_stored"), imm(254)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_inv_b", [imm(254), vreg_op("%r_stored")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_inv_b", [vreg_op("%r_inv_b"), imm(23)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_gt8", [vreg_op("%r_stored"), imm(254)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_inv_b", [ins::Operand::Imm(ins::Imm::Hex(0x00400000)), vreg_op("%r_inv_b"), vreg_op("%p_gt8")]));
        body.emit(Line::scalar(Alu::MovB32, "%f_inv", [vreg_op("%r_inv_b")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_stored", [vreg_op("%r_stored"), imm(255), vreg_op("%p_fin")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_fin")]));
    } else {
        emit_mxfp8_scale_from_peak(
            body,
            "%r_peak",
            "%r_biased",
            "%r_tmp",
            "%r_inv_b",
            "%r_stored",
            "%f_inv",
            "%p_fin",
            "%p_gt8",
        );
    }
}

/// Emits MXFP8 block scale computation from `%r_peak` and scales `val_reg` into `%f_sc`.
fn emit_mxfp8_scale_and_mul(body: &mut ins::PtxBody, val_reg: &str, ceil_pow2_scale: bool) {
    emit_mxfp8_scale_only(body, ceil_pow2_scale);
    let mul = if ceil_pow2_scale { Alu::MulRnF32 } else { Alu::MulF32 };
    body.emit(Line::scalar(mul, "%f_sc", [vreg_op(val_reg), vreg_op("%f_inv")]));
}

/// Shared block scale byte store (linear or Blackwell 128×4 tiled) from `%r_stored`.
fn emit_bq_scale_store(
    body: &mut ins::PtxBody,
    across: &str,
    blk: &str,
    nblks: &str,
    tiled_scales: bool,
) {
    if tiled_scales {
        emit_place(body, "%rd_soff", (across, blk, nblks), ["%r_st0", "%r_st1"], "%rd_st_tmp");
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_soff", [vreg_op(across), vreg_op(nblks)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(blk)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_soff", [vreg_op("%rd_soff"), vreg_op("%rd_tmp")]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_scales"), vreg_op("%rd_soff")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_stored")], addr: ins::Addr::from("%rd_ptr") }));
}

/// Unpacks 4 packed `.b32` BF16/F16 words (`{b_pfx}0..3`) into 8 `.f32` registers (`{f_pfx}{base..base+8}`).
fn emit_bq_unpack_v4_to_f32(
    body: &mut ins::PtxBody,
    dt: ReductionIoDType,
    base: usize,
    b_pfx: &str,
    f_pfx: &str,
) {
    let cvt = if matches!(dt, ReductionIoDType::Bf16) { Alu::CvtF32Bf16 } else { Alu::CvtF32F16 };
    for w in 0..4usize {
        let lo = base + w * 2;
        let hi = lo + 1;
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("{b_pfx}{w}").into() }));
        body.emit(Line::scalar(cvt, &format!("{f_pfx}{lo}"), [vreg_op("%h0")]));
        body.emit(Line::scalar(cvt, &format!("{f_pfx}{hi}"), [vreg_op("%h1")]));
    }
}

/// Unpacks `parts` packed `.b32` part lanes (`%b_p{p}_{w}`) at element `i` into FP32 `lane_regs`
/// with optional `rounded_to` quantization (shared by vectorized untransposed and `per_row_46_mae`).
/// Unpacks packed `input_parts` vectors, evaluates a `BlockQuantize` prologue at lane `i`,
/// and rounds its output into `dst` (zeroing if the prologue has no output).
fn emit_bq_eval_prologue_lane(
    body: &mut ins::PtxBody,
    spec: BlockQuantizeSpec,
    prog: &Program,
    site: RowHookSite<'_>,
    lanes: &[&str],
    preloaded: &[ColumnWindow],
    (i, tag, dst): (usize, &str, &str),
) {
    for (p, &lreg) in lanes.iter().enumerate() {
        match spec.io_dtype {
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                let cvt = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                    Alu::CvtF32Bf16
                } else {
                    Alu::CvtF32F16
                };
                let w = i / 2;
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_p{p}_{w}").into() }));
                let hreg = if i.is_multiple_of(2) { "%h0" } else { "%h1" };
                body.emit(Line::scalar(cvt, &lreg, [vreg_op(&hreg)]));
            }
            ReductionIoDType::F32 => {
                body.emit(Line::scalar(Alu::MovB32, lreg, [vreg_op(&format!("%b_p{p}_{i}"))]));
            }
        }
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(body, lreg, rt);
        }
    }
    let outs = emit_program_preloaded_at(body, prog, site, lanes, preloaded, i as u32, tag);
    if let Some(out_reg) = outs.first() {
        crate::codegen::hooks::emit::emit_round(body, prog.outputs()[0].dtype, out_reg, dst);
    } else {
        body.emit(Line::scalar(Alu::MovF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
}

/// Emits the shared NVFP4 E4M3 scale-from-peak sequence using the standard `BlockQuantize` registers.
fn emit_nvfp4_default_scale(body: &mut ins::PtxBody) {
    emit_nvfp4_scale_from_peak(
        body,
        "%r_peak",
        "%f_tscale",
        "%r_stored",
        "%f_inv",
        "%p_pos",
        "%f_enc",
        "%f_held",
        "%f_held6",
        "%f_ratio",
        "%f_dec",
        "%f_den",
        "%r_st_bits",
        "%b_f16x2",
        "%p_i0",
        "%p_i1",
        "%p_inv",
        true,
    );
}

/// Stores `count` (`4`, `8`, or `16`) `.f32` values (`{f_pfx}0..count`) to `[%rd_ptr]` in `kept_dt`
/// using coalesced 16B `v4` (or 8B `v2` for 4× 16-bit) vector stores.
fn emit_bq_store_kept_vec(
    body: &mut ins::PtxBody,
    kept_dt: ReductionIoDType,
    f_pfx: &str,
    count: usize,
) {
    match kept_dt {
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            let pack = if matches!(kept_dt, ReductionIoDType::Bf16) {
                Alu::CvtBf16x2F32
            } else {
                Alu::CvtF16x2F32
            };
            if count == 4 {
                for w in 0..2usize {
                    let lo = w * 2;
                    let hi = lo + 1;
                    body.emit(Line::scalar(pack, &format!("%b_v{w}"), [vreg_op(&format!("{f_pfx}{hi}")), vreg_op(&format!("{f_pfx}{lo}"))]));
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0"), vreg_op("%b_v1")], addr: ins::Addr::from("%rd_ptr") }));
            } else {
                for half in 0..(count / 8) {
                    let base = half * 8;
                    for w in 0..4usize {
                        let lo = base + w * 2;
                        let hi = lo + 1;
                        body.emit(Line::scalar(pack, &format!("%b_v{w}"), [vreg_op(&format!("{f_pfx}{hi}")), vreg_op(&format!("{f_pfx}{lo}"))]));
                    }
                    let off = if half == 0 { String::new() } else { format!(" + {}", half * 16) };
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0"), vreg_op("%b_v1"), vreg_op("%b_v2"), vreg_op("%b_v3")], addr: ins::Addr::from(format!("%rd_ptr{off}").as_str()) }));
                }
            }
        }
        ReductionIoDType::F32 => {
            for g in 0..(count / 4) {
                let b = g * 4;
                let off = if g == 0 { String::new() } else { format!(" + {}", g * 16) };
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&format!("{f_pfx}{b}")), vreg_op(&format!("{f_pfx}{}", b + 1)), vreg_op(&format!("{f_pfx}{}", b + 2)), vreg_op(&format!("{f_pfx}{}", b + 3))], addr: ins::Addr::from(format!("%rd_ptr{off}").as_str()) }));
            }
        }
    }
}

/// Shared layout decision: elements owned per thread on the 128-bit vectorized untransposed
/// `BlockQuantize` fast path (`8` for BF16/F16, `4` for F32, else `1`). Shared by ABI planning,
/// PTX emission, and `cost.rs` pricing.
pub(crate) const fn block_quantize_untransposed_vec_elems_params(
    spec: BlockQuantizeSpec,
    group_blocks: u32,
    has_decoded: bool,
    has_slices: bool,
    per_row_46_mae: bool,
) -> u32 {
    if !spec.transpose
        && !spec.dual_orientation
        && group_blocks <= 1
        && !has_decoded
        && !has_slices
        && !per_row_46_mae
    {
        16 / spec.io_dtype.element_bytes()
    } else {
        1
    }
}

const fn block_quantize_untransposed_vec_elems(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
) -> u32 {
    block_quantize_untransposed_vec_elems_params(
        spec,
        opts.effective_scale_group_blocks(),
        opts.decoded_dtype.is_some(),
        opts.has_slices(),
        opts.per_row_46_mae,
    )
}

/// Shared layout decision: whether `BlockQuantize` executes the coalesced `[32×32]` padded-SMEM
/// transpose fast path (`4,352 B` SMEM, zero bank conflicts, interleaved warp ownership so lane-0
/// scale stores never form 16-byte scalar runs). Shared by emitter planning and `cost.rs`.
pub(crate) const fn block_quantize_uses_tiled_transpose_params(
    spec: BlockQuantizeSpec,
    group_blocks: u32,
    has_decoded: bool,
    threads: u32,
) -> bool {
    spec.transpose && !spec.dual_orientation && group_blocks <= 1 && !has_decoded && threads >= 64
}

const fn block_quantize_uses_tiled_transpose(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    threads: u32,
) -> bool {
    block_quantize_uses_tiled_transpose_params(
        spec,
        opts.effective_scale_group_blocks(),
        opts.decoded_dtype.is_some(),
        threads,
    )
}

fn validate_block_quant_with_options(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32), RowSpecError> {
    let parts = opts.effective_parts(spec);
    let group_blocks = opts.effective_scale_group_blocks();
    let is_mx = matches!(spec.format, BlockQuantFormat::MxFp8);
    if opts.slice_planes && !opts.has_slices() {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if opts.per_row_46_mae
        && !block_quantize_per_row_46_legal(
            spec,
            group_blocks,
            opts.decoded_dtype.is_some(),
            opts.has_slices(),
        )
    {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if opts.ceil_pow2_scale && (!is_mx || group_blocks != 1 || opts.per_row_46_mae) {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if opts.has_slices()
        && (is_mx
            || spec.dual_orientation
            || spec.fused_gated_swiglu
            || opts.decoded_dtype.is_some()
            || opts.slice_copies() == 0
            || opts.slice_copies() > u32::from(u16::MAX))
    {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if opts.prologue.is_some() && spec.fused_gated_swiglu {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if parts == 0 || parts > 4 {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if parts > 1 && !spec.fused_gated_swiglu && opts.prologue.is_none() {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if spec.dual_orientation && !opts.is_dual_compatible() {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if group_blocks != 1 && group_blocks != 4 {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if group_blocks > 1 && (!is_mx || opts.decoded_dtype.is_some()) {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if let Some(dec_dt) = opts.decoded_dtype {
        if !is_mx
            || spec.tiled_scales
            || opts.keeps_activation(spec)
            || spec.dynamic_tensor_scale
        {
            return Err(RowSpecError::InvalidBlockQuantConfig);
        }
        let _ = dec_dt;
    }
    if opts.keeps_activation(spec) && !spec.fused_gated_swiglu && opts.prologue.is_none() {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if let Some(prog) = opts.prologue {
        validate_row_program(prog, parts as u8, facts)?;
        if prog.outputs().len() != 1 || prog.outputs()[0].dtype.kind() != Kind::F32 {
            return Err(RowSpecError::InvalidBlockQuantConfig);
        }
        if spec.batched && !prog.sides().is_empty() {
            return Err(RowSpecError::InvalidBlockQuantConfig);
        }
    }
    let base_spec = if opts.prologue.is_some() {
        BlockQuantizeSpec { keep_activation: false, ..spec }
    } else {
        spec
    };
    let threads = validate_block_quant_spec(base_spec, facts)?;
    if group_blocks == 4 && (threads < 128 || !threads.is_multiple_of(128)) {
        return Err(RowSpecError::InvalidThreadsPerBlock);
    }
    let tiled_tr = block_quantize_uses_tiled_transpose(spec, opts, threads);
    let smem_bytes = if opts.per_row_46_mae {
        opts.per_row_46_smem_bytes(threads, facts)
    } else if tiled_tr {
        BLOCK_QUANT_DUAL_SMEM_BYTES
    } else if group_blocks > 1 {
        align_up((threads / 32) * 4, 16)
    } else {
        0
    };
    if smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    Ok((threads, smem_bytes))
}

/// Keep scalar roles, storage dimensions and the iteration bound
/// in lockstep for both single- and dual-orientation launches.
fn quantization_dimensions(
    params: &mut Vec<PtxParam>, param_roles: &mut Vec<FormalParamRole>, scalar_rules: &mut Vec<ScalarParamRule>,
    row_dim: u8, col_dim: u8, parts: u32,
) -> usize {
    if row_dim != 0 {
        params.push(PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    }
    let extent = params.len();
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: row_dim },
        if parts > 1 {
            ScalarParamRule::EqArgDiv { arg: 0, dim: col_dim, div: parts }
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: col_dim }
        },
    ]);
    extent
}

fn plan_block_quantize_single_inner(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
    threads: u32,
    smem_bytes: u32,
) -> Result<PlannedRowKernel, RowSpecError> {
    let is_fp4 = matches!(spec.format, BlockQuantFormat::NvFp4);
    let block_sz: u32 = if is_fp4 { 16 } else { 32 };
    let pack: u32 = if is_fp4 { 2 } else { 1 };
    let parts = opts.effective_parts(spec);
    let parts_u16 = parts as u16;
    let copies = opts.slice_copies();
    let copies_u16 = copies as u16;
    let group_blocks = opts.effective_scale_group_blocks();
    let along_unit = block_sz * group_blocks;
    let tiled_blks_mult = if opts.slice_planes {
        4
    } else {
        4 / match copies % 4 { 0 => 4, 2 => 2, _ => 1 }
    };
    let tiled_along_unit = (tiled_blks_mult * block_sz).max(along_unit);
    let keep_act = opts.keeps_activation(spec);
    let kept_dt = opts.effective_kept_dtype(spec);
    let vec_elems = block_quantize_untransposed_vec_elems(spec, opts);
    let elems_per_cta = threads * vec_elems;

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let kept_mask = dtype_bit(io_to_buffer_dtype(kept_dt));
    let u8_mask = dtype_bit(BufferDType::U8);
    let f8_mask = dtype_bit(BufferDType::F8E4M3Fn);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let row_dim: u8 = if spec.batched { 1 } else { 0 };
    let col_dim: u8 = if spec.batched { 2 } else { 1 };
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: row_dim };
    let eq_c = if parts > 1 {
        DimConstraint::DivArgDim { arg: 0, dim: col_dim, div: parts_u16 }
    } else {
        DimConstraint::EqArgDim { arg: 0, dim: col_dim }
    };

    let (x_dim0, x_dim1) = if spec.transpose {
        let m0 = if spec.tiled_scales {
            DimConstraint::MultipleOf(tiled_along_unit)
        } else {
            DimConstraint::MultipleOf(along_unit)
        };
        let m1 = if spec.tiled_scales {
            DimConstraint::MultipleOf(parts * 128)
        } else if parts > 1 {
            DimConstraint::MultipleOf(parts)
        } else {
            d_any
        };
        (m0, m1)
    } else {
        let m0 = if spec.tiled_scales { DimConstraint::MultipleOf(128) } else { d_any };
        let col_mult = if spec.tiled_scales { tiled_along_unit } else { along_unit };
        let m1 = DimConstraint::MultipleOf(parts * col_mult);
        (m0, m1)
    };

    let mut params = vec![PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(if spec.batched { 3 } else { 2 }),
        dims: if spec.batched {
            [d_any, x_dim0, x_dim1, d_any, d_any]
        } else {
            [x_dim0, x_dim1, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    if spec.has_live {
        params.push(PtxParam { name: "p_live".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.dynamic_tensor_scale {
        params.push(PtxParam { name: "p_tscale_buf".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = Vec::new();
    if let Some(prog) = opts.prologue
        && !prog.sides().is_empty()
    {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        let rows_ext = Extent::of(0, row_dim);
        let cols_ext = Extent::divided(0, col_dim, parts_u16);
        declare_sides(&mut tables, prog, RowHookRole::Formed, rows_ext, cols_ext)?;
    }

    if let Some(dec_dt) = opts.decoded_dtype {
        let dec_mask = dtype_bit(io_to_buffer_dtype(dec_dt));
        let dec_same = (dec_dt == spec.io_dtype).then_some(0);
        params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: dec_mask,
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched {
                [eq_b, eq_r, eq_c, d_any, d_any]
            } else {
                [eq_r, eq_c, d_any, d_any, d_any]
            },
            same_dtype_as_arg: dec_same,
        });
    } else {
        let plain_dim = |dim: u8, div: u16| -> DimConstraint {
            if div == 1 {
                DimConstraint::EqArgDim { arg: 0, dim }
            } else {
                DimConstraint::DivArgDim { arg: 0, dim, div }
            }
        };
        let scaled_dim = |dim: u8, div: u16| -> DimConstraint {
            if copies > 1 {
                DimConstraint::MulDivArgDim { arg: 0, dim, mul: copies_u16, div }
            } else {
                plain_dim(dim, div)
            }
        };
        let (code_across, code_along) = if opts.slice_planes {
            if spec.transpose {
                (scaled_dim(col_dim, parts_u16), plain_dim(row_dim, pack as u16))
            } else {
                (scaled_dim(row_dim, 1), plain_dim(col_dim, (parts * pack) as u16))
            }
        } else if spec.transpose {
            (eq_c, scaled_dim(row_dim, pack as u16))
        } else {
            (eq_r, scaled_dim(col_dim, (parts * pack) as u16))
        };
        let code_spec = FormalBufferSpec {
            dtype_mask: if is_fp4 { u8_mask } else { f8_mask },
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched {
                [eq_b, code_across, code_along, d_any, d_any]
            } else {
                [code_across, code_along, d_any, d_any, d_any]
            },
            same_dtype_as_arg: None,
        };
        let e8m0_u8_mask = dtype_bit(BufferDType::F8E8M0Fnu) | u8_mask;
        let scale_mask = if is_fp4 { f8_mask | u8_mask } else { e8m0_u8_mask };
        let scale_spec = if spec.tiled_scales {
            let (sa_dim, sa_div, sb_dim, sb_div) = if spec.transpose {
                (col_dim, (parts * 128) as u16, row_dim, (4 * block_sz) as u16)
            } else {
                (row_dim, 128u16, col_dim, (parts * 4 * block_sz) as u16)
            };
            let (sa, sb) = if opts.slice_planes {
                (scaled_dim(sa_dim, sa_div), plain_dim(sb_dim, sb_div))
            } else {
                (DimConstraint::DivArgDim { arg: 0, dim: sa_dim, div: sa_div }, scaled_dim(sb_dim, sb_div))
            };
            if spec.batched {
                FormalBufferSpec { dtype_mask: scale_mask, rank: Some(4), dims: [eq_b, sa, sb, DimConstraint::Fixed(512), DimConstraint::AnyPos], same_dtype_as_arg: None }
            } else {
                FormalBufferSpec { dtype_mask: scale_mask, rank: Some(4), dims: [sa, sb, DimConstraint::Fixed(32), DimConstraint::Fixed(16), DimConstraint::AnyPos], same_dtype_as_arg: None }
            }
        } else {
            let (sa, sb) = if opts.slice_planes {
                if spec.transpose {
                    (scaled_dim(col_dim, parts_u16), plain_dim(row_dim, block_sz as u16))
                } else {
                    (scaled_dim(row_dim, 1), plain_dim(col_dim, (parts * block_sz) as u16))
                }
            } else if spec.transpose {
                (eq_c, scaled_dim(row_dim, block_sz as u16))
            } else {
                (eq_r, scaled_dim(col_dim, (parts * block_sz) as u16))
            };
            FormalBufferSpec {
                dtype_mask: scale_mask,
                rank: Some(if spec.batched { 3 } else { 2 }),
                dims: if spec.batched {
                    [eq_b, sa, sb, d_any, d_any]
                } else {
                    [sa, sb, d_any, d_any, d_any]
                },
                same_dtype_as_arg: None,
            }
        };

        params.push(PtxParam { name: "p_codes".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
        ret_specs.push(code_spec);
        ret_specs.push(scale_spec);

        if opts.per_row_46_mae {
            params.push(PtxParam { name: "p_row_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: dtype_bit(BufferDType::F32),
                rank: Some(1),
                dims: [eq_r, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        if keep_act {
            let kept_same = (kept_dt == spec.io_dtype).then_some(0);
            params.push(PtxParam { name: "p_kept".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: kept_mask,
                rank: Some(if spec.batched { 3 } else { 2 }),
                dims: if spec.batched {
                    [eq_b, eq_r, eq_c, d_any, d_any]
                } else {
                    [eq_r, eq_c, d_any, d_any, d_any]
                },
                same_dtype_as_arg: kept_same,
            });
        }
    }
    let extent = quantization_dimensions(&mut params, &mut param_roles, &mut scalar_rules, row_dim, col_dim, parts);
    if is_fp4 && !spec.dynamic_tensor_scale && !opts.per_row_46_mae {
        params.push(PtxParam { name: "p_tensor_scale".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.push(FormalParamRole::ScalarF32);
        scalar_rules.push(ScalarParamRule::Any);
    }
    check_param_budget(params.len())?;

    let tiled_tr = block_quantize_uses_tiled_transpose(spec, opts, threads);
    let (grid0, grid1) = if opts.per_row_46_mae {
        (GridDimRule::EqArgDim { arg: 0, dim: row_dim }, GridDimRule::Fixed(1))
    } else if tiled_tr {
        (
            GridDimRule::CeilDivArgDim { arg: 0, dim: col_dim, div: parts * 32, mul: 1 },
            GridDimRule::CeilDivArgDimClamped {
                arg: 0,
                dim: row_dim,
                div: 32,
                mul: 1,
                max: 65_535,
            },
        )
    } else if spec.transpose {
        (
            if parts > 1 {
                GridDimRule::CeilDivArgDim { arg: 0, dim: col_dim, div: parts, mul: 1 }
            } else {
                GridDimRule::EqArgDim { arg: 0, dim: col_dim }
            },
            GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: elems_per_cta, mul: 1 },
        )
    } else {
        (
            GridDimRule::EqArgDim { arg: 0, dim: row_dim },
            GridDimRule::CeilDivArgDim { arg: 0, dim: col_dim, div: parts * elems_per_cta, mul: 1 },
        )
    };
    let grid2 = if spec.batched {
        GridDimRule::CeilDivArgDimClamped {
            arg: 0,
            dim: 0,
            div: 1,
            mul: 1,
            max: 65_535,
        }
    } else {
        GridDimRule::Fixed(1)
    };
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads, grid_rules: [grid0, grid1, grid2], smem_bytes,
    });
    let min_cta = if smem_bytes <= facts.max_smem_bytes / 2
        && threads <= 512
        && !(opts.per_row_46_mae && threads >= 512)
        && threads * 2 <= facts.resident_threads
    {
        2
    } else {
        1
    };
    let legalize_dt = row_legalize_dtype(
        spec.io_dtype,
        &[
            opts.decoded_dtype.unwrap_or(spec.io_dtype),
            if keep_act { kept_dt } else { spec.io_dtype },
        ],
    );
    plan_row_kernel(
        spec.target_sm, legalize_dt, min_cta, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: if spec.transpose && !opts.per_row_46_mae { rime_schedule::tile_graph::GridAxis::Y } else { rime_schedule::tile_graph::GridAxis::X } },
    )
}

fn plan_block_quantize_dual_inner(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
    threads: u32,
) -> Result<PlannedRowKernel, RowSpecError> {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let u8_mask = dtype_bit(BufferDType::U8);
    let e8m0_u8_mask = dtype_bit(BufferDType::F8E8M0Fnu) | u8_mask;
    let f8_mask = dtype_bit(BufferDType::F8E4M3Fn);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let row_dim: u8 = if spec.batched { 1 } else { 0 };
    let col_dim: u8 = if spec.batched { 2 } else { 1 };
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: row_dim };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: col_dim };

    let need_128 = spec.tiled_scales || spec.tiled_scales_col;
    let x_dim0 = DimConstraint::MultipleOf(if need_128 { 128 } else { 32 });
    let x_dim1 = DimConstraint::MultipleOf(if need_128 { 128 } else { 32 });

    let mk_scale_spec = |across_dim: u8, along_dim: u8, tiled: bool| -> FormalBufferSpec {
        let eq_a = DimConstraint::EqArgDim { arg: 0, dim: across_dim };
        if tiled {
            if spec.batched {
                FormalBufferSpec { dtype_mask: e8m0_u8_mask, rank: Some(4), dims: [eq_b, DimConstraint::DivArgDim { arg: 0, dim: across_dim, div: 128 }, DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 128 }, DimConstraint::Fixed(512), DimConstraint::AnyPos], same_dtype_as_arg: None }
            } else {
                FormalBufferSpec { dtype_mask: e8m0_u8_mask, rank: Some(4), dims: [DimConstraint::DivArgDim { arg: 0, dim: across_dim, div: 128 }, DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 128 }, DimConstraint::Fixed(32), DimConstraint::Fixed(16), DimConstraint::AnyPos], same_dtype_as_arg: None }
            }
        } else {
            FormalBufferSpec {
                dtype_mask: e8m0_u8_mask,
                rank: Some(if spec.batched { 3 } else { 2 }),
                dims: if spec.batched {
                    [eq_b, eq_a, DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 32 }, d_any, d_any]
                } else {
                    [eq_a, DimConstraint::DivArgDim { arg: 0, dim: along_dim, div: 32 }, d_any, d_any, d_any]
                },
                same_dtype_as_arg: None,
            }
        }
    };

    let mut params = vec![PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(if spec.batched { 3 } else { 2 }),
        dims: if spec.batched {
            [d_any, x_dim0, x_dim1, d_any, d_any]
        } else {
            [x_dim0, x_dim1, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    if spec.has_live {
        params.push(PtxParam { name: "p_live".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(1));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    for (idx, name) in ["p_codes_r", "p_scales_r", "p_codes_c", "p_scales_c"].iter().enumerate() {
        params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx as u8));
        scalar_rules.push(ScalarParamRule::Any);
    }
    let ret_specs = vec![
        FormalBufferSpec {
            dtype_mask: f8_mask,
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched { [eq_b, eq_r, eq_c, d_any, d_any] } else { [eq_r, eq_c, d_any, d_any, d_any] },
            same_dtype_as_arg: None,
        },
        mk_scale_spec(row_dim, col_dim, spec.tiled_scales),
        FormalBufferSpec {
            dtype_mask: f8_mask,
            rank: Some(if spec.batched { 3 } else { 2 }),
            dims: if spec.batched { [eq_b, eq_c, eq_r, d_any, d_any] } else { [eq_c, eq_r, d_any, d_any, d_any] },
            same_dtype_as_arg: None,
        },
        mk_scale_spec(col_dim, row_dim, spec.tiled_scales_col),
    ];

    let extent = quantization_dimensions(&mut params, &mut param_roles, &mut scalar_rules, row_dim, col_dim, 1);

    let grid2 = if spec.batched {
        GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 1, mul: 1, max: 65_535 }
    } else {
        GridDimRule::Fixed(1)
    };
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads,
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: row_dim, div: 32, mul: 1 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: col_dim, div: 32, mul: 1, max: 65_535 },
            grid2,
        ],
        smem_bytes: BLOCK_QUANT_DUAL_SMEM_BYTES,
    });
    let fits_two = BLOCK_QUANT_DUAL_SMEM_BYTES <= facts.max_smem_bytes / 2
        && threads <= 512
        && threads * 2 <= facts.resident_threads;
    plan_row_kernel(
        spec.target_sm, spec.io_dtype, if fits_two { 2 } else { 1 }, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )
}

/// Plans a Stage 4 block-scaled quantization kernel without emitting PTX or auditing.
pub fn plan_block_quantize_with_facts(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_block_quantize_with_options(spec, BlockQuantizeOptions::default(), facts)
}

/// Plans a Stage 4 block-scaled quantization kernel with optional prologue program, decoded
/// quantize-and-dequantize output, custom `kept_dtype`, or 128-element `scale_group_blocks`.
pub fn plan_block_quantize_with_options(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let (threads, smem_bytes) = validate_block_quant_with_options(spec, opts, facts)?;
    if spec.dual_orientation {
        plan_block_quantize_dual_inner(spec, facts, threads)
    } else {
        plan_block_quantize_single_inner(spec, opts, facts, threads, smem_bytes)
    }
}

/// Like [`emit_block_quantize_ptx`], using caller-supplied target [`NvidiaTargetFacts`].
pub fn emit_block_quantize_ptx_with_facts(
    spec: BlockQuantizeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_block_quantize_ptx_with_options(spec, BlockQuantizeOptions::default(), facts)
}

/// Emits a certified Stage 4 block-scaled quantization kernel with optional [`BlockQuantizeOptions`].
pub fn emit_block_quantize_ptx_with_options(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (threads, smem_bytes) = validate_block_quant_with_options(spec, opts, facts)?;
    if spec.dual_orientation {
        let planned = plan_block_quantize_dual_inner(spec, facts, threads)?;
        return emit_block_quantize_dual_ptx(spec, opts.ceil_pow2_scale, facts, planned);
    }
    let planned = plan_block_quantize_single_inner(spec, opts, facts, threads, smem_bytes)?;
    if opts.per_row_46_mae {
        return emit_block_quantize_per_row_46_ptx(spec, opts, facts, threads, planned);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let elem_bytes = spec.io_dtype.element_bytes();
    let is_fp4 = matches!(spec.format, BlockQuantFormat::NvFp4);
    let block_sz: u32 = if is_fp4 { 16 } else { 32 };
    let vec_elems = block_quantize_untransposed_vec_elems(spec, opts);
    let elems_per_cta = threads * vec_elems;
    let parts = opts.effective_parts(spec);
    let copies = opts.slice_copies();
    let slices = opts.effective_slices();
    let max_term = opts.max_slice_term();
    let multi_slice = is_fp4 && opts.has_slices();
    let group_blocks = opts.effective_scale_group_blocks();
    let keep_act = opts.keeps_activation(spec);
    let kept_dt = opts.effective_kept_dtype(spec);
    let kept_bytes = kept_dt.element_bytes();
    let round_tag = match spec.rounded_to {
        Some(rt) => format!("_r{}", rt.tag()),
        None => String::new(),
    };
    let mut opt_tag = String::new();
    if let Some(dec_dt) = opts.decoded_dtype {
        opt_tag.push_str("_dec_");
        opt_tag.push_str(dec_dt.tag());
    }
    if keep_act && kept_dt != spec.io_dtype {
        opt_tag.push_str("_kd_");
        opt_tag.push_str(kept_dt.tag());
    }
    if group_blocks > 1 {
        opt_tag.push_str(&format!("_sg{group_blocks}"));
    }
    if opts.ceil_pow2_scale {
        opt_tag.push_str("_cp2");
    }
    if parts > 1 && !spec.fused_gated_swiglu {
        opt_tag.push_str(&format!("_p{parts}"));
    }
    if multi_slice {
        opt_tag.push_str(if opts.slice_planes { "_slp" } else { "_sl" });
        for &s in slices {
            opt_tag.push_str(&format!("_{s}"));
        }
    }
    if let Some(prog) = opts.prologue {
        opt_tag.push_str(&hooks_symbol_tag(Some(prog), None, &[]));
    }

    let spec_key = format!(
        "rime_rows_bquant_{}_{}_{}{}{}{}{}{}{}{}{}{}{}_t{}_{}",
        if is_fp4 { "nvfp4" } else { "mxfp8" },
        spec.io_dtype.tag(),
        if spec.transpose { "t" } else { "n" },
        if spec.batched { "_b3" } else { "" },
        if spec.has_live { "_live" } else { "" },
        round_tag,
        if spec.dynamic_tensor_scale { "_dts" } else { "" },
        if spec.tiled_scales { "_tiled" } else { "" },
        if spec.fused_gated_swiglu { "_gated" } else { "" },
        if keep_act { "_kept" } else { "" },
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        opt_tag,
        threads,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_bquant_{}_{}",
            if is_fp4 { "nvfp4" } else { "mxfp8" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let blk_shift = if is_fp4 { 4 } else { 5 };
    let blk_mask = block_sz - 1;

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(320));
    emit_bq_entry_x_and_live(&mut body, spec);
    if spec.dynamic_tensor_scale {
        emit_load_global_ptr(&mut body, "%rd_tsb", "p_tscale_buf");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tscale".into()], addr: ins::Addr::from("%rd_tsb") }));
    }
    if let Some(prog) = opts.prologue
        && !prog.sides().is_empty()
    {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Formed);
    }
    if opts.decoded_dtype.is_some() {
        emit_load_global_ptr(&mut body, "%rd_codes0", "p_out");
    } else {
        emit_load_global_ptrs(&mut body, &[
            ("%rd_codes0", "p_codes"),
            ("%rd_scales0", "p_scales"),
        ]);
        if keep_act {
            emit_load_global_ptr(&mut body, "%rd_kept0", "p_kept");
        }
    }
    if spec.batched {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_batch".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    if is_fp4 && !spec.dynamic_tensor_scale {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_tscale".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_tensor_scale".into()), offset: 0 } }));
    }
    if multi_slice {
        // Dekker split of `tensor_scale` (`bits.nvfp4_slices`: `(word >> 12) << 12`) so each
        // decoded 6-bit value multiplies `high` and `tensor - high` exactly without rounding.
        body.emit(Line::scalar(Alu::MovB32, "%r_tmp", [vreg_op("%f_tscale")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0xfffff000))]));
        body.emit(Line::scalar(Alu::MovB32, "%f_ts_hi", [vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::SubF32, "%f_ts_lo", [vreg_op("%f_tscale"), vreg_op("%f_ts_hi")]));
    }

    let tiled_tr = block_quantize_uses_tiled_transpose(spec, opts, threads);
    let warps = threads / 32;
    let unrolled_p1 = tiled_tr && opts.prologue.is_none() && !keep_act && 32u32.is_multiple_of(warps) && warps >= 4;
    let unrolled_p2 = tiled_tr && !multi_slice && 32u32.is_multiple_of(warps) && warps >= 4;
    let steps = if unrolled_p1 || unrolled_p2 { 32 / warps } else { 0 };

    if tiled_tr {
        // Coalesced [32x32] padded-SMEM transpose: grid.x = ceil(cols / 32), grid.y = tile-row
        // stride loop. Interleaved warp ownership (`warp + s * warps`) keeps global loads/stores
        // coalesced, SMEM bank-conflict-free, and lane-0 scale stores non-contiguous.
        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_c0", [vreg_op("%r_tmp"), imm(5)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_c0"), vreg_op("%r_cols")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_along_len", [vreg_op("%r_rows")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_across_len", [vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_c_ld", [vreg_op("%r_c0"), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_c_ld", [vreg_op("%r_c_ld"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ntr", [vreg_op("%r_rows"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_ntr", [vreg_op("%r_ntr"), imm(5)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_nblks", [vreg_op("%r_rows"), imm(blk_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_blane", [vreg_op("%r_lane"), imm(blk_mask as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_gy", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Y))]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_bq".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_warp"), imm(33), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr_r", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_lane"), imm(33), vreg_op("%r_warp")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr_c", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        if unrolled_p1 && steps > 1 {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_xstep", [vreg_op("%r_cols"), imm((warps * elem_bytes) as u64)]));
        }
    } else {
        // Coordinates: `across_id` = `%ctaid.x`, `along_idx` = `%ctaid.y * elems_per_cta + %tid.x`.
        body.emit(Line::scalar(Alu::MovU32, "%r_across", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_ctay", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
        if spec.transpose {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_across"), vreg_op("%r_cols")]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
            body.emit(Line::scalar(Alu::MovU32, "%r_along_len", [vreg_op("%r_rows")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_across_len", [vreg_op("%r_cols")]));
        } else {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_across"), vreg_op("%r_rows")]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
            body.emit(Line::scalar(Alu::MovU32, "%r_along_len", [vreg_op("%r_cols")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_across_len", [vreg_op("%r_rows")]));
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_nblks", [vreg_op("%r_along_len"), imm(blk_shift as u64)]));
        if vec_elems > 1 {
            let code_store_bytes = if is_fp4 { vec_elems / 2 } else { vec_elems };
            let kept_align = if keep_act { (vec_elems * kept_bytes).min(16) } else { 1 };
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cols"), imm(blk_mask as u64)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_vec", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_x0")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_vec", [vreg_op("%p_vec"), vreg_op("%p_in")]));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_codes0")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm((code_store_bytes - 1) as u64)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_vec", [vreg_op("%p_vec"), vreg_op("%p_in")]));
            if keep_act {
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_kept0")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm((kept_align - 1) as u64)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tmp"), imm(0)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_vec", [vreg_op("%p_vec"), vreg_op("%p_in")]));
            }
        } else {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_along", [vreg_op("%r_ctay"), imm(elems_per_cta as u64), vreg_op("%r_tid")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_along"), vreg_op("%r_along_len")]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_blk", [vreg_op("%r_along"), imm(blk_shift as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_blane", [vreg_op("%r_tid"), imm(blk_mask as u64)]));
        }
        if group_blocks > 1 {
            body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
            body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_bq".into())]));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
        }
    }

    if spec.batched {
        body.emit(Line::scalar(Alu::MovU32, "%r_b", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_gz", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Z))]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_b", [vreg_op("%r_b")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_batch", [vreg_op("%r_batch")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_gz", [vreg_op("%r_gz")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_x", [vreg_op("%r_rows"), vreg_op("%r_cols")]));
        if parts > 1 {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_x", [vreg_op("%rd_plane_x"), imm(parts as u64)]));
        }
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_x", [vreg_op("%rd_plane_x"), imm(elem_bytes as u64)]));
        if let Some(dec_dt) = opts.decoded_dtype {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_c", [vreg_op("%r_rows"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_c", [vreg_op("%rd_plane_c"), imm(dec_dt.element_bytes().into())]));
        } else {
            if is_fp4 {
                body.emit(Line::scalar(Alu::ShrU32, "%r_hlen", [vreg_op("%r_along_len"), imm(1)]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_c", [vreg_op("%r_across_len"), vreg_op("%r_hlen")]));
                if copies > 1 {
                    body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_c", [vreg_op("%rd_plane_c"), imm(copies as u64)]));
                }
            } else {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_c", [vreg_op("%r_across_len"), vreg_op("%r_along_len")]));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_s", [vreg_op("%r_across_len"), vreg_op("%r_nblks")]));
            if copies > 1 {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_s", [vreg_op("%rd_plane_s"), imm(copies as u64)]));
            }
            if keep_act {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_k", [vreg_op("%r_rows"), vreg_op("%r_cols")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_k", [vreg_op("%rd_plane_k"), imm(kept_bytes as u64)]));
            }
        }
        body.emit(Line::Label("L_B_LOOP".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_bdone", [vreg_op("%rd_b"), vreg_op("%rd_batch")]));
        body.emit(Line::guarded("%p_bdone", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_x")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_x", [vreg_op("%rd_x0"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_c")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_codes", [vreg_op("%rd_codes0"), vreg_op("%rd_tmp")]));
        if opts.decoded_dtype.is_none() {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_s")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_scales", [vreg_op("%rd_scales0"), vreg_op("%rd_tmp")]));
            if keep_act {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_k")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_kept", [vreg_op("%rd_kept0"), vreg_op("%rd_tmp")]));
            }
        }
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_x", [vreg_op("%rd_x0")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_codes", [vreg_op("%rd_codes0")]));
        if opts.decoded_dtype.is_none() {
            body.emit(Line::scalar(Alu::MovU64, "%rd_scales", [vreg_op("%rd_scales0")]));
            if keep_act {
                body.emit(Line::scalar(Alu::MovU64, "%rd_kept", [vreg_op("%rd_kept0")]));
            }
        }
    }

    let emit_load_and_keep =
        |body: &mut ins::PtxBody, row_coord: &str, col_coord: &str, lbl_pfx: &str| {
            body.emit(Line::scalar(Alu::MovF32, "%f_val", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            if let Some(prog) = opts.prologue {
                // Past-`live` rows zero the source inputs before running the prologue (matching Dew
                // `composites/rows.py:831-850`), so `prologue(0)` still produces codes and `kept`.
                body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{lbl_pfx}_after_load") }));
                let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
                for &lreg in lane_regs.iter().take(parts as usize) {
                    body.emit(Line::scalar(Alu::MovF32, lreg, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
                if spec.has_live {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op(row_coord), vreg_op("%r_live")]));
                    body.emit(Line::guarded("%p_live", true, Typed::Bra { target: format!("L_{lbl_pfx}_after_pro_load") }));
                }
                emit_load_bq_prologue_lanes(body, "%rd_x", row_coord, col_coord, parts, spec, &lane_regs);
                if spec.has_live {
                    body.emit(Line::Label(format!("L_{lbl_pfx}_after_pro_load")));
                }
                let outs = emit_program_at(
                    body,
                    prog,
                    RowHookRole::Formed,
                    &lane_regs[..parts as usize],
                    row_coord,
                    col_coord,
                    "%r_rows",
                    "%r_cols",
                    spec.accurate,
                );
                if let Some(out_reg) = outs.first() {
                    crate::codegen::hooks::emit::emit_round(
                        body,
                        prog.outputs()[0].dtype,
                        out_reg,
                        "%f_val",
                    );
                }
            } else {
                if spec.has_live {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op(row_coord), vreg_op("%r_live")]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_in"), vreg_op("%p_live")]));
                    body.emit(Line::guarded("%p_ld", true, Typed::Bra { target: format!("L_{lbl_pfx}_after_load") }));
                } else {
                    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{lbl_pfx}_after_load") }));
                }
                if spec.fused_gated_swiglu {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_stride2", [vreg_op("%r_cols"), imm(1)]));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op(row_coord), vreg_op("%r_stride2")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(col_coord)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
                    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
                    emit_scalar_load_to_f32(body, "%f_g", "%rd_ptr", spec.io_dtype);
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_tmp")]));
                    emit_scalar_load_to_f32(body, "%f_u", "%rd_ptr", spec.io_dtype);
                    if let Some(rt) = spec.rounded_to {
                        emit_round_to_io_f32(body, "%f_g", rt);
                        emit_round_to_io_f32(body, "%f_u", rt);
                    }
                    emit_gate_act_f32(body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
                    emit_round_to_io_f32(body, "%f_act", spec.io_dtype);
                    body.emit(Line::scalar(Alu::MulF32, "%f_val", [vreg_op("%f_act"), vreg_op("%f_u")]));
                    emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
                } else {
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op(row_coord), vreg_op("%r_cols")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(col_coord)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
                    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
                    emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
                    if let Some(rt) = spec.rounded_to {
                        emit_round_to_io_f32(body, "%f_val", rt);
                    }
                }
            }
            body.emit(Line::Label(format!("L_{lbl_pfx}_after_load")));

            if keep_act {
                body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{lbl_pfx}_after_kept") }));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ke", [vreg_op(row_coord), vreg_op("%r_cols")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(col_coord)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ke", [vreg_op("%rd_ke"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_ke"), imm(kept_bytes as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_kept"), vreg_op("%rd_off")]));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_val", kept_dt);
                body.emit(Line::Label(format!("L_{lbl_pfx}_after_kept")));
            }
        };

    let emit_nvfp4_term = |body: &mut ins::PtxBody, val_reg: &str| {
        if spec.accurate {
            emit_nvfp4_accurate_block(
                body,
                val_reg,
                "%f_tscale",
                "%r_stored",
                "%f_dec",
                "%f_sc",
                "%f_enc",
                "%f_ratio",
                "%f_held6",
                "%f_den",
                "%r_abs",
                "%r_biased",
                "%r_peak",
                "%r_st_bits",
                "%r_tmp",
                "%b_f16x2",
                "%p_fin",
                "%p_gt8",
                "%p_i0",
                "%p_i1",
                "%p_inv",
                "%p_pos",
            );
        } else {
            body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op(val_reg)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
            emit_subwarp_max_u32(body, "%r_abs", "%r_peak", true);
            emit_nvfp4_default_scale(body);
            body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op(val_reg), vreg_op("%f_inv")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
        }
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_sc")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(1), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_odd", [vreg_op("%b_shfl_out")]));
    };

    let emit_quant_store = |body: &mut ins::PtxBody,
                            val_reg: &str,
                            (row_coord, col_coord): (&str, &str),
                            (across, across_len, along, along_len): (&str, &str, &str, &str),
                            skip_lbl: &str,
                            lbl_pfx: &str| {
        if multi_slice {
            // Single-pass multi-term residual NVFP4 (`bits.nvfp4_slices`): reads `x` once, iterates
            // terms `0..=max_term` with Dekker-split residual subtraction in registers, and writes all
            // requested slice copies either interleaved per 16-element block (`!slice_planes`) or
            // stacked as contiguous row planes (`slice_planes`: `[copies * across, along/2]`).
            if opts.slice_planes {
                body.emit(Line::scalar(Alu::ShrU32, "%r_hlen", [vreg_op(&along_len), imm(1)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_hidx", [vreg_op(&along), imm(1)]));
            } else {
                body.emit(Line::scalar(Alu::ShrU32, "%r_hlen", [vreg_op(&along_len), imm(1)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_hlen", [vreg_op("%r_hlen"), imm(copies as u64)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_nblks_out", [vreg_op("%r_nblks"), imm(copies as u64)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_hidx", [vreg_op("%r_blane"), imm(1)]));
            }
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_blane"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_even", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_even", [vreg_op("%p_even"), vreg_op("%p_in")]));
            for term in 0..=max_term {
                emit_nvfp4_term(body, val_reg);
                let mut wrote_any = false;
                for (copy, &slice_term) in slices.iter().enumerate() {
                    if slice_term != term {
                        continue;
                    }
                    if !wrote_any {
                        body.emit(Line::scalar(Alu::CvtE2m1x2F32, "%b8_p", [vreg_op("%f_odd"), vreg_op("%f_sc")]));
                        body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_p".into(), "%b8_p".into(), "%b8_p".into(), "%b8_p".into()] }));
                        body.emit(Line::scalar(Alu::MovB32, "%r_cvt", [vreg_op("%b_pair")]));
                        wrote_any = true;
                    }
                    // Distribute slice scale writes across the 16 lanes of the NVFP4 half-warp
                    // (all 16 lanes hold the same `%r_stored` and uniform `%p_in`), keeping
                    // stores coalesced and preventing 16-byte single-lane runs for any copy count.
                    let scale_lane = copy % 16;
                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_blane"), imm(scale_lane as u64)]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_l0", [vreg_op("%p_l0"), vreg_op("%p_in")]));
                    let (row_reg, col_byte, blk_reg, nblks_reg) = if opts.slice_planes {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_st2", [imm(copy as u64), vreg_op(&across_len), vreg_op(&across)]));
                        ("%r_st2", "%r_hidx", "%r_blk", "%r_nblks")
                    } else {
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_st2", [vreg_op("%r_blk"), imm(copies as u64), imm(copy as u64)]));
                        (across, "%r_tmp", "%r_st2", "%r_nblks_out")
                    };
                    body.emit(Line::guarded("%p_even", true, Typed::Bra { target: format!("L_{lbl_pfx}_sl_c_{term}_{copy}") }));
                    if !opts.slice_planes {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_st2"), imm(3)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_hidx")]));
                    }
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op(&row_reg), vreg_op("%r_hlen")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(&col_byte)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ptr") }));
                    body.emit(Line::Label(format!("L_{lbl_pfx}_sl_c_{term}_{copy}")));
                    body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: format!("L_{lbl_pfx}_sl_s_{term}_{copy}") }));
                    if spec.tiled_scales {
                        emit_place(body, "%rd_soff", (row_reg, blk_reg, nblks_reg), ["%r_st0", "%r_st1"], "%rd_st_tmp");
                    } else {
                        body.emit(Line::scalar(Alu::MulWideU32, "%rd_soff", [vreg_op(row_reg), vreg_op(nblks_reg)]));
                        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(blk_reg)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_soff", [vreg_op("%rd_soff"), vreg_op("%rd_tmp")]));
                    }
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_scales"), vreg_op("%rd_soff")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_stored")], addr: ins::Addr::from("%rd_ptr") }));
                    body.emit(Line::Label(format!("L_{lbl_pfx}_sl_s_{term}_{copy}")));
                }
                if term < max_term {
                    body.emit(Line::scalar(Alu::CvtE2m1x2F32, "%b8_p", [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                    body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%b_f16x2", [vreg_op("%b8_p")]));
                    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_f16x2".into() }));
                    body.emit(Line::scalar(Alu::CvtF32F16, "%f_q", [vreg_op("%h0")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_q", [vreg_op("%f_q"), vreg_op("%f_dec")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_d0", [vreg_op("%f_q"), vreg_op("%f_ts_hi")]));
                    body.emit(Line::scalar(Alu::SubF32, val_reg, [vreg_op(val_reg), vreg_op("%f_d0")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_d1", [vreg_op("%f_q"), vreg_op("%f_ts_lo")]));
                    body.emit(Line::scalar(Alu::SubF32, val_reg, [vreg_op(val_reg), vreg_op("%f_d1")]));
                }
            }
            return;
        }
        if !is_fp4 {
            // Unsigned bit-magnitude max across 32 lanes for MXFP8.
            body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op(val_reg)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
            emit_subwarp_max_u32(body, "%r_abs", "%r_peak", false);
        }

        if group_blocks == 4 {
            // Reduce 4 adjacent warps (128 values) in SMEM, then compute DeepGEMM `fp8_block_scale`:
            // `ceil_pow2(max(amax, 1e-4) * (1/448))` replicated across all 4 MXFP8 blocks.
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_blane"), imm(0)]));
            body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: format!("L_{lbl_pfx}_sg_sync") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_st0", [vreg_op("%r_warp"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_st0", [vreg_op("%r_smem_base"), vreg_op("%r_st0")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_peak")], addr: ins::Addr::from("%r_st0") }));
            body.emit(Line::Label(format!("L_{lbl_pfx}_sg_sync")));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::AndB32, "%r_st0", [vreg_op("%r_warp"), ins::Operand::Imm(ins::Imm::Hex(0xfffffffc))]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_st0", [vreg_op("%r_st0"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_st0", [vreg_op("%r_smem_base"), vreg_op("%r_st0")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_peak".into()], addr: ins::Addr::from("%r_st0") }));
            for off in [4u32, 8, 12] {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_st1".into()], addr: ins::Addr { base: vreg_op("%r_st0"), offset: (off) as i64 } }));
                body.emit(Line::scalar(Alu::MaxU32, "%r_peak", [vreg_op("%r_peak"), vreg_op("%r_st1")]));
            }
            // Check finiteness before `max.f32` (PTX `max.f32` returns the non-NaN operand).
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_fin", [vreg_op("%r_peak"), ins::Operand::Imm(ins::Imm::Hex(0x7f800000))]));
            body.emit(Line::scalar(Alu::MovB32, "%f_peak", [vreg_op("%r_peak")]));
            // `0f38d1b717` = 1e-4_f32 (`AMAX_FLOOR`), `0f3b124925` = (1.0 / 448.0)_f32 (`1 / E4M3_MAX`).
            body.emit(Line::scalar(Alu::MaxF32, "%f_peak", [vreg_op("%f_peak"), ins::Operand::Imm(ins::Imm::F32(0x38d1b717))]));
            body.emit(Line::scalar(Alu::MulF32, "%f_ratio", [vreg_op("%f_peak"), ins::Operand::Imm(ins::Imm::F32(0x3b124925))]));
            body.emit(Line::scalar(Alu::MovB32, "%r_biased", [vreg_op("%f_ratio")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_biased"), ins::Operand::Imm(ins::Imm::Hex(0x007fffff))]));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0xff800000))]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_stored", [vreg_op("%r_tmp"), imm(23)]));
            body.emit(Line::scalar(Alu::MinU32, "%r_stored", [vreg_op("%r_stored"), imm(254)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_inv_b", [imm(254), vreg_op("%r_stored")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_inv_b", [vreg_op("%r_inv_b"), imm(23)]));
            body.emit(Line::scalar(Alu::MovB32, "%f_inv", [vreg_op("%r_inv_b")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_stored", [vreg_op("%r_stored"), imm(255), vreg_op("%p_fin")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%p_fin")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op(val_reg), vreg_op("%f_inv")]));
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: skip_lbl.to_string() }));
            body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_sc"), vreg_op("%f_sc")]));
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op(&across), vreg_op(&along_len)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(&along)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ptr") }));
        } else if !is_fp4 {
            emit_mxfp8_scale_and_mul(body, val_reg, opts.ceil_pow2_scale);
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: skip_lbl.to_string() }));
            body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_sc"), vreg_op("%f_sc")]));
            if let Some(dec_dt) = opts.decoded_dtype {
                // Exact `_mxfp8_decoded`: decode E4M3 code to F32, scale by `2^(stored - 127)` without
                // subnormal flush at `stored == 0` (`(code * 0.5) * 2^-126`), preserve NaN code sign,
                // and emit unsigned qNaN when `stored == 255` (`!p_fin`).
                body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_cvt", [vreg_op("%r_cvt"), ins::Operand::Imm(ins::Imm::Hex(0xff))]));
                body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_f16x2", [vreg_op("%h0")]));
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_f16x2".into() }));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_dec", [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_i0", [vreg_op("%r_stored"), imm(0)]));
                body.emit(Line::scalar(Alu::MulF32, "%f_ratio", [vreg_op("%f_dec"), ins::Operand::Imm(ins::Imm::F32(0x3f000000))]));
                body.emit(Line::scalar(Alu::SelpF32, "%f_dec", [vreg_op("%f_ratio"), vreg_op("%f_dec"), vreg_op("%p_i0")]));
                body.emit(Line::scalar(Alu::MaxU32, "%r_tmp", [vreg_op("%r_stored"), imm(1)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(23)]));
                body.emit(Line::scalar(Alu::MovB32, "%f_den", [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_dec", [vreg_op("%f_dec"), vreg_op("%f_den")]));
                // Check E4M3 NaN (`(code & 0x7f) == 0x7f`) and invalid scale (`!p_fin`).
                body.emit(Line::scalar(Alu::AndB32, "%r_st0", [vreg_op("%r_cvt"), ins::Operand::Imm(ins::Imm::Hex(0x7f))]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_i1", [vreg_op("%r_st0"), ins::Operand::Imm(ins::Imm::Hex(0x7f))]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_inv", [vreg_op("%r_cvt"), ins::Operand::Imm(ins::Imm::Hex(0xff))]));
                body.emit(Line::scalar(Alu::AndPred, "%p_inv", [vreg_op("%p_inv"), vreg_op("%p_fin")]));
                body.emit(Line::scalar(Alu::SelpF32, "%f_ratio", [ins::Operand::Imm(ins::Imm::F32(0xffc00000)), ins::Operand::Imm(ins::Imm::F32(0x7fc00000)), vreg_op("%p_inv")]));
                body.emit(Line::scalar(Alu::NotPred, "%p_pos", [vreg_op("%p_fin")]));
                body.emit(Line::scalar(Alu::OrPred, "%p_i1", [vreg_op("%p_i1"), vreg_op("%p_pos")]));
                body.emit(Line::scalar(Alu::SelpF32, "%f_dec", [vreg_op("%f_ratio"), vreg_op("%f_dec"), vreg_op("%p_i1")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op(row_coord), vreg_op("%r_cols")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(col_coord)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_co", [vreg_op("%rd_co"), imm(dec_dt.element_bytes().into())]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dec", dec_dt);
            } else {
                body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op(&across), vreg_op(&along_len)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(&along)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ptr") }));
            }
        } else {
            emit_nvfp4_term(body, val_reg);
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: skip_lbl.to_string() }));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_blane"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_even", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::guarded("%p_even", true, Typed::Bra { target: format!("L_{lbl_pfx}_after_code") }));
            body.emit(Line::scalar(Alu::CvtE2m1x2F32, "%b8_p", [vreg_op("%f_odd"), vreg_op("%f_sc")]));
            body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_p".into(), "%b8_p".into(), "%b8_p".into(), "%b8_p".into()] }));
            body.emit(Line::scalar(Alu::MovB32, "%r_cvt", [vreg_op("%b_pair")]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_hlen", [vreg_op(&along_len), imm(1)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_hidx", [vreg_op(&along), imm(1)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op(&across), vreg_op("%r_hlen")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_hidx")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::Label(format!("L_{lbl_pfx}_after_code")));
        }

        if opts.decoded_dtype.is_none() {
            // Subwarp lane 0 stores block scale byte (linear or Blackwell 128×4 tiled).
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_blane"), imm(0)]));
            body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: skip_lbl.to_string() }));
            emit_bq_scale_store(body, across, "%r_blk", "%r_nblks", spec.tiled_scales);
        }
    };

    if tiled_tr {
        body.emit(Line::scalar(Alu::MovU32, "%r_tr", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
        body.emit(Line::Label("L_TR_LOOP".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_trdone", [vreg_op("%r_tr"), vreg_op("%r_ntr")]));
        body.emit(Line::guarded("%p_trdone", false, Typed::Bra { target: "L_TR_DONE".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_r0", [vreg_op("%r_tr"), imm(5)]));

        // Phase 1: coalesced row-major loads (+ optional prologue & `kept` store) -> padded SMEM.
        if unrolled_p1 {
            body.emit(Line::scalar(Alu::AddU32, "%r_r_base", [vreg_op("%r_r0"), vreg_op("%r_warp")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_r_base"), vreg_op("%r_cols")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_c_ld")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_xp", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
            for s in 0..steps {
                match spec.io_dtype {
                    ReductionIoDType::F32 => body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{s}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
                    ReductionIoDType::Bf16 => body.emit(Line::scalar(Alu::MovU16, &format!("%uh_p{s}"), [imm(0)])),
                    ReductionIoDType::F16 => body.emit(Line::scalar(Alu::MovB16, &format!("%h_p{s}"), [imm(0)])),
                }
                let pred = if is_fp4 || spec.has_live {
                    if s == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_r", [vreg_op("%r_r_base")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_r", [vreg_op("%r_r_base"), imm((s * warps) as u64)]));
                    }
                    match (is_fp4, spec.has_live) {
                        (true, true) => {
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rin", [vreg_op("%r_r"), vreg_op("%r_rows")]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_r"), vreg_op("%r_live")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_rin"), vreg_op("%p_live")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_ld"), vreg_op("%p_c_ld")]));
                        }
                        (true, false) => {
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rin", [vreg_op("%r_r"), vreg_op("%r_rows")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_c_ld"), vreg_op("%p_rin")]));
                        }
                        (false, true) => {
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_r"), vreg_op("%r_live")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_c_ld"), vreg_op("%p_live")]));
                        }
                        (false, false) => unreachable!(),
                    }
                    "%p_ld"
                } else {
                    "%p_c_ld"
                };
                match spec.io_dtype {
                    ReductionIoDType::F32 => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_v{s}").into()], addr: ins::Addr::from("%rd_xp") })),
                    ReductionIoDType::Bf16 => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec![format!("%uh_p{s}").into()], addr: ins::Addr::from("%rd_xp") })),
                    ReductionIoDType::F16 => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B16, dst: vec![format!("%h_p{s}").into()], addr: ins::Addr::from("%rd_xp") })),
                }
                if s + 1 < steps {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_xp", [vreg_op("%rd_xp"), vreg_op("%rd_xstep")]));
                }
            }
            for s in 0..steps {
                let val_reg = match spec.io_dtype {
                    ReductionIoDType::F32 => format!("%f_v{s}"),
                    ReductionIoDType::Bf16 => {
                        body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op(&format!("%uh_p{s}"))]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_cvt"), imm(16)]));
                        body.emit(Line::scalar(Alu::MovB32, "%f_val", [vreg_op("%r_cvt")]));
                        "%f_val".to_owned()
                    }
                    ReductionIoDType::F16 => {
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_val", [vreg_op(&format!("%h_p{s}"))]));
                        "%f_val".to_owned()
                    }
                };
                if let Some(rt) = spec.rounded_to {
                    emit_round_to_io_f32(&mut body, &val_reg, rt);
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&val_reg)], addr: ins::Addr { base: vreg_op("%r_saddr_r"), offset: (s * warps * 132) as i64 } }));
            }
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_loc", [vreg_op("%r_warp")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_sa", [vreg_op("%r_saddr_r")]));
            body.emit(Line::Label("L_P1_LOOP".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_p1d", [vreg_op("%r_loc"), imm(32)]));
            body.emit(Line::guarded("%p_p1d", false, Typed::Bra { target: "L_P1_DONE".into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_r", [vreg_op("%r_r0"), vreg_op("%r_loc")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_rin", [vreg_op("%r_r"), vreg_op("%r_rows")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_c_ld"), vreg_op("%p_rin")]));
            emit_load_and_keep(&mut body, "%r_r", "%r_c_ld", "p1");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_val")], addr: ins::Addr::from("%r_sa") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_loc", [vreg_op("%r_loc"), imm(warps as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sa", [vreg_op("%r_sa"), imm((warps * 132) as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_P1_LOOP".into() }));
            body.emit(Line::Label("L_P1_DONE".into()));
        }

        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // Phase 2: bank-conflict-free SMEM column reads -> warp/half-warp quantize -> coalesced stores.
        body.emit(Line::scalar(Alu::AddU32, "%r_r", [vreg_op("%r_r0"), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_rin", [vreg_op("%r_r"), vreg_op("%r_rows")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_blk", [vreg_op("%r_r"), imm(blk_shift as u64)]));
        if unrolled_p2 {
            for s in 0..steps {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_v{s}").into()], addr: ins::Addr { base: vreg_op("%r_saddr_c"), offset: (s * warps * 4) as i64 } }));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_c_base", [vreg_op("%r_c0"), vreg_op("%r_warp")]));
            for s in 0..steps {
                if s == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_c", [vreg_op("%r_c_base")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c_base"), imm((s * warps) as u64)]));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_cin", [vreg_op("%r_c"), vreg_op("%r_cols")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_cin"), vreg_op("%p_rin")]));
                let step_done = format!("L_p2d_{s}");
                emit_quant_store(
                    &mut body,
                    &format!("%f_v{s}"),
                    ("%r_r", "%r_c"),
                    ("%r_c", "%r_cols", "%r_r", "%r_rows"),
                    &step_done,
                    &format!("p2_{s}"),
                );
                body.emit(Line::Label(step_done.to_string()));
            }
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_loc", [vreg_op("%r_warp")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_sa", [vreg_op("%r_saddr_c")]));
            body.emit(Line::Label("L_P2_LOOP".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_p2d", [vreg_op("%r_loc"), imm(32)]));
            body.emit(Line::guarded("%p_p2d", false, Typed::Bra { target: "L_P2_DONE".into() }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_val".into()], addr: ins::Addr::from("%r_sa") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c0"), vreg_op("%r_loc")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_cin", [vreg_op("%r_c"), vreg_op("%r_cols")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_cin"), vreg_op("%p_rin")]));
            emit_quant_store(
                &mut body,
                "%f_val",
                ("%r_r", "%r_c"),
                ("%r_c", "%r_cols", "%r_r", "%r_rows"),
                "L_p2_step_done",
                "p2",
            );
            if !multi_slice {
                body.emit(Line::Label("L_p2_step_done".into()));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_loc", [vreg_op("%r_loc"), imm(warps as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sa", [vreg_op("%r_sa"), imm((warps * 4) as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_P2_LOOP".into() }));
            body.emit(Line::Label("L_P2_DONE".into()));
        }

        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU32, "%r_tr", [vreg_op("%r_tr"), vreg_op("%r_gy")]));
        body.emit(Line::instruction(Typed::Bra { target: "L_TR_LOOP".into() }));
        body.emit(Line::Label("L_TR_DONE".into()));
    } else if vec_elems > 1 {
        let next_lbl = if spec.batched { "L_B_NEXT" } else { "L_exit" };
        let vec_shift = vec_elems.trailing_zeros();
        let lanes_per_blk = block_sz / vec_elems;
        // Unified vectorized untransposed path: 1 thread always owns `vec_elems` (`8` BF16/F16,
        // `4` F32) contiguous elements (`block_sz % vec_elems == 0`, ABI `MultipleOf(block_sz)`),
        // keeping all `shfl.sync` subwarp reductions unconditionally executed on every launch
        // while branching per-access on CTA-uniform `%p_vec` for misaligned pointers.
        body.emit(Line::scalar(Alu::MadLoU32, "%r_along", [vreg_op("%r_ctay"), imm(threads as u64), vreg_op("%r_tid")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_along", [vreg_op("%r_along"), imm(vec_shift as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_along"), vreg_op("%r_along_len")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_blk", [vreg_op("%r_along"), imm(blk_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_blane", [vreg_op("%r_tid"), imm((lanes_per_blk - 1) as u64)]));
        for i in 0..vec_elems as usize {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_vec_after_kept".into() }));
        body.emit(Line::guarded("%p_vec", false, Typed::Bra { target: "L_vec_ld_fast".into() }));
        for i in 0..vec_elems as usize {
            if i == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_fcol", [vreg_op("%r_along")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_fcol", [vreg_op("%r_along"), imm(i as u64)]));
            }
            emit_load_and_keep(&mut body, "%r_across", "%r_fcol", &format!("vs{i}"));
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{i}"), [vreg_op("%f_val")]));
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_vec_after_kept".into() }));
        body.emit(Line::Label("L_vec_ld_fast".into()));
        if let Some(prog) = opts.prologue {
            let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
            for p in 0..parts as usize {
                for w in 0..4usize {
                    body.emit(Line::scalar(Alu::MovB32, &format!("%b_p{p}_{w}"), [imm(0)]));
                }
            }
            if spec.has_live {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_across"), vreg_op("%r_live")]));
                body.emit(Line::guarded("%p_live", true, Typed::Bra { target: "L_vp_ev".into() }));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_across"), vreg_op("%r_cols")]));
            if parts > 1 {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(parts as u64)]));
            }
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_along")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
            if parts > 1 {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_pstep", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
            }
            for p in 0..parts as usize {
                if p > 0 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_pstep")]));
                }
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("%b_p{p}_0").into(), format!("%b_p{p}_1").into(), format!("%b_p{p}_2").into(), format!("%b_p{p}_3").into()], addr: ins::Addr::from("%rd_ptr") }));
            }
            if spec.has_live {
                body.emit(Line::Label("L_vp_ev".into()));
            }
            let pro_vec_sides = col_vector_sides(prog, vec_elems);
            let pro_site = RowHookSite {
                role: RowHookRole::Formed,
                row: "%r_across",
                col: "%r_fcol",
                rows: "%r_rows",
                cols: "%r_cols",
                accurate: spec.accurate,
            };
            for i in 0..vec_elems as usize {
                if i == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_fcol", [vreg_op("%r_along")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_fcol", [vreg_op("%r_along"), imm(i as u64)]));
                }
                emit_bq_eval_prologue_lane(
                    &mut body,
                    spec,
                    prog,
                    pro_site,
                    &lane_regs[..parts as usize],
                    &pro_vec_sides,
                    (i, "BQV", &format!("%f_v{i}")),
                );
            }
        } else {
            if spec.has_live {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_across"), vreg_op("%r_live")]));
                body.emit(Line::guarded("%p_live", true, Typed::Bra { target: "L_vec_after_load".into() }));
            }
            if spec.fused_gated_swiglu {
                body.emit(Line::scalar(Alu::ShlB32, "%r_stride2", [vreg_op("%r_cols"), imm(1)]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_across"), vreg_op("%r_stride2")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_along")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_pstep", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_p0_0".into(), "%b_p0_1".into(), "%b_p0_2".into(), "%b_p0_3".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_pstep")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_p1_0".into(), "%b_p1_1".into(), "%b_p1_2".into(), "%b_p1_3".into()], addr: ins::Addr::from("%rd_ptr") }));
                for i in 0..vec_elems as usize {
                    match spec.io_dtype {
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            let cvt = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                                Alu::CvtF32Bf16
                            } else {
                                Alu::CvtF32F16
                            };
                            let w = i / 2;
                            let hreg = if i.is_multiple_of(2) { "%h0" } else { "%h1" };
                            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_p0_{w}").into() }));
                            body.emit(Line::scalar(cvt, "%f_g", [vreg_op(&hreg)]));
                            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_p1_{w}").into() }));
                            body.emit(Line::scalar(cvt, "%f_u", [vreg_op(&hreg)]));
                        }
                        ReductionIoDType::F32 => {
                            body.emit(Line::scalar(Alu::MovB32, "%f_g", [vreg_op(&format!("%b_p0_{i}"))]));
                            body.emit(Line::scalar(Alu::MovB32, "%f_u", [vreg_op(&format!("%b_p1_{i}"))]));
                        }
                    }
                    if let Some(rt) = spec.rounded_to {
                        emit_round_to_io_f32(&mut body, "%f_g", rt);
                        emit_round_to_io_f32(&mut body, "%f_u", rt);
                    }
                    emit_gate_act_f32(&mut body, "%f_g", "%f_act", None, GateActivation::Silu, spec.accurate);
                    emit_round_to_io_f32(&mut body, "%f_act", spec.io_dtype);
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_v{i}"), [vreg_op("%f_act"), vreg_op("%f_u")]));
                    emit_round_to_io_f32(&mut body, &format!("%f_v{i}"), spec.io_dtype);
                }
            } else {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_across"), vreg_op("%r_cols")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_along")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
                match spec.io_dtype {
                    ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_v0".into(), "%b_v1".into(), "%b_v2".into(), "%b_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
                        emit_bq_unpack_v4_to_f32(&mut body, spec.io_dtype, 0, "%b_v", "%f_v");
                    }
                    ReductionIoDType::F32 => {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v0".into(), "%f_v1".into(), "%f_v2".into(), "%f_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
                    }
                }
                if let Some(rt) = spec.rounded_to {
                    for i in 0..vec_elems as usize {
                        emit_round_to_io_f32(&mut body, &format!("%f_v{i}"), rt);
                    }
                }
            }
        }
        body.emit(Line::Label("L_vec_after_load".into()));

        if keep_act {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ke", [vreg_op("%r_across"), vreg_op("%r_cols")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_along")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ke", [vreg_op("%rd_ke"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_ke"), imm(kept_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_kept"), vreg_op("%rd_off")]));
            emit_bq_store_kept_vec(&mut body, kept_dt, "%f_v", vec_elems as usize);
        }
        body.emit(Line::Label("L_vec_after_kept".into()));

        let emit_st_bytes = |body: &mut ins::PtxBody, regs: &[&str], count: usize| {
            for idx in 0..count {
                let r = regs[idx / 4];
                let sh = (idx % 4) * 8;
                body.emit(Line::scalar(Alu::MovB32, "%r_tmp", [vreg_op(&r)]));
                if sh != 0 {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_tmp"), imm(sh as u64)]));
                }
                if idx == 0 {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_tmp")], addr: ins::Addr::from("%rd_ptr") }));
                } else {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_tmp")], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: (idx) as i64 } }));
                }
            }
        };

        let emit_subwarp_max_lanes = |body: &mut ins::PtxBody, lanes: u32| {
            for delta in [4u32, 2, 1] {
                if delta < lanes {
                    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%r_peak")]));
                    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                    body.emit(Line::scalar(Alu::MovB32, "%r_shfl_u", [vreg_op("%b_shfl_out")]));
                    body.emit(Line::scalar(Alu::MaxU32, "%r_peak", [vreg_op("%r_peak"), vreg_op("%r_shfl_u")]));
                }
            }
        };

        if !is_fp4 {
            body.emit(Line::scalar(Alu::MovB32, "%r_peak", [vreg_op("%f_v0")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_peak", [vreg_op("%r_peak"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
            for i in 1..vec_elems as usize {
                body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op(&format!("%f_v{i}"))]));
                body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
                body.emit(Line::scalar(Alu::MaxU32, "%r_peak", [vreg_op("%r_peak"), vreg_op("%r_abs")]));
            }
            emit_subwarp_max_lanes(&mut body, lanes_per_blk);
            emit_mxfp8_scale_only(&mut body, opts.ceil_pow2_scale);
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: next_lbl.to_string() }));
            let mul_op = if opts.ceil_pow2_scale { Alu::MulRnF32 } else { Alu::MulF32 };
            for w in 0..(vec_elems as usize / 4) {
                let b = w * 4;
                body.emit(Line::scalar(mul_op, "%f_sc", [vreg_op(&format!("%f_v{b}")), vreg_op("%f_inv")]));
                body.emit(Line::scalar(mul_op, "%f_odd", [vreg_op(&format!("%f_v{}", b + 1)), vreg_op("%f_inv")]));
                body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_odd"), vreg_op("%f_sc")]));
                body.emit(Line::scalar(mul_op, "%f_sc", [vreg_op(&format!("%f_v{}", b + 2)), vreg_op("%f_inv")]));
                body.emit(Line::scalar(mul_op, "%f_odd", [vreg_op(&format!("%f_v{}", b + 3)), vreg_op("%f_inv")]));
                body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h1", [vreg_op("%f_odd"), vreg_op("%f_sc")]));
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: format!("%b_v{w}").into(), srcs: vec!["%h0".into(), "%h1".into()] }));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op("%r_across"), vreg_op("%r_along_len")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_along")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
            body.emit(Line::guarded("%p_vec", false, Typed::Bra { target: "L_vec_st_fast".into() }));
            emit_st_bytes(&mut body, &["%b_v0", "%b_v1"], vec_elems as usize);
            body.emit(Line::instruction(Typed::Bra { target: "L_vec_st_done".into() }));
            body.emit(Line::Label("L_vec_st_fast".into()));
            if vec_elems == 8 {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0"), vreg_op("%b_v1")], addr: ins::Addr::from("%rd_ptr") }));
            } else {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0")], addr: ins::Addr::from("%rd_ptr") }));
            }
            body.emit(Line::Label("L_vec_st_done".into()));
        } else {
            if spec.accurate {
                body.emit(Line::scalar(Alu::MovU32, "%r_peak", [imm(0)]));
                for i in 0..vec_elems as usize {
                    let vreg = format!("%f_v{i}");
                    emit_nvfp4_accurate_quotient_peak_entry(
                        &mut body,
                        &vreg,
                        "%f_tscale",
                        &vreg,
                        "%r_abs",
                        "%r_biased",
                        "%r_tmp",
                        "%p_fin",
                        "%p_gt8",
                        "%p_i1",
                    );
                    body.emit(Line::scalar(Alu::MaxU32, "%r_peak", [vreg_op("%r_peak"), vreg_op("%r_biased")]));
                }
                emit_subwarp_max_lanes(&mut body, lanes_per_blk);
                emit_nvfp4_accurate_scale_from_peak(
                    &mut body,
                    "%r_peak",
                    "%f_tscale",
                    "%r_stored",
                    "%f_dec",
                    "%f_den",
                    "%f_ratio",
                    "%f_held6",
                    "%r_st_bits",
                    "%r_tmp",
                    "%b_f16x2",
                    "%p_i0",
                    "%p_i1",
                    "%p_inv",
                    "%p_pos",
                );
                body.emit(Line::guarded("%p_in", true, Typed::Bra { target: next_lbl.to_string() }));
                for p in 0..(vec_elems as usize / 2) {
                    emit_nvfp4_accurate_scale_lane(
                        &mut body,
                        &format!("%f_v{}", p * 2),
                        "%f_den",
                        "%p_pos",
                        "%f_sc",
                        "%r_abs",
                        "%p_gt8",
                    );
                    emit_nvfp4_accurate_scale_lane(
                        &mut body,
                        &format!("%f_v{}", p * 2 + 1),
                        "%f_den",
                        "%p_pos",
                        "%f_odd",
                        "%r_abs",
                        "%p_gt8",
                    );
                    body.emit(Line::scalar(Alu::CvtE2m1x2F32, &format!("%b8_v{p}"), [vreg_op("%f_odd"), vreg_op("%f_sc")]));
                }
            } else {
                body.emit(Line::scalar(Alu::MovB32, "%r_peak", [vreg_op("%f_v0")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_peak", [vreg_op("%r_peak"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
                for i in 1..vec_elems as usize {
                    body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op(&format!("%f_v{i}"))]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
                    body.emit(Line::scalar(Alu::MaxU32, "%r_peak", [vreg_op("%r_peak"), vreg_op("%r_abs")]));
                }
                emit_subwarp_max_lanes(&mut body, lanes_per_blk);
                emit_nvfp4_default_scale(&mut body);
                body.emit(Line::guarded("%p_in", true, Typed::Bra { target: next_lbl.to_string() }));
                for p in 0..(vec_elems as usize / 2) {
                    body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op(&format!("%f_v{}", p * 2)), vreg_op("%f_inv")]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_odd", [vreg_op(&format!("%f_v{}", p * 2 + 1)), vreg_op("%f_inv")]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_odd", [vreg_op("%f_odd"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
                    body.emit(Line::scalar(Alu::CvtE2m1x2F32, &format!("%b8_v{p}"), [vreg_op("%f_odd"), vreg_op("%f_sc")]));
                }
            }
            body.emit(Line::scalar(Alu::ShrU32, "%r_hlen", [vreg_op("%r_along_len"), imm(1)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_hidx", [vreg_op("%r_along"), imm(1)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op("%r_across"), vreg_op("%r_hlen")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_hidx")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
            if vec_elems == 8 {
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_v0".into(), "%b8_v1".into(), "%b8_v2".into(), "%b8_v3".into()] }));
            } else {
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_v0".into(), "%b8_v1".into(), "%b8_v0".into(), "%b8_v1".into()] }));
            }
            body.emit(Line::guarded("%p_vec", false, Typed::Bra { target: "L_vec_st_fast".into() }));
            emit_st_bytes(&mut body, &["%b_pair"], (vec_elems / 2) as usize);
            body.emit(Line::instruction(Typed::Bra { target: "L_vec_st_done".into() }));
            body.emit(Line::Label("L_vec_st_fast".into()));
            if vec_elems == 8 {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_pair")], addr: ins::Addr::from("%rd_ptr") }));
            } else {
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_pair".into() }));
                body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: ins::Addr::from("%rd_ptr") }));
            }
            body.emit(Line::Label("L_vec_st_done".into()));
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_blane"), imm(0)]));
        body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: next_lbl.to_string() }));
        emit_bq_scale_store(&mut body, "%r_across", "%r_blk", "%r_nblks", spec.tiled_scales);
    } else {
        let (row_coord, col_coord) = if spec.transpose {
            ("%r_along", "%r_across")
        } else {
            ("%r_across", "%r_along")
        };
        let next_lbl = if spec.batched { "L_B_NEXT" } else { "L_exit" };
        emit_load_and_keep(&mut body, row_coord, col_coord, "s");
        emit_quant_store(
            &mut body,
            "%f_val",
            (row_coord, col_coord),
            ("%r_across", "%r_across_len", "%r_along", "%r_along_len"),
            next_lbl,
            "s",
        );
    }

    if spec.batched {
        body.emit(Line::Label("L_B_NEXT".into()));
        if group_blocks > 1 {
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_b", [vreg_op("%rd_b"), vreg_op("%rd_gz")]));
        body.emit(Line::instruction(Typed::Bra { target: "L_B_LOOP".into() }));
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut bq_f32_regs = vec![
        "%f_val", "%f_g", "%f_u", "%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3", "%f_act", "%f_sig_tmp",
        "%f_one_m_sig", "%f_tscale", "%f_enc", "%f_held", "%f_held6", "%f_peak", "%f_ratio",
        "%f_dec", "%f_den", "%f_inv", "%f_sc", "%f_odd",
    ];
    if multi_slice {
        bq_f32_regs.extend(["%f_ts_hi", "%f_ts_lo", "%f_q", "%f_d0", "%f_d1"]);
    }
    let mut bq_u32_regs = vec![
        "%r_batch", "%r_b", "%r_gz", "%r_live", "%r_rows", "%r_cols", "%r_across", "%r_across_len",
        "%r_ctay", "%r_tid", "%r_warp", "%r_smem_base", "%r_along", "%r_along_len", "%r_stride2",
        "%r_blk", "%r_blane", "%r_nblks", "%r_abs", "%r_peak", "%r_biased", "%r_tmp", "%r_stored",
        "%r_inv_b", "%r_st_bits", "%r_hlen", "%r_hidx", "%r_shfl_u", "%r_cvt", "%r_st0", "%r_st1",
        "%r_st2",
    ];
    if multi_slice {
        bq_u32_regs.push("%r_nblks_out");
    }
    let mut bq_u64_regs = vec![
        "%rd_x0", "%rd_x", "%rd_live", "%rd_tsb", "%rd_codes0", "%rd_codes", "%rd_scales0",
        "%rd_scales", "%rd_kept0", "%rd_kept", "%rd_smem_tmp", "%rd_b", "%rd_batch", "%rd_gz",
        "%rd_plane_x", "%rd_plane_c", "%rd_plane_s", "%rd_plane_k", "%rd_pstep", "%rd_el",
        "%rd_ke", "%rd_off", "%rd_co", "%rd_soff", "%rd_tmp", "%rd_st_tmp", "%rd_ptr",
    ];
    let mut bq_pred_regs = vec![
        "%p_oob", "%p_bdone", "%p_in", "%p_live", "%p_ld", "%p_sig_zero", "%p_fin", "%p_gt8",
        "%p_i0", "%p_i1", "%p_inv", "%p_pos", "%p_even", "%p_l0",
    ];
    if tiled_tr {
        bq_u32_regs.extend([
            "%r_lane", "%r_c0", "%r_c_ld", "%r_ntr", "%r_gy", "%r_tr", "%r_r0", "%r_r_base",
            "%r_c_base", "%r_r", "%r_c", "%r_soff", "%r_saddr_r", "%r_saddr_c", "%r_loc", "%r_sa",
        ]);
        bq_u64_regs.extend(["%rd_xp", "%rd_xstep"]);
        bq_pred_regs.extend(["%p_c_ld", "%p_trdone", "%p_rin", "%p_cin", "%p_p1d", "%p_p2d"]);
    } else if vec_elems > 1 {
        bq_u32_regs.push("%r_fcol");
        bq_pred_regs.push("%p_vec");
    }
    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &bq_f32_regs),
        PtxRegDecl::named(PtxType::U32, &bq_u32_regs),
        PtxRegDecl::named(PtxType::U64, &bq_u64_regs),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_f16x2", "%b_pair"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_p"]),
        PtxRegDecl::named(PtxType::Pred, &bq_pred_regs),
    ];
    if vec_elems > 1 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_v", vec_elems));
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%b_v", 4));
        if opts.prologue.is_some() || spec.fused_gated_swiglu {
            for p in 0..parts as usize {
                reg_decls.push(PtxRegDecl::bank(PtxType::B32, format!("%b_p{p}_"), 4));
            }
        }
        if is_fp4 {
            reg_decls.push(PtxRegDecl::bank(PtxType::B8, "%b8_v", vec_elems / 2));
        }
    } else if steps > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_v", steps));
        if unrolled_p1 {
            match spec.io_dtype {
                ReductionIoDType::Bf16 => reg_decls.push(PtxRegDecl::bank(PtxType::U16, "%uh_p", steps)),
                ReductionIoDType::F16 => reg_decls.push(PtxRegDecl::bank(PtxType::B16, "%h_p", steps)),
                ReductionIoDType::F32 => {}
            }
        }
    }

    finalize_bq_kernel(facts, planned, kernel_name, tiled_tr || group_blocks > 1, reg_decls, body)
}

/// Emits single-CTA-per-row NVFP4 quantization with per-row `amax / 1536` outer scale and
/// 4/6 minimum-MAE block-scale selection, returning `(codes[rows, cols/2], scales, row_scales[rows])`
/// plus optional `kept` activation. Supports arbitrary `prologue` (including multi-part `input_parts`
/// and row-indexed sides) and single-read SMEM caching when `opts.per_row_46_cache_cols` fits.
fn emit_block_quantize_per_row_46_ptx(
    spec: BlockQuantizeSpec,
    opts: BlockQuantizeOptions<'_>,
    facts: NvidiaTargetFacts,
    threads: u32,
    planned: PlannedRowKernel,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_100a");
    let elem_bytes = spec.io_dtype.element_bytes();
    let warps = threads / 32;
    let parts = opts.effective_parts(spec);
    let keep_act = opts.keeps_activation(spec);
    let kept_dt = opts.effective_kept_dtype(spec);
    let kept_bytes = kept_dt.element_bytes();
    let warp_smem = align_up(warps * 4, 16);
    let cache_cols = opts.per_row_46_cache_cols(threads, facts);
    let round_tag = match spec.rounded_to {
        Some(rt) => format!("_r{}", rt.tag()),
        None => String::new(),
    };
    let mut opt_tag = format!("_pr46_t{threads}");
    if cache_cols > 0 {
        opt_tag.push_str(&format!("_c{cache_cols}"));
    }
    if keep_act && kept_dt != spec.io_dtype {
        opt_tag.push_str("_kd_");
        opt_tag.push_str(kept_dt.tag());
    }
    if parts > 1 {
        opt_tag.push_str(&format!("_p{parts}"));
    }
    if let Some(prog) = opts.prologue {
        opt_tag.push_str(&hooks_symbol_tag(Some(prog), None, &[]));
    }
    let spec_key = format!(
        "rime_rows_bquant_nvfp4_{}_n{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.has_live { "_live" } else { "" },
        round_tag,
        if spec.tiled_scales { "_tiled" } else { "" },
        if keep_act { "_kept" } else { "" },
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        opt_tag,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_bquant_nvfp4_pr46_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(384));
    emit_bq_entry_x_and_live(&mut body, spec);
    if let Some(prog) = opts.prologue
        && !prog.sides().is_empty()
    {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Formed);
    }
    emit_load_global_ptrs(&mut body, &[
        ("%rd_codes", "p_codes"),
        ("%rd_scales", "p_scales"),
        ("%rd_rscales", "p_row_scales"),
    ]);
    if keep_act {
        emit_load_global_ptr(&mut body, "%rd_kept", "p_kept");
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_cols", [vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tid", [vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_blane", [vreg_op("%r_tid"), imm(15)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_nblks", [vreg_op("%r_cols"), imm(4)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_hlen", [vreg_op("%r_cols"), imm(1)]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_bq".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
    if cache_cols > 0 {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_cached", [vreg_op("%r_cols"), imm(cache_cols as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cache_base", [vreg_op("%r_smem_base"), imm(warp_smem as u64)]));
    }

    // Fast register-resident path: 1 thread owns one entire 16-element NVFP4 block (`ld.global.v4`,
    // zero SMEM cache, zero Pass-2 shuffles, 16× fewer `div.rn.f32`, coalesced `st.global.v2.u32`).
    let fast_max_cols = threads.saturating_mul(16);
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_fast", [vreg_op("%r_cols"), imm(fast_max_cols as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cols"), imm(15)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tmp"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_fast", [vreg_op("%p_fast"), vreg_op("%p_in")]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_tmp", [vreg_op("%rd_x0")]));
    if keep_act {
        body.emit(Line::scalar(Alu::OrB64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_kept")]));
    }
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tmp"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_fast", [vreg_op("%p_fast"), vreg_op("%p_in")]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_codes")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(7)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tmp"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_fast", [vreg_op("%p_fast"), vreg_op("%p_in")]));
    body.emit(Line::guarded("%p_fast", false, Typed::Bra { target: "L_FAST".into() }));

    let inv_1536_bits = (1.0_f32 / 1536.0_f32).to_bits();
    let inv_6_bits = (1.0_f32 / 6.0_f32).to_bits();
    let emit_row_reduce_and_outer = |body: &mut ins::PtxBody, tag: &str| {
        emit_subwarp_max_u32(body, "%r_rmax", "%r_rmax", false);
        if warps > 1 {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]));
            body.emit(Line::guarded("%p_lane0", true, Typed::Bra { target: format!("L_{tag}_WST") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_rmax")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::Label(format!("L_{tag}_WST")));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_inw", [vreg_op("%r_warp"), imm(0)]));
            body.emit(Line::guarded("%p_inw", true, Typed::Bra { target: format!("L_{tag}_WLD") }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_ld", [vreg_op("%r_lane"), imm(warps as u64)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_rmax", [imm(0)]));
            body.emit(Line::guarded("%p_ld", true, Typed::Bra { target: format!("L_{tag}_WRD") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_rmax".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::Label(format!("L_{tag}_WRD")));
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < warps.next_power_of_two() {
                    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%r_rmax")]));
                    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                    body.emit(Line::scalar(Alu::MovB32, "%r_shfl_u", [vreg_op("%b_shfl_out")]));
                    body.emit(Line::scalar(Alu::MaxU32, "%r_rmax", [vreg_op("%r_rmax"), vreg_op("%r_shfl_u")]));
                }
            }
            body.emit(Line::guarded("%p_lane0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_rmax")], addr: ins::Addr::from("%r_smem_base") }));
            body.emit(Line::Label(format!("L_{tag}_WLD")));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_rmax".into()], addr: ins::Addr::from("%r_smem_base") }));
        }
        body.emit(Line::scalar(Alu::MovB32, "%f_rmax", [vreg_op("%r_rmax")]));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_outer", [vreg_op("%f_rmax"), ins::Operand::Imm(ins::Imm::F32(inv_1536_bits))]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: format!("L_{tag}_RS_DONE") }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_rscales"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_outer")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::Label(format!("L_{tag}_RS_DONE")));
    };
    let emit_row_enc_dec = |body: &mut ins::PtxBody| {
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_rpos", [vreg_op("%f_rmax"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_den", [vreg_op("%f_rmax"), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%p_rpos")]));
        body.emit(Line::scalar(Alu::DivF32, "%f_enc", [ins::Operand::Imm(ins::Imm::F32(0x44c00000)), vreg_op("%f_den")]));
        body.emit(Line::scalar(Alu::MinF32, "%f_enc", [vreg_op("%f_enc"), ins::Operand::Imm(ins::Imm::F32(0x7f7fffff))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_enc", [vreg_op("%f_enc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_rpos")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_den", [vreg_op("%f_enc"), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%p_rpos")]));
        body.emit(Line::scalar(Alu::DivF32, "%f_dec", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_den")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_dec", [vreg_op("%f_dec"), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%p_rpos")]));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_enc6", [vreg_op("%f_enc"), ins::Operand::Imm(ins::Imm::F32(inv_6_bits))]));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_enc4", [vreg_op("%f_enc"), ins::Operand::Imm(ins::Imm::F32(0x3e800000))]));
    };
    let emit_cand_scale = |body: &mut ins::PtxBody, enc_reg: &str, s_reg: &str| {
        body.emit(Line::scalar(Alu::MulRnF32, "%f_cand", [vreg_op("%f_bmax"), vreg_op(enc_reg)]));
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op("%f_cand"), ins::Operand::Imm(ins::Imm::F32(0x43e00000))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_cand", [ins::Operand::Imm(ins::Imm::F32(0x43e00000)), vreg_op("%f_cand"), vreg_op("%p_pos")]));
        body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_cand"), vreg_op("%f_cand")]));
        body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
        body.emit(Line::scalar(Alu::CvtU32U16, s_reg, [vreg_op("%uh0")]));
        body.emit(Line::scalar(Alu::AndB32, s_reg, [vreg_op(s_reg), ins::Operand::Imm(ins::Imm::Hex(0xff))]));
        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_f16x2", [vreg_op("%h0")]));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_f16x2".into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_cand", [vreg_op("%h0")]));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_den", [vreg_op("%f_cand"), vreg_op("%f_dec")]));
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op("%f_den"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_den", [vreg_op("%f_den"), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%p_pos")]));
        body.emit(Line::scalar(Alu::DivF32, "%f_inv", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_den")]));
        body.emit(Line::scalar(Alu::MinF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(0x7f7fffff))]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
    };
    let emit_scale_store = |body: &mut ins::PtxBody| {
        emit_bq_scale_store(body, "%r_row", "%r_blk", "%r_nblks", spec.tiled_scales);
    };

    let emit_load_elem = |body: &mut ins::PtxBody, tag: &str| {
        body.emit(Line::scalar(Alu::MovF32, "%f_val", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        if let Some(prog) = opts.prologue {
            let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
            for &lreg in lane_regs.iter().take(parts as usize) {
                body.emit(Line::scalar(Alu::MovF32, lreg, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            if spec.has_live {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_row"), vreg_op("%r_live")]));
                body.emit(Line::guarded("%p_live", true, Typed::Bra { target: format!("L_pro_ld_{tag}") }));
            }
            emit_load_bq_prologue_lanes(body, "%rd_x0", "%r_row", "%r_col", parts, spec, &lane_regs);
            if spec.has_live {
                body.emit(Line::Label(format!("L_pro_ld_{tag}")));
            }
            let outs = emit_program_at(
                body,
                prog,
                RowHookRole::Formed,
                &lane_regs[..parts as usize],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            if let Some(out_reg) = outs.first() {
                crate::codegen::hooks::emit::emit_round(body, prog.outputs()[0].dtype, out_reg, "%f_val");
            }
        } else {
            if spec.has_live {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_row"), vreg_op("%r_live")]));
                body.emit(Line::guarded("%p_live", true, Typed::Bra { target: format!("L_ld_end_{tag}") }));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_col")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x0"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
            if let Some(rt) = spec.rounded_to {
                emit_round_to_io_f32(body, "%f_val", rt);
            }
            if spec.has_live {
                body.emit(Line::Label(format!("L_ld_end_{tag}")));
            }
        }
    };

    // Pass 1: single-pass row amax via unsigned bit-max (propagates NaN identically to Pass 2
    // `emit_subwarp_max_u32` and host `max(|x|)`), plus optional SMEM cache and kept write.
    body.emit(Line::scalar(Alu::MovU32, "%r_rmax", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_col", [vreg_op("%rd_tid")]));
    body.emit(Line::Label("L_P1".into()));
    body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_col"), vreg_op("%rd_cols")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_P1_DONE".into() }));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
    emit_load_elem(&mut body, "p1");
    if keep_act {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ke", [vreg_op("%r_row"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ke", [vreg_op("%rd_ke"), vreg_op("%rd_col")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_ke"), imm(kept_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_kept"), vreg_op("%rd_off")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", kept_dt);
    }
    if cache_cols > 0 {
        body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_P1_NC".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_col"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_cache_base"), vreg_op("%r_tmp")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_val")], addr: ins::Addr::from("%r_tmp") }));
        body.emit(Line::Label("L_P1_NC".into()));
    }
    body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op("%f_val")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
    body.emit(Line::scalar(Alu::MaxU32, "%r_rmax", [vreg_op("%r_rmax"), vreg_op("%r_abs")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_col"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_P1".into() }));
    body.emit(Line::Label("L_P1_DONE".into()));

    emit_row_reduce_and_outer(&mut body, "PR46");
    emit_row_enc_dec(&mut body);

    // Pass 2: subwarp-16 dual-candidate (6 vs 4) minimum-MAE quantization and coalesced stores.
    body.emit(Line::scalar(Alu::MovU64, "%rd_base", [imm(0)]));
    body.emit(Line::Label("L_P2".into()));
    body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_base"), vreg_op("%rd_cols")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_col", [vreg_op("%rd_base"), vreg_op("%rd_tid")]));
    body.emit(Line::scalar(Alu::SetpLtU64, "%p_in", [vreg_op("%rd_col"), vreg_op("%rd_cols")]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_col", [vreg_op("%rd_col")]));
    body.emit(Line::scalar(Alu::MovF32, "%f_val", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if cache_cols > 0 {
        body.emit(Line::scalar(Alu::AndPred, "%p_ld", [vreg_op("%p_in"), vreg_op("%p_cached")]));
        body.emit(Line::guarded("%p_ld", true, Typed::Bra { target: "L_P2_GLOB".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_col"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_cache_base"), vreg_op("%r_tmp")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_val".into()], addr: ins::Addr::from("%r_tmp") }));
        body.emit(Line::instruction(Typed::Bra { target: "L_P2_VAL".into() }));
        body.emit(Line::Label("L_P2_GLOB".into()));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_P2_VAL".into() }));
        emit_load_elem(&mut body, "p2");
        body.emit(Line::Label("L_P2_VAL".into()));
    } else {
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_P2_VAL".into() }));
        emit_load_elem(&mut body, "p2");
        body.emit(Line::Label("L_P2_VAL".into()));
    }

    body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op("%f_val")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
    emit_subwarp_max_u32(&mut body, "%r_abs", "%r_peak", true);
    body.emit(Line::scalar(Alu::MovB32, "%f_bmax", [vreg_op("%r_peak")]));

    let emit_cand = |body: &mut ins::PtxBody, enc_reg: &str, s_reg: &str, p_reg: &str, err_reg: &str| {
        emit_cand_scale(body, enc_reg, s_reg);
        body.emit(Line::scalar(Alu::MulRnF32, "%f_sc", [vreg_op("%f_val"), vreg_op("%f_inv")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_sc")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(1), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_odd", [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::CvtE2m1x2F32, p_reg, [vreg_op("%f_odd"), vreg_op("%f_sc")]));
        body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%b_f16x2", [vreg_op(p_reg)]));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_f16x2".into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, "%f_q", [vreg_op("%h0")]));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_q", [vreg_op("%f_q"), vreg_op("%f_cand")]));
        body.emit(Line::scalar(Alu::MulRnF32, "%f_q", [vreg_op("%f_q"), vreg_op("%f_outer")]));
        body.emit(Line::scalar(Alu::SubF32, err_reg, [vreg_op("%f_q"), vreg_op("%f_val")]));
        body.emit(Line::scalar(Alu::AbsF32, err_reg, [vreg_op(err_reg)]));
    };
    emit_cand(&mut body, "%f_enc6", "%r_s6", "%b8_p6", "%f_err6");
    emit_cand(&mut body, "%f_enc4", "%r_s4", "%b8_p4", "%f_err4");

    // Pairwise 16-lane MAE sum tree (`delta = 1, 2, 4, 8`).
    for delta in [1u32, 2, 4, 8] {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_err6")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_err6", [vreg_op("%f_err6"), vreg_op("%f_shfl")]));
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_err4")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_err4", [vreg_op("%f_err4"), vreg_op("%f_shfl")]));
    }
    body.emit(Line::scalar(Alu::SetpLtF32, "%p_c4", [vreg_op("%f_err4"), vreg_op("%f_err6")]));
    body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_p6".into(), "%b8_p6".into(), "%b8_p6".into(), "%b8_p6".into()] }));
    body.emit(Line::scalar(Alu::MovB32, "%r_p6", [vreg_op("%b_pair")]));
    body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_p4".into(), "%b8_p4".into(), "%b8_p4".into(), "%b8_p4".into()] }));
    body.emit(Line::scalar(Alu::MovB32, "%r_p4", [vreg_op("%b_pair")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_cvt", [vreg_op("%r_p4"), vreg_op("%r_p6"), vreg_op("%p_c4")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_stored", [vreg_op("%r_s4"), vreg_op("%r_s6"), vreg_op("%p_c4")]));

    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_blane"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_even", [vreg_op("%r_tmp"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_even", [vreg_op("%p_even"), vreg_op("%p_in")]));
    body.emit(Line::guarded("%p_even", true, Typed::Bra { target: "L_P2_SC".into() }));
    body.emit(Line::scalar(Alu::ShrU32, "%r_hidx", [vreg_op("%r_col"), imm(1)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op("%r_row"), vreg_op("%r_hlen")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_hidx")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::Label("L_P2_SC".into()));

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_blane"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_l0", [vreg_op("%p_l0"), vreg_op("%p_in")]));
    body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: "L_P2_NEXT".into() }));
    body.emit(Line::scalar(Alu::ShrU32, "%r_blk", [vreg_op("%r_col"), imm(4)]));
    emit_scale_store(&mut body);
    body.emit(Line::Label("L_P2_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU64, "%rd_base", [vreg_op("%rd_base"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_P2".into() }));

    // Fast register-resident path: 1 thread per 16-element NVFP4 block (`cols <= threads * 16`).
    body.emit(Line::Label("L_FAST".into()));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), vreg_op("%r_nblks")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_rmax", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bmax", [imm(0)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_FAST_RM".into() }));

    if let Some(prog) = opts.prologue {
        let lane_regs = ["%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3"];
        if spec.has_live {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_row"), vreg_op("%r_live")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
        if parts > 1 {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_el", [vreg_op("%rd_el"), imm(parts as u64)]));
        }
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_col")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_x0"), vreg_op("%rd_off")]));
        if parts > 1 {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_pstep", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
        }
        let pro_vec_sides = col_vector_sides(prog, 8);
        let pro_site = RowHookSite::standard(RowHookRole::Formed, "%r_fcol", spec.accurate);
        for half in 0..2usize {
            let base = half * 8;
            let half_off = half * 8 * (elem_bytes as usize);
            let words_per_part = if matches!(spec.io_dtype, ReductionIoDType::F32) { 8usize } else { 4usize };
            for p in 0..parts as usize {
                for w in 0..words_per_part {
                    body.emit(Line::scalar(Alu::MovB32, &format!("%b_p{p}_{w}"), [imm(0)]));
                }
            }
            if spec.has_live {
                body.emit(Line::guarded("%p_live", true, Typed::Bra { target: format!("L_FP_EV_{half}") }));
            }
            if half_off == 0 {
                body.emit(Line::scalar(Alu::MovU64, "%rd_ptr", [vreg_op("%rd_el")]));
            } else {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_el"), imm(half_off as u64)]));
            }
            for p in 0..parts as usize {
                if p > 0 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_pstep")]));
                }
                let bp = format!("%b_p{p}_");
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("{bp}0").into(), format!("{bp}1").into(), format!("{bp}2").into(), format!("{bp}3").into()], addr: ins::Addr::from("%rd_ptr") }));
                if matches!(spec.io_dtype, ReductionIoDType::F32) {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("{bp}4").into(), format!("{bp}5").into(), format!("{bp}6").into(), format!("{bp}7").into()], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: 16 } }));
                }
            }
            if spec.has_live {
                body.emit(Line::Label(format!("L_FP_EV_{half}")));
            }
            for i in 0..8usize {
                let idx = base + i;
                if idx == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_fcol", [vreg_op("%r_col")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_fcol", [vreg_op("%r_col"), imm(idx as u64)]));
                }
                emit_bq_eval_prologue_lane(
                    &mut body,
                    spec,
                    prog,
                    pro_site,
                    &lane_regs[..parts as usize],
                    &pro_vec_sides,
                    (i, &format!("BQF{half}"), &format!("%f_q{idx}")),
                );
            }
        }
    } else {
        for i in 0..16usize {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_q{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        if spec.has_live {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_row"), vreg_op("%r_live")]));
            body.emit(Line::guarded("%p_live", true, Typed::Bra { target: "L_FAST_LD_END".into() }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_col")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_x0"), vreg_op("%rd_off")]));
        match spec.io_dtype {
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_v0".into(), "%b_v1".into(), "%b_v2".into(), "%b_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
                emit_bq_unpack_v4_to_f32(&mut body, spec.io_dtype, 0, "%b_v", "%f_q");
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_v0".into(), "%b_v1".into(), "%b_v2".into(), "%b_v3".into()], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: 16 } }));
                emit_bq_unpack_v4_to_f32(&mut body, spec.io_dtype, 8, "%b_v", "%f_q");
            }
            ReductionIoDType::F32 => {
                for g in 0..4usize {
                    let b = g * 4;
                    let off = if g == 0 { String::new() } else { format!(" + {}", g * 16) };
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_q{b}").into(), format!("%f_q{}", b + 1).into(), format!("%f_q{}", b + 2).into(), format!("%f_q{}", b + 3).into()], addr: ins::Addr::from(format!("%rd_ptr{off}").as_str()) }));
                }
            }
        }
        if let Some(rt) = spec.rounded_to {
            for i in 0..16usize {
                emit_round_to_io_f32(&mut body, &format!("%f_q{i}"), rt);
            }
        }
        if spec.has_live {
            body.emit(Line::Label("L_FAST_LD_END".into()));
        }
    }

    if keep_act {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ke", [vreg_op("%r_row"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_col")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ke", [vreg_op("%rd_ke"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_ke"), imm(kept_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_kept"), vreg_op("%rd_off")]));
        emit_bq_store_kept_vec(&mut body, kept_dt, "%f_q", 16);
    }

    // In-register 16-element block amax (0 shuffles).
    for i in 0..16usize {
        body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op(&format!("%f_q{i}"))]));
        body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
        body.emit(Line::scalar(Alu::MaxU32, "%r_bmax", [vreg_op("%r_bmax"), vreg_op("%r_abs")]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_rmax", [vreg_op("%r_bmax")]));
    body.emit(Line::Label("L_FAST_RM".into()));
    emit_row_reduce_and_outer(&mut body, "FPR");
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_exit".into() }));
    emit_row_enc_dec(&mut body);
    body.emit(Line::scalar(Alu::MovB32, "%f_bmax", [vreg_op("%r_bmax")]));

    // In-register dual-candidate (6 vs 4) MAE quantization: exact binary-tree reduction matching
    // `shfl.sync.bfly (1, 2, 4, 8)` bit-for-bit with zero shuffles and 1 `div.rn.f32` per 16 elems.
    let emit_fast_cand = |body: &mut ins::PtxBody,
                          enc_reg: &str,
                          s_reg: &str,
                          p0_reg: &str,
                          p1_reg: &str,
                          err_reg: &str| {
        emit_cand_scale(body, enc_reg, s_reg);
        for pair in 0..8usize {
            let lo = pair * 2;
            let hi = lo + 1;
            let b8 = format!("%b8_f{}", pair % 4);
            body.emit(Line::scalar(Alu::MulRnF32, "%f_sc", [vreg_op(&format!("%f_q{lo}")), vreg_op("%f_inv")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
            body.emit(Line::scalar(Alu::MulRnF32, "%f_odd", [vreg_op(&format!("%f_q{hi}")), vreg_op("%f_inv")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_odd", [vreg_op("%f_odd"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
            body.emit(Line::scalar(Alu::CvtE2m1x2F32, &b8, [vreg_op("%f_odd"), vreg_op("%f_sc")]));
            body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%b_f16x2", [vreg_op(&b8)]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_f16x2".into() }));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_q", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_qe", [vreg_op("%h1")]));
            body.emit(Line::scalar(Alu::MulRnF32, "%f_q", [vreg_op("%f_q"), vreg_op("%f_cand")]));
            body.emit(Line::scalar(Alu::MulRnF32, "%f_q", [vreg_op("%f_q"), vreg_op("%f_outer")]));
            body.emit(Line::scalar(Alu::SubF32, "%f_q", [vreg_op("%f_q"), vreg_op(&format!("%f_q{lo}"))]));
            body.emit(Line::scalar(Alu::AbsF32, "%f_q", [vreg_op("%f_q")]));
            body.emit(Line::scalar(Alu::MulRnF32, "%f_qe", [vreg_op("%f_qe"), vreg_op("%f_cand")]));
            body.emit(Line::scalar(Alu::MulRnF32, "%f_qe", [vreg_op("%f_qe"), vreg_op("%f_outer")]));
            body.emit(Line::scalar(Alu::SubF32, "%f_qe", [vreg_op("%f_qe"), vreg_op(&format!("%f_q{hi}"))]));
            body.emit(Line::scalar(Alu::AbsF32, "%f_qe", [vreg_op("%f_qe")]));
            body.emit(Line::scalar(Alu::AddF32, &format!("%f_pe{pair}"), [vreg_op("%f_q"), vreg_op("%f_qe")]));
            if pair == 3 {
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_f0".into(), "%b8_f1".into(), "%b8_f2".into(), "%b8_f3".into()] }));
                body.emit(Line::scalar(Alu::MovB32, p0_reg, [vreg_op("%b_pair")]));
            } else if pair == 7 {
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_pair".into(), srcs: vec!["%b8_f0".into(), "%b8_f1".into(), "%b8_f2".into(), "%b8_f3".into()] }));
                body.emit(Line::scalar(Alu::MovB32, p1_reg, [vreg_op("%b_pair")]));
            }
        }
        body.emit(Line::scalar(Alu::AddF32, "%f_pe0", [vreg_op("%f_pe0"), vreg_op("%f_pe1")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_pe2", [vreg_op("%f_pe2"), vreg_op("%f_pe3")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_pe4", [vreg_op("%f_pe4"), vreg_op("%f_pe5")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_pe6", [vreg_op("%f_pe6"), vreg_op("%f_pe7")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_pe0", [vreg_op("%f_pe0"), vreg_op("%f_pe2")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_pe4", [vreg_op("%f_pe4"), vreg_op("%f_pe6")]));
        body.emit(Line::scalar(Alu::AddF32, err_reg, [vreg_op("%f_pe0"), vreg_op("%f_pe4")]));
    };
    emit_fast_cand(&mut body, "%f_enc6", "%r_s6", "%r_p6", "%r_p6_hi", "%f_err6");
    emit_fast_cand(&mut body, "%f_enc4", "%r_s4", "%r_p4", "%r_p4_hi", "%f_err4");

    body.emit(Line::scalar(Alu::SetpLtF32, "%p_c4", [vreg_op("%f_err4"), vreg_op("%f_err6")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_cvt", [vreg_op("%r_p4"), vreg_op("%r_p6"), vreg_op("%p_c4")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_cvt_hi", [vreg_op("%r_p4_hi"), vreg_op("%r_p6_hi"), vreg_op("%p_c4")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_stored", [vreg_op("%r_s4"), vreg_op("%r_s6"), vreg_op("%p_c4")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_hidx", [vreg_op("%r_tid"), imm(3)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_co", [vreg_op("%r_row"), vreg_op("%r_hlen")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_hidx")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_co", [vreg_op("%rd_co"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_codes"), vreg_op("%rd_co")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op("%r_cvt"), vreg_op("%r_cvt_hi")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::MovU32, "%r_blk", [vreg_op("%r_tid")]));
    emit_scale_store(&mut body);

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut b32_regs: Vec<String> = vec![
        "%b_shfl_in", "%b_shfl_out", "%b_f16x2", "%b_pair",
        "%b_v0", "%b_v1", "%b_v2", "%b_v3",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if opts.prologue.is_some() {
        let words_per_part = if matches!(spec.io_dtype, ReductionIoDType::F32) { 8usize } else { 4usize };
        for p in 0..parts as usize {
            for w in 0..words_per_part {
                b32_regs.push(format!("%b_p{p}_{w}"));
            }
        }
    }
    let b32_refs: Vec<&str> = b32_regs.iter().map(String::as_str).collect();
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_val", "%f_pl0", "%f_pl1", "%f_pl2", "%f_pl3", "%f_rmax", "%f_shfl", "%f_outer",
                "%f_enc", "%f_dec", "%f_enc6", "%f_enc4", "%f_bmax", "%f_cand", "%f_den", "%f_inv",
                "%f_sc", "%f_odd", "%f_q", "%f_qe", "%f_err6", "%f_err4",
                "%f_q0", "%f_q1", "%f_q2", "%f_q3", "%f_q4", "%f_q5", "%f_q6", "%f_q7",
                "%f_q8", "%f_q9", "%f_q10", "%f_q11", "%f_q12", "%f_q13", "%f_q14", "%f_q15",
                "%f_pe0", "%f_pe1", "%f_pe2", "%f_pe3", "%f_pe4", "%f_pe5", "%f_pe6", "%f_pe7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_live", "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp",
                "%r_blane", "%r_nblks", "%r_hlen", "%r_smem_base", "%r_cache_base", "%r_soff",
                "%r_saddr", "%r_col", "%r_fcol", "%r_abs", "%r_rmax", "%r_bmax", "%r_shfl_u",
                "%r_peak", "%r_tmp", "%r_s6", "%r_s4", "%r_p6", "%r_p6_hi", "%r_p4", "%r_p4_hi",
                "%r_cvt", "%r_cvt_hi", "%r_stored", "%r_hidx", "%r_blk", "%r_st0", "%r_st1",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x0", "%rd_live", "%rd_codes", "%rd_scales", "%rd_rscales", "%rd_kept",
                "%rd_cols", "%rd_tid", "%rd_col", "%rd_base", "%rd_smem_tmp", "%rd_pstep",
                "%rd_el", "%rd_ke", "%rd_off", "%rd_co", "%rd_soff", "%rd_tmp", "%rd_st_tmp",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &b32_refs),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_p6", "%b8_p4", "%b8_f0", "%b8_f1", "%b8_f2", "%b8_f3"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_in", "%p_live", "%p_cached", "%p_ld", "%p_lane0", "%p_inw",
                "%p_l0", "%p_rpos", "%p_pos", "%p_c4", "%p_even", "%p_fast",
            ],
        ),
    ];

    finalize_bq_kernel(facts, planned, kernel_name, true, reg_decls, body)
}

/// Single-read dual-orientation MXFP8 quantization (`[32×32]` padded SMEM, 0 bank conflicts, 1 barrier):
/// reads each `[32×32]` tile of `x` ONCE and writes both rows-orientation `(codes_r, scales_r)` and
/// columns-orientation `(codes_c, scales_c)` with coalesced 32-lane stores and independent tiling flags.
fn emit_block_quantize_dual_ptx(
    spec: BlockQuantizeSpec,
    ceil_pow2_scale: bool,
    facts: NvidiaTargetFacts,
    planned: PlannedRowKernel,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_89");
    let elem_bytes = spec.io_dtype.element_bytes();
    let round_tag = match spec.rounded_to {
        Some(rt) => format!("_r{}", rt.tag()),
        None => String::new(),
    };
    let spec_key = format!(
        "rime_rows_bquant_mxfp8_{}_dual{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.batched { "_b3" } else { "" },
        if spec.has_live { "_live" } else { "" },
        round_tag,
        if spec.tiled_scales { "_tr" } else { "" },
        if spec.tiled_scales_col { "_tc" } else { "" },
        if ceil_pow2_scale { "_cp2" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_bquant_mxfp8_dual_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(384));
    emit_bq_entry_x_and_live(&mut body, spec);
    emit_load_global_ptrs(&mut body, &[
        ("%rd_cr0", "p_codes_r"),
        ("%rd_sr0", "p_scales_r"),
        ("%rd_cc0", "p_codes_c"),
        ("%rd_sc0", "p_scales_c"),
    ]);
    if spec.batched {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_batch".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::ShrU32, "%r_ntr", [vreg_op("%r_rows"), imm(5)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_ntc", [vreg_op("%r_cols"), imm(5)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tr", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_tr"), vreg_op("%r_ntr")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_r0", [vreg_op("%r_tr"), imm(5)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_w8", [vreg_op("%r_warp"), imm(3)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_lane"), imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_gy", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_bq".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    // Hoist loop-invariant row/column strides and padded SMEM bases once outside `L_B_LOOP`/`L_TC_LOOP`.
    body.emit(Line::scalar(Alu::AddU32, "%r_r_base", [vreg_op("%r_r0"), vreg_op("%r_w8")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_cols64", [vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_rows64", [vreg_op("%r_rows")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_col_bytes", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
    if !spec.tiled_scales {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ntc64", [vreg_op("%r_ntc")]));
    }
    if !spec.tiled_scales_col {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ntr64", [vreg_op("%r_ntr")]));
    }
    body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_w8"), imm(33), vreg_op("%r_lane")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr_r", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_lane"), imm(33), vreg_op("%r_w8")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr_c", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));

    if spec.batched {
        body.emit(Line::scalar(Alu::MovU32, "%r_b", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_gz", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Z))]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_b", [vreg_op("%r_b")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_batch", [vreg_op("%r_batch")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_gz", [vreg_op("%r_gz")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_c", [vreg_op("%r_rows"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_plane_x", [vreg_op("%rd_plane_c"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::ShrU64, "%rd_plane_s", [vreg_op("%rd_plane_c"), imm(5)]));
        body.emit(Line::Label("L_B_LOOP".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_bdone", [vreg_op("%rd_b"), vreg_op("%rd_batch")]));
        body.emit(Line::guarded("%p_bdone", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_x")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_x", [vreg_op("%rd_x0"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_c")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_cr", [vreg_op("%rd_cr0"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_cc", [vreg_op("%rd_cc0"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_b"), vreg_op("%rd_plane_s")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sr", [vreg_op("%rd_sr0"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sc", [vreg_op("%rd_sc0"), vreg_op("%rd_tmp")]));
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_x", [vreg_op("%rd_x0")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_cr", [vreg_op("%rd_cr0")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_sr", [vreg_op("%rd_sr0")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_cc", [vreg_op("%rd_cc0")]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_sc", [vreg_op("%rd_sc0")]));
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_tc", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::Label("L_TC_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tcdone", [vreg_op("%r_tc"), vreg_op("%r_ntc")]));
    body.emit(Line::guarded("%p_tcdone", false, Typed::Bra { target: "L_TC_DONE".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_c0", [vreg_op("%r_tc"), imm(5)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c0"), vreg_op("%r_lane")]));

    struct DualMxfp8Store<'a> {
        across: &'a str,
        blk: &'a str,
        nblks: &'a str,
        codes_ptr: &'a str,
        codes_stride: &'a str,
        scales_base: &'a str,
        scales_ptr: &'a str,
        scales_stride: &'a str,
        tiled: bool,
    }
    let emit_dual_mxfp8_quant_store =
        |body: &mut ins::PtxBody, val_reg: &str, dst: &DualMxfp8Store<'_>, skip_lbl: &str, advance: bool| {
            body.emit(Line::scalar(Alu::MovB32, "%r_abs", [vreg_op(val_reg)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_abs", [vreg_op("%r_abs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
            emit_subwarp_max_u32(body, "%r_abs", "%r_peak", false);
            emit_mxfp8_scale_and_mul(body, val_reg, ceil_pow2_scale);
            body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_sc"), vreg_op("%f_sc")]));
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, addr: dst.codes_ptr.into(), src: vec![vreg_op("%r_cvt")] }));
            if advance {
                body.emit(Line::scalar(Alu::AddU64, dst.codes_ptr, [vreg_op(dst.codes_ptr), vreg_op(dst.codes_stride)]));
            }
            body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: skip_lbl.to_string() }));
            if dst.tiled {
                emit_place(
                    body,
                    "%rd_soff",
                    (dst.across, dst.blk, dst.nblks),
                    ["%r_st0", "%r_st1"],
                    "%rd_st_tmp",
                );
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(dst.scales_base), vreg_op("%rd_soff")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, addr: "%rd_ptr".into(), src: vec![vreg_op("%r_stored")] }));
            } else {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, addr: dst.scales_ptr.into(), src: vec![vreg_op("%r_stored")] }));
                if advance {
                    body.emit(Line::scalar(Alu::AddU64, dst.scales_ptr, [vreg_op(dst.scales_ptr), vreg_op(dst.scales_stride)]));
                }
            }
            body.emit(Line::Label(skip_lbl.to_string()));
        };
    let row_dst = DualMxfp8Store {
        across: "%r_r",
        blk: "%r_tc",
        nblks: "%r_ntc",
        codes_ptr: "%rd_crp",
        codes_stride: "%rd_cols64",
        scales_base: "%rd_sr",
        scales_ptr: "%rd_srp",
        scales_stride: "%rd_ntc64",
        tiled: spec.tiled_scales,
    };
    let col_dst = DualMxfp8Store {
        across: "%r_c",
        blk: "%r_tr",
        nblks: "%r_ntr",
        codes_ptr: "%rd_ccp",
        codes_stride: "%rd_rows64",
        scales_base: "%rd_sc",
        scales_ptr: "%rd_scp",
        scales_stride: "%rd_ntr64",
        tiled: spec.tiled_scales_col,
    };

    // Phase 1: issue all 8 row global loads back-to-back into distinct registers to hide HBM/L2
    // latency, then unpack into padded SMEM (`%r_saddr_r + i * 132`) and emit row MXFP8.
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_r_base"), vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_c")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_el"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_xp", [vreg_op("%rd_x"), vreg_op("%rd_off")]));
    for i in 0..8u32 {
        if spec.has_live {
            match spec.io_dtype {
                ReductionIoDType::F32 => body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
                ReductionIoDType::Bf16 => body.emit(Line::scalar(Alu::MovU16, &format!("%uh_p{i}"), [imm(0)])),
                ReductionIoDType::F16 => body.emit(Line::scalar(Alu::MovB16, &format!("%h_p{i}"), [imm(0)])),
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_r", [vreg_op("%r_r_base"), imm(i as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_live", [vreg_op("%r_r"), vreg_op("%r_live")]));
            body.emit(Line::guarded("%p_live", true, Typed::Bra { target: format!("L_D1L_{i}") }));
        }
        match spec.io_dtype {
            ReductionIoDType::F32 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_v{i}").into()], addr: ins::Addr::from("%rd_xp") })),
            ReductionIoDType::Bf16 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec![format!("%uh_p{i}").into()], addr: ins::Addr::from("%rd_xp") })),
            ReductionIoDType::F16 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B16, dst: vec![format!("%h_p{i}").into()], addr: ins::Addr::from("%rd_xp") })),
        }
        if spec.has_live {
            body.emit(Line::Label(format!("L_D1L_{i}")));
        }
        if i < 7 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_xp", [vreg_op("%rd_xp"), vreg_op("%rd_col_bytes")]));
        }
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_crp", [vreg_op("%rd_cr"), vreg_op("%rd_el")]));
    if !spec.tiled_scales {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_srp", [vreg_op("%r_r_base"), vreg_op("%r_ntc")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_tc")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_srp", [vreg_op("%rd_srp"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_srp", [vreg_op("%rd_sr"), vreg_op("%rd_srp")]));
    }
    for i in 0..8u32 {
        let val_reg = match spec.io_dtype {
            ReductionIoDType::F32 => format!("%f_v{i}"),
            ReductionIoDType::Bf16 => {
                body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op(&format!("%uh_p{i}"))]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_cvt"), imm(16)]));
                body.emit(Line::scalar(Alu::MovB32, "%f_val", [vreg_op("%r_cvt")]));
                "%f_val".to_owned()
            }
            ReductionIoDType::F16 => {
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_val", [vreg_op(&format!("%h_p{i}"))]));
                "%f_val".to_owned()
            }
        };
        if let Some(rt) = spec.rounded_to {
            emit_round_to_io_f32(&mut body, &val_reg, rt);
        }
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&val_reg)], addr: ins::Addr { base: vreg_op("%r_saddr_r"), offset: (i * 132) as i64 } }));
        if spec.tiled_scales {
            body.emit(Line::scalar(Alu::AddU32, "%r_r", [vreg_op("%r_r_base"), imm(i as u64)]));
        }
        emit_dual_mxfp8_quant_store(&mut body, &val_reg, &row_dst, &format!("L_D1S_{i}"), i < 7);
    }

    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Phase 2: prefetch all 8 bank-conflict-free SMEM column floats back-to-back, then emit
    // coalesced transposed column MXFP8 with stepped pointers.
    for i in 0..8u32 {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_v{i}").into()], addr: ins::Addr { base: vreg_op("%r_saddr_c"), offset: (i * 4) as i64 } }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_r", [vreg_op("%r_r0"), vreg_op("%r_lane")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_c_base", [vreg_op("%r_c0"), vreg_op("%r_w8")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ccp", [vreg_op("%r_c_base"), vreg_op("%r_rows")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_r")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ccp", [vreg_op("%rd_ccp"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ccp", [vreg_op("%rd_cc"), vreg_op("%rd_ccp")]));
    if !spec.tiled_scales_col {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_scp", [vreg_op("%r_c_base"), vreg_op("%r_ntr")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_tr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_scp", [vreg_op("%rd_scp"), vreg_op("%rd_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_scp", [vreg_op("%rd_sc"), vreg_op("%rd_scp")]));
    }
    for i in 0..8u32 {
        if spec.tiled_scales_col {
            body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c_base"), imm(i as u64)]));
        }
        emit_dual_mxfp8_quant_store(&mut body, &format!("%f_v{i}"), &col_dst, &format!("L_D2S_{i}"), i < 7);
    }

    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::AddU32, "%r_tc", [vreg_op("%r_tc"), vreg_op("%r_gy")]));
    body.emit(Line::instruction(Typed::Bra { target: "L_TC_LOOP".into() }));
    body.emit(Line::Label("L_TC_DONE".into()));
    if spec.batched {
        body.emit(Line::scalar(Alu::AddU64, "%rd_b", [vreg_op("%rd_b"), vreg_op("%rd_gz")]));
        body.emit(Line::instruction(Typed::Bra { target: "L_B_LOOP".into() }));
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_val", "%f_peak", "%f_ratio", "%f_inv", "%f_sc"]),
        PtxRegDecl::bank(PtxType::F32, "%f_v", 8),
        PtxRegDecl::named(PtxType::U32, &["%r_batch", "%r_b", "%r_gz", "%r_gy", "%r_live", "%r_rows", "%r_cols", "%r_ntr", "%r_ntc", "%r_tr", "%r_tc", "%r_r0", "%r_c0", "%r_r_base", "%r_c_base", "%r_tid", "%r_lane", "%r_warp", "%r_w8", "%r_smem_base", "%r_r", "%r_c", "%r_soff", "%r_saddr_r", "%r_saddr_c", "%r_abs", "%r_peak", "%r_biased", "%r_tmp", "%r_stored", "%r_inv_b", "%r_shfl_u", "%r_cvt", "%r_st0", "%r_st1"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_x0", "%rd_x", "%rd_live", "%rd_cr0", "%rd_cr", "%rd_sr0", "%rd_sr", "%rd_cc0", "%rd_cc", "%rd_sc0", "%rd_sc", "%rd_smem", "%rd_b", "%rd_batch", "%rd_gz", "%rd_plane_x", "%rd_plane_c", "%rd_plane_s", "%rd_cols64", "%rd_rows64", "%rd_col_bytes", "%rd_ntc64", "%rd_ntr64", "%rd_el", "%rd_off", "%rd_xp", "%rd_crp", "%rd_srp", "%rd_ccp", "%rd_scp", "%rd_soff", "%rd_tmp", "%rd_st_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_bdone", "%p_tcdone", "%p_live", "%p_fin", "%p_gt8", "%p_l0"]),
    ];
    match spec.io_dtype {
        ReductionIoDType::Bf16 => reg_decls.push(PtxRegDecl::bank(PtxType::U16, "%uh_p", 8)),
        ReductionIoDType::F16 => reg_decls.push(PtxRegDecl::bank(PtxType::B16, "%h_p", 8)),
        ReductionIoDType::F32 => {}
    }

    finalize_bq_kernel(facts, planned, kernel_name, true, reg_decls, body)
}

/// Score activation for `rime.router` (`RouterOptions::score_function`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RouterScore {
    #[default]
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

/// Group-score aggregation for group-limited MoE routing (`RouterOptions::group_score`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RouterGroupScore {
    #[default]
    Top2,
    Max,
}

/// Extended routing options for `rime.router` (`emit_router_ptx_with_options` /
/// `plan_router_with_options`): score activation, optional selection bias `[E]`,
/// bias-in-weights, group-limited routing (`expert_groups`, `groups_per_token`,
/// `group_score`, `excluded_group_score`), and linear weight renormalization
/// (`weight_sum_epsilon`, `weight_sum_min`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RouterOptions {
    pub score_function: RouterScore,
    pub has_bias: bool,
    pub bias_in_weights: bool,
    pub expert_groups: u32,
    pub groups_per_token: u32,
    pub group_score: RouterGroupScore,
    /// Bit pattern of f32 fill for excluded groups (`None` => `-inf`).
    pub excluded_group_score_bits: Option<u32>,
    /// Bit pattern of f32 `weight_sum_epsilon` (default `0.0`).
    pub weight_sum_epsilon_bits: u32,
    /// Bit pattern of f32 `weight_sum_min` (`0.0` = no floor).
    pub weight_sum_min_bits: u32,
    /// When `spec.emit_counts` is set, expect caller-zeroed `p_counts` (`zeroed_ret_indices = [3]`)
    /// and allow arbitrary multi-token `rows >= 1` via `red.global.add.u32`. When `false`, the
    /// single-token (`rows == 1`) kernel zeroes `p_counts` in place so raw FFI needs no pre-zeroing.
    pub atomic_counts: bool,
}

impl Default for RouterOptions {
    fn default() -> Self {
        Self {
            score_function: RouterScore::Softmax,
            has_bias: false,
            bias_in_weights: false,
            expert_groups: 1,
            groups_per_token: 1,
            group_score: RouterGroupScore::Top2,
            excluded_group_score_bits: None,
            weight_sum_epsilon_bits: 0.0f32.to_bits(),
            weight_sum_min_bits: 0.0f32.to_bits(),
            atomic_counts: false,
        }
    }
}

/// Shared compile-time eligibility for the warp-per-token grouped butterfly path (`1..=8` warps
/// packed per CTA, `G <= 8`, `top_k <= 32`; single-token non-atomic counts stay on 1 warp).
pub(crate) const fn router_warp_grouped_eligible(
    spec: RouterSpec,
    opts: RouterOptions,
    warps: u32,
) -> bool {
    warps >= 1
        && warps <= 8
        && opts.expert_groups > 1
        && opts.expert_groups <= 8
        && spec.top_k <= 32
        && !(spec.emit_counts && !opts.atomic_counts && warps > 1)
}

/// Whether multi-warp packed grouped routing accumulates atomic expert counts in CTA SMEM
/// (`<= 1 KiB` for `E = G * P <= 256`) and flushes non-zero bins once per CTA.
pub(crate) const fn router_uses_cta_histogram(
    spec: RouterSpec,
    opts: RouterOptions,
    warps: u32,
) -> bool {
    router_warp_grouped_eligible(spec, opts, warps)
        && warps > 1
        && spec.emit_counts
        && opts.atomic_counts
}

/// Shared layout decision: whether `emit_router_ptx_with_options` executes the warp-per-token
/// grouped butterfly fast path at runtime for `cols` experts (`P <= 32`).
pub(crate) const fn router_warp_grouped(
    spec: RouterSpec,
    opts: RouterOptions,
    warps: u32,
    cols: u32,
) -> bool {
    router_warp_grouped_eligible(spec, opts, warps) && cols.div_ceil(opts.expert_groups) <= 32
}

/// Single source of truth for router hardware plan + 128B-aligned grouped / CTA-histogram SMEM
/// reservation, shared by both `plan_router_inner` (emission) and `cost.rs` (occupancy pricing).
pub(crate) fn validate_router_plan_with_options(
    spec: RouterSpec,
    opts: RouterOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, u32), RowSpecError> {
    if opts.bias_in_weights && !opts.has_bias {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if opts.expert_groups == 0 {
        return Err(RowSpecError::InvalidTopK);
    }
    if opts.expert_groups > 1
        && (opts.groups_per_token == 0 || opts.groups_per_token > opts.expert_groups)
    {
        return Err(RowSpecError::InvalidTopK);
    }
    let weps = f32::from_bits(opts.weight_sum_epsilon_bits);
    let wmin = f32::from_bits(opts.weight_sum_min_bits);
    if !weps.is_finite() || weps < 0.0 || !wmin.is_finite() || wmin < 0.0 {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if let Some(bits) = opts.excluded_group_score_bits
        && f32::from_bits(bits).is_nan()
    {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let mut plan = validate_router_spec(spec, facts)?;
    let base_total_smem = plan.total_smem_bytes;
    if opts.expert_groups > 1 {
        let raw_group = opts
            .expert_groups
            .checked_mul(8)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        let rem = raw_group % 128;
        let group_bytes = if rem == 0 {
            raw_group
        } else {
            raw_group
                .checked_add(128 - rem)
                .ok_or(RowSpecError::SmemBudgetInsufficient)?
        };
        let mut total = base_total_smem
            .checked_add(group_bytes)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        if router_uses_cta_histogram(spec, opts, plan.warps_per_block) {
            let hist_bytes = align_up(opts.expert_groups * 32 * 4, 128);
            if hist_bytes > total {
                total = hist_bytes;
            }
        }
        if total > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        let fits_two = total <= facts.max_smem_bytes / 2
            && plan.threads_per_block <= 512
            && plan.threads_per_block * 2 <= facts.resident_threads;
        plan.stage_smem_bytes = plan
            .stage_smem_bytes
            .checked_add(group_bytes)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        plan.total_smem_bytes = total;
        plan.min_cta_per_sm = if fits_two { 2 } else { 1 };
    }
    Ok((plan, base_total_smem))
}

impl RouterOptions {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

fn score_identity(logit: bool) -> ins::Operand {
    let x = if logit { f32::NEG_INFINITY } else { 0.0 };
    ins::Operand::Imm(ins::Imm::F32(x.to_bits()))
}

fn f32_order_key_const(v: f32) -> u32 {
    let norm = v + 0.0f32;
    if norm.is_nan() {
        return 0xffff_ffff;
    }
    let bits = norm.to_bits();
    if bits >= 0x8000_0000 {
        bits ^ 0xffff_ffff
    } else {
        bits ^ 0x8000_0000
    }
}

fn emit_router_non_softmax_score(
    body: &mut ins::PtxBody,
    dst_f32: &str,
    src_f32: &str,
    score_fn: RouterScore,
    accurate: bool,
    ex2: Alu,
) {
    match score_fn {
        RouterScore::Softmax => unreachable!("softmax uses Passes 1-2"),
        RouterScore::Sigmoid => {
            body.emit(Line::scalar(Alu::NegF32, dst_f32, [vreg_op(src_f32)]));
            body.emit(Line::scalar(Alu::MulF32, dst_f32, [vreg_op(dst_f32), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
            body.emit(Line::scalar(ex2, dst_f32, [vreg_op(dst_f32)]));
            body.emit(Line::scalar(Alu::AddF32, dst_f32, [vreg_op(dst_f32), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
            if accurate {
                body.emit(Line::scalar(Alu::DivF32, dst_f32, [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op(dst_f32)]));
            } else {
                body.emit(Line::scalar(Alu::RcpFtzF32, dst_f32, [vreg_op(dst_f32)]));
            }
        }
        RouterScore::SqrtSoftplus => {
            // `sqrt_softplus`: `exp(x / 2)` below `ln(f32::EPSILON)` (avoiding
            // `exp(x)` underflow while keeping exact 24-bit continuity), else cancellation-safe
            // `sqrt(max(x, 0) + log1p(exp(-|x|)))` via shared `emit_softplus_f32`.
            let tail_bits = (-23.0f32 * std::f32::consts::LN_2).to_bits();
            let half_log2e_bits = (0.5f32 * std::f32::consts::LOG2_E).to_bits();
            let sqrt_op = if accurate { Alu::SqrtF32 } else { Alu::SqrtApproxF32 };
            body.emit(Line::scalar(Alu::SetpLtF32, "%p_sp_lo", [vreg_op(src_f32), ins::Operand::Imm(ins::Imm::F32(tail_bits))]));
            body.emit(Line::scalar(Alu::MulF32, "%f_sp_t", [vreg_op(src_f32), ins::Operand::Imm(ins::Imm::F32(half_log2e_bits))]));
            body.emit(Line::scalar(ex2, "%f_sp_t", [vreg_op("%f_sp_t")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_sp_c", [ins::Operand::Imm(ins::Imm::F32(tail_bits)), vreg_op(src_f32), vreg_op("%p_sp_lo")]));
            emit_softplus_f32(
                body,
                "%f_sp_c",
                "%f_sp_a",
                ["%f_sp_m", "%f_sp_lu", "%f_sp_du"],
                ex2,
                false,
            );
            body.emit(Line::scalar(sqrt_op, "%f_sp_a", [vreg_op("%f_sp_a")]));
            body.emit(Line::scalar(Alu::SelpF32, dst_f32, [vreg_op("%f_sp_t"), vreg_op("%f_sp_a"), vreg_op("%p_sp_lo")]));
        }
    }
}

/// Emits fused MoE Softmax/Sigmoid/SqrtSoftplus + Top-K router kernel (replaces 13 XLA launches
/// per MoE layer): arbitrary expert count `E`, optional selection bias and group-limited routing,
/// NaN-safe lowest-index tie breaking, optional weight renormalization, and optional counts.
pub fn emit_router_ptx(spec: RouterSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_router_ptx_with_options(spec, RouterOptions::default(), facts)
}

pub fn emit_router_ptx_with_facts(
    spec: RouterSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_router_ptx_with_options(spec, RouterOptions::default(), facts)
}

fn plan_router_inner(
    spec: RouterSpec,
    opts: RouterOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, u32, PlannedRowKernel), RowSpecError> {
    let (plan, base_total_smem) = validate_router_plan_with_options(spec, opts, facts)?;
    let top_k = spec.top_k;
    let min_per_group = if matches!(opts.group_score, RouterGroupScore::Top2) { 2 } else { 1 };
    let min_experts = if opts.expert_groups > 1 {
        opts.expert_groups
            .saturating_mul(min_per_group.max(top_k.div_ceil(opts.groups_per_token)))
    } else {
        top_k
    };
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_e = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];
    let rows_constraint = if spec.emit_counts && !opts.atomic_counts {
        DimConstraint::Fixed(1)
    } else {
        d_any
    };
    let experts_constraint = if opts.expert_groups > 1 {
        DimConstraint::AtLeastMultipleOf {
            min: min_experts,
            mul: opts.expert_groups,
        }
    } else {
        DimConstraint::AtLeast(min_experts)
    };
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: [
            rows_constraint,
            experts_constraint,
            d_any,
            d_any,
            d_any,
        ],
        same_dtype_as_arg: None,
    }];
    if opts.has_bias {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(1));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_e, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    params.extend([
        PtxParam { name: "p_weights".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_indices".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_scores".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ]);
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(top_k.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(top_k.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, eq_e, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::DeviceRet(2),
    ]);
    scalar_rules.extend([ScalarParamRule::Any; 3]);

    if spec.emit_counts {
        params.push(PtxParam { name: "p_counts".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(3));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_e, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let extent = params.len();
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_experts".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let multi_row_cta =
        router_warp_grouped_eligible(spec, opts, plan.warps_per_block) && plan.warps_per_block > 1;
    let grid0 = if multi_row_cta {
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: plan.warps_per_block, mul: 1 }
    } else {
        GridDimRule::EqArgDim { arg: 0, dim: 0 }
    };
    let mut formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
    });
    if spec.emit_counts && opts.atomic_counts {
        formal_abi.zeroed_ret_indices = vec![3];
    }
    let planned = plan_row_kernel(
        spec.target_sm, ReductionIoDType::F32, plan.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )?;
    Ok((plan, base_total_smem, planned))
}

/// Plans a Stage 4 MoE router kernel without emitting PTX or auditing.
pub fn plan_router_with_facts(
    spec: RouterSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_router_with_options(spec, RouterOptions::default(), facts)
}

/// Plans a Stage 4 MoE router kernel with extended routing options without emitting PTX or auditing.
pub fn plan_router_with_options(
    spec: RouterSpec,
    opts: RouterOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_router_inner(spec, opts, facts).map(|(_, _, planned)| planned)
}

pub fn emit_router_ptx_with_options(
    spec: RouterSpec,
    opts: RouterOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, base_total_smem, planned) = plan_router_inner(spec, opts, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let stride = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let is_softmax = matches!(opts.score_function, RouterScore::Softmax);
    let weps = f32::from_bits(opts.weight_sum_epsilon_bits);
    let wmin = f32::from_bits(opts.weight_sum_min_bits);
    let renormalize_from_logits =
        spec.renormalize && is_softmax && !opts.bias_in_weights && wmin == 0.0;
    let renormalize_linear = spec.renormalize && !renormalize_from_logits;
    let has_groups = opts.expert_groups > 1;
    let use_warp0_regs = top_k <= 32;
    let warp_grouped = router_warp_grouped_eligible(spec, opts, warps);
    let multi_row = warp_grouped && warps > 1;
    let use_cta_hist = router_uses_cta_histogram(spec, opts, warps);
    let max_fast_e = opts.expert_groups * 32;
    let cval_bytes = if use_warp0_regs { 0 } else { top_k * 4 };
    let cval_off = base_total_smem - cval_bytes;
    let gs_off = base_total_smem;
    let gk_off = gs_off + opts.expert_groups * 4;
    let bank_bytes = warps * 12;
    // Two ping-pong banks (`bank0` past Pass 1/2 scratch, `bank1` reusing `[0..bank_bytes)`
    // after iteration 0's barrier) cut each top-k iteration from 2 barriers to 1 without
    // growing the planned SMEM footprint.
    let ping_pong = warps > 1
        && plan.reduce_scratch_bytes >= bank_bytes
        && plan.reduce_scratch_bytes + bank_bytes <= cval_off;
    let bank0_off = if ping_pong { plan.reduce_scratch_bytes } else { 0 };
    let bank1_off = 0u32;

    let mut ext_tag = String::new();
    if !opts.is_default() {
        match opts.score_function {
            RouterScore::Softmax => ext_tag.push_str("_sm"),
            RouterScore::Sigmoid => ext_tag.push_str("_sig"),
            RouterScore::SqrtSoftplus => ext_tag.push_str("_ssp"),
        }
        if opts.has_bias {
            ext_tag.push_str(if opts.bias_in_weights { "_bw" } else { "_b" });
        }
        if has_groups {
            let gkind = match opts.group_score {
                RouterGroupScore::Top2 => "t2",
                RouterGroupScore::Max => "mx",
            };
            ext_tag.push_str(&format!("_g{}k{}_{}", opts.expert_groups, opts.groups_per_token, gkind));
            if let Some(bits) = opts.excluded_group_score_bits {
                ext_tag.push_str(&format!("_ex{bits:08x}"));
            }
        }
        if weps != 0.0 {
            ext_tag.push_str(&format!("_e{:08x}", opts.weight_sum_epsilon_bits));
        }
        if wmin != 0.0 {
            ext_tag.push_str(&format!("_m{:08x}", opts.weight_sum_min_bits));
        }
        if spec.emit_counts && opts.atomic_counts {
            ext_tag.push_str("_ac1");
        }
    }

    let spec_key = format!(
        "rime_rows_router_k{}_rn{}_cnt{}{}_{}{}_t{}_{}",
        top_k,
        u8::from(spec.renormalize),
        u8::from(spec.emit_counts),
        ext_tag,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        stride,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rows_router", &spec_key);

    let ex2 = Alu::ex2(spec.accurate);
    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(380));
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptr(&mut body, "%rd_log", "p_logits");
    if opts.has_bias {
        emit_load_global_ptr(&mut body, "%rd_bias", "p_bias");
    }
    emit_load_global_ptrs(&mut body, &[
        ("%rd_w", "p_weights"),
        ("%rd_idx", "p_indices"),
        ("%rd_sc", "p_scores"),
    ]);
    if spec.emit_counts {
        emit_load_global_ptr(&mut body, "%rd_cnt", "p_counts");
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_E".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_experts".into()), offset: 0 } }));
    if multi_row {
        body.emit(Line::scalar(Alu::MovU32, "%r_row_base", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row_base"), imm(warps as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_rows")]));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_oob", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_row_base", [vreg_op("%rd_off")]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_oob", [vreg_op("%r_E"), imm(top_k as u64)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    if has_groups {
        body.emit(Line::scalar(Alu::RemU32, "%r_oi", [vreg_op("%r_E"), imm(opts.expert_groups as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_oob", [vreg_op("%r_oi"), imm(0)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
        body.emit(Line::scalar(Alu::DivU32, "%r_P", [vreg_op("%r_E"), imm(opts.expert_groups as u64)]));
        let min_per_group = if matches!(opts.group_score, RouterGroupScore::Top2) { 2 } else { 1 };
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_oob", [vreg_op("%r_P"), imm(min_per_group as u64)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    if spec.emit_counts && !opts.atomic_counts {
        // Single-token (`rows == 1`) path zeroes `p_counts` in place so raw FFI needs no pre-zeroing.
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_cnt_z".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_cnt_ze".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cnt"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![imm(0)], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_cnt_z".into() }));
        body.emit(Line::Label("L_cnt_ze".into()));
        body.emit(Line::instruction(if warps > 1 {
            Typed::BarSync { id: 0, threads: None, aligned: true }
        } else {
            Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(u32::MAX.into())) }
        }));
    }
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_rt".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bank0", [vreg_op("%r_smem_base"), imm(bank0_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bank1", [vreg_op("%r_smem_base"), imm(bank1_off as u64)]));
    if !use_warp0_regs {
        body.emit(Line::scalar(Alu::AddU32, "%r_cv_base", [vreg_op("%r_smem_base"), imm(cval_off as u64)]));
    }
    if has_groups {
        body.emit(Line::scalar(Alu::AddU32, "%r_gs_base", [vreg_op("%r_smem_base"), imm(gs_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gk_base", [vreg_op("%r_smem_base"), imm(gk_off as u64)]));
    }

    let emit_row_ptrs = |body: &mut ins::PtxBody| {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_off", [vreg_op("%r_row"), vreg_op("%r_E")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_row_off", [vreg_op("%rd_row_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_log_row", [vreg_op("%rd_log"), vreg_op("%rd_row_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sc_row", [vreg_op("%rd_sc"), vreg_op("%rd_row_off")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_k_off", [vreg_op("%r_row"), imm((top_k * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_w_row", [vreg_op("%rd_w"), vreg_op("%rd_k_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_idx_row", [vreg_op("%rd_idx"), vreg_op("%rd_k_off")]));
    };
    let emit_warp_pass5 = |body: &mut ins::PtxBody, lane_reg: &str, use_hist: bool| {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_inw", [vreg_op(lane_reg), imm(top_k as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(lane_reg), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_idx_row"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_inw", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op("%r_my_idx")], addr: ins::Addr::from("%rd_ptr") }));
        if spec.emit_counts {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_my_idx"), vreg_op("%r_E")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_inw"), vreg_op("%p_lti")]));
            if use_hist {
                body.emit(Line::scalar(Alu::SubU32, "%r_soff", [vreg_op("%r_he"), imm(1)]));
                body.emit(Line::scalar(Alu::MinU32, "%r_soff", [vreg_op("%r_my_idx"), vreg_op("%r_soff")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
                body.emit(Line::guarded("%p_eq", false, Typed::AtomSharedAddU32 { dst: "%r_oi".into(), addr: ins::Addr::from("%r_saddr"), src: imm(1) }));
            } else {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_my_idx"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cnt"), vreg_op("%rd_ptr")]));
                body.emit(Line::guarded("%p_eq", false, Typed::RedGlobal { op: ins::RedOp::AddU32, addr: ins::Addr::from("%rd_ptr"), src: vec![imm(1)] }));
            }
        }
        let k_pow2 = top_k.checked_next_power_of_two().unwrap_or(32).min(32);
        if renormalize_from_logits {
            body.emit(Line::scalar(Alu::SelpF32, "%f_rmax", [vreg_op("%f_my_val"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_inw")]));
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < k_pow2 {
                    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_rmax")]));
                    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                    body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                    body.emit(Line::scalar(Alu::MaxF32, "%f_rmax", [vreg_op("%f_rmax"), vreg_op("%f_shfl")]));
                }
            }
            emit_shifted_exp(body, ex2, "%f_my_val", "%f_v", "%f_rmax", "%f_v");
            body.emit(Line::scalar(Alu::SelpF32, "%f_rsum", [vreg_op("%f_v"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_inw")]));
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < k_pow2 {
                    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_rsum")]));
                    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                    body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                    body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), vreg_op("%f_shfl")]));
                }
            }
            if spec.accurate {
                body.emit(Line::scalar(Alu::DivF32, "%f_w0", [vreg_op("%f_v"), vreg_op("%f_rsum")]));
            } else {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv", [vreg_op("%f_rsum")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op("%f_v"), vreg_op("%f_inv")]));
            }
        } else if renormalize_linear {
            body.emit(Line::scalar(Alu::SelpF32, "%f_rsum", [vreg_op("%f_my_val"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_inw")]));
            for delta in [16u32, 8, 4, 2, 1] {
                if delta < k_pow2 {
                    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_rsum")]));
                    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                    body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                    body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), vreg_op("%f_shfl")]));
                }
            }
            if weps != 0.0 {
                body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), ins::Operand::Imm(ins::Imm::F32(opts.weight_sum_epsilon_bits))]));
            }
            if wmin != 0.0 {
                body.emit(Line::scalar(Alu::MaxF32, "%f_rsum", [vreg_op("%f_rsum"), ins::Operand::Imm(ins::Imm::F32(opts.weight_sum_min_bits))]));
            }
            if spec.accurate {
                body.emit(Line::scalar(Alu::DivF32, "%f_w0", [vreg_op("%f_my_val"), vreg_op("%f_rsum")]));
            } else {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv", [vreg_op("%f_rsum")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op("%f_my_val"), vreg_op("%f_inv")]));
            }
        } else {
            body.emit(Line::scalar(Alu::MovF32, "%f_w0", [vreg_op("%f_my_val")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_w_row"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_inw", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_w0")], addr: ins::Addr::from("%rd_ptr") }));
    };
    if !multi_row {
        emit_row_ptrs(&mut body);
    }

    // Register-resident fast path when `E <= 8 * stride` (up to 1024 experts at 128 threads):
    // reads `logits` from global ONCE, exits early past the active slots, holds the winner
    // payload (`logit` when softmax-renormalizing, `gating` otherwise) in `%f_c0..7` alongside
    // order-preserving selection keys in `%r_ck0..7`, and zeros picked slots in place (every
    // valid IEEE f32 order key, including `-inf`, is >= 0x007fffff > 0).
    const REG_CACHE: u32 = 8;
    let fill_key = f32_order_key_const(
        opts.excluded_group_score_bits
            .map(f32::from_bits)
            .unwrap_or(f32::NEG_INFINITY),
    );
    if warp_grouped {
        // Multi-warp packed register-only grouped router (`1..=8` warps/CTA, `G <= 8`, `P <= 32`,
        // e.g. DeepSeek V3 `E=256, G=8, P=32`): each warp owns one token row in parallel (100% SM
        // occupancy at `W = 8` / 256t) and optionally coalesces `atomic_counts` in a 1 KiB CTA
        // SMEM histogram flushed once per CTA.
        let g_cnt = opts.expert_groups;
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_wgrp", [vreg_op("%r_P"), imm(32)]));
        body.emit(Line::guarded("%p_wgrp", true, Typed::Bra { target: "L_general".into() }));
        if use_cta_hist {
            body.emit(Line::scalar(Alu::MinU32, "%r_he", [vreg_op("%r_E"), imm(max_fast_e as u64)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
            body.emit(Line::Label("L_hz".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_he")]));
            body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_hze".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_e"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![imm(0)], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_hz".into() }));
            body.emit(Line::Label("L_hze".into()));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
        if multi_row {
            body.emit(Line::scalar(Alu::SubU32, "%r_oi", [vreg_op("%r_rows"), vreg_op("%r_row_base")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_row_in", [vreg_op("%r_warp"), vreg_op("%r_oi")]));
            body.emit(Line::guarded("%p_row_in", true, Typed::Bra { target: if use_cta_hist { "L_wg_hist_sync" } else { "L_exit" }.into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row_base"), vreg_op("%r_warp")]));
            emit_row_ptrs(&mut body);
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_inw", [vreg_op("%r_lane"), vreg_op("%r_P")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_lane")]));
        if is_softmax {
            body.emit(Line::scalar(Alu::MovF32, "%f_rmax", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        }
        for g in 0..g_cnt {
            if g > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), vreg_op("%r_P")]));
            }
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_c{g}"), [score_identity(is_softmax)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
            body.emit(Line::guarded("%p_inw", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_c{g}").into()], addr: ins::Addr::from("%rd_ptr") }));
            if is_softmax {
                body.emit(Line::scalar(Alu::MaxF32, "%f_rmax", [vreg_op("%f_rmax"), vreg_op(&format!("%f_c{g}"))]));
            }
        }
        if is_softmax {
            for delta in [16u32, 8, 4, 2, 1] {
                body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_rmax")]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                body.emit(Line::scalar(Alu::MaxF32, "%f_rmax", [vreg_op("%f_rmax"), vreg_op("%f_shfl")]));
            }
            body.emit(Line::scalar(Alu::MovF32, "%f_rsum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            for g in 0..g_cnt {
                emit_shifted_exp(&mut body, ex2, &format!("%f_c{g}"), &format!("%f_e{g}"), "%f_rmax", "%f_v");
                body.emit(Line::scalar(Alu::SelpF32, &format!("%f_e{g}"), [vreg_op(&format!("%f_e{g}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_inw")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), vreg_op(&format!("%f_e{g}"))]));
            }
            for delta in [16u32, 8, 4, 2, 1] {
                body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_rsum")]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), vreg_op("%f_shfl")]));
            }
            if !spec.accurate {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv", [vreg_op("%f_rsum")]));
            }
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_lane")]));
        for g in 0..g_cnt {
            if g > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), vreg_op("%r_P")]));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
            if is_softmax {
                if spec.accurate {
                    body.emit(Line::scalar(Alu::DivF32, "%f_v", [vreg_op(&format!("%f_e{g}")), vreg_op("%f_rsum")]));
                } else {
                    body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op(&format!("%f_e{g}")), vreg_op("%f_inv")]));
                }
            } else {
                emit_router_non_softmax_score(
                    &mut body,
                    "%f_v",
                    &format!("%f_c{g}"),
                    opts.score_function,
                    spec.accurate,
                    ex2,
                );
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sc_row"), vreg_op("%rd_off")]));
            body.emit(Line::guarded("%p_inw", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%rd_ptr") }));
            if opts.has_bias {
                body.emit(Line::scalar(Alu::MovF32, "%f_b", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
                body.emit(Line::guarded("%p_inw", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_b".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::AddF32, "%f_sel", [vreg_op("%f_v"), vreg_op("%f_b")]));
            } else {
                body.emit(Line::scalar(Alu::MovF32, "%f_sel", [vreg_op("%f_v")]));
            }
            if !renormalize_from_logits {
                let pay_reg = if opts.bias_in_weights { "%f_sel" } else { "%f_v" };
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_c{g}"), [vreg_op(pay_reg)]));
            }
            emit_f32_order_key_u32(&mut body, &format!("%r_ck{g}"), "%f_sel");
            body.emit(Line::scalar(Alu::SelpU32, &format!("%r_ck{g}"), [vreg_op(&format!("%r_ck{g}")), imm(0), vreg_op("%p_inw")]));
            match opts.group_score {
                RouterGroupScore::Max => {
                    body.emit(Line::scalar(Alu::MovU32, "%r_bk", [vreg_op(&format!("%r_ck{g}"))]));
                    for delta in [16u32, 8, 4, 2, 1] {
                        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_ok".into(), src: "%r_bk".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                        body.emit(Line::scalar(Alu::MaxU32, "%r_bk", [vreg_op("%r_bk"), vreg_op("%r_ok")]));
                    }
                    body.emit(Line::scalar(Alu::MovU32, &format!("%r_gs{g}"), [vreg_op("%r_bk")]));
                }
                RouterGroupScore::Top2 => {
                    body.emit(Line::scalar(Alu::MovU32, "%r_bk", [vreg_op(&format!("%r_ck{g}"))]));
                    body.emit(Line::scalar(Alu::MovU32, "%r_bi", [vreg_op("%r_lane")]));
                    body.emit(Line::scalar(Alu::MovF32, "%f_bv", [vreg_op("%f_sel")]));
                    emit_warp_argmax_key_idx_val(
                        &mut body,
                        ("%r_bk", "%r_bi", "%f_bv"),
                        ("%r_ok", "%r_oi", "%f_ov"),
                        &[16, 8, 4, 2, 1],
                        false,
                    );
                    body.emit(Line::scalar(Alu::MovF32, "%f_wacc", [vreg_op("%f_bv")]));
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_eq", [vreg_op("%r_lane"), vreg_op("%r_bi")]));
                    body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op(&format!("%r_ck{g}")), imm(0), vreg_op("%p_eq")]));
                    body.emit(Line::scalar(Alu::MovU32, "%r_bi", [vreg_op("%r_lane")]));
                    body.emit(Line::scalar(Alu::MovF32, "%f_bv", [vreg_op("%f_sel")]));
                    emit_warp_argmax_key_idx_val(
                        &mut body,
                        ("%r_bk", "%r_bi", "%f_bv"),
                        ("%r_ok", "%r_oi", "%f_ov"),
                        &[16, 8, 4, 2, 1],
                        false,
                    );
                    body.emit(Line::scalar(Alu::AddF32, "%f_v", [vreg_op("%f_wacc"), vreg_op("%f_bv")]));
                    emit_f32_order_key_u32(&mut body, &format!("%r_gs{g}"), "%f_v");
                }
            }
        }
        // Select top `groups_per_token` groups out of `G <= 8` in registers (lowest index wins ties).
        body.emit(Line::scalar(Alu::MovU32, "%r_gmask", [imm(0)]));
        for _ in 0..opts.groups_per_token {
            body.emit(Line::scalar(Alu::MovU32, "%r_bk", [imm(0)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_bi", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
            for g in 0..g_cnt {
                let bit = 1u32 << g;
                body.emit(Line::scalar(Alu::AndB32, "%r_oi", [vreg_op("%r_gmask"), imm(bit as u64)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_oi"), imm(0)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_key", [vreg_op(&format!("%r_gs{g}")), imm(0), vreg_op("%p_eq")]));
                body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_bk")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op("%r_key"), vreg_op("%r_bk"), vreg_op("%p_gt")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_bi", [imm(g as u64), vreg_op("%r_bi"), vreg_op("%p_gt")]));
            }
            body.emit(Line::scalar(Alu::MovU32, "%r_oi", [imm(1)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_oi", [vreg_op("%r_oi"), vreg_op("%r_bi")]));
            body.emit(Line::scalar(Alu::OrB32, "%r_gmask", [vreg_op("%r_gmask"), vreg_op("%r_oi")]));
        }
        for g in 0..g_cnt {
            let bit = 1u32 << g;
            body.emit(Line::scalar(Alu::AndB32, "%r_oi", [vreg_op("%r_gmask"), imm(bit as u64)]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_eq", [vreg_op("%r_oi"), imm(0)]));
            body.emit(Line::scalar(Alu::SelpU32, &format!("%r_ck{g}"), [vreg_op(&format!("%r_ck{g}")), ins::Operand::Imm(ins::Imm::Hex(fill_key as u64)), vreg_op("%p_eq")]));
            body.emit(Line::scalar(Alu::SelpU32, &format!("%r_ck{g}"), [vreg_op(&format!("%r_ck{g}")), imm(0), vreg_op("%p_inw")]));
        }
        // Warp-only register Top-K loop over the `G` cached slots.
        body.emit(Line::scalar(Alu::MovU32, "%r_my_idx", [imm(0)]));
        body.emit(Line::scalar(Alu::MovF32, "%f_my_val", [score_identity(renormalize_from_logits)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label("L_wg_tk".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(top_k as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_wg_pass5".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bk", [vreg_op("%r_ck0")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bi", [vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::MovF32, "%f_bv", [vreg_op("%f_c0")]));
        for g in 1..g_cnt {
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), vreg_op("%r_P")]));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op(&format!("%r_ck{g}")), vreg_op("%r_bk")]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op(&format!("%r_ck{g}")), vreg_op("%r_bk")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_e"), vreg_op("%r_bi")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
            body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op(&format!("%r_ck{g}")), vreg_op("%r_bk"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bi", [vreg_op("%r_e"), vreg_op("%r_bi"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_bv", [vreg_op(&format!("%f_c{g}")), vreg_op("%f_bv"), vreg_op("%p_gt")]));
        }
        emit_warp_argmax_key_idx_val(
            &mut body,
            ("%r_bk", "%r_bi", "%f_bv"),
            ("%r_ok", "%r_oi", "%f_ov"),
            &[16, 8, 4, 2, 1],
            false,
        );
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_lane"), vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_my_idx", [vreg_op("%r_bi"), vreg_op("%r_my_idx"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_my_val", [vreg_op("%f_bv"), vreg_op("%f_my_val"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_lane")]));
        for g in 0..g_cnt {
            if g > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), vreg_op("%r_P")]));
            }
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_e"), vreg_op("%r_bi")]));
            body.emit(Line::scalar(Alu::SelpU32, &format!("%r_ck{g}"), [imm(0), vreg_op(&format!("%r_ck{g}")), vreg_op("%p_eq")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_wg_tk".into() }));
        body.emit(Line::Label("L_wg_pass5".into()));
        emit_warp_pass5(&mut body, "%r_lane", use_cta_hist);
        if use_cta_hist {
            body.emit(Line::Label("L_wg_hist_sync".into()));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
            body.emit(Line::Label("L_hf".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_he")]));
            body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_exit".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_e"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_oi".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_eq", [vreg_op("%r_oi"), imm(0)]));
            body.emit(Line::guarded("%p_eq", true, Typed::Bra { target: "L_hfn".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cnt"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddU32, addr: ins::Addr::from("%rd_ptr"), src: vec![vreg_op("%r_oi")] }));
            body.emit(Line::Label("L_hfn".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_hf".into() }));
        } else {
            body.emit(Line::instruction(Typed::Bra { target: "L_exit".into() }));
        }
        body.emit(Line::Label("L_general".into()));
        if multi_row {
            body.emit(Line::scalar(Alu::MovU32, "%r_rslot", [imm(0)]));
            body.emit(Line::Label("L_row_loop".into()));
            body.emit(Line::scalar(Alu::SubU32, "%r_oi", [vreg_op("%r_rows"), vreg_op("%r_row_base")]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_rslot"), vreg_op("%r_oi")]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row_base"), vreg_op("%r_rslot")]));
            emit_row_ptrs(&mut body);
        }
    }
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_cached", [vreg_op("%r_E"), imm((REG_CACHE * stride) as u64)]));

    if is_softmax {
        // Pass 1: row max logit (plus register cache fill when `%p_cached`).
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_rmax_g".into() }));
        for i in 0..REG_CACHE {
            let base = i * stride;
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm(base as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
            body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_rmaxe".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_c{i}").into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::MaxF32, "%f_acc", [vreg_op("%f_acc"), vreg_op(&format!("%f_c{i}"))]));
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_rmaxe".into() }));
        body.emit(Line::Label("L_rmax_g".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_rmax".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_rmaxe".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::MaxF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_v")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_p", [vreg_op("%r_E"), vreg_op("%r_e")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_d", [vreg_op("%r_p"), imm(stride as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_rmaxe".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_rmax".into() }));
        body.emit(Line::Label("L_rmaxe".into()));
        emit_block_reduce_f32_disjoint(&mut body, "%f_acc", "%f_rmax", ReduceOp::Max, warps, 0, "rt_max");

        // Pass 2: exp sum (keeps raw logits intact in `%f_c{i}` when softmax-renormalizing).
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_rsum_g".into() }));
        for i in 0..REG_CACHE {
            let base = i * stride;
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm(base as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
            body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_rsume".into() }));
            emit_shifted_exp(&mut body, ex2, &format!("%f_c{i}"), &format!("%f_e{i}"), "%f_rmax", "%f_v");
            body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op(&format!("%f_e{i}"))]));
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_rsume".into() }));
        body.emit(Line::Label("L_rsum_g".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_rsum".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_rsume".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
        emit_shifted_exp(&mut body, ex2, "%f_v", "%f_v", "%f_rmax", "%f_v");
        body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_v")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_p", [vreg_op("%r_E"), vreg_op("%r_e")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_d", [vreg_op("%r_p"), imm(stride as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_rsume".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_rsum".into() }));
        body.emit(Line::Label("L_rsume".into()));
        emit_block_reduce_f32_disjoint(&mut body, "%f_acc", "%f_rsum", ReduceOp::Sum, warps, warps * 4, "rt_sum");
        if !spec.accurate {
            body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv", [vreg_op("%f_rsum")]));
        }
    }

    // Pass 3: write scores[t, e] and cache order keys `%r_ck0..7` (and payload in `%f_c0..7`:
    // raw logit if `renormalize_from_logits`, `score + bias` if `bias_in_weights`, else `score`).
    body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_rsc_g".into() }));
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm(base as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_rsce".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
        if is_softmax {
            if spec.accurate {
                body.emit(Line::scalar(Alu::DivF32, "%f_v", [vreg_op(&format!("%f_e{i}")), vreg_op("%f_rsum")]));
            } else {
                body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op(&format!("%f_e{i}")), vreg_op("%f_inv")]));
            }
        } else {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_c{i}").into()], addr: ins::Addr::from("%rd_ptr") }));
            emit_router_non_softmax_score(
                &mut body,
                "%f_v",
                &format!("%f_c{i}"),
                opts.score_function,
                spec.accurate,
                ex2,
            );
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sc_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%rd_ptr") }));
        let sel_reg = if opts.has_bias {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_b".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_sel", [vreg_op("%f_v"), vreg_op("%f_b")]));
            "%f_sel"
        } else {
            "%f_v"
        };
        if !renormalize_from_logits {
            let pay_reg = if opts.bias_in_weights { "%f_sel" } else { "%f_v" };
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_c{i}"), [vreg_op(pay_reg)]));
        }
        emit_f32_order_key_u32(&mut body, &format!("%r_ck{i}"), sel_reg);
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_rsce".into() }));
    body.emit(Line::Label("L_rsc_g".into()));
    body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_rsc".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
    body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_rsce".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
    if is_softmax {
        emit_shifted_exp(&mut body, ex2, "%f_v", "%f_v", "%f_rmax", "%f_v");
        if spec.accurate {
            body.emit(Line::scalar(Alu::DivF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_rsum")]));
        } else {
            body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_inv")]));
        }
    } else {
        emit_router_non_softmax_score(&mut body, "%f_v", "%f_v", opts.score_function, spec.accurate, ex2);
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sc_row"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::SubU32, "%r_p", [vreg_op("%r_E"), vreg_op("%r_e")]));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_d", [vreg_op("%r_p"), imm(stride as u64)]));
    body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_rsce".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_rsc".into() }));
    body.emit(Line::Label("L_rsce".into()));

    if has_groups {
        // Ensure all `scores[t, 0..E]` written in Pass 3 are visible across the CTA.
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        // Step G1: compute each group's order key (`max` or `top2` sum of selection scores).
        body.emit(Line::scalar(Alu::MovU32, "%r_g", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_gs".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_g"), imm(opts.expert_groups as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_gse".into() }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_e", [vreg_op("%r_g"), vreg_op("%r_P")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gend", [vreg_op("%r_e"), vreg_op("%r_P")]));
        let top_two = matches!(opts.group_score, RouterGroupScore::Top2);
        body.emit(Line::scalar(Alu::MovU32, "%r_bk", [imm(0)]));
        if top_two {
            body.emit(Line::scalar(Alu::MovF32, "%f_bv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_ok", [imm(0)]));
            body.emit(Line::scalar(Alu::MovF32, "%f_ov", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::Label("L_gm".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_gend")]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_gme".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sc_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
        if opts.has_bias {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_b".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_b")]));
        }
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
        if top_two {
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_bk")]));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_lti", [vreg_op("%r_key"), vreg_op("%r_ok")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_oi", [vreg_op("%r_bk"), vreg_op("%r_key"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_shfl", [vreg_op("%f_bv"), vreg_op("%f_v"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::OrPred, "%p_eq", [vreg_op("%p_gt"), vreg_op("%p_lti")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_ok", [vreg_op("%r_oi"), vreg_op("%r_ok"), vreg_op("%p_eq")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_ov", [vreg_op("%f_shfl"), vreg_op("%f_ov"), vreg_op("%p_eq")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op("%r_key"), vreg_op("%r_bk"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_bv", [vreg_op("%f_v"), vreg_op("%f_bv"), vreg_op("%p_gt")]));
        } else {
            body.emit(Line::scalar(Alu::MaxU32, "%r_bk", [vreg_op("%r_bk"), vreg_op("%r_key")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gm".into() }));
        body.emit(Line::Label("L_gme".into()));
        if top_two {
            body.emit(Line::scalar(Alu::AddF32, "%f_v", [vreg_op("%f_bv"), vreg_op("%f_ov")]));
            emit_f32_order_key_u32(&mut body, "%r_bk", "%f_v");
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_g"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gs_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_bk")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MovU32, "%r_oi", [imm(0)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gk_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_oi")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SubU32, "%r_p", [imm(opts.expert_groups as u64), vreg_op("%r_g")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_d", [vreg_op("%r_p"), imm(stride as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_gse".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_g", [vreg_op("%r_g"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gs".into() }));
        body.emit(Line::Label("L_gse".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // Step G2: thread 0 selects top `groups_per_token` groups (lowest group index on ties)
        // using strictly data-independent shared-memory addresses and branchless updates.
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_gt_done".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label("L_gt".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(opts.groups_per_token as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_gt_done".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_bk", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bi", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_g", [imm(0)]));
        body.emit(Line::Label("L_gti".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_g"), imm(opts.expert_groups as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_gtie".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_g"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gk_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_oi".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gs_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_key".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_oi"), imm(0)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_key", [vreg_op("%r_key"), imm(0), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_bk")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_bk")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_g"), vreg_op("%r_bi")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op("%r_key"), vreg_op("%r_bk"), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_bi", [vreg_op("%r_g"), vreg_op("%r_bi"), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_g", [vreg_op("%r_g"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gti".into() }));
        body.emit(Line::Label("L_gtie".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_g", [imm(0)]));
        body.emit(Line::Label("L_gtw".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_g"), imm(opts.expert_groups as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_gtn".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_g"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gk_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_oi".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_g"), vreg_op("%r_bi")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_oi", [imm(1), vreg_op("%r_oi"), vreg_op("%p_eq")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_oi")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_g", [vreg_op("%r_g"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gtw".into() }));
        body.emit(Line::Label("L_gtn".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gt".into() }));
        body.emit(Line::Label("L_gt_done".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // Step G3: mask excluded experts in cached `%r_ck0..7` to `fill_key`.
        body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_gmask_done".into() }));
        for i in 0..REG_CACHE {
            let base = i * stride;
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm(base as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
            body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_gmask_done".into() }));
            body.emit(Line::scalar(Alu::DivU32, "%r_g", [vreg_op("%r_e"), vreg_op("%r_P")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_g", [vreg_op("%r_g"), imm((opts.expert_groups - 1) as u64)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_g"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gk_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_oi".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_eq", [vreg_op("%r_oi"), imm(0)]));
            body.emit(Line::scalar(Alu::SelpU32, &format!("%r_ck{i}"), [vreg_op(&format!("%r_ck{i}")), ins::Operand::Imm(ins::Imm::Hex(fill_key as u64)), vreg_op("%p_eq")]));
        }
        body.emit(Line::Label("L_gmask_done".into()));
    } else if !ping_pong && warps > 1 && is_softmax {
        // Without ping-pong, bank 0 reuses Pass 1/2 scratch at offset 0.
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    // Pass 4: O(E*K) deterministic top-K selection carrying `(key, idx, payload)` across
    // all warps in parallel with single-barrier ping-pong reduction.
    if use_warp0_regs {
        body.emit(Line::scalar(Alu::MovU32, "%r_my_idx", [imm(0)]));
        body.emit(Line::scalar(Alu::MovF32, "%f_my_val", [score_identity(renormalize_from_logits)]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_prev_key", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_prev_idx", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
    body.emit(Line::Label("L_tk".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(top_k as u64)]));
    body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_tke".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_bk", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bi", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_bv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_scan_g".into() }));
    for i in 0..REG_CACHE {
        let base = i * stride;
        if i == 0 {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_tid"), vreg_op("%r_E")]));
            body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_scane".into() }));
            body.emit(Line::scalar(Alu::MovU32, "%r_bk", [vreg_op("%r_ck0")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_bi", [vreg_op("%r_tid")]));
            body.emit(Line::scalar(Alu::MovF32, "%f_bv", [vreg_op("%f_c0")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm(base as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
            body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_scane".into() }));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op(&format!("%r_ck{i}")), vreg_op("%r_bk")]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op(&format!("%r_ck{i}")), vreg_op("%r_bk")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_e"), vreg_op("%r_bi")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
            body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op(&format!("%r_ck{i}")), vreg_op("%r_bk"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bi", [vreg_op("%r_e"), vreg_op("%r_bi"), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_bv", [vreg_op(&format!("%f_c{i}")), vreg_op("%f_bv"), vreg_op("%p_gt")]));
        }
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_scane".into() }));
    body.emit(Line::Label("L_scan_g".into()));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_has_prev", [vreg_op("%r_k"), imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_e", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_scan".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
    body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_scane".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_e"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sc_row"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
    let (scan_sel_reg, scan_pay_reg) = if opts.has_bias {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_b".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::AddF32, "%f_sel", [vreg_op("%f_v"), vreg_op("%f_b")]));
        ("%f_sel", if opts.bias_in_weights { "%f_sel" } else { "%f_v" })
    } else {
        ("%f_v", "%f_v")
    };
    emit_f32_order_key_u32(&mut body, "%r_key", scan_sel_reg);
    if has_groups {
        body.emit(Line::scalar(Alu::DivU32, "%r_g", [vreg_op("%r_e"), vreg_op("%r_P")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_g", [vreg_op("%r_g"), imm((opts.expert_groups - 1) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_g"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_gk_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_oi".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_eq", [vreg_op("%r_oi"), imm(0)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_key", [vreg_op("%r_key"), ins::Operand::Imm(ins::Imm::Hex(fill_key as u64)), vreg_op("%p_eq")]));
    }
    body.emit(Line::guarded("%p_has_prev", true, Typed::Bra { target: "L_elig_ok".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_elig", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_lti", [vreg_op("%r_e"), vreg_op("%r_prev_idx")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
    body.emit(Line::scalar(Alu::OrPred, "%p_elig", [vreg_op("%p_elig"), vreg_op("%p_eq")]));
    body.emit(Line::guarded("%p_elig", true, Typed::Bra { target: "L_scann".into() }));
    body.emit(Line::Label("L_elig_ok".into()));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_bk")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_bk")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_e"), vreg_op("%r_bi")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
    body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_bk", [vreg_op("%r_key"), vreg_op("%r_bk"), vreg_op("%p_gt")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_bi", [vreg_op("%r_e"), vreg_op("%r_bi"), vreg_op("%p_gt")]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_bv", [vreg_op(scan_pay_reg), vreg_op("%f_bv"), vreg_op("%p_gt")]));
    body.emit(Line::Label("L_scann".into()));
    body.emit(Line::scalar(Alu::SubU32, "%r_p", [vreg_op("%r_E"), vreg_op("%r_e")]));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_d", [vreg_op("%r_p"), imm(stride as u64)]));
    body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_scane".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_e"), imm(stride as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_scan".into() }));
    body.emit(Line::Label("L_scane".into()));

    // Warp-butterfly argmax over `(%r_bk, %r_bi, %f_bv)`.
    emit_warp_argmax_key_idx_val(
        &mut body,
        ("%r_bk", "%r_bi", "%f_bv"),
        ("%r_ok", "%r_oi", "%f_ov"),
        &[16, 8, 4, 2, 1],
        false,
    );
    if warps > 1 {
        if ping_pong {
            body.emit(Line::scalar(Alu::AndB32, "%r_p", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_p"), imm(0)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bank", [vreg_op("%r_bank0"), vreg_op("%r_bank1"), vreg_op("%p_eq")]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_bank", [vreg_op("%r_bank0")]));
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]));
        body.emit(Line::guarded("%p_lane0", true, Typed::Bra { target: "L_w0r".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_bank"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_bk")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_bi")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (warps * 4) as i64 } }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_bv")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (warps * 8) as i64 } }));
        body.emit(Line::Label("L_w0r".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // All warps reduce the `warps` entries in parallel -> every thread gets `(r_bk, r_bi, f_bv)`.
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_inw", [vreg_op("%r_lane"), imm(warps as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bk", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bi", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
        body.emit(Line::scalar(Alu::MovF32, "%f_bv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::guarded("%p_inw", true, Typed::Bra { target: "L_wld".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_bank"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_bk".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_bi".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (warps * 4) as i64 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_bv".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (warps * 8) as i64 } }));
        body.emit(Line::Label("L_wld".into()));
        let warp_pow2 = warps.checked_next_power_of_two().unwrap_or(32);
        let warp_deltas: Vec<u32> = [16u32, 8, 4, 2, 1]
            .into_iter()
            .filter(|&d| d < warp_pow2)
            .collect();
        emit_warp_argmax_key_idx_val(
            &mut body,
            ("%r_bk", "%r_bi", "%f_bv"),
            ("%r_ok", "%r_oi", "%f_ov"),
            &warp_deltas,
            warp_pow2 < 32,
        );
    }

    // On the uncached global path (`E > 8 * stride`) with softmax renormalization, reload the raw
    // logit for the single winning expert on the thread recording slot `k` (zero work when cached).
    if renormalize_from_logits {
        body.emit(Line::guarded("%p_cached", false, Typed::Bra { target: "L_have_val".into() }));
        if use_warp0_regs {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_tid"), vreg_op("%r_k")]));
            body.emit(Line::guarded("%p_eq", true, Typed::Bra { target: "L_have_val".into() }));
        } else {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
            body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_have_val".into() }));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_bi"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_lti", true, Typed::Bra { target: "L_have_val".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bi"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bv".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::Label("L_have_val".into()));
    }

    // Record chosen slot (Warp-0 registers when `top_k <= 32`, else Thread-0 SMEM + index store).
    if use_warp0_regs {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_tid"), vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_my_idx", [vreg_op("%r_bi"), vreg_op("%r_my_idx"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_my_val", [vreg_op("%f_bv"), vreg_op("%f_my_val"), vreg_op("%p_eq")]));
    } else {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_rec_done".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_k"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_idx_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op("%r_bi")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_cv_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_bv")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::Label("L_rec_done".into()));
    }
    if spec.emit_counts && !use_warp0_regs {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_cnt_done".into() }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_bi"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_lti", true, Typed::Bra { target: "L_cnt_done".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bi"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cnt"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddU32, addr: ins::Addr::from("%rd_ptr"), src: vec![imm(1)] }));
        body.emit(Line::Label("L_cnt_done".into()));
    }

    // Mark winner closed (cached: branchless zero of matching slot's key; uncached: advance frontier).
    body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_mark_g".into() }));
    for i in 0..REG_CACHE {
        let base = i * stride;
        body.emit(Line::scalar(Alu::AddU32, "%r_e", [vreg_op("%r_tid"), imm(base as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_e"), vreg_op("%r_E")]));
        body.emit(Line::guarded("%p_d", true, Typed::Bra { target: "L_mark_done".into() }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_e"), vreg_op("%r_bi")]));
        body.emit(Line::scalar(Alu::SelpU32, &format!("%r_ck{i}"), [imm(0), vreg_op(&format!("%r_ck{i}")), vreg_op("%p_eq")]));
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_mark_done".into() }));
    body.emit(Line::Label("L_mark_g".into()));
    body.emit(Line::scalar(Alu::MovU32, "%r_prev_key", [vreg_op("%r_bk")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_prev_idx", [vreg_op("%r_bi")]));
    body.emit(Line::Label("L_mark_done".into()));
    if !ping_pong && warps > 1 {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_tk".into() }));
    body.emit(Line::Label("L_tke".into()));

    // Pass 5: write chosen indices & weights (Warp-0 parallel renorm + coalesced stores + parallel
    // atomic expert counts for `top_k <= 32`).
    let pass5_exit = if multi_row { "L_row_next" } else { "L_exit" };
    body.emit(Line::Label("L_pass5".into()));
    if use_warp0_regs {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_tid"), imm(32)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: pass5_exit.to_string() }));
        emit_warp_pass5(&mut body, "%r_tid", false);
    } else {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: pass5_exit.to_string() }));
        if renormalize_from_logits {
            body.emit(Line::scalar(Alu::MovF32, "%f_rmax", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_km".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(top_k as u64)]));
            body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_kme".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_cv_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MaxF32, "%f_rmax", [vreg_op("%f_rmax"), vreg_op("%f_v")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_km".into() }));
            body.emit(Line::Label("L_kme".into()));
            body.emit(Line::scalar(Alu::MovF32, "%f_rsum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_ke".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(top_k as u64)]));
            body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_kee".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_cv_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_shifted_exp(&mut body, ex2, "%f_v", "%f_v", "%f_rmax", "%f_v");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), vreg_op("%f_v")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_ke".into() }));
            body.emit(Line::Label("L_kee".into()));
            if !spec.accurate {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv", [vreg_op("%f_rsum")]));
            }
        } else if renormalize_linear {
            body.emit(Line::scalar(Alu::MovF32, "%f_rsum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_ke".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(top_k as u64)]));
            body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_kee".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_cv_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), vreg_op("%f_v")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_ke".into() }));
            body.emit(Line::Label("L_kee".into()));
            if weps != 0.0 {
                body.emit(Line::scalar(Alu::AddF32, "%f_rsum", [vreg_op("%f_rsum"), ins::Operand::Imm(ins::Imm::F32(opts.weight_sum_epsilon_bits))]));
            }
            if wmin != 0.0 {
                body.emit(Line::scalar(Alu::MaxF32, "%f_rsum", [vreg_op("%f_rsum"), ins::Operand::Imm(ins::Imm::F32(opts.weight_sum_min_bits))]));
            }
            if !spec.accurate {
                body.emit(Line::scalar(Alu::RcpFtzF32, "%f_inv", [vreg_op("%f_rsum")]));
            }
        }
        let lanes = results_per_store(top_k, ReductionIoDType::F32);
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::Label("L_kw".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_d", [vreg_op("%r_k"), imm(top_k as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: pass5_exit.to_string() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_cv_base"), vreg_op("%r_soff")]));
        for i in 0..lanes {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_w{i}").into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (4 * i) as i64 } }));
            if spec.renormalize && spec.accurate {
                body.emit(Line::scalar(Alu::DivF32, &format!("%f_w{i}"), [vreg_op(&format!("%f_w{i}")), vreg_op("%f_rsum")]));
            } else if spec.renormalize {
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_w{i}"), [vreg_op(&format!("%f_w{i}")), vreg_op("%f_inv")]));
            }
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_k"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_w_row"), vreg_op("%rd_off")]));
        emit_results_store(&mut body, "%rd_ptr", lanes, ReductionIoDType::F32);
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(lanes as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_kw".into() }));
    }
    if multi_row {
        body.emit(Line::Label("L_row_next".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU32, "%r_rslot", [vreg_op("%r_rslot"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_d", [vreg_op("%r_rslot"), imm(warps as u64)]));
        body.emit(Line::guarded("%p_d", false, Typed::Bra { target: "L_row_loop".into() }));
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut f32_regs = vec![
        "%f_acc", "%f_v", "%f_ok_c", "%f_rmax", "%f_rsum", "%f_inv", "%f_shfl", "%f_wacc",
        "%f_bv", "%f_ov", "%f_my_val",
    ];
    if opts.has_bias {
        f32_regs.push("%f_b");
    }
    if opts.has_bias || warp_grouped {
        f32_regs.push("%f_sel");
    }
    if matches!(opts.score_function, RouterScore::SqrtSoftplus) {
        f32_regs.extend(["%f_sp_t", "%f_sp_c", "%f_sp_a", "%f_sp_m", "%f_sp_lu", "%f_sp_du"]);
    }
    let mut u32_regs = vec![
        "%r_rows", "%r_E", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_bank0",
        "%r_bank1", "%r_bank", "%r_cv_base", "%r_e", "%r_k", "%r_p", "%r_prev_key", "%r_prev_idx",
        "%r_key", "%r_bk", "%r_bi", "%r_ok", "%r_oi", "%r_ok_pos", "%r_ok_neg", "%r_soff",
        "%r_saddr", "%r_my_idx",
    ];
    if has_groups {
        u32_regs.extend(["%r_P", "%r_g", "%r_gend", "%r_gs_base", "%r_gk_base"]);
    }
    if warp_grouped {
        u32_regs.push("%r_gmask");
    }
    if multi_row {
        u32_regs.extend(["%r_row_base", "%r_rslot"]);
        if use_cta_hist {
            u32_regs.push("%r_he");
        }
    }
    let mut u64_regs = vec![
        "%rd_log", "%rd_w", "%rd_idx", "%rd_sc", "%rd_cnt", "%rd_smem_tmp", "%rd_row_off",
        "%rd_k_off", "%rd_log_row", "%rd_sc_row", "%rd_w_row", "%rd_idx_row", "%rd_off", "%rd_ptr",
    ];
    if opts.has_bias {
        u64_regs.push("%rd_bias");
    }
    let mut pred_regs = vec![
        "%p_oob", "%p_d", "%p_pd", "%p_has_prev", "%p_elig", "%p_ok_nan", "%p_ok_sign", "%p_gt",
        "%p_eq", "%p_lti", "%p_lane0", "%p_inw", "%p_t0", "%p_cached",
    ];
    if warp_grouped {
        pred_regs.push("%p_wgrp");
    }
    if multi_row {
        pred_regs.push("%p_row_in");
    }
    if matches!(opts.score_function, RouterScore::SqrtSoftplus) {
        pred_regs.push("%p_sp_lo");
    }

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &f32_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_c", REG_CACHE),
        PtxRegDecl::bank(PtxType::F32, "%f_e", REG_CACHE),
        PtxRegDecl::named(PtxType::F32, &RESULTS[..4]),
        PtxRegDecl::named(PtxType::U32, &u32_regs),
        PtxRegDecl::bank(PtxType::U32, "%r_ck", REG_CACHE),
        PtxRegDecl::named(PtxType::U64, &u64_regs),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::Pred, &pred_regs),
    ];
    if warp_grouped {
        reg_decls.push(PtxRegDecl::bank(PtxType::U32, "%r_gs", opts.expert_groups));
    }

    let group_turns = if has_groups {
        2u64.saturating_mul(u64::from(opts.groups_per_token))
            .saturating_mul(u64::from(opts.expert_groups))
    } else {
        0
    };
    let hist_turns = if use_cta_hist {
        2u64.saturating_mul(u64::from(max_fast_e.div_ceil(stride)))
    } else {
        0
    };
    let row_mult = if multi_row { u64::from(warps) } else { 1 };
    let turns = u64::from(top_k)
        .saturating_add(group_turns)
        .saturating_mul(row_mult)
        .saturating_add(hist_turns);

    finalize_planned_row_kernel_turning(
        Emitter::Router,
        facts,
        planned,
        kernel_name,
        Some("smem_rt".into()),
        reg_decls,
        body,
        turns,
    )
}

/// Emits zero-atomic routed gather kernels (`GatherSum` combine & `GatherDot` route-weight cotangent).
pub fn emit_gather_row_ptx(spec: GatherRowSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_gather_row_ptx_with_facts(spec, facts)
}

/// Hardware-derived launch configuration for `GatherSum` and `GatherDot` shared by
/// `plan_gather_row_inner`, `emit_gather_row_ptx_with_facts`, and `codegen::cost`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatherLaunchConfig {
    pub hoisted_routes: bool,
    pub unrolled_sum: bool,
    pub fused_dot: bool,
    pub direct_routes: bool,
    pub batch_routes: usize,
    pub smem_bytes: u32,
    pub min_cta_per_sm: u32,
    pub max_grid: u32,
    pub live_regs: u32,
}

/// Hardware 256-register/warp (8-register/thread) register allocation granularity shared between
/// row launch occupancy planning and `cost.rs::rows_resident`.
pub(crate) const fn row_alloc_regs_per_thread(live_regs: u32) -> u32 {
    if live_regs == 0 {
        0
    } else {
        live_regs.div_ceil(8) * 8
    }
}

pub(crate) fn gather_row_launch_config(
    spec: GatherRowSpec,
    plan: RowLaunchPlan,
    facts: NvidiaTargetFacts,
) -> GatherLaunchConfig {
    let is_dot = matches!(spec.kind, GatherRowKind::GatherDot);
    let routes = spec.routes;
    let vlen = 16 / spec.io_dtype.element_bytes();
    let target_threads = if is_dot { facts.resident_threads / 2 } else { facts.resident_threads };
    let by_threads = (target_threads / plan.threads_per_block).max(1);

    // Derive register-hoisted & direct-global-table eligibility from hardware register budgets:
    // CTA-uniform table/weight loads keep route pointers in uniform registers on Hopper/Blackwell,
    // and in-place word-by-word unpacking avoids keeping a full `v_vec[8]` live beside `acc_vec`.
    let hoist_base_regs = 24 + vlen + 2 * u32::from(!is_dot && spec.has_initial);
    let hoist_per_route_regs = 2 + u32::from(is_dot || spec.has_weights);
    let route_cost = hoist_per_route_regs + u32::from(is_dot);
    let hoist_live = hoist_base_regs.saturating_add(routes.saturating_mul(route_cost));
    let alloc = facts.block_registers / plan.threads_per_block;
    let resident = plan.threads_per_block.max(facts.resident_threads / 2);
    let hoist_reg_budget = (facts.block_registers / resident).min(facts.thread_registers).min(alloc) & !7;
    let hoist_fits = hoist_live <= hoist_reg_budget;
    let fused_dot = is_dot
        && hoist_fits
        && plan.warps_per_block.saturating_mul(routes).saturating_mul(4)
            <= plan.reduce_scratch_bytes;
    let unrolled_sum = !is_dot && hoist_fits;
    let hoisted_routes = unrolled_sum || fused_dot;
    let direct_routes = hoisted_routes;

    // 4-way batched concurrent `ld.global.v4` (64 B/thread in flight) saturates HBM bandwidth on
    // wide GPUs without spilling; drop to 2-way on very wide blocks or high route counts (`>8`).
    let batch_routes = if !hoisted_routes || routes <= 1 {
        1usize
    } else if (4..=8).contains(&routes) && plan.threads_per_block <= 256 && hoist_reg_budget >= 48 {
        4usize
    } else {
        2usize
    };

    let smem_bytes = if unrolled_sum {
        0
    } else if fused_dot {
        if plan.warps_per_block > 1 {
            plan.reduce_scratch_bytes
        } else {
            0
        }
    } else {
        plan.total_smem_bytes
    };
    let route_regs = if hoisted_routes {
        // On Hopper/Blackwell (`sm >= 90`) wide (`>= 256t`) `GatherSum` launches, CTA-uniform
        // route weights live in uniform registers (`UR`), saving 1 per-thread reg/route; narrow
        // `<= 128t` launches and `GatherDot` keep extra column-loop / per-route dot accumulators,
        // so budget full `hoist_per_route_regs` (+ `routes` for `dot_acc`) to stay zero-spill.
        if !is_dot
            && plan.threads_per_block >= 256
            && matches!(
                facts.family,
                ProductPath::Wgmma
                    | ProductPath::Tcgen05
                    | ProductPath::MmaSync(true)
            )
        {
            routes.saturating_mul(2)
        } else {
            routes
                .saturating_mul(hoist_per_route_regs)
                .saturating_add(if fused_dot { routes } else { 0 })
        }
    } else {
        0
    };
    let live_regs = (32
        + vlen
        + 2 * u32::from(!is_dot && spec.has_initial)
        + route_regs
        + (batch_routes as u32) * 4
        + if hoisted_routes && plan.threads_per_block <= 128 && routes >= 8 { 8 } else { 0 })
        .min(facts.thread_registers);
    let reg_stride = row_alloc_regs_per_thread(live_regs).max(8);
    let by_regs = (facts.block_registers
        / plan.threads_per_block.saturating_mul(reg_stride).max(1))
        .max(1);
    let by_smem = facts.shared_residency(plan.threads_per_block, smem_bytes);
    let min_cta_per_sm = by_threads.min(by_smem).min(by_regs).max(1);
    let max_grid = facts.multiprocessors.saturating_mul(min_cta_per_sm).saturating_mul(4);

    GatherLaunchConfig {
        hoisted_routes,
        unrolled_sum,
        fused_dot,
        direct_routes,
        batch_routes,
        smem_bytes,
        min_cta_per_sm,
        max_grid,
        live_regs,
    }
}

fn plan_gather_row_inner(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, GatherLaunchConfig, PlannedRowKernel), RowSpecError> {
    if matches!(spec.kind, GatherRowKind::GatherDot) && spec.out_dtype != ReductionIoDType::F32 {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let plan = validate_gather_row_spec(spec, facts)?;
    let cfg = gather_row_launch_config(spec, plan, facts);
    let is_dot = matches!(spec.kind, GatherRowKind::GatherDot);
    let routes = spec.routes;
    let smem_bytes = cfg.smem_bytes;

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(spec.out_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_d = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_t = DimConstraint::EqArgDim { arg: 1, dim: 0 };

    let mut params = vec![
        PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_table".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [d_any, DimConstraint::Fixed(routes.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];

    let ret_specs = if is_dot {
        params.push(PtxParam { name: "p_against".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(2));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_t, eq_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        vec![FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(routes.into()), d_any, d_any, d_any], same_dtype_as_arg: None }]
    } else {
        if spec.has_weights {
            params.push(PtxParam { name: "p_weights".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_t, DimConstraint::Fixed(routes.into()), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        }
        if spec.has_initial {
            params.push(PtxParam { name: "p_init".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_t, eq_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: (spec.out_dtype == spec.io_dtype).then_some(0) });
        }
        vec![FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_t, eq_d, d_any, d_any, d_any], same_dtype_as_arg: None }]
    };

    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_src_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    let extent = params.len();
    params.push(PtxParam { name: "p_tokens".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [
            GridDimRule::CeilDivArgDimClamped { arg: 1, dim: 0, div: 1, mul: 1, max: cfg.max_grid },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes,
    });
    let legalize_dtype = row_legalize_dtype(spec.io_dtype, &[spec.out_dtype]);
    let planned = plan_row_kernel(
        spec.target_sm, legalize_dtype, cfg.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )?;
    Ok((plan, cfg, planned))
}

/// Plans a Stage 4 routed gather kernel without emitting PTX or auditing.
pub fn plan_gather_row_with_facts(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_gather_row_inner(spec, facts).map(|(_, _, planned)| planned)
}

pub fn emit_gather_row_ptx_with_facts(
    spec: GatherRowSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, cfg, planned) = plan_gather_row_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let out_elem_bytes = spec.out_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let is_dot = matches!(spec.kind, GatherRowKind::GatherDot);
    let routes = spec.routes;
    let tbl_off = plan.reduce_scratch_bytes;
    let wgt_off = tbl_off + align_up(routes * 4, 16);
    let (hoisted_routes, unrolled_sum, fused_dot, direct_routes) =
        (cfg.hoisted_routes, cfg.unrolled_sum, cfg.fused_dot, cfg.direct_routes);
    let (batch_routes, smem_bytes, min_cta_per_sm, max_grid) =
        (cfg.batch_routes, cfg.smem_bytes, cfg.min_cta_per_sm, cfg.max_grid);

    let out_tag = if !is_dot && spec.out_dtype != spec.io_dtype {
        format!("_to_{}", spec.out_dtype.tag())
    } else {
        String::new()
    };
    let spec_key = format!(
        "rime_rows_{}_{}{}_k{}_w{}_i{}_t{}_m{}_g{}_b{}{}_{}",
        if is_dot { "gather_dot" } else { "gather_sum" },
        spec.io_dtype.tag(),
        out_tag,
        routes,
        u8::from(spec.has_weights),
        u8::from(spec.has_initial),
        stride,
        min_cta_per_sm,
        max_grid,
        batch_routes,
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_{}_{}",
            if is_dot { "gather_dot" } else { "gather_sum" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let vlen = (16 / elem_bytes) as usize;
    let vstride_bytes = u64::from(stride) * 16;
    let vec_align = |elems: usize, bytes: u32| ((elems as u32) * bytes).min(16);
    let acc_vec = ["%f_a0", "%f_a1", "%f_a2", "%f_a3", "%f_a4", "%f_a5", "%f_a6", "%f_a7"];
    let v_vec = ["%f_v0", "%f_v1", "%f_v2", "%f_v3", "%f_v4", "%f_v5", "%f_v6", "%f_v7"];

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(280));
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(&mut body, &[
        ("%rd_src", "p_rows"),
        ("%rd_tbl", "p_table"),
    ]);
    if is_dot {
        emit_load_global_ptr(&mut body, "%rd_ag", "p_against");
    } else {
        if spec.has_weights {
            emit_load_global_ptr(&mut body, "%rd_w", "p_weights");
        }
        if spec.has_initial {
            emit_load_global_ptr(&mut body, "%rd_init", "p_init");
        }
    }
    emit_load_global_ptr(&mut body, "%rd_out", "p_out");
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_src_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_src_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_T".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_tokens".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_cols"), imm(0)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    if smem_bytes > 0 {
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem_tmp", [ins::Operand::Symbol("smem_g".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem_tmp")]));
        if !direct_routes {
            body.emit(Line::scalar(Alu::AddU32, "%r_tbl_base", [vreg_op("%r_smem_base"), imm(tbl_off as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_wgt_base", [vreg_op("%r_smem_base"), imm(wgt_off as u64)]));
        }
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_d_bytes", [vreg_op("%r_cols"), imm(elem_bytes as u64)]));
    if !is_dot {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_d_bytes", [vreg_op("%r_cols"), imm(out_elem_bytes as u64)]));
    }

    // Hoist CTA-uniform 16B vector alignment check ONCE outside the persistent row loop:
    // if base pointers and row byte strides are aligned, every row `t` is aligned.
    body.emit(Line::scalar(Alu::OrB64, "%rd_or_ptrs", [vreg_op("%rd_src"), vreg_op("%rd_d_bytes")]));
    if is_dot {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_ag", 16);
    } else {
        let out_align = vec_align(vlen, out_elem_bytes);
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_out", out_align);
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_out_d_bytes", out_align);
        if spec.has_initial {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_init", out_align);
        }
    }
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_align", [vreg_op("%rd_or_ptrs")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_align", [vreg_op("%r_align"), imm(15)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_vec", [vreg_op("%r_align"), imm(0)]));

    // Persistent grid-stride token loop: eliminates hundreds of thousands of tiny 1-row CTAs.
    body.emit(Line::scalar(Alu::MovU32, "%r_t", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_gstride", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::X))]));
    body.emit(Line::Label("L_row_loop".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_t"), vreg_op("%r_T")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_off", [vreg_op("%r_t"), imm((routes * 4) as u64)]));

    if direct_routes {
        // Direct CTA-uniform global loads of `table[t, 0..routes]` (+ optional `weights[t, 0..routes]`):
        // zero SMEM staging and zero pre-loop `bar.sync 0`.
        body.emit(Line::scalar(Alu::AddU64, "%rd_tbl_row", [vreg_op("%rd_tbl"), vreg_op("%rd_row_off")]));
        if unrolled_sum && spec.has_weights {
            body.emit(Line::scalar(Alu::AddU64, "%rd_w_row", [vreg_op("%rd_w"), vreg_op("%rd_row_off")]));
        }
        for k in 0..routes {
            let k_off = k * 4;
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_idx".into()], addr: ins::Addr { base: vreg_op("%rd_tbl_row"), offset: (k_off) as i64 } }));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_neg", [vreg_op("%r_idx"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_hi", [vreg_op("%r_idx"), vreg_op("%r_src_rows")]));
            body.emit(Line::scalar(Alu::OrPred, &format!("%p_inv{k}"), [vreg_op("%p_neg"), vreg_op("%p_hi")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_idx", [imm(0), vreg_op("%r_idx"), vreg_op(&format!("%p_inv{k}"))]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_idx")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_src{k}"), [vreg_op("%rd_src"), vreg_op("%rd_tmp")]));
            if unrolled_sum && spec.has_weights {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_rw{k}").into()], addr: ins::Addr { base: vreg_op("%rd_w_row"), offset: (k_off) as i64 } }));
            }
        }
    } else {
        // High-route SMEM staging (`routes > 16` or tight scratch).
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_tc_loop".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_inw", [vreg_op("%r_k"), imm(routes as u64)]));
        body.emit(Line::guarded("%p_inw", false, Typed::Bra { target: "L_tc".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_k"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_row_off"), vreg_op("%rd_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tbl"), vreg_op("%rd_ptr")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_idx".into()], addr: ins::Addr::from("%rd_tmp") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tbl_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_idx")], addr: ins::Addr::from("%r_saddr") }));
        if !is_dot && spec.has_weights {
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_w"), vreg_op("%rd_ptr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_w".into()], addr: ins::Addr::from("%rd_tmp") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wgt_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_w")], addr: ins::Addr::from("%r_saddr") }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(stride as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_tc_loop".into() }));
        body.emit(Line::Label("L_tc".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    let emit_load_checked_route_row = |body: &mut ins::PtxBody, skip_lbl: &str| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tbl_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_idx".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_neg", [vreg_op("%r_idx"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_hi", [vreg_op("%r_idx"), vreg_op("%r_src_rows")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_inv", [vreg_op("%p_neg"), vreg_op("%p_hi")]));
        body.emit(Line::guarded("%p_inv", false, Typed::Bra { target: skip_lbl.to_string() }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_idx")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_src_row", [vreg_op("%rd_src"), vreg_op("%rd_tmp")]));
    };

    // Emits a single predicated 128-bit load for route `k` into bank `slot` (`%b_g{slot}_0..3` or `%f_g{slot}_0..3`).
    let emit_batched_v4_load = |body: &mut ins::PtxBody, slot: usize, k: u32| {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr2", [vreg_op(&format!("%rd_src{k}")), vreg_op("%rd_coff")]));
        match spec.io_dtype {
            ReductionIoDType::F32 => {
                body.emit(Line::guarded(&format!("%p_inv{k}"), true, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_g{slot}_0").into(), format!("%f_g{slot}_1").into(), format!("%f_g{slot}_2").into(), format!("%f_g{slot}_3").into()], addr: ins::Addr::from("%rd_ptr2") }));
            }
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                body.emit(Line::guarded(&format!("%p_inv{k}"), true, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![format!("%b_g{slot}_0").into(), format!("%b_g{slot}_1").into(), format!("%b_g{slot}_2").into(), format!("%b_g{slot}_3").into()], addr: ins::Addr::from("%rd_ptr2") }));
            }
        }
    };

    let cvt_16 = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
        Alu::CvtF32Bf16
    } else {
        Alu::CvtF32F16
    };

    if !is_dot {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_out_row_off", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_out_row_off", [vreg_op("%rd_out_row_off"), vreg_op("%rd_out_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_out_row", [vreg_op("%rd_out"), vreg_op("%rd_out_row_off")]));
        if spec.has_initial {
            body.emit(Line::scalar(Alu::AddU64, "%rd_init_row", [vreg_op("%rd_init"), vreg_op("%rd_out_row_off")]));
        }

        // Coalesced 128-bit `v4` full-row loop (`8` BF16/F16 or `4` F32 columns per iteration) in
        // exact `0..routes` order + post-sum `initial` add (bit-exact with scalar fallback).
        body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_gc_init".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_tid"), imm(16)]));
        body.emit(Line::Label("L_gc_vec".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_coff"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_row_next".into() }));
        for &ar in &acc_vec[..vlen] {
            body.emit(Line::scalar(Alu::MovF32, ar, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        if unrolled_sum {
            let mut k0 = 0u32;
            while k0 < routes {
                let b = (routes - k0).min(batch_routes as u32) as usize;
                // Issue all `b` 128-bit loads back-to-back into separate banks for `b`-way HBM MLP.
                for slot in 0..b {
                    emit_batched_v4_load(&mut body, slot, k0 + slot as u32);
                }
                // Unpack & accumulate in exact `k0..k0+b` order (bit-exact with scalar oracle).
                for slot in 0..b {
                    let k = k0 + slot as u32;
                    body.emit(Line::guarded(&format!("%p_inv{k}"), false, Typed::Bra { target: format!("L_gcv_sk_{k}") }));
                    match spec.io_dtype {
                        ReductionIoDType::F32 => {
                            for (w, &ar) in acc_vec.iter().take(4).enumerate() {
                                if spec.has_weights {
                                    body.emit(Line::scalar(Alu::FmaF32, &ar, [vreg_op(&format!("%f_g{slot}_{w}")), vreg_op(&format!("%f_rw{k}")), vreg_op(&ar)]));
                                } else {
                                    body.emit(Line::scalar(Alu::AddF32, &ar, [vreg_op(&ar), vreg_op(&format!("%f_g{slot}_{w}"))]));
                                }
                            }
                        }
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            for (w, &[a0, a1]) in acc_vec.as_chunks::<2>().0.iter().enumerate() {
                                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_g{slot}_{w}").into() }));
                                body.emit(Line::scalar(cvt_16, "%f_v0", [vreg_op("%h0")]));
                                body.emit(Line::scalar(cvt_16, "%f_v1", [vreg_op("%h1")]));
                                if spec.has_weights {
                                    body.emit(Line::scalar(Alu::FmaF32, a0, [vreg_op("%f_v0"), vreg_op(&format!("%f_rw{k}")), vreg_op(a0)]));
                                    body.emit(Line::scalar(Alu::FmaF32, a1, [vreg_op("%f_v1"), vreg_op(&format!("%f_rw{k}")), vreg_op(a1)]));
                                } else {
                                    body.emit(Line::scalar(Alu::AddF32, a0, [vreg_op(a0), vreg_op("%f_v0")]));
                                    body.emit(Line::scalar(Alu::AddF32, a1, [vreg_op(a1), vreg_op("%f_v1")]));
                                }
                            }
                        }
                    }
                    body.emit(Line::Label(format!("L_gcv_sk_{k}")));
                }
                k0 += b as u32;
            }
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_gkv".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_kd", [vreg_op("%r_k"), imm(routes as u64)]));
            body.emit(Line::guarded("%p_kd", false, Typed::Bra { target: "L_gkve".into() }));
            emit_load_checked_route_row(&mut body, "L_gkvn");
            if spec.has_weights {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wgt_base"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_w".into()], addr: ins::Addr::from("%r_saddr") }));
            }
            emit_vec_global_load_matching(
                &mut body, &v_vec[..vlen], "%rd_src_row", "%rd_coff", "%rd_ptr2", spec.io_dtype, spec.io_dtype,
            );
            for (&ar, &vr) in acc_vec[..vlen].iter().zip(&v_vec[..vlen]) {
                if spec.has_weights {
                    body.emit(Line::scalar(Alu::FmaF32, &ar, [vreg_op(&vr), vreg_op("%f_w"), vreg_op(&ar)]));
                } else {
                    body.emit(Line::scalar(Alu::AddF32, &ar, [vreg_op(&ar), vreg_op(&vr)]));
                }
            }
            body.emit(Line::Label("L_gkvn".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_gkv".into() }));
            body.emit(Line::Label("L_gkve".into()));
        }
        if spec.has_initial {
            // Add `initial` after the route sum so large residuals never absorb cancelling route terms
            // and post-sum `gather_sum(...) + initial` fusion stays bit-exact.
            emit_vec_global_load_matching(
                &mut body,
                &v_vec[..vlen],
                "%rd_init_row",
                "%rd_coff",
                "%rd_ptr2",
                spec.io_dtype,
                spec.out_dtype,
            );
            for (&ar, &vr) in acc_vec[..vlen].iter().zip(&v_vec[..vlen]) {
                body.emit(Line::scalar(Alu::AddF32, &ar, [vreg_op(&ar), vreg_op(&vr)]));
            }
        }
        emit_vec_global_store_matching(
            &mut body,
            "%rd_out_row",
            "%rd_coff",
            "%rd_ptr2",
            &acc_vec[..vlen],
            spec.io_dtype,
            spec.out_dtype,
        );
        body.emit(Line::scalar(Alu::AddU64, "%rd_coff", [vreg_op("%rd_coff"), imm(vstride_bytes)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gc_vec".into() }));

        // Scalar fallback for unaligned pointers or non-multiple-of-16B row strides.
        let stride_in_bytes = u64::from(stride) * u64::from(elem_bytes);
        let stride_out_bytes = u64::from(stride) * u64::from(out_elem_bytes);
        body.emit(Line::Label("L_gc_init".into()));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_tid"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_out_coff", [vreg_op("%r_tid"), imm(out_elem_bytes as u64)]));
        body.emit(Line::Label("L_gc".into()));
        body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_coff"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_row_next".into() }));
        body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        if unrolled_sum {
            for k in 0..routes {
                body.emit(Line::guarded(&format!("%p_inv{k}"), false, Typed::Bra { target: format!("L_gcs_sk_{k}") }));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_src{k}")), vreg_op("%rd_coff")]));
                emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
                if spec.has_weights {
                    body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_v"), vreg_op(&format!("%f_rw{k}")), vreg_op("%f_acc")]));
                } else {
                    body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_v")]));
                }
                body.emit(Line::Label(format!("L_gcs_sk_{k}")));
            }
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_gk".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_kd", [vreg_op("%r_k"), imm(routes as u64)]));
            body.emit(Line::guarded("%p_kd", false, Typed::Bra { target: "L_gke".into() }));
            emit_load_checked_route_row(&mut body, "L_gkn");
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_src_row"), vreg_op("%rd_coff")]));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            if spec.has_weights {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wgt_base"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_w".into()], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_v"), vreg_op("%f_w"), vreg_op("%f_acc")]));
            } else {
                body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_v")]));
            }
            body.emit(Line::Label("L_gkn".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_gk".into() }));
            body.emit(Line::Label("L_gke".into()));
        }
        if spec.has_initial {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_init_row"), vreg_op("%rd_out_coff")]));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.out_dtype);
            body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_v")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_out_coff")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.out_dtype);
        body.emit(Line::scalar(Alu::AddU64, "%rd_coff", [vreg_op("%rd_coff"), imm(stride_in_bytes)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_out_coff", [vreg_op("%rd_out_coff"), imm(stride_out_bytes)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_gc".into() }));
    } else {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ag_row", [vreg_op("%r_t")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_ag_row", [vreg_op("%rd_ag_row"), vreg_op("%rd_d_bytes")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ag_row", [vreg_op("%rd_ag"), vreg_op("%rd_ag_row")]));
        let emit_dot_scalar_chunks =
            |body: &mut ins::PtxBody, emit_elem: &mut dyn FnMut(&mut Vec<String>)| {
                body.emit(Line::Label("L_dc".into()));
                body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_coff"), vreg_op("%rd_d_bytes")]));
                body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_dce".into() }));
                body.emit(Line::scalar(Alu::AddU64, "%rd_chunk_end", [vreg_op("%rd_coff"), imm(16)]));
                body.emit(Line::scalar(Alu::MovU64, "%rd_eoff", [vreg_op("%rd_coff")]));
                body.emit(Line::Label("L_dc_e".into()));
                body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_eoff"), vreg_op("%rd_d_bytes")]));
                body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_dce".into() }));
                body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_eoff"), vreg_op("%rd_chunk_end")]));
                body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_dc_next".into() }));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ag_row"), vreg_op("%rd_eoff")]));
                emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr", spec.io_dtype);
                emit_elem(body);
                body.emit(Line::scalar(Alu::AddU64, "%rd_eoff", [vreg_op("%rd_eoff"), imm(elem_bytes as u64)]));
                body.emit(Line::instruction(Typed::Bra { target: "L_dc_e".into() }));
                body.emit(Line::Label("L_dc_next".into()));
                body.emit(Line::scalar(Alu::AddU64, "%rd_coff", [vreg_op("%rd_coff"), imm(vstride_bytes)]));
                body.emit(Line::instruction(Typed::Bra { target: "L_dc".into() }));
                body.emit(Line::Label("L_dce".into()));
            };
        let load_dot_vec = |body: &mut ins::PtxBody, dsts: &[&str], base: &str| {
            emit_vec_global_load_matching(body, dsts, base, "%rd_coff", "%rd_ptr2", spec.io_dtype, spec.io_dtype);
        };
        if fused_dot {
            for k in 0..routes {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_acc{k}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_tid"), imm(16)]));
            body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_dc".into() }));
            body.emit(Line::Label("L_dc_vec".into()));
            body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_coff"), vreg_op("%rd_d_bytes")]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_dce".into() }));
            load_dot_vec(&mut body, &acc_vec[..vlen], "%rd_ag_row");
            let mut k0 = 0u32;
            while k0 < routes {
                let b = (routes - k0).min(batch_routes as u32) as usize;
                for slot in 0..b {
                    emit_batched_v4_load(&mut body, slot, k0 + slot as u32);
                }
                for slot in 0..b {
                    let k = k0 + slot as u32;
                    body.emit(Line::guarded(&format!("%p_inv{k}"), false, Typed::Bra { target: format!("L_dcv_sk_{k}") }));
                    match spec.io_dtype {
                        ReductionIoDType::F32 => {
                            for (w, &av) in acc_vec.iter().take(4).enumerate() {
                                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_acc{k}"), [vreg_op(&format!("%f_g{slot}_{w}")), vreg_op(&av), vreg_op(&format!("%f_acc{k}"))]));
                            }
                        }
                        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                            for (w, &[a0, a1]) in acc_vec.as_chunks::<2>().0.iter().enumerate() {
                                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_g{slot}_{w}").into() }));
                                body.emit(Line::scalar(cvt_16, "%f_v0", [vreg_op("%h0")]));
                                body.emit(Line::scalar(cvt_16, "%f_v1", [vreg_op("%h1")]));
                                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_acc{k}"), [vreg_op("%f_v0"), vreg_op(&a0), vreg_op(&format!("%f_acc{k}"))]));
                                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_acc{k}"), [vreg_op("%f_v1"), vreg_op(&a1), vreg_op(&format!("%f_acc{k}"))]));
                            }
                        }
                    }
                    body.emit(Line::Label(format!("L_dcv_sk_{k}")));
                }
                k0 += b as u32;
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_coff", [vreg_op("%rd_coff"), imm(vstride_bytes)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_dc_vec".into() }));

            emit_dot_scalar_chunks(&mut body, &mut |body: &mut ins::PtxBody| {
                for k in 0..routes {
                    body.emit(Line::guarded(&format!("%p_inv{k}"), false, Typed::Bra { target: format!("L_dc_sk_{k}") }));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_src{k}")), vreg_op("%rd_eoff")]));
                    emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_acc{k}"), [vreg_op("%f_v"), vreg_op("%f_w"), vreg_op(&format!("%f_acc{k}"))]));
                    body.emit(Line::Label(format!("L_dc_sk_{k}")));
                }
            });

            let warps = plan.warps_per_block;
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]));
            for k in 0..routes {
                emit_warp_reduce_f32(&mut body, &format!("%f_acc{k}"), &format!("%f_acc{k}"), ReduceOp::Sum);
                if warps > 1 {
                    body.emit(Line::guarded("%p_lane0", true, Typed::Bra { target: format!("L_wred_{k}") }));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_acc{k}"))], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (k * warps * 4) as i64 } }));
                    body.emit(Line::Label(format!("L_wred_{k}")));
                }
            }
            if warps > 1 {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_t0", [vreg_op("%r_tid"), imm(routes as u64)]));
            body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_row_next".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_t"), imm((routes * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_out"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_eoff", [vreg_op("%r_tid"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_eoff")]));
            if warps > 1 {
                body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_tid"), imm((warps * 4) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
                body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                for w in 0..warps {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (w * 4) as i64 } }));
                    body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_v")]));
                }
            } else {
                body.emit(Line::scalar(Alu::MovF32, "%f_sum", [vreg_op("%f_acc0")]));
                for k in 1..routes {
                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_tid"), imm(k as u64)]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_sum", [vreg_op(&format!("%f_acc{k}")), vreg_op("%f_sum"), vreg_op("%p_lane0")]));
                }
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%rd_tmp") }));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_dk".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_kd", [vreg_op("%r_k"), imm(routes as u64)]));
            body.emit(Line::guarded("%p_kd", false, Typed::Bra { target: "L_dke".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tbl_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_idx".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_neg", [vreg_op("%r_idx"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_hi", [vreg_op("%r_idx"), vreg_op("%r_src_rows")]));
            body.emit(Line::scalar(Alu::OrPred, "%p_inv", [vreg_op("%p_neg"), vreg_op("%p_hi")]));
            body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::guarded("%p_inv", true, Typed::Bra { target: "L_dk_sum".into() }));
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            body.emit(Line::instruction(Typed::Bra { target: "L_dk_store".into() }));
            body.emit(Line::Label("L_dk_sum".into()));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_idx")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_tmp", [vreg_op("%rd_tmp"), vreg_op("%rd_d_bytes")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_src_row", [vreg_op("%rd_src"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_coff", [vreg_op("%r_tid"), imm(16)]));
            body.emit(Line::guarded("%p_vec", true, Typed::Bra { target: "L_dc".into() }));
            body.emit(Line::Label("L_dc_vec".into()));
            body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_coff"), vreg_op("%rd_d_bytes")]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_dce".into() }));
            load_dot_vec(&mut body, &v_vec[..vlen], "%rd_src_row");
            load_dot_vec(&mut body, &acc_vec[..vlen], "%rd_ag_row");
            for (&vr, &ag_r) in v_vec[..vlen].iter().zip(&acc_vec[..vlen]) {
                body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op(&vr), vreg_op(&ag_r), vreg_op("%f_acc")]));
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_coff", [vreg_op("%rd_coff"), imm(vstride_bytes)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_dc_vec".into() }));
            emit_dot_scalar_chunks(&mut body, &mut |body: &mut ins::PtxBody| {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_src_row"), vreg_op("%rd_eoff")]));
                emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
                body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_v"), vreg_op("%f_w"), vreg_op("%f_acc")]));
            });
            emit_block_reduce_f32(&mut body, "%f_acc", "%f_sum", ReduceOp::Sum, plan.warps_per_block, 0, "gd_sum");
            if plan.warps_per_block == 1 {
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }
            body.emit(Line::Label("L_dk_store".into()));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
            body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_dkn".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tbl_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_sum")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::Label("L_dkn".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_dk".into() }));
            body.emit(Line::Label("L_dke".into()));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
            body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_row_next".into() }));

            let lanes = results_per_store(routes, ReductionIoDType::F32);
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_t"), imm((routes * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_out"), vreg_op("%rd_tmp")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
            body.emit(Line::Label("L_dw".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_kd", [vreg_op("%r_k"), imm(routes as u64)]));
            body.emit(Line::guarded("%p_kd", false, Typed::Bra { target: "L_row_next".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_k"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tbl_base"), vreg_op("%r_soff")]));
            for i in 0..lanes {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_w{i}").into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (4 * i) as i64 } }));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ptr", [vreg_op("%r_k"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tmp"), vreg_op("%rd_ptr")]));
            emit_results_store(&mut body, "%rd_ptr", lanes, ReductionIoDType::F32);
            body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(lanes as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_dw".into() }));
        }
    }

    body.emit(Line::Label("L_row_next".into()));
    if smem_bytes > 0 {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    // Check `remaining <= gstride` before advancing so `%r_t` can never wrap past `u32::MAX`.
    body.emit(Line::scalar(Alu::SubU32, "%r_idx", [vreg_op("%r_T"), vreg_op("%r_t")]));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_oob", [vreg_op("%r_idx"), vreg_op("%r_gstride")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), vreg_op("%r_gstride")]));
    body.emit(Line::instruction(Typed::Bra { target: "L_row_loop".into() }));

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_acc", "%f_v", "%f_w", "%f_sum", "%f_shfl", "%f_wacc"]),
        PtxRegDecl::named(PtxType::F32, &RESULTS[..4]),
        PtxRegDecl::named(PtxType::F32, &acc_vec[..vlen]),
        PtxRegDecl::named(PtxType::F32, &v_vec[..vlen]),
        PtxRegDecl::named(PtxType::U32, &["%r_src_rows", "%r_T", "%r_cols", "%r_t", "%r_gstride", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_tbl_base", "%r_wgt_base", "%r_soff", "%r_saddr", "%r_idx", "%r_k", "%r_cvt", "%r_align"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_src", "%rd_tbl", "%rd_tbl_row", "%rd_ag", "%rd_w", "%rd_w_row", "%rd_init", "%rd_out", "%rd_smem_tmp", "%rd_d_bytes", "%rd_out_d_bytes", "%rd_row_off", "%rd_out_row_off", "%rd_out_row", "%rd_init_row", "%rd_ag_row", "%rd_src_row", "%rd_coff", "%rd_out_coff", "%rd_chunk_end", "%rd_eoff", "%rd_tmp", "%rd_ptr", "%rd_ptr2", "%rd_or_ptrs"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_kd", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_neg", "%p_hi", "%p_inv", "%p_vec"]),
    ];
    if hoisted_routes {
        reg_decls.push(PtxRegDecl::bank(PtxType::U64, "%rd_src", routes));
        reg_decls.push(PtxRegDecl::bank(PtxType::Pred, "%p_inv", routes));
        for slot in 0..batch_routes {
            match spec.io_dtype {
                ReductionIoDType::F32 => {
                    reg_decls.push(PtxRegDecl::bank(PtxType::F32, format!("%f_g{slot}_"), 4));
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    reg_decls.push(PtxRegDecl::bank(PtxType::B32, format!("%b_g{slot}_"), 4));
                }
            }
        }
    }
    if unrolled_sum && spec.has_weights {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rw", routes));
    }
    if fused_dot {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_acc", routes));
    }

    finalize_planned_row_kernel_turning(
        Emitter::GatherRow,
        facts,
        planned,
        kernel_name,
        (smem_bytes > 0).then(|| "smem_g".into()),
        reg_decls,
        body,
        0,
    )
}
