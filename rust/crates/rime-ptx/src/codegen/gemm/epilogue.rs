//! Shared Stage 4 GEMM epilogue, row-major tile staging, and planar-snake L2 tile-swizzle PTX
//! emitters.
//!
//! Strictly DRY with `rows::primitives`: shares scalar global load/store, SiLU activation,
//! MXFP8/NVFP4 scale derivation, and Blackwell 128×4 scale-tile addressing so dense, persistent,
//! and grouped GEMMs use one audited implementation across `sm_80`..`sm_120a`.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, dtype_bit,
};
use crate::codegen::cute::{
    self, CopyAtom, MmaAtom, MmaSyncScale, Tcgen05Kind, TmaClusterMode, TmaCopyMode,
};
use crate::codegen::hooks::emit::{Site, defect, emit};
use crate::codegen::hooks::{Binary, Builder, Dtype, HookError, Index, Program, Unary};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmLaunchPlan, GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmReads,
};
use crate::codegen::gemm::grouped::emit_scattered_row;
use crate::codegen::gemm::hooked::{Declared, Element, Hooked, Hooks, epilogue_element};
use crate::codegen::gemm::persistent::{
    HopperTmaEpilogue, emit_gated_rows, emit_hopper_smem_store_subtile, emit_wg_bar_sync,
};
use crate::codegen::ir::{
    MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType, SwizzleMode,
};
use crate::codegen::legalize::{
    IsaRequest, LegalizedIsaPlan, ProductPath, NvidiaTargetFacts,
    legalize_nvidia_request_with_facts,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::block_scales::emit_place;
use crate::codegen::rows::primitives::{
    emit_gate_act_f32, emit_mxfp8_scale_from_peak, emit_nvfp4_accurate_quotient_peak_entry,
    emit_nvfp4_accurate_scale_from_peak, emit_nvfp4_accurate_scale_lane,
    emit_nvfp4_scale_from_peak, emit_round_to_io_f32, emit_scalar_load_to_f32,
    emit_scalar_store_from_f32,
};
use crate::codegen::tma::{BufferDType, check_tma_swizzle_row, emit_tma_swizzle, tma_atom_bytes};

pub(crate) use crate::codegen::cute::schedule::builder::{
    KernelAbiBuilder as GemmAbiBuilder, buf_spec as gemm_buf, buf_spec_1d as gemm_buf_1d,
    buf_spec_2d as gemm_buf_2d, buf_spec_3d as gemm_buf_3d, emit_kbytes_from_k,
    emit_load_global_ptr, emit_load_global_ptrs, emit_load_tma_map, emit_load_tma_or_ptr,
    emit_load_u32_params, emit_mbar_spin_wait, emit_pdl_barrier_exit, emit_stage_advance_parity,
};

impl GemmAbiBuilder {
    pub(crate) fn push_epilogue_scales(
        &mut self,
        scales: GemmEpilogueScales,
        b_col_spec: FormalBufferSpec,
        include_out_tscale_buf: bool,
    ) {
        let f32_scalar = gemm_buf_1d(dtype_bit(BufferDType::F32), DimConstraint::Fixed(1));
        if scales.has_a_tensor_scale {
            self.push_device_arg("p_a_tscale", f32_scalar);
        }
        if scales.has_b_tensor_scale {
            self.push_device_arg("p_b_tscale", f32_scalar);
        }
        if scales.has_b_column_scales {
            self.push_device_arg("p_b_col_scales", b_col_spec);
        }
        if include_out_tscale_buf && scales.has_out_tensor_scale_buf {
            self.push_device_arg("p_out_tscale_buf", f32_scalar);
        }
    }

    pub(crate) fn declared(&mut self) -> Declared<'_> {
        Declared {
            params: &mut self.params,
            param_roles: &mut self.param_roles,
            scalar_rules: &mut self.scalar_rules,
            arg_specs: &mut self.arg_specs,
            ret_specs: &mut self.ret_specs,
        }
    }
}

pub(crate) fn emit_gmm_group_f32_row_ptr(
    body: &mut ins::PtxBody,
    group_reg: &str,
    width_reg: &str,
    base_all: &str,
    dst: &str,
) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(group_reg), vreg_op(width_reg)]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(base_all), vreg_op("%rd_ep_off")]));
}

pub(crate) fn emit_gmm_group_strided_ptr(
    body: &mut ins::PtxBody,
    group_reg: &str,
    stride_reg: &str,
    base_reg: &str,
    dst: &str,
) {
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op(group_reg)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op(stride_reg)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(base_reg), vreg_op("%rd_ep_off")]));
}

/// Builds the auxiliary non-MMA `IsaRequest` shared by dense, TGMM, and batched split-K finish
/// kernels.
pub(crate) fn gemm_finish_aux_isa_req(
    target_sm: TargetSm,
    mma_dtype: MmaDType,
    threads_per_block: u32,
) -> IsaRequest {
    IsaRequest {
        target_sm, mma_dtype, tile_m: 16, tile_n: 8, tile_k: 16, stages: 1,
        smem_bytes: 0, tmem_columns: 0, threads_per_block, cluster_ctas: 1,
        allow_nonportable_cluster: false, uses_tma: false, uses_mma: false,
        uses_cta_group_2: false, uses_clc: false, uses_pdl: false,
    }
}

/// Optional device-buffer epilogue scale operands (for traced delayed-scaling NVFP4/MXFP8
/// training and joined per-column banks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GemmEpilogueScales {
    /// Multiply FP32 accumulator by device scalar `a_tensor_scale: F32[1]` before bias/activation.
    pub has_a_tensor_scale: bool,
    /// Multiply FP32 accumulator by device scalar `b_tensor_scale: F32[1]` before bias/activation.
    pub has_b_tensor_scale: bool,
    /// Multiply FP32 accumulator by `b_column_scales: F32[N]` (dense) or `F32[G, N]` (grouped)
    /// before bias/activation (for packed SwiGLU/GeGLU, gate uses `col` and up uses `N_out + col`).
    pub has_b_column_scales: bool,
    /// Read NVFP4 output quantization tensor scale from device buffer `out_tensor_scale_buf: F32[1]`
    /// instead of static scalar parameter `p_out_tscale`.
    pub has_out_tensor_scale_buf: bool,
}

impl GemmEpilogueScales {
    pub const fn has_tensor_scale(self) -> bool {
        self.has_a_tensor_scale || self.has_b_tensor_scale
    }

    pub const fn has_input_scales(self) -> bool {
        self.has_tensor_scale() || self.has_b_column_scales
    }

    pub const fn any(self) -> bool {
        self.has_input_scales() || self.has_out_tensor_scale_buf
    }

    pub const fn to_mask(self) -> u8 {
        (self.has_a_tensor_scale as u8)
            | ((self.has_b_tensor_scale as u8) << 1)
            | ((self.has_b_column_scales as u8) << 2)
            | ((self.has_out_tensor_scale_buf as u8) << 3)
    }

    pub const fn from_mask(mask: u8) -> Option<Self> {
        if (mask & !0x0F) != 0 {
            return None;
        }
        Some(Self {
            has_a_tensor_scale: (mask & 1) != 0,
            has_b_tensor_scale: (mask & 2) != 0,
            has_b_column_scales: (mask & 4) != 0,
            has_out_tensor_scale_buf: (mask & 8) != 0,
        })
    }
}

/// Loads optional device-buffer epilogue tensor/column scale pointers and scalar products once at
/// kernel entry: `%f_ab_ts` (`a_ts * b_ts`), `%rd_b_col_s` (dense) / `%rd_b_col_all` (grouped),
/// and `%f_otscale` (when `has_out_tensor_scale_buf` replaces static scalar `p_out_tscale`).
pub fn emit_load_epilogue_scales(
    body: &mut ins::PtxBody,
    scales: GemmEpilogueScales,
    grouped: bool,
) {
    let mut loaded = false;
    for (present, param) in [(scales.has_a_tensor_scale, "p_a_tscale"), (scales.has_b_tensor_scale, "p_b_tscale")] {
        if present {
            let dst = if loaded { "%f_ep_tmp" } else { "%f_ab_ts" };
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ep_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ep_ptr", [vreg_op("%rd_ep_ptr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![dst.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            if loaded {
                body.emit(Line::scalar(Alu::MulF32, "%f_ab_ts", [vreg_op("%f_ab_ts"), vreg_op("%f_ep_tmp")]));
            }
            loaded = true;
        }
    }
    if scales.has_b_column_scales {
        let reg = if grouped { "%rd_b_col_all" } else { "%rd_b_col_s" };
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol("p_b_col_scales".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
    }
    if scales.has_out_tensor_scale_buf {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ep_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_tscale_buf".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ep_ptr", [vreg_op("%rd_ep_ptr")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_otscale".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
    }
}

/// Applies optional traced `a_tensor_scale * b_tensor_scale` (`%f_ab_ts`) and `b_column_scales[col]`
/// to FP32 register `val_f32` BEFORE bias, activation, residual, accumulate, or output cast.
/// Caller guarantees `col_u32 < N` when `b_col_ptr` is `Some`.
pub fn emit_apply_epilogue_input_scales_f32(
    body: &mut ins::PtxBody,
    val_f32: &str,
    col_u32: &str,
    scales: GemmEpilogueScales,
    b_col_ptr: Option<&str>,
) {
    if scales.has_tensor_scale() {
        body.emit(Line::scalar(Alu::MulF32, val_f32, [vreg_op(val_f32), vreg_op("%f_ab_ts")]));
    }
    if let Some(cptr) = b_col_ptr.filter(|_| scales.has_b_column_scales) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(col_u32), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(&cptr), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::scalar(Alu::MulF32, val_f32, [vreg_op(val_f32), vreg_op("%f_ep_tmp")]));
    }
}

/// Applies optional traced tensor/column scales to a packed SwiGLU/GeGLU `(gate, up)` pair
/// (`gate` at `col_u32`, `up` at `col_u32 + ldo_u32`) BEFORE activation.
/// Caller guarantees `col_u32 < ldo_u32` (so `col_u32 + ldo_u32 < N`) when `b_col_ptr` is `Some`.
#[allow(clippy::too_many_arguments)]
pub fn emit_apply_gated_input_scales_f32(
    body: &mut ins::PtxBody,
    gate_f32: &str,
    up_f32: &str,
    col_u32: &str,
    ldo_u32: &str,
    scales: GemmEpilogueScales,
    b_col_ptr: Option<&str>,
) {
    emit_apply_epilogue_input_scales_f32(body, gate_f32, col_u32, scales, b_col_ptr);
    if scales.has_tensor_scale() {
        body.emit(Line::scalar(Alu::MulF32, up_f32, [vreg_op(up_f32), vreg_op("%f_ab_ts")]));
    }
    if let Some(cptr) = b_col_ptr.filter(|_| scales.has_b_column_scales) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(col_u32), imm(4)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_ptr", [vreg_op(ldo_u32), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(&cptr), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::scalar(Alu::MulF32, up_f32, [vreg_op(up_f32), vreg_op("%f_ep_tmp")]));
    }
}

/// Returns whether `round_pre_act` is valid for `(epilogue, output_dtype)` on dense/grouped GEMM:
/// rounding gate & up to the output dtype before activation applies to packed gated epilogues
/// (`SwigluPacked`/`GegluPacked`) with standard floating output dtypes (`F32`/`Bf16`/`F16`).
pub const fn validate_gemm_round_pre_act(
    epilogue: GemmEpilogue,
    output_dtype: GemmOutputDType,
    round_pre_act: bool,
) -> bool {
    !round_pre_act
        || (epilogue.is_gated_packed()
            && matches!(
                output_dtype,
                GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16
            ))
}

/// Optionally rounds `gate_reg` and `up_reg` to `output_dtype` (`round_pre_act`), then emits
/// `silu(gate) * up` (`SwigluPacked`) or `gelu(gate) * up` (`GegluPacked`) into `dst_reg`.
/// Uses `%f_ep_tmp` as intermediate scratch; `dst_reg` may alias `gate_reg` or `%f_ep_tmp`.
#[allow(clippy::too_many_arguments)]
pub fn emit_gated_pair_f32(
    body: &mut ins::PtxBody,
    epilogue: GemmEpilogue,
    output_dtype: GemmOutputDType,
    gate_reg: &str,
    up_reg: &str,
    dst_reg: &str,
    round_pre_act: bool,
    accurate: bool,
) {
    let round_io = if round_pre_act {
        match output_dtype {
            GemmOutputDType::Bf16 => Some(ReductionIoDType::Bf16),
            GemmOutputDType::F16 => Some(ReductionIoDType::F16),
            _ => None,
        }
    } else {
        None
    };
    if let Some(io) = round_io {
        emit_round_to_io_f32(body, gate_reg, io);
        emit_round_to_io_f32(body, up_reg, io);
    }
    match epilogue {
        GemmEpilogue::GegluPacked => emit_gelu_f32(body, gate_reg, "%f_ep_tmp", None, accurate),
        _ => emit_gate_act_f32(body, gate_reg, "%f_ep_tmp", None, GateActivation::Silu, accurate),
    }
    if let Some(io) = round_io {
        emit_round_to_io_f32(body, "%f_ep_tmp", io);
    }
    body.emit(Line::scalar(Alu::MulF32, dst_reg, [vreg_op("%f_ep_tmp"), vreg_op(up_reg)]));
}

/// Number of 4-column `tcgen05.st.x4` B-scale chunks required for `tile_n` (`1` for `<= 128`, `2` for `129..=256`).
pub const fn tcgen05_sfb_panel_chunks(tile_n: u32) -> u32 {
    if tile_n > 128 { 2 } else { 1 }
}

/// Emits Blackwell `tcgen05` unit-scale TMEM panel initialization (`[sfa]` 4 cols + `[sfb]`
/// `4 * tcgen05_sfb_panel_chunks(tile_n)` cols) shared across `gemm::mod` and `gemm::persistent`.
/// Ends the block's generic loads (`ldmatrix`, `ld.shared`) of a slot. Before TMA refills it each reader also
/// fences them towards the async proxy: a barrier alone does not order the two proxies (PTX ISA §8.6).
pub(crate) use crate::codegen::cute::sync::emit_slot_release;

/// Orders every warp's finished tensor-memory loads and stores before any warp's later tensor-memory
/// instructions, across both CTAs of a pair (PTX ISA §9.7.18.6.4.4).
pub(crate) fn emit_tmem_barrier(body: &mut ins::PtxBody, cta_group: u32) {
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
    if cta_group == 2 {
        cute::emit_cluster_barrier(body);
    } else {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
}

/// Read the two offsets bounding a routed group and clip both to the output.
pub(super) fn emit_clamped_group_bounds(body: &mut impl ins::EmitPtx, grp_reg: &str) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(grp_reg), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_off"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_gstart".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_gend".into()], addr: ins::Addr { base: vreg_op("%rd_ep_ptr"), offset: 4 } }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_empty", [vreg_op("%r_gstart"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_gstart", [imm(0), vreg_op("%r_gstart"), vreg_op("%p_empty")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_empty", [vreg_op("%r_gend"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_gend", [imm(0), vreg_op("%r_gend"), vreg_op("%p_empty")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_gstart", [vreg_op("%r_gstart"), vreg_op("%r_M_out")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_gend", [vreg_op("%r_gend"), vreg_op("%r_M_out")]));
}

pub(super) fn scale_column(body: &mut impl ins::EmitPtx, index: u32, atoms: u32, gated: bool) {
    let up = gated && index >= atoms / 2;
    let sub = if up { index - atoms / 2 } else { index };
    body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase_tile"), vreg_op("%r_grp")]));
    if sub != 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm((sub * 8).into())]));
    }
    if up {
        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_N")]));
}

/// Emits alignment-safe and bounds-safe loading of `n_bytes` (`1..=4`) scale bytes into `dst_b32`,
/// substituting `unit_byte` for any out-of-bounds row or K-block.
///
/// Supports both:
/// - `input_tiled_scales == false`: linear `[rows, kblks]` row-major layout;
/// - `input_tiled_scales == true`: Blackwell `tcgen05` 128×4 tiled layout
///   `[ceil(rows / 128), ceil(kblks / 4), 32, 16]` matching `mosaic_sm100.scale_tile_place`:
///   `tile = (row / 128) * ceil(kblks / 4) + (kblk / 4)`,
///   `byte_off = ((tile * 32 + (row % 32)) * 16) + ((row / 32) % 4) * 4 + (kblk % 4)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_load_block_scale_word(
    body: &mut ins::PtxBody,
    ptr_reg: &str,
    row_reg: &str,
    row_ok_pred: &str,
    kblk_reg: &str,
    kblks_reg: &str,
    kblk_bounds: Option<(&str, &str)>,
    n_bytes: u32,
    fast_u32_aligned: bool,
    input_tiled_scales: bool,
    unit_byte: u8,
    dst_b32: &str,
    tag: &str,
) {
    debug_assert_ne!(row_reg, "%r_tmp");
    debug_assert_ne!(kblk_reg, "%r_tmp");
    let ub = unit_byte as u32;
    let unit_word = u32::from_ne_bytes([unit_byte; 4]);
    let allow_fast_u32 = fast_u32_aligned && n_bytes == 4 && kblk_bounds.is_none();
    let emit_fast_k_guard = |body: &mut ins::PtxBody, slow_lbl: &str| {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_kb_ok", [vreg_op(kblk_reg), vreg_op(kblks_reg)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_sb_u", [vreg_op(kblks_reg), vreg_op(kblk_reg)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_k_in", [vreg_op("%r_sb_u"), imm(4)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_k_in")]));
        body.emit(Line::guarded("%p_kb_ok", true, Typed::Bra { target: slow_lbl.to_string() }));
    };
    body.emit(Line::scalar(Alu::MovB32, dst_b32, [ins::Operand::Imm(ins::Imm::Hex(unit_word.into()))]));
    body.emit(Line::guarded(row_ok_pred, true, Typed::Bra { target: format!("L_BS_{tag}_END") }));
    if allow_fast_u32 {
        emit_fast_k_guard(body, &format!("L_BS_{tag}_SCAL"));
        if input_tiled_scales {
            emit_place(body, "%rd_ep_off", (row_reg, kblk_reg, kblks_reg), ["%r_sb_acc", "%r_sb_u"], "%rd_ep_ptr");
        } else {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_reg), vreg_op(kblks_reg)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(kblk_reg)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(ptr_reg), vreg_op("%rd_ep_off")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_sb_u", [vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sb_u", [vreg_op("%r_sb_u"), imm(3)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_kb_ok", [vreg_op("%r_sb_u"), imm(0)]));
        body.emit(Line::guarded("%p_kb_ok", false, Typed::Bra { target: format!("L_BS_{tag}_SCAL") }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![dst_b32.into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_BS_{tag}_END") }));
        body.emit(Line::Label(format!("L_BS_{tag}_SCAL")));
    }
    if !input_tiled_scales {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_reg), vreg_op(kblks_reg)]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_sb_acc", [imm(0)]));
    for j in 0..4u32 {
        if j < n_bytes {
            body.emit(Line::scalar(Alu::AddU32, "%r_sb_k", [vreg_op(kblk_reg), imm(j.into())]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_kb_ok", [vreg_op("%r_sb_k"), vreg_op(kblks_reg)]));
            if let Some((kb_lo, kb_hi)) = kblk_bounds {
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_k_in", [vreg_op("%r_sb_k"), vreg_op(&kb_lo)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_k_in")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_sb_k"), vreg_op(&kb_hi)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_k_in")]));
            }
            body.emit(Line::scalar(Alu::MovU32, "%r_sb_u", [imm(ub.into())]));
            body.emit(Line::guarded("%p_kb_ok", true, Typed::Bra { target: format!("L_BS_{tag}_{j}") }));
            if input_tiled_scales {
                emit_place(body, "%rd_ep_off", (row_reg, "%r_sb_k", kblks_reg), ["%r_tmp", "%r_sb_u"], "%rd_ep_ptr");
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(ptr_reg), vreg_op("%rd_ep_off")]));
            } else {
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_sb_k")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(ptr_reg), vreg_op("%rd_ep_ptr")]));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_sb_u".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::Label(format!("L_BS_{tag}_{j}")));
            if j > 0 {
                body.emit(Line::scalar(Alu::ShlB32, "%r_sb_u", [vreg_op("%r_sb_u"), imm((j * 8) as u64)]));
            }
            body.emit(Line::scalar(Alu::OrB32, "%r_sb_acc", [vreg_op("%r_sb_acc"), vreg_op("%r_sb_u")]));
        } else {
            body.emit(Line::scalar(Alu::OrB32, "%r_sb_acc", [vreg_op("%r_sb_acc"), imm((ub << (j * 8)).into())]));
        }
    }
    body.emit(Line::scalar(Alu::MovB32, dst_b32, [vreg_op("%r_sb_acc")]));
    body.emit(Line::Label(format!("L_BS_{tag}_END")));
}

/// Stages one 512-byte `[32, 16]` A-scale panel (`[dst_smem .. +512)`) and `sfb_chunks` 512-byte
/// B-scale panels (`[dst_smem + 512 .. +512*(1+sfb_chunks))`) into SMEM using **64 threads**
/// (`warps 6..7`, `%r_warp ∈ {6, 7}`, `%r_lane = %r_tid & 31`) in exact `tcgen05.cp.32x128b.warpx4`
/// layout (`NV/Async/Tcgen05.lean:558-634`: SMEM row `r` word `q` holds logical row/col `32*q + r`).
///
/// Caller ensures `dst_smem_reg` is 128-byte aligned and finishes the stage with
/// `fence.proxy.async.shared::cta; bar.warp.sync 0xffffffff;` + lane-0 `mbarrier.arrive` on
/// `full[stage]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_stage_block_scales_to_smem(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    (a_tiled_scales, b_tiled_scales): (bool, bool),
    tile_n: u32,
    local_n: u32,
    is_swiglu: bool,
    dst_smem_reg: &str,
    sfa_ptr_reg: &str,
    sfb_ptr_reg: &str,
    a_base_row_reg: &str,
    a_lim_row_reg: &str,
    gather_a: Option<(&str, &str)>,
    b_base_col_reg: &str,
    b_lim_reg: &str,
    kblk_reg: &str,
    kblks_reg: &str,
    kblk_bounds: Option<(&str, &str)>,
    n_bytes: u32,
    fast_u32_scales: bool,
    tag: &str,
) {
    let unit_byte: u8 = if matches!(dtype, MmaDType::NvFp4) { 0x38 } else { 0x7F };
    let sfb_chunks = tcgen05_sfb_panel_chunks(tile_n);
    // `w_bit = %r_warp - 6` (`0` for warp 6, `1` for warp 7).
    body.emit(Line::scalar(Alu::SubU32, "%r_sf_wbit", [vreg_op("%r_warp"), imm(6)]));
    // Base row byte offset inside each 512 B `[32, 16]` panel: `%r_lane * 16`.
    body.emit(Line::scalar(Alu::ShlB32, "%r_sf_r16", [vreg_op("%r_lane"), imm(4)]));

    // 1. A-scale 512 B panel at `[dst_smem + 0 .. +512)`: interior tiled panels copy directly in
    // one coalesced 16 B/thread `v4.b32` warp transfer (`32 × 16 B = 512 B`, zero bank conflicts);
    // boundary/gathered/untiled panels fall back to the 2-pass word path across warps 6..7.
    let fast_tiled_a = a_tiled_scales && n_bytes == 4;
    let fast_tiled_b = b_tiled_scales && n_bytes == 4;
    let emit_fast_tiled_512b = |body: &mut ins::PtxBody,
                                ptr_reg: &str,
                                base_reg: &str,
                                lim_reg: &str,
                                smem_off_reg: Option<&str>,
                                smem_off_imm: u32,
                                warp_owner: u32,
                                slow_lbl: &str,
                                done_lbl: &str| {
        body.emit(Line::scalar(Alu::AndB32, "%r_sb_u", [vreg_op(base_reg), imm(127)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_kb_ok", [vreg_op("%r_sb_u"), imm(0)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sb_u", [vreg_op(kblk_reg), imm(3)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_sfb_ok", [vreg_op("%r_sb_u"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_sfb_ok")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_sb_u", [vreg_op(ptr_reg)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sb_u", [vreg_op("%r_sb_u"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_sfb_ok", [vreg_op("%r_sb_u"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_sfb_ok")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sfb_ok", [vreg_op(base_reg), vreg_op(lim_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_sfb_ok")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sfb_ok", [vreg_op(kblk_reg), vreg_op(kblks_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_sfb_ok")]));
        body.emit(Line::guarded("%p_kb_ok", true, Typed::Bra { target: slow_lbl.to_string() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_sb_u", [vreg_op(lim_reg), vreg_op(base_reg)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kb_ok", [vreg_op("%r_sb_u"), imm(128)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_sb_u", [vreg_op(kblks_reg), vreg_op(kblk_reg)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sfb_ok", [vreg_op("%r_sb_u"), imm(4)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_sfb_ok")]));
        if let Some((kb_lo, kb_hi)) = kblk_bounds {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_k_in", [vreg_op(&kblk_reg), vreg_op(&kb_lo)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op(&kblk_reg), vreg_op(&kb_hi)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_kb_ok", [vreg_op("%p_kb_ok"), vreg_op("%p_k_in")]));
            body.emit(Line::guarded("%p_kb_ok", true, Typed::Bra { target: slow_lbl.to_string() }));
            body.emit(Line::scalar(Alu::SubU32, "%r_sb_u", [vreg_op(&kb_hi), vreg_op(&kblk_reg)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_kb_ok", [vreg_op("%r_sb_u"), imm(4)]));
        }
        body.emit(Line::guarded("%p_kb_ok", true, Typed::Bra { target: slow_lbl.to_string() }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_sfb_ok", [vreg_op("%r_sf_wbit"), imm(warp_owner as u64)]));
        body.emit(Line::guarded("%p_sfb_ok", false, Typed::Bra { target: done_lbl.to_string() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_sb_acc", [vreg_op(kblks_reg), imm(3)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_sb_acc", [vreg_op("%r_sb_acc"), imm(2)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_sb_u", [vreg_op(base_reg), imm(7)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_sb_u"), vreg_op("%r_sb_acc")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_sb_u", [vreg_op(kblk_reg), imm(2)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_sb_u")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(9)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_sf_r16")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(ptr_reg), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into(), "%r_pk2".into(), "%r_pk3".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        if let Some(off_reg) = smem_off_reg {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op("%r_sf_r16"), vreg_op(off_reg)]));
        } else if smem_off_imm > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op("%r_sf_r16"), imm(smem_off_imm as u64)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_sf_dst", [vreg_op("%r_sf_r16")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op(dst_smem_reg), vreg_op("%r_sf_dst")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%r_sf_dst") }));
        body.emit(Line::instruction(Typed::Bra { target: done_lbl.to_string() }));
        body.emit(Line::Label(slow_lbl.to_string()));
    };
    if fast_tiled_a && gather_a.is_none() {
        emit_fast_tiled_512b(
            body,
            sfa_ptr_reg,
            a_base_row_reg,
            a_lim_row_reg,
            None,
            0,
            0,
            &format!("L_SSA_SLOW_{tag}"),
            &format!("L_SSA_DONE_{tag}"),
        );
    }
    for pass in 0..2u32 {
        if pass == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_sf_q", [vreg_op("%r_sf_wbit")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_sf_wbit"), imm(2)]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_sf_row", [vreg_op("%r_sf_q"), imm(5)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_row", [vreg_op("%r_sf_row"), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_row", [vreg_op(a_base_row_reg), vreg_op("%r_sf_row")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sfb_ok", [vreg_op("%r_sf_row"), vreg_op(a_lim_row_reg)]));
        let (eff_row, eff_pred) = if let Some((gath_ptr, m_src_reg)) = gather_a {
            body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [imm(0)]));
            body.emit(Line::guarded("%p_sfb_ok", true, Typed::Bra { target: format!("L_SSG_{tag}_{pass}") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_sf_row"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(gath_ptr), vreg_op("%rd_ep_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_kb_ok", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sfb_ok", [vreg_op("%p_sfb_ok"), vreg_op("%p_kb_ok")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_kb_ok", [vreg_op("%r_src_row"), vreg_op(m_src_reg)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sfb_ok", [vreg_op("%p_sfb_ok"), vreg_op("%p_kb_ok")]));
            body.emit(Line::Label(format!("L_SSG_{tag}_{pass}")));
            ("%r_src_row", "%p_sfb_ok")
        } else {
            ("%r_sf_row", "%p_sfb_ok")
        };
        emit_load_block_scale_word(
            body,
            sfa_ptr_reg,
            eff_row,
            eff_pred,
            kblk_reg,
            kblks_reg,
            kblk_bounds,
            n_bytes,
            fast_u32_scales,
            a_tiled_scales,
            unit_byte,
            "%r_sfa0",
            &format!("ssa_{tag}_{pass}"),
        );
        body.emit(Line::scalar(Alu::ShlB32, "%r_sf_dst", [vreg_op("%r_sf_q"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op("%r_sf_dst"), vreg_op("%r_sf_r16")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op(dst_smem_reg), vreg_op("%r_sf_dst")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_sfa0")], addr: ins::Addr::from("%r_sf_dst") }));
    }
    if fast_tiled_a && gather_a.is_none() {
        body.emit(Line::Label(format!("L_SSA_DONE_{tag}")));
    }

    // 2. B-scale 512 B panels at `[dst_smem + 512 * (1 + chunk) .. +512]`.
    let b_seg = local_n / 2;
    if sfb_chunks > 1 {
        body.emit(Line::scalar(Alu::MovU32, "%r_sf_ch", [imm(0)]));
        body.emit(Line::Label(format!("L_SFB_CH_{tag}")));
    }
    if fast_tiled_b && !is_swiglu {
        let base_col_reg = if sfb_chunks > 1 {
            body.emit(Line::scalar(Alu::ShlB32, "%r_sf_col", [vreg_op("%r_sf_ch"), imm(7)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_col", [vreg_op(b_base_col_reg), vreg_op("%r_sf_col")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_row", [vreg_op("%r_sf_ch"), imm(1)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sf_row", [vreg_op("%r_sf_row"), imm(9)]));
            "%r_sf_col"
        } else {
            b_base_col_reg
        };
        emit_fast_tiled_512b(
            body,
            sfb_ptr_reg,
            base_col_reg,
            b_lim_reg,
            (sfb_chunks > 1).then_some("%r_sf_row"),
            512,
            1,
            &format!("L_SSB_SLOW_{tag}"),
            &format!("L_SSB_DONE_{tag}"),
        );
    }
    for pass in 0..2u32 {
        if pass == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_sf_q", [vreg_op("%r_sf_wbit")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_q", [vreg_op("%r_sf_wbit"), imm(2)]));
        }
        // `col_panel = chunk * 4 + q`, logical column = `col_panel * 32 + %r_lane`.
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_sf_q"), imm(5)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_lane")]));
        if sfb_chunks > 1 {
            body.emit(Line::scalar(Alu::ShlB32, "%r_sf_row", [vreg_op("%r_sf_ch"), imm(7)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_sf_row")]));
        }
        if is_swiglu {
            body.emit(Line::scalar(Alu::RemU32, "%r_sf_col", [vreg_op("%r_tmp"), imm(b_seg as u64)]));
            if tile_n > local_n {
                // 2-CTA pair: pair `p = %r_tmp / local_n` owns output columns `[p * b_seg .. (p + 1) * b_seg)`.
                body.emit(Line::scalar(Alu::DivU32, "%r_sf_row", [vreg_op("%r_tmp"), imm(local_n as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_sf_col", [vreg_op("%r_sf_row"), imm(b_seg as u64), vreg_op("%r_sf_col")]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_col", [vreg_op(b_base_col_reg), vreg_op("%r_sf_col")]));
            body.emit(Line::scalar(Alu::DivU32, "%r_tmp", [vreg_op("%r_tmp"), imm(b_seg as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_sfb_ok", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_sf_col"), vreg_op("%r_ldo")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_sf_col", [vreg_op("%r_tmp"), vreg_op("%r_sf_col"), vreg_op("%p_sfb_ok")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_col", [vreg_op(b_base_col_reg), vreg_op("%r_tmp")]));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sfb_ok", [vreg_op("%r_sf_col"), vreg_op(b_lim_reg)]));
        emit_load_block_scale_word(
            body,
            sfb_ptr_reg,
            "%r_sf_col",
            "%p_sfb_ok",
            kblk_reg,
            kblks_reg,
            kblk_bounds,
            n_bytes,
            fast_u32_scales,
            b_tiled_scales,
            unit_byte,
            "%r_sfb0",
            &format!("ssb_{tag}_{pass}"),
        );
        body.emit(Line::scalar(Alu::ShlB32, "%r_sf_dst", [vreg_op("%r_sf_q"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op("%r_sf_dst"), vreg_op("%r_sf_r16")]));
        if sfb_chunks > 1 {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_row", [vreg_op("%r_sf_ch"), imm(1)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sf_row", [vreg_op("%r_sf_row"), imm(9)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op("%r_sf_dst"), vreg_op("%r_sf_row")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op("%r_sf_dst"), imm(512)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_dst", [vreg_op(dst_smem_reg), vreg_op("%r_sf_dst")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_sfb0")], addr: ins::Addr::from("%r_sf_dst") }));
    }
    if fast_tiled_b && !is_swiglu {
        body.emit(Line::Label(format!("L_SSB_DONE_{tag}")));
    }
    if sfb_chunks > 1 {
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_ch", [vreg_op("%r_sf_ch"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_sf_ch"), imm(sfb_chunks as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_SFB_CH_{tag}") }));
    }
}

pub(super) fn emit_matrix_byte_offsets(body: &mut impl ins::EmitPtx, [a_bytes, b_bytes]: [u32; 2]) {
    body.emit(Line::scalar(Alu::AndB32, "%r_l0", [vreg_op("%r_tid"), imm(15)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_l1", [vreg_op("%r_tid"), imm(16)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_la", [vreg_op("%r_l0"), imm(a_bytes.into()), vreg_op("%r_l1")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_l0", [vreg_op("%r_tid"), imm(7)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_l1", [vreg_op("%r_tid"), imm(8)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_l1", [vreg_op("%r_l1"), imm(1)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_lb", [vreg_op("%r_l0"), imm(b_bytes.into()), vreg_op("%r_l1")]));
}

/// Precomputes shared `mma.sync` / `ldmatrix` lane offsets (`%r_la`, `%r_lb`, `%r_ln`, `%r_grp`,
/// `%r_lquad`, `%r_pr`) for dense `persistent.rs` and fused `linear_ce.rs` Ampere/Ada kernels.
pub(crate) fn emit_mma_sync_lane_offsets(body: &mut ins::PtxBody, atom_bytes: u32) {
    emit_matrix_byte_offsets(body, [atom_bytes; 2]);
    body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lquad", [vreg_op("%r_ln"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_lquad"), imm(1)]));
}

/// How an N-minor B (`B[K, N]`, `W[G, K, N]`) lies in the stages of `plan`; `None` where it lies K-minor, transposed.
pub fn gemm_kn_b_swizzle(req: GemmPlanRequest, plan: GemmLaunchPlan) -> Option<SwizzleMode> {
    let (_, box_n) = super::plan::derive_gemm_box_mn(plan, req.epilogue);
    super::plan::gemm_n_minor_swizzle(plan.family, req.dtype, box_n, plan.swizzle)
}

/// Dense GEMM output destination characteristics that determine epilogue shared-memory staging
/// inside [`derive_gemm_plan_for_destination`], so planning, pricing, and emission share one
/// authoritative `plan.smem_bytes` owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DenseDestination {
    /// Writing split-K FP32 sums into a separate scratch buffer (`Launch::Sums`) rather than the
    /// final output tensor.
    pub scratch: bool,
    /// Per-element epilogue work (`has_b_column_scales || hooks.epilogue.is_some()`).
    pub elem_ops: bool,
    /// Epilogue hook contains inline global stores that cannot share multi-chunk TMA staging.
    pub inline_stores: bool,
    /// Count of 2D `Index::ELEMENT` F32 epilogue sides eligible for coalesced SMEM staging.
    pub side_f32_count: u8,
    /// Count of 2D `Index::ELEMENT` BF16/F16 epilogue sides eligible for coalesced SMEM staging.
    pub side_f16_count: u8,
}

impl DenseDestination {
    pub const WHOLE: Self = Self {
        scratch: false,
        elem_ops: false,
        inline_stores: false,
        side_f32_count: 0,
        side_f16_count: 0,
    };
}

/// Plans a GEMM whose B lies N-minor in global memory where `b_kn`, in `b_parts` buffers side by side along N
/// (`Stage4GemmSpec::b_parts`, each row a part's columns), its operands `reads` names read through element
/// programs, for dense `rime.gemm`, grouped `rime.grouped_gmm`, XLA planning and Python's `codegen_plan_gemm_launch`.
/// Returns with the plan how such a B lies in its stages: N-minor with that swizzle, or K-minor where `None`.
pub fn derive_gemm_plan_for_layout(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    layout: (bool, u8),
    reads: GemmReads,
) -> Result<(GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    derive_gemm_plan_for_destination(req, facts, layout, reads, DenseDestination::WHOLE, 0)
}

pub fn derive_gemm_plan_for_layout_cluster(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    layout: (bool, u8),
    reads: GemmReads,
    requested_cluster: u32,
) -> Result<(GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    derive_gemm_plan_for_destination(req, facts, layout, reads, DenseDestination::WHOLE, requested_cluster)
}

/// Single authoritative planner for GEMM layout, cluster, and destination-specific dense epilogue
/// shared memory (`plan.smem_bytes`).
pub fn derive_gemm_plan_for_destination(
    req: GemmPlanRequest,
    facts: NvidiaTargetFacts,
    (b_kn, b_parts): (bool, u8),
    reads: GemmReads,
    dest: DenseDestination,
    requested_cluster: u32,
) -> Result<(GemmLaunchPlan, Option<SwizzleMode>), GemmPlanError> {
    if b_kn
        && (req.dtype.is_block_scaled_fp4()
            || matches!(
                req.scale_mode,
                super::plan::GemmScaleMode::BlockScaledMxFp8
                    | super::plan::GemmScaleMode::BlockScaledNvFp4
                    | super::plan::GemmScaleMode::WeightOnlyMxFp8
                    | super::plan::GemmScaleMode::WeightOnlyNvFp4
            ))
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    if !matches!(b_parts, 1 | 2) {
        return Err(GemmPlanError::InvalidDimensions);
    }
    // An N-minor B in parts lies in one buffer each, a row a part's `N / b_parts` columns: where those rows are no
    // TMA stride, it is staged as it lies (`GemmReads`), though the parts' rows side by side would be one.
    let parted =
        b_kn && b_parts > 1 && !super::plan::gemm_row_stride_tma_aligned(req.dtype, req.n / u32::from(b_parts));
    let reads = if parted {
        GemmReads { b: Some(reads.b.unwrap_or(super::plan::RawOperand::Elements(req.dtype))), ..reads }
    } else {
        reads
    };
    let mut plan = super::plan::derive_gemm_plan_for_b_cluster(req, facts, b_kn, reads, requested_cluster)?;
    let b_kn_swz = if b_kn { gemm_kn_b_swizzle(req, plan) } else { None };
    let (tma_box_m, tma_box_n) = super::plan::derive_gemm_tma_box_mn(plan, req.epilogue);
    if plan.uses_tma {
        crate::codegen::abi::derive_expected_tma_spec(
            0,
            2,
            tma_box_m,
            plan.tile_k,
            req.dtype,
            plan.swizzle,
        )
        .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    }
    if plan.b_uses_tma {
        let (b_outer, b_inner, b_swz) = if let Some(b_swz) = b_kn_swz {
            (plan.tile_k, tma_box_n, b_swz)
        } else {
            (tma_box_n, plan.tile_k, plan.swizzle)
        };
        crate::codegen::abi::derive_expected_tma_spec(1, 2, b_outer, b_inner, req.dtype, b_swz)
            .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
    }
    if req.kind.is_dense() {
        let family = plan.exec_family();
        let trailer = super::plan::gemm_stage_trailer_bytes(plan.stages);
        match family {
            ProductPath::Wgmma => {
                let base_smem = plan.stages * plan.stage_stride_bytes + trailer;
                if dest.scratch {
                    // Scratch reductions and ordered partial planes coalesce through SMEM one
                    // subtile at a time (no TMA double buffering), budgeting one 64-row box per
                    // consumer warpgroup directly against `max_smem_bytes`.
                    let eligible_sums = !dest.elem_ops
                        && matches!(req.output_dtype, GemmOutputDType::F32)
                        && matches!(req.epilogue, GemmEpilogue::Plain)
                        && !req.accumulate;
                    if eligible_sums {
                        let avail = facts.max_smem_bytes.saturating_sub(base_smem);
                        let (atom, _, _) = super::plan::hopper_epilogue_tma_box(
                            req,
                            family,
                            plan.warpgroups,
                            plan.tile_n,
                            avail,
                            plan.uses_tma || plan.b_uses_tma,
                            plan.persistent,
                        );
                        plan.smem_bytes = if atom > 0 {
                            base_smem.saturating_add(plan.warpgroups.saturating_mul(64 * atom))
                        } else {
                            base_smem
                        };
                    } else {
                        plan.smem_bytes = base_smem;
                    }
                } else {
                    let free_slack = super::plan::hopper_epilogue_slack_smem(
                        facts,
                        base_smem,
                        plan.threads_per_block,
                        0,
                    );
                    let (atom, _, bytes) = super::persistent::hopper_epilogue_tma_box_expanded(
                        req, plan, family, free_slack,
                    );
                    plan.smem_bytes = if atom > 0 {
                        base_smem.saturating_add(bytes)
                    } else {
                        base_smem
                    };
                }
            }
            ProductPath::Tcgen05 => {
                let base_smem = plan
                    .stage_stride_bytes
                    .saturating_mul(plan.stages)
                    .saturating_add(trailer);
                if let Some(ep) = super::persistent::blackwell_smem_epilogue(
                    req,
                    plan,
                    family,
                    dest.elem_ops,
                    dest.scratch,
                    dest.inline_stores,
                ) {
                    // Trim SMEM to the exact TMA epilogue buffers used (`ep.bufs * ep.sub_bytes`,
                    // e.g. 64 B hooked chunks use 16 KiB instead of `plan.rs`'s unhooked 32 KiB
                    // box), expanding only into already-free occupancy-preserving slack when a
                    // multi-side 2D epilogue hook stages all sides cooperatively in SMEM so
                    // `live-buffers` sees zero unreferenced trailing SMEM.
                    let resident = (plan.active_ctas / facts.multiprocessors.max(1)).max(1);
                    let per_cta_cap = if resident <= 1 {
                        facts.max_smem_bytes
                    } else {
                        (facts.smem_per_sm / resident)
                            .saturating_sub(facts.reserved_smem_per_cta)
                            .min(facts.max_smem_bytes)
                    };
                    let free_slack = per_cta_cap.saturating_sub(base_smem);
                    let ep_bytes = super::ring::blackwell_2d_side_epilogue_smem(
                        req,
                        plan,
                        ep,
                        dest.side_f32_count,
                        dest.side_f16_count,
                        free_slack,
                    );
                    plan.smem_bytes = base_smem.saturating_add(ep_bytes);
                } else if super::plan::is_blackwell_dense_swapped_ab(req, plan) {
                    let ep_slack = plan.smem_bytes.saturating_sub(base_smem);
                    let (_, _, single_ep) = super::plan::blackwell_swapped_ab_epilogue_box(
                        req.output_dtype,
                        plan.tile_m,
                        ep_slack,
                        false,
                        plan.persistent,
                    );
                    if single_ep == 0 {
                        return Err(GemmPlanError::SmemBudgetExceeded);
                    }
                    plan.smem_bytes = base_smem.saturating_add(single_ep);
                } else if dest.scratch || dest.inline_stores {
                    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
                    let ep_slack = plan.smem_bytes.saturating_sub(base_smem);
                    let (_, _, single_ep) = super::plan::blackwell_epilogue_smem_box(
                        req,
                        family,
                        plan.tile_m,
                        plan.tile_n,
                        cta_group,
                        plan.splits,
                        ep_slack,
                        false,
                    );
                    plan.smem_bytes = base_smem.saturating_add(single_ep);
                }
            }
            ProductPath::MmaSync(false) if !plan.uses_tma => {
                plan.smem_bytes = plan.stages * plan.stage_stride_bytes;
            }
            _ => {}
        }
    } else if super::plan::is_block_scaled_tcgen05_was_a(req, plan) {
        let ep_elem = super::plan::block_scaled_was_a_ep_elem_bytes(req, dest.elem_ops);
        if ep_elem != super::plan::block_scaled_was_a_ep_elem_bytes(req, false) {
            plan = super::plan::plan_block_scaled_was_a_gmm_with_ep(
                req,
                facts,
                plan.uses_tma,
                plan.cluster_ctas,
                ep_elem,
            )?;
        }
    }
    Ok((plan, b_kn_swz))
}

/// Zeroes out-of-group token elements `[t, t + tile_k) \ [gstart, gend)` inside a staged TMA TGMM
/// tile (`A` + `B`, preventing neighbor Inf/NaN × 0 -> NaN) using an outlined cold block
/// (`cold_body`), leaving only the 5-instruction fast-path guard inline inside `L_AUX_K` and
/// unifying 16B-aligned (`st.shared.u64 0 × 2`) and unaligned byte/nibble masking into one loop
/// per plane so tight 64-reg kernels avoid duplicate-loop code bloat.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tgmm_smem_mask_k_bounds(
    body: &mut ins::PtxBody,
    cold_body: &mut Vec<Line>,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_k: u32,
    local_m: u32,
    local_n: u32,
    a_bytes: u32,
    threads: u32,
    sbase: &str,
    t_reg: &str,
    gstart_reg: &str,
    gend_reg: &str,
    tag: &str,
) {
    let is_fp4 = dtype.is_block_scaled_fp4();
    let row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, tile_k);

    body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op(t_reg), vreg_op(gstart_reg)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op(t_reg), imm(tile_k as u64)]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_r_in", [vreg_op("%r_tmp"), vreg_op(gend_reg)]));
    body.emit(Line::scalar(Alu::OrPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_r_in")]));
    body.emit(Line::guarded("%p_k_in", false, Typed::Bra { target: format!("L_KMASK_COLD_{tag}") }));
    body.emit(Line::Label(format!("L_KMASK_DONE_{tag}")));

    cold_body.emit(Line::Label(format!("L_KMASK_COLD_{tag}")));

    let row_pow2 = row_bytes >= 16 && row_bytes.is_power_of_two();
    let atom_pow2 = atom_bytes >= 16 && atom_bytes.is_power_of_two();
    let vec_ok = row_pow2 && atom_pow2;
    if vec_ok {
        let align_mask: u32 = if is_fp4 { 31 } else { 15 };
        cold_body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op(&t_reg), vreg_op(&gstart_reg)]));
        cold_body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op(&gend_reg)]));
        cold_body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(align_mask as u64)]));
        cold_body.emit(Line::scalar(Alu::SetpEqU32, "%p_mz", [vreg_op("%r_tmp"), imm(0)]));
        cold_body.emit(Line::scalar(Alu::SelpU32, "%r_mza", [imm(16), imm(1), vreg_op("%p_mz")]));
        cold_body.emit(Line::scalar(Alu::SelpU32, "%r_mzero", [imm((threads * 16) as u64), imm(threads as u64), vreg_op("%p_mz")]));
    }

    let contiguous_ab = atom_bytes == row_bytes && a_bytes == local_m.saturating_mul(row_bytes);
    let planes: &[(&str, u32, u32)] = if contiguous_ab {
        &[("AB", local_m + local_n, 0u32)]
    } else {
        &[("A", local_m, 0u32), ("B", local_n, a_bytes)]
    };

    for &(pfx, rows, base_off) in planes {
        let total_bytes = rows * row_bytes;
        if vec_ok {
            cold_body.emit(Line::scalar(Alu::MulLoU32, "%r_el", [vreg_op("%r_tid"), vreg_op("%r_mza")]));
        } else {
            cold_body.emit(Line::scalar(Alu::MovU32, "%r_el", [vreg_op("%r_tid")]));
        }
        cold_body.emit(Line::Label(format!("L_KM_{tag}_{pfx}")));
        cold_body.emit(Line::instruction(Typed::NoUnroll));
        cold_body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_el"), imm(total_bytes as u64)]));
        cold_body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_KME_{tag}_{pfx}") }));
        if row_pow2 {
            cold_body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_el"), imm((row_bytes.trailing_zeros()) as u64)]));
            cold_body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_el"), imm((row_bytes - 1) as u64)]));
        } else {
            cold_body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_el"), imm(row_bytes as u64)]));
            cold_body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_el"), imm(row_bytes as u64)]));
        }
        if is_fp4 {
            cold_body.emit(Line::scalar(Alu::ShlB32, "%r_gt", [vreg_op("%r_lc"), imm(1)]));
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_gt", [vreg_op(&t_reg), vreg_op("%r_gt")]));
            // `even_ok` in `%p_r_in`, `odd_ok` in `%p_k_in`.
            cold_body.emit(Line::scalar(Alu::SetpGeU32, "%p_r_in", [vreg_op("%r_gt"), vreg_op(&gstart_reg)]));
            cold_body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_gt"), vreg_op(&gend_reg)]));
            cold_body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_v")]));
            if vec_ok {
                cold_body.emit(Line::guarded("%p_mz", false, Typed::Bra { target: format!("L_KM_F4V_{tag}_{pfx}") }));
            }
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_gt"), imm(1)]));
            cold_body.emit(Line::scalar(Alu::SetpGeU32, "%p_k_in", [vreg_op("%r_tmp"), vreg_op(&gstart_reg)]));
            cold_body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tmp"), vreg_op(&gend_reg)]));
            cold_body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_v")]));
            cold_body.emit(Line::scalar(Alu::AndPred, "%p_v", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            cold_body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_KMN_{tag}_{pfx}") }));
            if vec_ok {
                cold_body.emit(Line::instruction(Typed::Bra { target: format!("L_KM_ADR_{tag}_{pfx}") }));
                cold_body.emit(Line::Label(format!("L_KM_F4V_{tag}_{pfx}")));
                cold_body.emit(Line::guarded("%p_r_in", false, Typed::Bra { target: format!("L_KMN_{tag}_{pfx}") }));
                cold_body.emit(Line::Label(format!("L_KM_ADR_{tag}_{pfx}")));
            }
        } else {
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_gt", [vreg_op(&t_reg), vreg_op("%r_lc")]));
            cold_body.emit(Line::scalar(Alu::SetpGeU32, "%p_r_in", [vreg_op("%r_gt"), vreg_op(&gstart_reg)]));
            cold_body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gt"), vreg_op(&gend_reg)]));
            cold_body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            cold_body.emit(Line::guarded("%p_r_in", false, Typed::Bra { target: format!("L_KMN_{tag}_{pfx}") }));
        }

        if atom_bytes < row_bytes {
            if atom_pow2 {
                cold_body.emit(Line::scalar(Alu::ShrU32, "%r_soff", [vreg_op("%r_lc"), imm((atom_bytes.trailing_zeros()) as u64)]));
                cold_body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_lc"), imm((atom_bytes - 1) as u64)]));
            } else {
                cold_body.emit(Line::scalar(Alu::DivU32, "%r_soff", [vreg_op("%r_lc"), imm(atom_bytes as u64)]));
                cold_body.emit(Line::scalar(Alu::RemU32, "%r_tmp", [vreg_op("%r_lc"), imm(atom_bytes as u64)]));
            }
            cold_body.emit(Line::scalar(Alu::MulLoU32, "%r_dst", [vreg_op("%r_soff"), imm((rows * atom_bytes) as u64)]));
            cold_body.emit(Line::scalar(Alu::MadLoU32, "%r_dst", [vreg_op("%r_lr"), imm(atom_bytes as u64), vreg_op("%r_dst")]));
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
        } else {
            cold_body.emit(Line::scalar(Alu::MadLoU32, "%r_dst", [vreg_op("%r_lr"), imm(atom_bytes as u64), vreg_op("%r_lc")]));
        }
        if base_off > 0 {
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(base_off as u64)]));
        }
        cold_body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(&sbase), vreg_op("%r_dst")]));
        emit_tma_swizzle(cold_body, "%r_dst", "%r_tmp", swizzle);

        if vec_ok {
            cold_body.emit(Line::guarded("%p_mz", true, Typed::Bra { target: format!("L_KM_SC_{tag}_{pfx}") }));
            cold_body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U64, src: vec![imm(0)], addr: ins::Addr::from("%r_dst") }));
            cold_body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U64, src: vec![imm(0)], addr: ins::Addr { base: vreg_op("%r_dst"), offset: 8 } }));
            cold_body.emit(Line::instruction(Typed::Bra { target: format!("L_KMN_{tag}_{pfx}") }));
            cold_body.emit(Line::Label(format!("L_KM_SC_{tag}_{pfx}")));
        }
        if is_fp4 {
            cold_body.emit(Line::scalar(Alu::OrPred, "%p_v", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            cold_body.emit(Line::scalar(Alu::MovU32, "%r_val", [imm(0)]));
            cold_body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_KMS_{tag}_{pfx}") }));
            cold_body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_val".into()], addr: ins::Addr::from("%r_dst") }));
            cold_body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [ins::Operand::Imm(ins::Imm::Hex(0x0F)), ins::Operand::Imm(ins::Imm::Hex(0xF0)), vreg_op("%p_r_in")]));
            cold_body.emit(Line::scalar(Alu::AndB32, "%r_val", [vreg_op("%r_val"), vreg_op("%r_tmp")]));
            cold_body.emit(Line::Label(format!("L_KMS_{tag}_{pfx}")));
            cold_body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![vreg_op("%r_val")], addr: ins::Addr::from("%r_dst") }));
        } else {
            cold_body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![imm(0)], addr: ins::Addr::from("%r_dst") }));
        }
        cold_body.emit(Line::Label(format!("L_KMN_{tag}_{pfx}")));
        if vec_ok {
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_el", [vreg_op("%r_el"), vreg_op("%r_mzero")]));
        } else {
            cold_body.emit(Line::scalar(Alu::AddU32, "%r_el", [vreg_op("%r_el"), imm(threads as u64)]));
        }
        cold_body.emit(Line::instruction(Typed::Bra { target: format!("L_KM_{tag}_{pfx}") }));
        cold_body.emit(Line::Label(format!("L_KME_{tag}_{pfx}")));
    }

    cold_body.emit(Line::instruction(Typed::Bra { target: format!("L_KMASK_DONE_{tag}") }));
}

/// Cluster delivery mode for TMA bulk tensor loads (`cp.async.bulk.tensor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmaLoadCluster<'a> {
    /// Standard single-CTA load onto local `shared::cta` mbarrier.
    Local,
    /// Leader-only cluster multicast load onto `.shared::cluster` mbarriers matching `mask`.
    Multicast(&'a str),
    /// Symmetric 2-CTA peer-sliced cluster multicast (each CTA rank loads half of B and multicasts
    /// its slice to both CTAs via `mask`, doubling TMA issue bandwidth).
    PeerSlicedMulticast { mask: &'a str, rank: &'a str },
    /// Blackwell `cta_group::2` direct-arrive load onto partner-leader `shared::cluster` mbarrier
    /// (PTX §9.7.10.28.5.3; eliminates `pfull_bars` software relay).
    Paired2Cta,
    /// Blackwell 4-CTA `2x2` `cta_group::2` peer-sliced A-multicast: each N-peer (`npeer ∈ {0,1}`)
    /// loads its disjoint `local_m / 2` half of A and multicasts it across both pairs (`a_mask`,
    /// `0x5 << (rank & 1)`), while B loads unicast per pair (`Paired2Cta`).
    Paired2CtaPeerSlicedA { a_mask: &'a str, npeer: &'a str },
}

/// Maps a GEMM `(MmaDType, block_scaled)` pair to its typed Blackwell [`Tcgen05Kind`].
pub(crate) const fn tcgen05_kind_for(dtype: MmaDType, block_scaled: bool) -> Tcgen05Kind {
    match (dtype, block_scaled) {
        (MmaDType::Bf16 | MmaDType::F16, _) => Tcgen05Kind::F16,
        (MmaDType::Tf32, _) => Tcgen05Kind::Tf32,
        (MmaDType::F8E4M3 | MmaDType::F8E5M2, true) => Tcgen05Kind::Mxf8f6f4,
        (MmaDType::F8E4M3 | MmaDType::F8E5M2, false) => Tcgen05Kind::F8f6f4,
        (MmaDType::NvFp4, _) => Tcgen05Kind::Mxf4Nvf4,
        (MmaDType::MxFp4, _) => Tcgen05Kind::Mxf4,
    }
}

pub(super) fn tensor_scope(ctas: u32) -> ins::Scope {
    if ctas == 2 { ins::Scope::Cluster } else { ins::Scope::Cta }
}

/// Instruction shape shared by the dense and scaled product loops.
pub(crate) const fn tcgen05_atom(
    dtype: MmaDType,
    cta_group: u8,
    tile_m: u32,
    tile_n: u32,
    atom_k: u32,
    block_scaled: bool,
) -> MmaAtom {
    MmaAtom::tcgen05(cute::mma_operand_type(dtype), cta_group, tile_m, tile_n, atom_k, block_scaled)
}

/// Derives `(k_unit, tc_kind, tc_atom, idesc)` for a Blackwell `tcgen05.mma` tile from one owner.
pub(crate) const fn tcgen05_tile_spec(
    dtype: MmaDType,
    cta_group: u8,
    tile_m: u32,
    tile_n: u32,
    block_scaled: bool,
    a_mn_major: bool,
    b_mn_major: bool,
) -> (u32, Tcgen05Kind, MmaAtom, u32) {
    let k_unit = dtype.tcgen05_k();
    let tc_kind = tcgen05_kind_for(dtype, block_scaled);
    let tc_atom = tcgen05_atom(dtype, cta_group, tile_m, tile_n, k_unit, block_scaled);
    let idesc = cute::tcgen05_idesc(tc_atom, dtype, a_mn_major, b_mn_major, None);
    (k_unit, tc_kind, tc_atom, idesc)
}

impl<'a> TmaLoadCluster<'a> {
    pub const fn to_cute(self) -> TmaClusterMode<'a> {
        match self {
            Self::Local => TmaClusterMode::Local,
            Self::Multicast(mask) | Self::PeerSlicedMulticast { mask, .. } => {
                TmaClusterMode::Multicast(mask)
            }
            Self::Paired2Cta => TmaClusterMode::Paired2Cta,
            Self::Paired2CtaPeerSlicedA { a_mask, .. } => {
                TmaClusterMode::Paired2CtaMulticast(a_mask)
            }
        }
    }
}

/// Scratch registers used by `emit_gather4_load_indices` and `emit_tma_gather4_atoms`.
pub(crate) fn gather4_registers() -> [PtxRegDecl; 3] {
    [
        PtxRegDecl::named(PtxType::Pred, &["%p_g4"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_g4_buf", "%r_g4_ptr", "%r_g4_dst", "%r_g4_q", "%r_g4_col",
                "%r_g4_y0", "%r_g4_y1", "%r_g4_y2", "%r_g4_y3",
                "%r_g4_y4", "%r_g4_y5", "%r_g4_y6", "%r_g4_y7",
                "%r_g4_y8", "%r_g4_y9", "%r_g4_y10", "%r_g4_y11",
                "%r_g4_y12", "%r_g4_y13", "%r_g4_y14", "%r_g4_y15",
                "%r_g4_r", "%r_g4_t",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &["%rd_g4_p"]),
    ]
}

/// Cooperatively loads `rows` (`rows % 4 == 0`) gather indices across all 32 lanes of one warp
/// from `gather_ptr[base_row .. row_lim]` into 16B-aligned SMEM `gbuf_reg[0..4*rows]`, clamping
/// rows `>= row_lim` and indices `< 0` or `>= m_src` to `-1` (`0xffffffff`, hardware zero-fill),
/// followed by `bar.warp.sync 0xffffffff`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gather4_load_indices(
    body: &mut ins::PtxBody,
    rows: u32,
    base_row_offset: u32,
    (base_row, row_lim): (&str, &str),
    (gather_ptr, m_src): (&str, &str),
    gbuf_reg: &str,
    tag: &str,
) {
    debug_assert!(rows > 0 && rows.is_multiple_of(4));
    use crate::codegen::inst::{
        Addr, EmitPtx, Imm, Operand, PtxInst as Inst, PtxStmt as Stmt, ScalarOp as S, Space,
        immediate as n, register as r,
    };
    // A warp stages 128 route IDs at a time. Only complete, aligned
    // groups may issue a vector read. A partial group reads each valid
    // word separately and leaves the other indices at the TMA sentinel.
    let lanes = ["%r_g4_y0", "%r_g4_y1", "%r_g4_y2", "%r_g4_y3"];
    let invalid = Operand::Imm(Imm::Hex(u32::MAX.into()));
    for offset in (0..rows).step_by(128) {
        let store = format!("L_GATHER_STORE_{tag}_{offset}");
        let tail = format!("L_GATHER_TAIL_{tag}_{offset}");
        let done = format!("L_GATHER_DONE_{tag}_{offset}");
        body.emit(Stmt::scalar(S::ShlB32, "%r_g4_r", [r("%r_lane"), n(2)]));
        if rows - offset < 128 {
            body.emit(Stmt::scalar(S::SetpGeU32, "%p_g4", [r("%r_g4_r"), n((rows - offset).into())]));
            body.emit(Stmt::guarded("%p_g4", false, Inst::Bra { target: done.clone() }));
        }
        body.emit_all([
            Stmt::scalar(S::MadLoU32, "%r_g4_ptr", [r("%r_g4_r"), n(4), r(gbuf_reg)]),
            Stmt::scalar(S::AddU32, "%r_g4_r", [r(base_row), r("%r_g4_r")]),
        ]);
        if base_row_offset + offset != 0 {
            body.emit(Stmt::scalar(S::AddU32, "%r_g4_r", [r("%r_g4_r"), n((base_row_offset + offset).into())]));
        }
        body.emit_all([
            Stmt::scalar(S::MadWideU32, "%rd_g4_p", [r("%r_g4_r"), n(4), r(gather_ptr)]),
            Stmt::scalar(S::CvtU32U64, "%r_g4_t", [r("%rd_g4_p")]),
            Stmt::scalar(S::AndB32, "%r_g4_t", [r("%r_g4_t"), n(15)]),
            Stmt::scalar(S::SetpNeU32, "%p_g4", [r("%r_g4_t"), n(0)]),
            Stmt::guarded("%p_g4", false, Inst::Bra { target: tail.clone() }),
            Stmt::scalar(S::MaxU32, "%r_g4_t", [r(row_lim), r("%r_g4_r")]),
            Stmt::scalar(S::SubU32, "%r_g4_t", [r("%r_g4_t"), r("%r_g4_r")]),
            Stmt::scalar(S::SetpLtU32, "%p_g4", [r("%r_g4_t"), n(4)]),
            Stmt::guarded("%p_g4", false, Inst::Bra { target: tail.clone() }),
            Stmt::instruction(Inst::Load { space: Space::Global, ty: PtxType::U32,
                dst: lanes.map(Into::into).to_vec(), addr: Addr { base: r("%rd_g4_p"), offset: 0 } }),
            Stmt::instruction(Inst::Bra { target: store.clone() }),
            Stmt::Label(tail),
        ]);
        for (i, dst) in lanes.iter().enumerate() {
            body.emit_all([
                Stmt::scalar(S::MovU32, dst, [invalid.clone()]),
                Stmt::scalar(S::AddU32, "%r_g4_t", [r("%r_g4_r"), n(i as u64)]),
                Stmt::scalar(S::SetpLtU32, "%p_g4", [r("%r_g4_t"), r(row_lim)]),
                Stmt::guarded("%p_g4", false, Inst::Load {
                    space: Space::Global, ty: PtxType::U32, dst: vec![(*dst).into()],
                    addr: Addr { base: r("%rd_g4_p"), offset: 4 * i as i64 },
                }),
            ]);
        }
        body.emit(Stmt::Label(store));
        for dst in lanes {
            body.emit_all([
                Stmt::scalar(S::SetpLtU32, "%p_g4", [r(dst), r(m_src)]),
                Stmt::scalar(S::SelpU32, dst, [r(dst), invalid.clone(), r("%p_g4")]),
            ]);
        }
        body.emit(Stmt::instruction(Inst::Store {
            space: Space::Shared, ty: PtxType::U32, src: lanes.map(r).to_vec(),
            addr: Addr { base: r("%r_g4_ptr"), offset: 4 * i64::from(offset) },
        }));
        if rows - offset < 128 { body.emit(Stmt::Label(done)); }
    }
    body.emit(Stmt::instruction(Inst::BarWarpSync { mask: invalid }));
}

/// Emits Blackwell `cp.async.bulk.tensor.2d...tile::gather4` loads (lane 0) for `rows` gathered
/// rows × `inner_cols` columns from 2D tensor map `map_reg` (`box_dim = [atom_elems, 1]`) into
/// swizzled SMEM atoms at `dst_base_reg`, reading 4 row indices per iteration via 16B-aligned
/// `ld.shared.v4.u32` from `gbuf_reg`. Preserves `col_reg`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tma_gather4_atoms(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    inner_cols: u32,
    (chunk_rows, total_rows, row_offset): (u32, u32, u32),
    map_reg: &str,
    dst_base_reg: &str,
    col_reg: &str,
    bar_reg: &str,
    gbuf_reg: &str,
    cluster: TmaLoadCluster<'_>,
    tag: &str,
) {
    let inner_bytes = dtype.checked_tile_bytes(inner_cols).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, inner_cols);
    debug_assert!(
        atom_bytes >= 32
            && chunk_rows > 0
            && chunk_rows.is_multiple_of(4)
            && row_offset.is_multiple_of(4)
            && row_offset + chunk_rows <= total_rows
    );
    let num_atoms = inner_bytes.checked_div(atom_bytes).unwrap_or(1).max(1);
    let inner_tma_elems = if dtype.is_block_scaled_fp4() {
        inner_cols / 2
    } else {
        inner_cols
    };
    let atom_elems = inner_tma_elems / num_atoms;
    let atom_plane_bytes = total_rows * atom_bytes;
    let quartet_bytes = 4 * atom_bytes;
    let num_quartets = chunk_rows / 4;
    let g4_cta_group = if matches!(cluster, TmaLoadCluster::Paired2Cta) { 2 } else { 1 };

    body.emit(Line::scalar(Alu::MovU32, "%r_g4_ptr", [vreg_op(gbuf_reg)]));
    let row_off_bytes = row_offset * atom_bytes;
    if row_off_bytes == 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_g4_dst", [vreg_op(dst_base_reg)]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_g4_dst", [vreg_op(dst_base_reg), imm(row_off_bytes as u64)]));
    }
    let batch4 = num_atoms <= 2 && num_quartets >= 4 && num_quartets.is_multiple_of(4);
    let step_q = if batch4 { 4u32 } else { 1u32 };
    let loop_q = num_quartets > step_q;
    if loop_q {
        body.emit(Line::scalar(Alu::MovU32, "%r_g4_q", [imm(0)]));
        body.emit(Line::Label(format!("L_G4_Q_{tag}")));
        // Keep `.pragma "nounroll"` only for wide multi-atom (`> 2` atoms) fallback loops where
        // unrolling explodes live UR tuples; `batch4` (`num_atoms <= 2`) schedules cleanly with
        // 0B spill when ptxas overlaps across quartet batches.
        if !batch4 {
            body.emit(Line::instruction(Typed::NoUnroll));
        }
    }
    if batch4 {
        // Overlap 4 `ld.shared.v4.u32` quartet loads ahead of their `UTMALDG.GATHER4` issues
        // (and unroll `num_atoms <= 2` inside) to hide SMEM latency without UR spills.
        for b in 0..4u32 {
            let rows: [String; 4] = std::array::from_fn(|i| format!("%r_g4_y{}", b * 4 + i as u32));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::U32, ("%r_g4_ptr", b * 16), &rows)));
        }
        if loop_q {
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_ptr", [vreg_op("%r_g4_ptr"), imm(64)]));
        }
        if num_atoms == 2 {
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_col", [vreg_op(col_reg), imm(atom_elems as u64)]));
        }
        for b in 0..4u32 {
            let y0 = b * 4;
            let (s0, s1, s2, s3) = (
                format!("%r_g4_y{y0}"),
                format!("%r_g4_y{}", y0 + 1),
                format!("%r_g4_y{}", y0 + 2),
                format!("%r_g4_y{}", y0 + 3),
            );
            cute::emit_tma_copy(
                body,
                2,
                TmaCopyMode::Gather4 { bar: bar_reg, cta_group: g4_cta_group },
                "%r_g4_dst",
                map_reg,
                &[col_reg, &s0, &s1, &s2, &s3],
            );
            if num_atoms == 2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_g4_t", [vreg_op("%r_g4_dst"), imm(atom_plane_bytes as u64)]));
                cute::emit_tma_copy(
                    body,
                    2,
                    TmaCopyMode::Gather4 { bar: bar_reg, cta_group: g4_cta_group },
                    "%r_g4_t",
                    map_reg,
                    &["%r_g4_col", &s0, &s1, &s2, &s3],
                );
            }
            if loop_q || b < 3 {
                body.emit(Line::scalar(Alu::AddU32, "%r_g4_dst", [vreg_op("%r_g4_dst"), imm(quartet_bytes as u64)]));
            }
        }
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_g4_y0".into(), "%r_g4_y1".into(), "%r_g4_y2".into(), "%r_g4_y3".into()], addr: ins::Addr::from("%r_g4_ptr") }));
        if num_atoms > 1 {
            body.emit(Line::scalar(Alu::MovU32, "%r_g4_r", [imm(0)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_g4_t", [vreg_op("%r_g4_dst")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_g4_col", [vreg_op(col_reg)]));
            body.emit(Line::Label(format!("L_G4_A_{tag}")));
            body.emit(Line::instruction(Typed::NoUnroll));
            cute::emit_tma_copy(
                body,
                2,
                TmaCopyMode::Gather4 { bar: bar_reg, cta_group: g4_cta_group },
                "%r_g4_t",
                map_reg,
                &["%r_g4_col", "%r_g4_y0", "%r_g4_y1", "%r_g4_y2", "%r_g4_y3"],
            );
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_t", [vreg_op("%r_g4_t"), imm(atom_plane_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_col", [vreg_op("%r_g4_col"), imm(atom_elems as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_r", [vreg_op("%r_g4_r"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_g4", [vreg_op("%r_g4_r"), imm(num_atoms as u64)]));
            body.emit(Line::guarded("%p_g4", false, Typed::Bra { target: format!("L_G4_A_{tag}") }));
        } else {
            cute::emit_tma_copy(
                body,
                2,
                TmaCopyMode::Gather4 { bar: bar_reg, cta_group: g4_cta_group },
                "%r_g4_dst",
                map_reg,
                &[col_reg, "%r_g4_y0", "%r_g4_y1", "%r_g4_y2", "%r_g4_y3"],
            );
        }
        if loop_q {
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_ptr", [vreg_op("%r_g4_ptr"), imm(16)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_g4_dst", [vreg_op("%r_g4_dst"), imm(quartet_bytes as u64)]));
        }
    }
    if loop_q {
        body.emit(Line::scalar(Alu::AddU32, "%r_g4_q", [vreg_op("%r_g4_q"), imm(step_q as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_g4", [vreg_op("%r_g4_q"), imm(num_quartets as u64)]));
        body.emit(Line::guarded("%p_g4", false, Typed::Bra { target: format!("L_G4_Q_{tag}") }));
    }
}

/// Whether Hopper `2×1` cluster B-multicast can symmetrically peer-slice B across both CTAs
/// (`Rank 0` loads the first half / gate, `Rank 1` loads the second half / up).
pub fn hopper_mcast_b_peer_sliced(
    dtype: MmaDType,
    b_kn_swz: Option<SwizzleMode>,
    rows_b: u32,
    swiglu_b_segments: u32,
) -> bool {
    if swiglu_b_segments == 2 {
        return true;
    }
    if swiglu_b_segments != 0 {
        return false;
    }
    if let Some(b_swz) = b_kn_swz {
        let elem_bytes = match dtype {
            MmaDType::Tf32 => 4u32,
            MmaDType::Bf16 | MmaDType::F16 => 2u32,
            _ => 1u32,
        };
        let b_atom_bytes = tma_atom_bytes(dtype, b_swz, rows_b);
        let b_seg_atoms = (rows_b * elem_bytes).checked_div(b_atom_bytes).unwrap_or(1).max(1);
        b_seg_atoms >= 2 && b_seg_atoms.is_multiple_of(2)
    } else {
        rows_b >= 16 && rows_b.is_multiple_of(2)
    }
}

/// Emits MN-major 2D (`g_reg = None`) or 3D (`g_reg = Some(g)`) TMA loads for N-minor `B[K, N]` /
/// `W[G, K, N]` into SMEM `[b_base_reg ..]` as contiguous N-swizzle atoms (gate atoms followed by
/// up atoms when `is_gated`, sharing uniform stride `LBO = tile_k * b_atom_bytes`).
///
/// Uses `%r_bcol_u` as the N-coordinate scratch register and leaves `k_reg` unmodified so callers
/// can run A's K-atom TMA loop immediately afterward. A gated pair's values are read from `up_map` at
/// `up_cols` columns past the gates' (the same B's `ldo`, or none of the values' own map where B lies in
/// two parts).
/// Geometry of N-minor (`b_kn`) B TMA swizzle atoms shared by `emit_tma_kn_b_atoms` and
/// interleaved A/B emission in `persistent::emit_tma_2d_atoms_stage4`.
pub(crate) struct KnTmaBAtoms {
    pub(crate) b_seg_atoms: u32,
    pub(crate) b_atom_elems: u32,
    pub(crate) b_atom_smem_bytes: u32,
    pub(crate) segments: u32,
}

impl KnTmaBAtoms {
    pub(crate) fn new(dtype: MmaDType, b_swz: SwizzleMode, tile_k: u32, rows_b: u32, is_gated: bool) -> Self {
        let elem_bytes = match dtype {
            MmaDType::Tf32 => 4u32,
            MmaDType::Bf16 | MmaDType::F16 => 2u32,
            _ => 1u32,
        };
        let seg_n = if is_gated { rows_b / 2 } else { rows_b };
        let b_atom_bytes = tma_atom_bytes(dtype, b_swz, seg_n);
        let b_seg_atoms = (seg_n * elem_bytes).checked_div(b_atom_bytes).unwrap_or(1).max(1);
        let b_atom_elems = b_atom_bytes / elem_bytes;
        let b_atom_smem_bytes = tile_k * b_atom_bytes;
        let segments = if is_gated { 2u32 } else { 1u32 };
        Self { b_seg_atoms, b_atom_elems, b_atom_smem_bytes, segments }
    }

    pub(crate) fn total_atoms(&self) -> u32 {
        self.segments * self.b_seg_atoms
    }

    /// Emits the `idx`-th N-minor B TMA atom (`0..self.total_atoms()`), advancing `%r_bcol_u`
    /// along each segment so callers can interleave A and B TMA atoms cleanly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_one(
        &self,
        body: &mut ins::PtxBody,
        idx: u32,
        tmap_reg: &str,
        b_base_reg: &str,
        n_reg: &str,
        k_reg: &str,
        g_reg: Option<&str>,
        (up_map, up_cols): (&str, &str),
        bar_reg: &str,
        cluster: TmaLoadCluster<'_>,
    ) {
        let seg = idx / self.b_seg_atoms;
        let atom = idx % self.b_seg_atoms;
        let map = if seg == 0 { tmap_reg } else { up_map };
        if atom == 0 {
            if seg == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_bcol_u", [vreg_op(n_reg)]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_cols)]));
            }
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op("%r_bcol_u"), imm(self.b_atom_elems as u64)]));
        }
        let mode = TmaCopyMode::Load { bar: bar_reg, cluster: cluster.to_cute() };
        emit_tma_kn_atom(body, mode, b_base_reg, idx * self.b_atom_smem_bytes, map, k_reg, g_reg);
    }
}

fn emit_tma_kn_atom(
    body: &mut ins::PtxBody,
    mode: TmaCopyMode<'_>,
    base_reg: &str,
    off: u32,
    map: &str,
    k_reg: &str,
    g_reg: Option<&str>,
) {
    let dst = (base_reg, off);
    if let Some(g) = g_reg {
        cute::emit_tma_copy(body, 3, mode, dst, map, &["%r_bcol_u", k_reg, g]);
    } else {
        cute::emit_tma_copy(body, 2, mode, dst, map, &["%r_bcol_u", k_reg]);
    }
}

/// Emits N-minor (`b_kn`) B TMA swizzle atoms (`b_seg_atoms` per segment across `n_reg`), leaving
/// `k_reg` unchanged so a caller can run A's K-atom TMA loop beside it. A gated pair's values are
/// read from `up_map` at `up_cols` columns past the gates' (the same B's `ldo`, or none of the
/// values' own map where B lies in two parts).
#[allow(clippy::too_many_arguments)]
pub fn emit_tma_kn_b_atoms(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    b_swz: SwizzleMode,
    tile_k: u32,
    rows_b: u32,
    tmap_reg: &str,
    b_base_reg: &str,
    n_reg: &str,
    k_reg: &str,
    g_reg: Option<&str>,
    (up_map, up_cols): (&str, &str),
    bar_reg: &str,
    is_gated: bool,
    cluster: TmaLoadCluster<'_>,
) {
    let kn = KnTmaBAtoms::new(dtype, b_swz, tile_k, rows_b, is_gated);
    let mode = TmaCopyMode::Load { bar: bar_reg, cluster: cluster.to_cute() };
    let emit_atom = |body: &mut ins::PtxBody, base_reg: &str, off: u32, map: &str| {
        emit_tma_kn_atom(body, mode, base_reg, off, map, k_reg, g_reg);
    };

    if let TmaLoadCluster::PeerSlicedMulticast { rank, .. } = cluster {
        if is_gated {
            // Rank 0 multicasts gate (`seg = 0`), Rank 1 multicasts up (`seg = 1`).
            body.emit(Line::guarded("%p_leader", true, Typed::Bra { target: "L_MCAST_B_UP".into() }));
            body.emit(Line::scalar(Alu::MovU32, "%r_bcol_u", [vreg_op(n_reg)]));
            for atom in 0..kn.b_seg_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op("%r_bcol_u"), imm((kn.b_atom_elems) as u64)]));
                }
                emit_atom(body, b_base_reg, atom * kn.b_atom_smem_bytes, tmap_reg);
            }
            body.emit(Line::instruction(Typed::Bra { target: "L_MCAST_B_DONE".into() }));
            body.emit(Line::Label("L_MCAST_B_UP".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_cols)]));
            for atom in 0..kn.b_seg_atoms {
                if atom > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op("%r_bcol_u"), imm((kn.b_atom_elems) as u64)]));
                }
                emit_atom(body, b_base_reg, (kn.b_seg_atoms + atom) * kn.b_atom_smem_bytes, up_map);
            }
            body.emit(Line::Label("L_MCAST_B_DONE".into()));
            return;
        }
        let half_atoms = kn.b_seg_atoms / 2;
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bcol_u", [vreg_op(&rank), imm((half_atoms * kn.b_atom_elems) as u64), vreg_op(&n_reg)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bbase_m", [vreg_op(rank), imm((half_atoms * kn.b_atom_smem_bytes).into()), vreg_op(b_base_reg)]));
        for atom in 0..half_atoms {
            if atom > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op("%r_bcol_u"), imm((kn.b_atom_elems) as u64)]));
            }
            emit_atom(body, "%r_bbase_m", atom * kn.b_atom_smem_bytes, tmap_reg);
        }
        return;
    }

    for idx in 0..kn.total_atoms() {
        kn.emit_one(body, idx, tmap_reg, b_base_reg, n_reg, k_reg, g_reg, (up_map, up_cols), bar_reg, cluster);
    }
}

/// Emission-free ISA plan, launch geometry, and formal launch ABI shared by Stage 4 GEMM,
/// grouped-GEMM, Split-K GEMV, LinearCe, specialized GEMM, and hook-epilogue planners and emitters.
#[derive(Debug, Clone)]
pub struct PlannedGemmKernel {
    pub target_sm: TargetSm,
    pub isa_plan: LegalizedIsaPlan,
    pub launch_plan: Option<GemmLaunchPlan>,
    pub exec_family: ProductPath,
    pub b_kn_swz: Option<SwizzleMode>,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub formal_abi: FormalKernelAbi,
    pub(crate) kernel_name: String,
    pub(crate) params: Vec<PtxParam>,
}

impl PlannedGemmKernel {
    pub(crate) fn auxiliary(
        target_sm: TargetSm, isa_plan: LegalizedIsaPlan, plan: GemmLaunchPlan, kernel_name: String,
        abi: (Vec<PtxParam>, FormalKernelAbi),
    ) -> Self {
        let threads_per_block = abi.1.required_block[0];
        let kernel = Self::for_plan(target_sm, isa_plan, plan, plan.family, None, kernel_name, abi);
        Self { tmem_columns: 0, threads_per_block, ..kernel }
    }

    pub(crate) fn for_plan(
        target_sm: TargetSm,
        isa_plan: LegalizedIsaPlan,
        plan: GemmLaunchPlan,
        exec_family: ProductPath,
        b_kn_swz: Option<SwizzleMode>,
        kernel_name: String,
        (params, formal_abi): (Vec<PtxParam>, FormalKernelAbi),
    ) -> Self {
        Self {
            target_sm,
            isa_plan,
            launch_plan: Some(plan),
            exec_family,
            b_kn_swz,
            tmem_columns: plan.tmem_columns,
            threads_per_block: plan.threads_per_block,
            formal_abi,
            kernel_name,
            params,
        }
    }
}

/// Legalizes an auxiliary non-MMA GEMM-family ISA request (Split-K GEMV, LinearCe merge, or
/// hook epilogue) against caller-supplied `facts`, enforcing `facts.target_sm == req.target_sm`.
pub(crate) fn legalize_gemm_aux_request(
    req: IsaRequest,
    facts: NvidiaTargetFacts,
    version_dtype: MmaDType,
    output_dtype: GemmOutputDType,
) -> Result<LegalizedIsaPlan, GemmPlanError> {
    if facts.target_sm != req.target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let mut isa_plan =
        legalize_nvidia_request_with_facts(req, facts).map_err(GemmPlanError::Legalize)?;
    isa_plan.ptx_version =
        resolve_gemm_ptx_version(req.target_sm, isa_plan.ptx_version, version_dtype, output_dtype, false);
    Ok(isa_plan)
}

/// Shared ISA legalization for Stage 4 GEMM, Grouped GEMM, and LinearCe kernels, whose instructions are
/// `exec_family`'s, legalized against caller-supplied `facts`.
pub fn legalize_gemm_isa_request(
    target_sm: TargetSm,
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    exec_family: ProductPath,
    facts: NvidiaTargetFacts,
) -> Result<LegalizedIsaPlan, GemmPlanError> {
    if facts.target_sm != target_sm {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let uses_mma = exec_family == plan.family
        || matches!(
            plan.family,
            ProductPath::MmaSync(_)
        );
    let transposed_wo = super::plan::is_weight_only_tcgen05(req, plan)
        || super::plan::is_block_scaled_tcgen05_was_a(req, plan)
        || super::plan::is_blackwell_dense_swapped_ab(req, plan);
    let legalize_req = IsaRequest {
        target_sm,
        mma_dtype: req.dtype,
        tile_m: if transposed_wo { plan.tile_n } else { plan.tile_m },
        tile_n: if transposed_wo { plan.tile_m } else { plan.tile_n },
        tile_k: plan.tile_k,
        stages: plan.stages,
        smem_bytes: plan.smem_bytes,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        cluster_ctas: plan.cluster_ctas,
        allow_nonportable_cluster: false,
        uses_tma: plan.uses_tma || plan.b_uses_tma,
        uses_mma,
        uses_cta_group_2: plan.uses_cta_group_2,
        uses_clc: plan.uses_clc,
        uses_pdl: req.uses_pdl,
    };
    let mut isa_plan =
        legalize_nvidia_request_with_facts(legalize_req, facts).map_err(GemmPlanError::Legalize)?;
    // A K-major box's rows lie in the stage's swizzle; a kernel gradient's MN-major ones each in its own columns',
    // which its ABI's tensor maps state (`grouped::TgmmLoads::MnMajor`).
    if plan.uses_tma
        && !super::plan::tgmm_mn_rows(req)
        && matches!(
            exec_family,
            ProductPath::Wgmma | ProductPath::Tcgen05
        )
    {
        check_tma_swizzle_row(target_sm, req.dtype, plan.tile_k, plan.swizzle)
            .map_err(GemmPlanError::Legalize)?;
    }
    isa_plan.ptx_version = resolve_gemm_ptx_version(
        target_sm,
        isa_plan.ptx_version,
        req.dtype,
        req.output_dtype,
        req.scale_mode.is_weight_only(),
    );
    Ok(isa_plan)
}

/// Maximum resident CTAs per SM for a Blackwell `tcgen05` specialized/LinearCe kernel based on
/// SMEM, TMEM, thread, and register-file hardware budgets (`>= 1`).
pub(super) fn blackwell_min_cta_per_sm(plan: GemmLaunchPlan, facts: NvidiaTargetFacts) -> u32 {
    let cta_smem = plan.smem_bytes.saturating_add(facts.reserved_smem_per_cta).max(1);
    let by_smem = facts.smem_per_sm / cta_smem;
    let by_tmem = if plan.tmem_columns > 0 && facts.max_tmem_columns > 0 {
        facts.max_tmem_columns / plan.tmem_columns
    } else {
        facts.resident_blocks.max(1)
    };
    let by_thr = facts.resident_threads / plan.threads_per_block.max(1);
    let by_regs = facts.block_registers
        / plan.threads_per_block.saturating_mul(facts.thread_registers).max(1);
    by_smem
        .min(by_tmem)
        .min(by_thr)
        .min(by_regs)
        .min(facts.resident_blocks.max(1))
        .max(1)
}

/// Returns a half-SMEM stage count (`2..plan.stages`) that unlocks `2 CTAs/SM` on multi-wave
/// Blackwell `tcgen05` kernels (`LinearCe`, `SYRK`, `BatchedGemm`) so peer CTAs overlap epilogue
/// and TMA latency instead of occupying the full SM with a single 4-warp CTA.
pub(super) fn blackwell_half_smem_stages(
    plan: GemmLaunchPlan,
    out_tiles: u64,
    facts: NvidiaTargetFacts,
) -> Option<u32> {
    if !matches!(plan.exec_family(), ProductPath::Tcgen05)
        || plan.stages <= 2
        || out_tiles < u64::from(facts.multiprocessors)
        || plan.tmem_columns.saturating_mul(2) > facts.max_tmem_columns
        || plan.threads_per_block.saturating_mul(2) > facts.resident_threads
    {
        return None;
    }
    let half_room = (facts.smem_per_sm / 2).saturating_sub(facts.reserved_smem_per_cta);
    if plan.smem_bytes <= half_room {
        return None;
    }
    (2..plan.stages).rev().find(|&s| {
        s.saturating_mul(plan.stage_stride_bytes)
            .saturating_add(super::plan::gemm_stage_trailer_bytes(s))
            <= half_room
    })
}

/// Single-source-of-truth PTX ISA version resolution for Stage 4 dense and grouped GEMM kernels
/// (`sm_89` FP8 `mma.sync` / `cvt.rn.satfinite.e4m3x2` / `cvt.rn.f16x2.e4m3x2` requires PTX ISA >= 8.4).
pub const fn resolve_gemm_ptx_version(
    target_sm: TargetSm,
    base_version: (u32, u32),
    dtype: MmaDType,
    output_dtype: GemmOutputDType,
    weight_only: bool,
) -> (u32, u32) {
    if target_sm.supports_fp8() && !target_sm.supports_tma()
        && (weight_only
            || matches!(dtype, MmaDType::F8E4M3 | MmaDType::F8E5M2)
            || matches!(output_dtype, GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8))
        && (base_version.0 < 8 || (base_version.0 == 8 && base_version.1 < 4))
    {
        (8, 4)
    } else {
        base_version
    }
}

/// Maps non-quantizing `GemmOutputDType` to `ReductionIoDType` (`None` for FP8/MXFP8/NVFP4).
pub const fn output_to_io_dtype(out: GemmOutputDType) -> Option<ReductionIoDType> {
    match out {
        GemmOutputDType::F32 => Some(ReductionIoDType::F32),
        GemmOutputDType::Bf16 => Some(ReductionIoDType::Bf16),
        GemmOutputDType::F16 => Some(ReductionIoDType::F16),
        GemmOutputDType::F8E4M3 | GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => None,
    }
}

/// Element byte stride of a side residual or initial-accumulator tensor for `out_dtype`:
/// `F8E4M3` uses 1-byte E4M3 elements; block-quantized outputs (`MxFp8`/`NvFp4`) use FP32
/// pre-quantization residuals; `F32`/`Bf16`/`F16` match their native element width.
pub const fn epilogue_side_elem_bytes(out: GemmOutputDType) -> u32 {
    match out {
        GemmOutputDType::F32 | GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => 4,
        GemmOutputDType::Bf16 | GemmOutputDType::F16 => 2,
        GemmOutputDType::F8E4M3 => 1,
    }
}

/// Loads one residual or initial-accumulator element into `dst_f32` from `ptr_u64` (`F32`, `Bf16`,
/// `F16`, or 1-byte `F8E4M3` decoded via `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
///
/// Scratch registers used for `F8E4M3`: `%r_cvt`, `%uh0`, `%h0`, `%h1`, `%b_qf16x2`.
pub fn emit_epilogue_load_f32(
    body: &mut ins::PtxBody,
    dst_f32: &str,
    ptr_u64: &str,
    out_dtype: GemmOutputDType,
) {
    match out_dtype {
        GemmOutputDType::F32 | GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => {
            emit_scalar_load_to_f32(body, dst_f32, ptr_u64, ReductionIoDType::F32);
        }
        GemmOutputDType::Bf16 => {
            emit_scalar_load_to_f32(body, dst_f32, ptr_u64, ReductionIoDType::Bf16);
        }
        GemmOutputDType::F16 => {
            emit_scalar_load_to_f32(body, dst_f32, ptr_u64, ReductionIoDType::F16);
        }
        GemmOutputDType::F8E4M3 => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_cvt".into()], addr: ins::Addr { base: vreg_op(ptr_u64), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_cvt")]));
            body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%uh0")]));
            body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h0")]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf16x2".into() }));
            body.emit(Line::scalar(Alu::CvtF32F16, dst_f32, [vreg_op("%h0")]));
        }
    }
}

/// Emits branch-free planar-snake L2 tile coordinate mapping from flat `tile_idx` -> `(m_tile, n_tile)`.
///
/// Adjacent column bands of width `band` reverse row traversal on odd bands (`band_id & 1`),
/// maximizing L2 persistence of A and B tiles across persistent SM waves.
/// Scratch registers used: `%r_ps0..%r_ps5`, `%p_ps0`.
#[allow(clippy::too_many_arguments)]
pub fn emit_planar_snake_coords(
    body: &mut ins::PtxBody,
    tile_idx: &str,
    tiles_m: &str,
    tiles_n: &str,
    band: u32,
    m_tile_out: &str,
    n_tile_out: &str,
) {
    if band <= 1 {
        body.emit(Line::scalar(Alu::DivU32, n_tile_out, [vreg_op(tile_idx), vreg_op(tiles_m)]));
        body.emit(Line::scalar(Alu::RemU32, m_tile_out, [vreg_op(tile_idx), vreg_op(tiles_m)]));
        return;
    }
    body.emit(Line::scalar(Alu::MulLoU32, "%r_ps0", [vreg_op(tiles_m), imm(band as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_ps1", [vreg_op(tile_idx), vreg_op("%r_ps0")]));
    body.emit(Line::scalar(Alu::RemU32, "%r_ps2", [vreg_op(tile_idx), vreg_op("%r_ps0")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_ps3", [vreg_op("%r_ps1"), imm(band as u64)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ps4", [vreg_op(tiles_n), vreg_op("%r_ps3")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_ps4", [vreg_op("%r_ps4"), imm(band as u64)]));
    body.emit(Line::scalar(Alu::DivU32, m_tile_out, [vreg_op("%r_ps2"), vreg_op("%r_ps4")]));
    body.emit(Line::scalar(Alu::RemU32, "%r_ps5", [vreg_op("%r_ps2"), vreg_op("%r_ps4")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_ps0", [vreg_op("%r_ps1"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_ps0", [vreg_op("%r_ps0"), imm(0)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ps0", [vreg_op(tiles_m), imm(1)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ps0", [vreg_op("%r_ps0"), vreg_op(m_tile_out)]));
    body.emit(Line::scalar(Alu::SelpU32, m_tile_out, [vreg_op("%r_ps0"), vreg_op(m_tile_out), vreg_op("%p_ps0")]));
    body.emit(Line::scalar(Alu::AddU32, n_tile_out, [vreg_op("%r_ps3"), vreg_op("%r_ps5")]));
}

/// Row-mapping mode when cooperatively staging a row-major tile `[tile_rows, tile_k]` into SMEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileRowSource<'a> {
    /// Direct global row `base_row + lr`, bounded by `row_lim`.
    Direct { base_row: &'a str, row_lim: &'a str },
    /// Gathered global row `gather_ptr[base_row + lr]` with signed bounds clamping `[0, m_src)`.
    Gathered {
        base_row: &'a str,
        row_lim: &'a str,
        gather_ptr: &'a str,
        m_src: &'a str,
    },
    /// Like [`Gathered`](Self::Gathered), with the tile's `[tile_rows]` resolved source row indices
    /// (`0xFFFFFFFF` sentinel for invalid/OOB rows) cached once per tile in SMEM at `smem_base + smem_off`.
    GatheredCached {
        smem_base: &'a str,
        smem_off: u32,
    },
    /// SwiGLU concatenated-halves B layout (`B[0..ldo]` = gate, `B[ldo..2*ldo]` = up) split into
    /// two warp halves (`warp_n = tile_rows / 2`, `warp_half = warp_n / 2`):
    /// within each warp half `w ∈ {0, 1}`, rows `0..warp_half` read `gate[base_out_col + w*warp_half + r]`
    /// and rows `warp_half..warp_n` read `up[ldo + base_out_col + w*warp_half + r]`; or, where the values lie
    /// in a buffer of their own (`up`, the 64-bit register with its address: B in two parts), the gates'
    /// own rows `base_out_col + w*warp_half + r` of it.
    SwigluHalves {
        base_out_col: &'a str,
        ldo: &'a str,
        up: Option<&'a str>,
        warp_n: u32,
    },
}

/// The register holding a row's length of B's step scales (`GemmScaleMode::StepScales1x128`'s `sfb`, a row each
/// 128 steps of K): `%r_N`, a scale each column, or `%r_sfb_n` (`emit_step_scale_row`) where they lie one each 128
/// columns (`tiled`, `[.., K / 128, ceil(N / 128)]`: blockwise FP8's 128×128 weight blocks, read where they lie).
pub(crate) const fn step_scale_row(tiled: bool) -> &'static str {
    if tiled { "%r_sfb_n" } else { "%r_N" }
}

/// Sets `%r_sfb_n` (`step_scale_row`) where B's step scales lie one each 128 columns, once `%r_N` holds N.
pub(crate) fn emit_step_scale_row(body: &mut ins::PtxBody, tiled: bool) {
    if tiled {
        body.emit(Line::scalar(Alu::AddU32, "%r_sfb_n", [vreg_op("%r_N"), imm(127)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_sfb_n", [vreg_op("%r_sfb_n"), imm(7)]));
    }
}

/// The register with output column `col`'s place in its row of B's step scales (`step_scale_row`): the column, or
/// its block of 128 (`%r_sfb_c`) where they lie one each 128 columns.
pub(crate) fn emit_step_scale_column(body: &mut ins::PtxBody, col: &str, tiled: bool) -> String {
    if !tiled {
        return col.to_string();
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_sfb_c", [vreg_op(col), imm(7)]));
    "%r_sfb_c".into()
}

/// The registers B's step scales lying one each 128 columns use (`emit_step_scale_row`, `emit_step_scale_column`).
pub(crate) fn step_scale_registers() -> PtxRegDecl {
    PtxRegDecl::named(PtxType::U32, &["%r_sfb_n", "%r_sfb_c"])
}

/// Puts in `lr_reg` the row of the operand that tile row `lr_reg` is (`row_src`), and whether there is one
/// (and `%p_k_in` holds) in `%p_r_in`; where the caller reads the row from the operand at `base`, returns the
/// 64-bit register holding the address of row 0 of the buffer that row lies in: `base`, or `%rd_ep_ptr` set
/// to a gated pair's values' own buffer where the row is a value's there (`TileRowSource::SwigluHalves::up`),
/// which the caller reads the row from before it writes `%rd_ep_ptr` again.
pub(crate) fn emit_resolve_tile_row<'a>(
    body: &mut ins::PtxBody,
    row_src: TileRowSource<'_>,
    lr_reg: &str,
    mut base: &'a str,
) -> &'a str {
    emit_resolve_tile_row_inner(body, row_src, lr_reg, Some(&mut base), false);
    base
}

/// Resolves a tile row for an operand read program (`staging::emit_read_fragment`): when
/// `routed_rows` is true on `TileRowSource::Gathered`, validates `gather[slot] < m_src` into
/// `%p_r_in` and returns the routed `slot` (`[0, M_out)`) in `lr_reg` instead of `gather[slot]`.
pub(crate) fn emit_resolve_tile_row_for_read(
    body: &mut ins::PtxBody,
    row_src: TileRowSource<'_>,
    lr_reg: &str,
    routed_rows: bool,
) {
    emit_resolve_tile_row_inner(body, row_src, lr_reg, None, routed_rows);
}

fn emit_resolve_tile_row_inner(
    body: &mut ins::PtxBody,
    row_src: TileRowSource<'_>,
    lr_reg: &str,
    base: Option<&mut &str>,
    routed_rows: bool,
) {
    match row_src {
        TileRowSource::Direct { base_row, row_lim } => {
            body.emit(Line::scalar(Alu::AddU32, lr_reg, [vreg_op(base_row), vreg_op(lr_reg)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op(lr_reg), vreg_op(row_lim)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SelpU32, lr_reg, [vreg_op(lr_reg), imm(0), vreg_op("%p_r_in")]));
        }
        TileRowSource::Gathered {
            base_row,
            row_lim,
            gather_ptr,
            m_src,
        } => {
            body.emit(Line::scalar(Alu::AddU32, lr_reg, [vreg_op(base_row), vreg_op(lr_reg)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op(lr_reg), vreg_op(row_lim)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            // Load the gather-table entry under the row predicate without branching so tile row loads overlap.
            body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [imm(0)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(lr_reg), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(gather_ptr), vreg_op("%rd_ep_off")]));
            body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), vreg_op(m_src)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            let resolved = if routed_rows { lr_reg } else { "%r_src_row" };
            body.emit(Line::scalar(Alu::SelpU32, &lr_reg, [vreg_op(&resolved), imm(0), vreg_op("%p_r_in")]));
        }
        TileRowSource::GatheredCached { smem_base, smem_off } => {
            debug_assert!(!routed_rows, "GatheredCached does not carry routed slot indices");
            body.emit(Line::scalar(Alu::ShlB32, "%r_src_row", [vreg_op(lr_reg), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_src_row", [vreg_op("%r_src_row"), vreg_op(smem_base)]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr { base: vreg_op("%r_src_row"), offset: smem_off as i64 } }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SelpU32, lr_reg, [vreg_op("%r_src_row"), imm(0), vreg_op("%p_r_in")]));
        }
        TileRowSource::SwigluHalves {
            base_out_col,
            ldo,
            up,
            warp_n,
        } => {
            let warp_half = warp_n / 2;
            // `w = lr / warp_n`, `rem = lr % warp_n`, `is_up = rem >= warp_half`,
            // `out_c = base_out_col + w * warp_half + (rem % warp_half)` (`< ldo`),
            // `global_row = is_up ? (ldo + out_c) : out_c`.
            body.emit(Line::scalar(Alu::DivU32, "%r_src_row", [vreg_op(&lr_reg), imm(warp_n as u64)]));
            body.emit(Line::scalar(Alu::RemU32, &lr_reg, [vreg_op(&lr_reg), imm(warp_n as u64)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_r_in", [vreg_op(lr_reg), imm(warp_half as u64)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op(lr_reg), imm(warp_half as u64)]));
            body.emit(Line::scalar(Alu::SelpU32, lr_reg, [vreg_op("%r_remk"), vreg_op(lr_reg), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::MadLoU32, lr_reg, [vreg_op("%r_src_row"), imm(warp_half as u64), vreg_op(lr_reg)]));
            body.emit(Line::scalar(Alu::AddU32, &lr_reg, [vreg_op(&base_out_col), vreg_op(&lr_reg)]));
            // A value's row: `ldo` rows on in the same B, or the gate's own in the values' buffer, its row
            // base `%rd_ep_ptr` (`up`).
            match up {
                Some(up) => {
                    if let Some(base) = base {
                        body.emit(Line::scalar(Alu::SelpB64, "%rd_ep_ptr", [vreg_op(up), vreg_op(base), vreg_op("%p_r_in")]));
                        *base = "%rd_ep_ptr";
                    }
                    body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [vreg_op(lr_reg)]));
                }
                None => {
                    body.emit(Line::scalar(Alu::AddU32, "%r_remk", [vreg_op(&lr_reg), vreg_op(&ldo)]));
                    body.emit(Line::scalar(Alu::SelpU32, "%r_src_row", [vreg_op("%r_remk"), vreg_op(lr_reg), vreg_op("%p_r_in")]));
                }
            };
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op(&lr_reg), vreg_op(&ldo)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SelpU32, lr_reg, [vreg_op("%r_src_row"), imm(0), vreg_op("%p_r_in")]));
        }
    }
}

/// How a staged tile's rows lie in shared memory (`emit_stage_rowmajor_tile_to_smem`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageLayout {
    /// Each row whole after the last.
    Rows,
    /// The tensor cores' core matrices: 8 rows of 16 bytes together (LBO 128, SBO eight rows).
    CoreMatrix,
    /// Each row whole after the last, its 16-byte pieces swizzled by its row:
    /// byte offset `off ^= (row << row_shl) & byte_mask` (matching `recurrence/chunk_bwd.rs::bank_bits`),
    /// placing the same piece of eight rows in eight distinct 16-byte bank groups for every `row_bytes`
    /// divisible by 32 (including 32B/64B pitches and `NMinorB` `ldmatrix.trans`).
    Swizzled { row_shl: u32, byte_mask: u32 },
}

impl StageLayout {
    /// Bank-conflict-free SMEM row swizzle for any `row_bytes` divisible by 16, delegated to the
    /// shared [`crate::codegen::tma::row_bank_bits`] bank-bit derivation.
    pub(crate) const fn swizzled(row_bytes: u32) -> Self {
        let (row_shl, byte_mask) = crate::codegen::tma::row_bank_bits(row_bytes);
        if byte_mask == 0 {
            Self::Rows
        } else {
            Self::Swizzled { row_shl, byte_mask }
        }
    }
}

/// Copies the row-major tile `[tile_rows, tile_k]` from global memory to `[sbase + smem_off .. +total_bytes]` in shared
/// memory as `layout` lays its rows, zeros where a row or its columns end.
///
/// The threads copy pieces of 16 bytes with `cp.async.cg` where every piece starts at a multiple of 16 bytes: the operand
/// at `gptr` does, and its rows of `k_bytes` lie a multiple of 16 bytes apart. Otherwise they load and store one element
/// at a time, each thread those of the same pieces. Neither is known before the launch, so the caller waits for both: for
/// the copies, and for what the threads wrote themselves.
#[allow(clippy::too_many_arguments)]
pub fn emit_stage_rowmajor_tile_to_smem(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    tile_rows: u32,
    tile_k: u32,
    threads: u32,
    sbase: &str,
    smem_off: u32,
    gptr: &str,
    k_bytes: &str,
    k_off: &str,
    row_src: TileRowSource<'_>,
    layout: StageLayout,
    tag: &str,
) {
    emit_stage_rows(
        body, dtype, (tile_rows, tile_k), threads, (sbase, smem_off), gptr, (k_bytes, k_off), row_src, layout,
        Copies::Either, tag,
    );
}

/// Bank-conflict-free SMEM swizzle for non-TMA `mma.sync` row-major stages:
/// returns `(StageLayout::Swizzled { row_shl, byte_mask }, offset_shr)` for any power-of-two
/// `row_bytes >= 32` (`32, 64, 128, 256, 512, ...`), else `(StageLayout::Rows, 0)`. Matches
/// [`emit_mma_sync_row_swizzle`] bit-for-bit.
pub(crate) const fn mma_sync_row_swizzle(row_bytes: u32) -> (StageLayout, u32) {
    if row_bytes >= 32 && row_bytes.is_power_of_two() {
        match StageLayout::swizzled(row_bytes) {
            layout @ StageLayout::Swizzled { row_shl, .. } => {
                (layout, row_bytes.trailing_zeros() - row_shl)
            }
            _ => (StageLayout::Rows, 0),
        }
    } else {
        (StageLayout::Rows, 0)
    }
}

/// Applies the inverse SMEM swizzle on `offset` for `ldmatrix` in `mma.sync` kernels:
/// TMA operands use [`emit_tma_swizzle`]; non-TMA `StageLayout::Swizzled` operands apply
/// `offset ^= ((offset >> shift) & byte_mask)`.
pub(crate) fn emit_mma_sync_row_swizzle(
    body: &mut ins::PtxBody,
    offset: &str,
    tmp: &str,
    uses_tma: bool,
    tma_swizzle: crate::codegen::ir::SwizzleMode,
    row_layout: (StageLayout, u32),
) {
    if uses_tma {
        crate::codegen::tma::emit_tma_swizzle(body, offset, tmp, tma_swizzle);
    } else if let (StageLayout::Swizzled { byte_mask, .. }, shift) = row_layout {
        body.emit(Line::scalar(Alu::ShrU32, tmp, [vreg_op(offset), imm(shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, tmp, [vreg_op(tmp), imm(byte_mask as u64)]));
        body.emit(Line::scalar(Alu::XorB32, offset, [vreg_op(offset), vreg_op(tmp)]));
    }
}

/// How a staged tile's pieces are copied (`emit_stage_rows`): 16 bytes at a time by `cp.async` where every piece
/// starts at a multiple of 16 bytes, which the launch tells (its operand's start and its rows' length, `Either`),
/// or element by element (`Elements`: rows no ABI holds to whole pieces).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Copies {
    Either,
    Elements,
}

fn core_matrix_address(body: &mut impl ins::EmitPtx, row_bytes: u32, sbase: &str, smem_off: u32) {
    body.emit(Line::scalar(Alu::ShrU32, "%r_dst", [vreg_op("%r_lr"), imm(3)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_dst", [vreg_op("%r_dst"), imm((8 * row_bytes) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_remk", [vreg_op("%r_lc"), imm(4)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_remk", [vreg_op("%r_remk"), imm(7)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_remk")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_lr"), imm(7)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_remk", [vreg_op("%r_remk"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_remk")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_lc"), imm(15)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_remk")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_dst")]));
    if smem_off > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(smem_off.into())]));
    }
}

/// [`emit_stage_rowmajor_tile_to_smem`], its pieces copied as `copies` says.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_stage_rows(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    (tile_rows, tile_k): (u32, u32),
    threads: u32,
    (sbase, smem_off): (&str, u32),
    gptr: &str,
    (k_bytes, k_off): (&str, &str),
    row_src: TileRowSource<'_>,
    layout: StageLayout,
    copies: Copies,
    tag: &str,
) {
    let row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let total_bytes = tile_rows * row_bytes;
    let vec_stride = threads * 16;
    let n_vecs = total_bytes.div_ceil(vec_stride).max(1);
    let warps = threads / 32;
    let total_vecs = total_bytes / 16;
    let stripe_warps = matches!(row_src, TileRowSource::GatheredCached { .. })
        && total_bytes < vec_stride
        && total_bytes.is_multiple_of(16)
        && threads.is_multiple_of(32)
        && warps > 1
        && total_vecs > 0
        && total_vecs.is_multiple_of(warps);

    let paths: &[bool] = match copies {
        Copies::Either => &[true, false],
        Copies::Elements => &[false],
    };
    if copies == Copies::Either {
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_remk", [vreg_op(gptr)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_remk", [vreg_op("%r_remk"), vreg_op(k_bytes)]));
        // A gated pair's values in their own buffer are read 16 bytes at a time only where it too is aligned.
        if let TileRowSource::SwigluHalves { up: Some(up), .. } = row_src {
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_lr", [vreg_op(&up)]));
            body.emit(Line::scalar(Alu::OrB32, "%r_remk", [vreg_op("%r_remk"), vreg_op("%r_lr")]));
        }
        body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_remk"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_v", [vreg_op("%r_remk"), imm(0)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_SCAL_{tag}") }));
    }

    for &whole in paths {
        let path = if whole { "CP" } else { "EL" };
        if !whole && copies == Copies::Either {
            body.emit(Line::instruction(Typed::Bra { target: format!("L_STG_DONE_{tag}") }));
            body.emit(Line::Label(format!("L_SCAL_{tag}")));
        }
        for v in 0..n_vecs {
            let off_bytes = v * vec_stride;
            if stripe_warps {
                // Distribute contiguous 16B vectors evenly across all warps so every warp
                // participates in copying and consumes fresh cached gather addresses.
                let per_warp = total_vecs / warps;
                body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_tid"), imm(31)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_lc"), imm(per_warp as u64)]));
                body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_{path}_{tag}_{v}") }));
                body.emit(Line::scalar(Alu::ShrU32, "%r_off", [vreg_op("%r_tid"), imm(5)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_off"), imm(per_warp as u64), vreg_op("%r_lc")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_off"), imm(4)]));
            } else {
                if off_bytes == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_off", [vreg_op("%r_t16")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_t16"), imm(off_bytes as u64)]));
                }
                // Every thread's pieces within the tile where it is whole rounds of them: no branch between the pieces'
                // copies, whose loads then issue together.
                if !total_bytes.is_multiple_of(vec_stride) {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_off"), imm(total_bytes as u64)]));
                    body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_{path}_{tag}_{v}") }));
                }
            }
            if row_bytes.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_off"), imm(row_bytes.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_off"), imm((row_bytes - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_off"), imm(row_bytes as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_off"), imm(row_bytes as u64)]));
            }
            if let StageLayout::Swizzled { row_shl, byte_mask } = layout {
                // Bank-conflict-free row swizzle (`off ^ ((row << row_shl) & byte_mask)`):
                // keeps each 16B piece inside its own row while spreading 8 rows across 8 bank groups.
                body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_lr"), imm(row_shl as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_dst", [vreg_op("%r_dst"), imm(byte_mask as u64)]));
                body.emit(Line::scalar(Alu::XorB32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_off")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_dst")]));
                if smem_off > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(smem_off as u64)]));
                }
            }
            if layout == StageLayout::CoreMatrix {
                // Core matrix (8 rows x 16B = 128B, LBO = 128, SBO = 8 * row_bytes).
                core_matrix_address(body, row_bytes, sbase, smem_off);
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), vreg_op(k_off)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op(k_bytes)]));
            let row_base = emit_resolve_tile_row(body, row_src, "%r_lr", gptr);
            if layout == StageLayout::Rows {
                if smem_off == 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_off")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), imm(smem_off as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_off")]));
                }
            }
            body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op(k_bytes), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_remk", [vreg_op("%r_remk"), imm(16)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_remk"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op(k_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op(&row_base)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            emit_gathered_packet(body, whole, "%rd_ep_ptr", 0, dtype);
            body.emit(Line::Label(format!("L_{path}_{tag}_{v}")));
        }
    }
    body.emit(Line::Label(format!("L_STG_DONE_{tag}")));
}

fn emit_gathered_packet(
    body: &mut ins::PtxBody, whole: bool, src: &str, dst_off: u32, dtype: MmaDType,
) {
    if whole {
        body.emit(Line::instruction(Typed::CpAsync {
            dst: ("%r_dst", dst_off).into(), src: src.into(), bytes: 16,
            cache_global: true, src_bytes: Some(vreg_op("%r_remk")),
        }));
        return;
    }
    let (bytes, ty, elem, zero) = match dtype {
        MmaDType::Tf32 => (4, PtxTy::U32, "%r_cvt", Alu::MovU32),
        MmaDType::Bf16 | MmaDType::F16 => (2, PtxTy::U16, "%uh0", Alu::MovU16),
        MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 =>
            (1, PtxTy::U8, "%r_cvt", Alu::MovU32),
    };
    for byte in (0..16u32).step_by(bytes) {
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_v", [vreg_op("%r_remk"), imm(byte.into())]));
        body.emit(Line::scalar(zero, elem, [imm(0)]));
        body.emit(Line::guarded("%p_v", false, Typed::read(ins::Space::Global, ty, (src, byte), &[elem])));
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, ty, ("%r_dst", dst_off + byte), &[elem])));
    }
}

/// Shared staging parameters for gathered-row `cp.async` staging into SMEM.
#[derive(Clone, Copy)]
pub(crate) struct GatheredStageSpec<'a> {
    pub(crate) dtype: MmaDType,
    pub(crate) tile_rows: u32,
    pub(crate) tile_k: u32,
    pub(crate) threads: u32,
    pub(crate) sbase: &'a str,
    pub(crate) gptr: &'a str,
    pub(crate) k_bytes: &'a str,
    pub(crate) k_off: &'a str,
    pub(crate) rows: &'a str,
    pub(crate) valid_bytes: &'a str,
    pub(crate) aligned: &'a str,
    pub(crate) tag: &'a str,
}

/// Copies a gathered `[tile_rows, tile_k]` tile to `sbase` in zero-bank-conflict `SwizzleMode::B128`
/// atom layout directly matching `tcgen05.mma` `B128` descriptors (`row_bytes % 128 == 0`,
/// `tile_rows % 8 == 0`, `threads % 64 == 0`). Eight lanes cooperate per row (`src_row` loaded once
/// across all 128 B atoms); the XOR swizzle offset is invariant across the `threads / 8` row step.
pub(crate) fn emit_stage_cached_gathered_rows_b128(body: &mut ins::PtxBody, spec: GatheredStageSpec<'_>) {
    let GatheredStageSpec {
        dtype, tile_rows, tile_k, threads, sbase, gptr, k_bytes, k_off, rows, valid_bytes, aligned, tag,
    } = spec;
    let row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    assert!(
        row_bytes > 0
            && row_bytes.is_multiple_of(128)
            && tile_rows.is_multiple_of(8)
            && threads.is_multiple_of(64),
        "B128 gathered-A stage requires 128B row multiple and 8-row/64-thread alignment ({tile_rows}x{row_bytes}, t={threads})"
    );
    let n_atoms = row_bytes / 128;
    let atom_stride = tile_rows * 128;
    let row_step = threads / 8;
    let dst_step = row_step * 128;

    if row_bytes.is_power_of_two() {
        body.emit(Line::scalar(Alu::ShrU32, "%r_ep_rb", [vreg_op(&valid_bytes), imm((row_bytes.trailing_zeros()) as u64)]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, "%r_ep_rb", [vreg_op(valid_bytes), imm(row_bytes as u64)]));
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_st0", [vreg_op("%r_t16"), imm(4)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_off", [vreg_op("%r_st0"), imm(3)]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_off"), vreg_op("%r_ep_rb")]));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_B128_DONE_{tag}") }));
    body.emit(Line::scalar(Alu::AndB32, "%r_ep_gv", [vreg_op("%r_st0"), imm(7)]));
    body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_ep_gv"), vreg_op("%r_off")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(7)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(4)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_off"), imm(7)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op(sbase)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_ep_gv", [vreg_op("%r_ep_gv"), imm(4)]));
    if n_atoms <= 2 {
        let len_regs = ["%r_st0", "%r_st1"];
        let ptr_regs = ["%rd_ep_ptr0", "%rd_ep_ptr1"];
        for atom in 0..n_atoms as usize {
            if atom == 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op(k_off), vreg_op("%r_ep_gv")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), imm(128)]));
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op(k_bytes)]));
            body.emit(Line::scalar(Alu::SubU32, len_regs[atom], [vreg_op(k_bytes), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MinU32, len_regs[atom], [vreg_op(len_regs[atom]), imm(16)]));
            body.emit(Line::scalar(Alu::SelpU32, len_regs[atom], [vreg_op(len_regs[atom]), imm(0), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_lc"), imm(0), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, &ptr_regs[atom], [vreg_op(&gptr), vreg_op("%rd_ep_off")]));
        }
    }
    body.emit(Line::guarded(aligned, true, Typed::Bra { target: format!("L_B128_SCAL_{tag}") }));

    for whole in [true, false] {
        let walk = if whole { format!("L_B128_VEC_{tag}") } else { format!("L_B128_SCAL_{tag}") };
        if !whole {
            body.emit(Line::instruction(Typed::Bra { target: format!("L_B128_DONE_{tag}") }));
        }
        body.emit(Line::Label(walk.to_string()));
        body.emit(Line::scalar(Alu::ShlB32, "%r_remk", [vreg_op("%r_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_remk", [vreg_op(rows), vreg_op("%r_remk")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%r_remk") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_lr", [vreg_op("%r_src_row"), imm(0), vreg_op("%p_r_in")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op(k_bytes)]));
        if n_atoms <= 2 {
            let len_regs = ["%r_st0", "%r_st1"];
            let ptr_regs = ["%rd_ep_ptr0", "%rd_ep_ptr1"];
            for atom in 0..n_atoms as usize {
                body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op(len_regs[atom]), imm(0), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_st_tmp", [vreg_op(ptr_regs[atom]), vreg_op("%rd_ep_off")]));
                emit_gathered_packet(body, whole, "%rd_st_tmp", atom as u32 * atom_stride, dtype);
            }
        } else {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(&gptr), vreg_op("%rd_ep_off")]));
            for atom in 0..n_atoms {
                if atom == 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op(k_off), vreg_op("%r_ep_gv")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), imm(128)]));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op(k_bytes)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_v", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
                body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op(k_bytes), vreg_op("%r_lc")]));
                body.emit(Line::scalar(Alu::MinU32, "%r_remk", [vreg_op("%r_remk"), imm(16)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_remk"), imm(0), vreg_op("%p_v")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_lc"), imm(0), vreg_op("%p_v")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_st_tmp", [vreg_op("%rd_ep_ptr"), vreg_op("%rd_ep_off")]));
                emit_gathered_packet(body, whole, "%rd_st_tmp", atom * atom_stride, dtype);
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), imm(row_step as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(dst_step as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_off"), vreg_op("%r_ep_rb")]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: walk.to_string() }));
    }
    body.emit(Line::Label(format!("L_B128_DONE_{tag}")));
}

/// Copies a gathered `[tile_rows, tile_k]` tile to `sbase` as the tensor cores' core matrices lay it
/// (`StageLayout::CoreMatrix`), each row the operand's at the tile's entry of `rows` in shared memory: a 32-bit row
/// number each, `0xFFFFFFFF` where the tile has no row there ([`emit_cache_gathered_rows`] writes them once a tile,
/// so no K step reads the gather table from global memory).
///
/// Each thread's 16-byte pieces are walked in the stage's own order, so a warp's 32 pieces fill 512 consecutive
/// bytes, every bank once. The pieces are copied by `cp.async.cg` where `aligned` holds (the operand and its rows'
/// `k_bytes` whole 16-byte pieces), else element by element. Only the first `valid_bytes` of the stage are written:
/// whole groups of eight rows, the rest of the tile rows no output keeps, which the kernel zeroed once at its entry
/// (each later tile's rows there those of an earlier one, read only into rows no output keeps).
pub(crate) fn emit_stage_cached_gathered_rows(body: &mut ins::PtxBody, spec: GatheredStageSpec<'_>) {
    let GatheredStageSpec {
        dtype, tile_rows, tile_k, threads, sbase, gptr, k_bytes, k_off, rows, valid_bytes, aligned, tag,
    } = spec;
    let row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    // A tcgen05 tile's: its rows whole core matrices, eight of them 16 bytes each.
    assert!(
        row_bytes.is_multiple_of(16) && row_bytes > 0 && tile_rows.is_multiple_of(8),
        "a core-matrix stage of {tile_rows} rows of {row_bytes} bytes"
    );
    let vec_stride = threads * 16;
    let looped = tile_rows * row_bytes > vec_stride;
    // Eight rows of the stage lie together: `row_bytes / 16` core matrices of 128 bytes.
    let group_bytes = 8 * row_bytes;
    let invariant_k = looped && vec_stride.is_multiple_of(group_bytes);
    let row_step = 8 * (vec_stride / group_bytes);

    body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_t16"), vreg_op(valid_bytes)]));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_STG_DONE_{tag}") }));
    body.emit(Line::scalar(Alu::MovU32, "%r_off", [vreg_op("%r_t16")]));
    if invariant_k {
        // Every iteration steps by an exact multiple of `group_bytes`, so `%r_off % group_bytes`
        // (and thus `%r_lc`, `%p_k_in`, clamped byte count `%r_st0`, and `gptr + %r_lc`) stays
        // loop-invariant across all `L_VEC`/`L_SCAL` rounds; only row index `%r_lr` and `%r_dst` step.
        if group_bytes.is_power_of_two() {
            body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_t16"), imm(group_bytes.trailing_zeros() as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_t16"), imm((group_bytes - 1) as u64)]));
        } else {
            body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_t16"), imm(group_bytes as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_remk", [vreg_op("%r_t16"), imm(group_bytes as u64)]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_lr", [vreg_op("%r_lr"), imm(3)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_lc", [vreg_op("%r_remk"), imm(7)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(4)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_remk", [vreg_op("%r_remk"), imm(4)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_remk"), imm(7)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_lr", [vreg_op("%r_lr"), vreg_op("%r_remk")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_t16")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), vreg_op(k_off)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op(k_bytes)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_st0", [vreg_op(k_bytes), vreg_op("%r_lc")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_st0", [vreg_op("%r_st0"), imm(16)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_st0", [vreg_op("%r_st0"), imm(0), vreg_op("%p_k_in")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_lc", [vreg_op("%r_lc"), imm(0), vreg_op("%p_k_in")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_lc")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_st_tmp", [vreg_op(&gptr), vreg_op("%rd_ep_ptr")]));
    }
    body.emit(Line::guarded(aligned, true, Typed::Bra { target: format!("L_SCAL_{tag}") }));
    for whole in [true, false] {
        let walk = if whole { format!("L_VEC_{tag}") } else { format!("L_SCAL_{tag}") };
        if !whole {
            body.emit(Line::instruction(Typed::Bra { target: format!("L_STG_DONE_{tag}") }));
        }
        body.emit(Line::Label(walk.to_string()));
        if invariant_k {
            body.emit(Line::scalar(Alu::ShlB32, "%r_remk", [vreg_op("%r_lr"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_remk", [vreg_op(rows), vreg_op("%r_remk")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%r_remk") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_src_row"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_st0"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_tmp"), vreg_op(k_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_st_tmp"), vreg_op("%rd_ep_off")]));
        } else {
            // The piece at `off` of the stage: row `8 * (off / group) + (off % group / 16) % 8` of the tile, its byte
            // `16 * (off % group / 128)` of the row.
            if group_bytes.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_off"), imm(group_bytes.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_off"), imm((group_bytes - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_off"), imm(group_bytes as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_remk", [vreg_op("%r_off"), imm(group_bytes as u64)]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_lr", [vreg_op("%r_lr"), imm(3)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_lc", [vreg_op("%r_remk"), imm(7)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(4)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_remk", [vreg_op("%r_remk"), imm(4)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_remk"), imm(7)]));
            body.emit(Line::scalar(Alu::OrB32, "%r_lr", [vreg_op("%r_lr"), vreg_op("%r_remk")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_off")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_remk", [vreg_op("%r_lr"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_remk", [vreg_op(rows), vreg_op("%r_remk")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%r_remk") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), vreg_op(k_off)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op(k_bytes)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            // Bytes of the piece the row holds, none past its end or of no row (whose address is row 0's).
            body.emit(Line::scalar(Alu::SelpU32, "%r_lr", [vreg_op("%r_src_row"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op(k_bytes), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_remk", [vreg_op("%r_remk"), imm(16)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_remk"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op(k_bytes)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(&gptr), vreg_op("%rd_ep_off")]));
        }
        emit_gathered_packet(body, whole, "%rd_ep_ptr", 0, dtype);
        if looped {
            if invariant_k {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(row_step as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(vec_stride as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), imm(vec_stride as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_off"), vreg_op(valid_bytes)]));
            body.emit(Line::guarded("%p_v", false, Typed::Bra { target: walk.to_string() }));
        }
    }
    body.emit(Line::Label(format!("L_STG_DONE_{tag}")));
}

/// Writes the rows of a gathered operand's tile once (`emit_stage_cached_gathered_rows` reads them each K step) to
/// `rows` in shared memory, `threads` threads each its share: entry `i` the row at `base_row + i` of the gather table
/// (`gather_ptr`) where it is below `row_lim` and names a row below `m_src` (`TileRowSource::Gathered`'s), else
/// `0xFFFFFFFF`. Puts the bytes of the stage those rows fill in `valid_bytes`: whole groups of eight rows of
/// `row_bytes`, as the core matrices lie. The `threads` threads meet at named barrier `bar` before writing (each
/// done reading the last tile's) and after.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_cache_gathered_rows(
    body: &mut ins::PtxBody,
    (tile_rows, row_bytes): (u32, u32),
    (bar, threads): (u32, u32),
    (base_row, row_lim): (&str, &str),
    (gather_ptr, m_src): (&str, &str),
    (rows, valid_bytes): (&str, &str),
) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op(base_row), vreg_op(row_lim)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op(row_lim), vreg_op(base_row)]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_tmp"), imm(0), vreg_op("%p_v")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_tmp", [vreg_op("%r_tmp"), imm(tile_rows as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_tmp"), imm(7)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lr", [vreg_op("%r_lr"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFF8))]));
    body.emit(Line::scalar(Alu::MulLoU32, valid_bytes, [vreg_op("%r_lr"), imm(row_bytes as u64)]));
    body.emit(Line::instruction(Typed::BarSync { id: bar, threads: Some(threads), aligned: false }));
    for round in 0..tile_rows.div_ceil(threads) {
        if round == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_tid")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_tid"), imm((round * threads) as u64)]));
        }
        let partial = (round + 1) * threads > tile_rows;
        if partial {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_lr"), imm(tile_rows as u64)]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_GC_SKIP_{round}") }));
        }
        // No row past the tile's, and none a negative or too large entry names (`TileRowSource::Gathered`).
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_lr"), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_GC_ST_{round}") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op(base_row), vreg_op("%r_lr")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lc"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(gather_ptr), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), vreg_op(m_src)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_src_row", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF)), vreg_op("%p_r_in")]));
        body.emit(Line::Label(format!("L_GC_ST_{round}")));
        body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_lr"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(rows), vreg_op("%r_dst")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_src_row")], addr: ins::Addr::from("%r_dst") }));
        if partial {
            body.emit(Line::Label(format!("L_GC_SKIP_{round}")));
        }
    }
    body.emit(Line::instruction(Typed::BarSync { id: bar, threads: Some(threads), aligned: false }));
}

/// Emits the consumer warpgroup exit (non-aligned `barrier.sync 1` + PDL launch when enabled, then `ret`).
pub(crate) fn emit_pdl_consumer_exit(body: &mut ins::PtxBody, uses_pdl: bool, consumer_threads: u32) {
    if uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 1, threads: Some(consumer_threads), aligned: false }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));
}

/// N-minor 16-bit `B[K, N]` staged row-major via `cp.async` and read transposed by `ldmatrix.trans`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NMinorB {
    /// The tile's columns, a row of the stage.
    pub(crate) tile_n: u32,
    /// A warp's columns of the tile.
    pub(crate) warp_n: u32,
    /// Whether B's rows are whole 16-byte pieces (N a multiple of 8, as the kernel's ABI states, `n_rule`), copied
    /// 16 bytes at a time where the operand starts on one (a view may start past one); else element by element.
    pub(crate) aligned: bool,
}

impl NMinorB {
    /// The stage of an `mma.sync` kernel planned as `plan` whose B lies N-minor (`b_kn`), neither a gated pair's nor
    /// read through a program (`b_read`): one where `ldmatrix.trans` reads its 16-bit elements, every column a warp
    /// reads in its own whole pieces. Its kernel and its ABI ask it alike.
    pub(crate) fn planned(req: GemmPlanRequest, plan: GemmLaunchPlan, b_kn: bool, b_read: bool) -> Option<Self> {
        let mma_sync =
            matches!(plan.family, ProductPath::MmaSync(_));
        let (_, warps_n) = crate::codegen::gemm::plan::mma_sync_warp_grid(plan.tile_m, plan.tile_n, plan.warpgroups);
        let warp_n = (plan.tile_n / warps_n).max(8);
        (b_kn
            && mma_sync
            && !plan.b_uses_tma
            && !req.epilogue.is_gated_packed()
            && !b_read
            && matches!(req.dtype, MmaDType::Bf16 | MmaDType::F16)
            && warp_n.is_multiple_of(8))
        .then_some(Self { tile_n: plan.tile_n, warp_n, aligned: req.n.is_multiple_of(8) })
    }

    /// The rule its kernel's ABI states of B's N: whole 16-byte pieces a row where it copies them so.
    pub(crate) fn n_rule(self) -> Option<DimConstraint> {
        self.aligned.then_some(DimConstraint::LogicalMultipleOf(8))
    }

    pub(crate) const fn row_bytes(self) -> u32 {
        self.tile_n * 2
    }

    /// Bank-conflict-free SMEM row swizzle matching `emit_stage_rows`.
    pub(crate) const fn layout(self) -> StageLayout {
        StageLayout::swizzled(self.row_bytes())
    }

    /// Registers the stage uses beside the kernel's.
    pub(crate) fn registers() -> PtxRegDecl {
        PtxRegDecl::named(PtxType::U32, &["%r_nb_row", "%r_nb_col", "%r_nb_lk", "%r_nb_lx", "%r_nb_wp", "%r_nb_p"])
    }

    /// Copies steps `[k_start, k_start + tile_k)` of the tile at column `col` of B at `gptr` (`n` columns a row,
    /// `k` rows) to byte `smem_off` of the stage at `sbase`, zeros past either.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_copy(
        self,
        body: &mut ins::PtxBody,
        dtype: MmaDType,
        tile_k: u32,
        threads: u32,
        (sbase, smem_off): (&str, u32),
        gptr: &str,
        (n, col): (&str, &str),
        (k, k_start): (&str, &str),
        tag: &str,
    ) {
        body.emit(Line::scalar(Alu::ShlB32, "%r_nb_row", [vreg_op(n), imm(1)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_nb_col", [vreg_op(&col), imm(1)]));
        emit_stage_rows(
            body,
            dtype,
            (tile_k, self.tile_n),
            threads,
            (sbase, smem_off),
            gptr,
            ("%r_nb_row", "%r_nb_col"),
            TileRowSource::Direct { base_row: k_start, row_lim: k },
            self.layout(),
            if self.aligned { Copies::Either } else { Copies::Elements },
            tag,
        );
    }

    fn emit_swz_from_lk(self, body: &mut ins::PtxBody) {
        match self.layout() {
            StageLayout::Swizzled { row_shl, byte_mask } => {
                let row_shift = 4 - row_shl;
                if row_shift > 0 {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_nb_lx", [vreg_op("%r_nb_lk"), imm(row_shift as u64)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_nb_lx", [vreg_op("%r_nb_lx"), imm((byte_mask >> 4) as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::AndB32, "%r_nb_lx", [vreg_op("%r_nb_lk"), imm((byte_mask >> 4) as u64)]));
                }
            }
            _ => body.emit(Line::scalar(Alu::MovU32, "%r_nb_lx", [imm(0)])),
        }
    }

    /// Each thread's place in the fragments it reads, once `warp_col` holds its warp's index along N: its row of the
    /// sixteen an `ldmatrix.trans` reads, that row's swizzle and its warp's first piece.
    pub(crate) fn emit_lanes(self, body: &mut ins::PtxBody, warp_col: &str) {
        body.emit(Line::scalar(Alu::AndB32, "%r_nb_lk", [vreg_op("%r_tid"), imm(15)]));
        self.emit_swz_from_lk(body);
        body.emit(Line::scalar(Alu::MulLoU32, "%r_nb_lk", [vreg_op("%r_nb_lk"), imm((self.row_bytes()) as u64)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_nb_wp", [vreg_op(warp_col), imm((self.warp_n / 8) as u64)]));
    }

    /// Like [`Self::emit_lanes`] for paired `ldmatrix.x4.trans` (`emit_mma_sync_dbl_k_subtiles_x4`):
    /// maps lanes `0..7` -> `(k 0..7, ni0)`, `8..15` -> `(k 0..7, ni1)`,
    /// `16..23` -> `(k 8..15, ni0)`, `24..31` -> `(k 8..15, ni1)`, folding `n_half` into `%r_nb_wp`.
    pub(crate) fn emit_lanes_x4(self, body: &mut ins::PtxBody, warp_col: &str) {
        body.emit(Line::scalar(Alu::AndB32, "%r_nb_lk", [vreg_op("%r_tid"), imm(7)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_nb_p", [vreg_op("%r_tid"), imm(16)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_nb_p", [vreg_op("%r_nb_p"), imm(1)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_nb_lk", [vreg_op("%r_nb_lk"), vreg_op("%r_nb_p")]));
        self.emit_swz_from_lk(body);
        body.emit(Line::scalar(Alu::MulLoU32, "%r_nb_lk", [vreg_op("%r_nb_lk"), imm((self.row_bytes()) as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_nb_p", [vreg_op("%r_tid"), imm(3)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_nb_p", [vreg_op("%r_nb_p"), imm(1)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_nb_wp", [vreg_op(warp_col), imm((self.warp_n / 8) as u64), vreg_op("%r_nb_p")]));
    }

    /// Precomputes the K-step-invariant swizzled SMEM byte offset for paired `ldmatrix.x4.trans`
    /// columns `[16 p, 16 p + 16)` (`row_bank_bits` has period dividing 8, so `+ 16 * ks` rows
    /// preserves the XOR swizzle).
    pub(crate) fn emit_swz_base_x4(self, body: &mut ins::PtxBody, p: u32, dst_reg: &str) {
        if p == 0 {
            body.emit(Line::scalar(Alu::MovU32, dst_reg, [vreg_op("%r_nb_wp")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, dst_reg, [vreg_op("%r_nb_wp"), imm((p * 2) as u64)]));
        }
        body.emit(Line::scalar(Alu::XorB32, dst_reg, [vreg_op(dst_reg), vreg_op("%r_nb_lx")]));
        body.emit(Line::scalar(Alu::ShlB32, dst_reg, [vreg_op(dst_reg), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, dst_reg, [vreg_op(dst_reg), vreg_op("%r_nb_lk")]));
    }

    /// Loads two adjacent `m16n8k16` B fragments via one hoisted `ldmatrix.x4.trans` at step `ks`.
    pub(crate) fn emit_load_hoisted_x4(
        self,
        body: &mut ins::PtxBody,
        addr_reg: &str,
        swz_base: &str,
        sbase: &str,
        ks: u32,
        regs: [&str; 4],
    ) {
        body.emit(Line::scalar(Alu::AddU32, addr_reg, [vreg_op(swz_base), vreg_op(sbase)]));
        let k_off = ks * 16 * self.row_bytes();
        if k_off > 0 {
            body.emit(Line::scalar(Alu::AddU32, addr_reg, [vreg_op(addr_reg), imm(k_off as u64)]));
        }
        cute::emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose: true }, &regs, addr_reg);
    }

    /// Unhoisted `ldmatrix.x4.trans` fallback for `NMinorB` when register budget disables `%r_bswz`.
    pub(crate) fn emit_fragment_x4(
        self,
        body: &mut ins::PtxBody,
        (sbase, b_off): (&str, u32),
        (ks, p): (u32, u32),
        regs: [&str; 4],
    ) {
        self.emit_swz_base_x4(body, p, "%r_nb_p");
        let at = b_off + ks * 16 * self.row_bytes();
        if at > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_nb_p", [vreg_op("%r_nb_p"), imm(at as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_nb_p", [vreg_op("%r_nb_p"), vreg_op(sbase)]));
        cute::emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose: true }, &regs, "%r_nb_p");
    }

    /// Loads the B fragment (`regs`, an `m16n8k16`'s two) of steps `[16 ks, 16 ks + 16)` and the warp's columns
    /// `[8 ni, 8 ni + 8)` from the stage at byte `b_off` of `sbase`.
    pub(crate) fn emit_fragment(
        self,
        body: &mut ins::PtxBody,
        (sbase, b_off): (&str, u32),
        (ks, ni): (u32, u32),
        regs: [&str; 2],
    ) {
        body.emit(Line::scalar(Alu::AddU32, "%r_nb_p", [vreg_op("%r_nb_wp"), imm(ni as u64)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_nb_p", [vreg_op("%r_nb_p"), vreg_op("%r_nb_lx")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_nb_p", [vreg_op("%r_nb_p"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_nb_p", [vreg_op("%r_nb_p"), vreg_op("%r_nb_lk")]));
        let at = b_off + ks * 16 * self.row_bytes();
        if at > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_nb_p", [vreg_op("%r_nb_p"), imm(at as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_nb_p", [vreg_op("%r_nb_p"), vreg_op(sbase)]));
        cute::emit_ldmatrix(
            body,
            CopyAtom::LdMatrix { matrices: 2, transpose: true },
            &regs,
            "%r_nb_p",
        );
    }
}

/// Cooperatively transposes a `[tile_k, tile_n]` slice of N-minor global `B[K, N]` (`n_reg` its rows' length: a
/// part's where B lies in parts, `persistent::b_rows`) into K-major SMEM `[tile_n, tile_k]` (`core_matrix_layout`
/// or flat row-major) with exact OOB zero-fill.
#[allow(clippy::too_many_arguments)]
pub fn emit_stage_kn_b_tile_to_smem(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    tile_n: u32,
    tile_k: u32,
    threads: u32,
    sbase: &str,
    smem_off: u32,
    gptr: &str,
    n_reg: &str,
    k_reg: &str,
    k_start_reg: &str,
    row_src: TileRowSource<'_>,
    core_matrix_layout: bool,
    tag: &str,
) {
    let (elem_bytes, elem_shift) = match dtype {
        MmaDType::Tf32 => (4u32, 2u32),
        MmaDType::Bf16 | MmaDType::F16 => (2u32, 1u32),
        MmaDType::F8E4M3 | MmaDType::F8E5M2 | MmaDType::NvFp4 | MmaDType::MxFp4 => (1u32, 0u32),
    };
    let row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let total_bytes = tile_n * row_bytes;
    body.emit(Line::scalar(Alu::MulLoU32, "%r_off", [vreg_op("%r_tid"), imm(elem_bytes as u64)]));
    body.emit(Line::Label(format!("L_KNL_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_off"), imm(total_bytes as u64)]));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_KND_{tag}") }));
    body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_off"), imm(row_bytes as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_off"), imm(row_bytes as u64)]));
    if core_matrix_layout {
        core_matrix_address(body, row_bytes, sbase, smem_off);
    } else if smem_off == 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_off")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), imm(smem_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_off")]));
    }
    if elem_shift > 0 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_lc", [vreg_op("%r_lc"), imm(elem_shift as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), vreg_op(k_start_reg)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op(k_reg)]));
    let row_base = emit_resolve_tile_row(body, row_src, "%r_lr", gptr);
    body.emit(Line::scalar(Alu::MovU32, "%r_cvt", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU16, "%uh0", [imm(0)]));
    body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_KNS_{tag}") }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lc"), vreg_op(n_reg)]));
    if elem_shift > 0 {
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(elem_shift as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op(&row_base)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_ptr", [vreg_op("%r_lr"), imm(elem_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
    match elem_bytes {
        4 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_cvt".into()], addr: ins::Addr::from("%rd_ep_ptr") })),
        2 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec!["%uh0".into()], addr: ins::Addr::from("%rd_ep_ptr") })),
        _ => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_cvt".into()], addr: ins::Addr::from("%rd_ep_ptr") })),
    }
    body.emit(Line::Label(format!("L_KNS_{tag}")));
    match elem_bytes {
        4 => body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%r_dst") })),
        2 => body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: ins::Addr::from("%r_dst") })),
        _ => body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%r_dst") })),
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), imm((threads * elem_bytes) as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_KNL_{tag}") }));
    body.emit(Line::Label(format!("L_KND_{tag}")));
}

/// A fused epilogue as the one element program every family runs (`hooks`): the accumulator (lane 0) plus
/// its column's bias (`biased`, FP32 `[N]`) and its element's residual (`residual`, of the output's side type,
/// `epilogue_side_elem_bytes`), through the activation `epilogue` names, as one FP32 output. A gated pair's
/// activation runs where both accumulators are (`emit_gated_pair_f32`); its program adds nothing.
pub fn epilogue_program(
    epilogue: GemmEpilogue,
    out_dtype: GemmOutputDType,
    biased: bool,
    residual: bool,
) -> Result<Program, HookError> {
    let mut b = Builder::new(1);
    let mut value = b.lane(0)?;
    if biased && epilogue.has_bias() {
        let bias = b.side(Dtype::F32, Index::COL)?;
        value = b.binary(Binary::Add, value, bias)?;
    }
    if residual && epilogue.has_residual() {
        let side = match out_dtype {
            GemmOutputDType::F32 | GemmOutputDType::MxFp8 | GemmOutputDType::NvFp4 => Dtype::F32,
            GemmOutputDType::Bf16 => Dtype::Bf16,
            GemmOutputDType::F16 => Dtype::F16,
            GemmOutputDType::F8E4M3 => Dtype::F8E4M3,
        };
        let added = b.side(side, Index::ELEMENT)?;
        value = b.binary(Binary::Add, value, added)?;
    }
    value = match epilogue {
        GemmEpilogue::Silu => b.unary(Unary::Silu, value)?,
        GemmEpilogue::Gelu => b.unary(Unary::GeluTanh, value)?,
        GemmEpilogue::ReluSq => {
            let zero = b.constant(0.0)?;
            let relu = b.binary(Binary::Max, value, zero)?;
            b.binary(Binary::Mul, relu, relu)?
        }
        GemmEpilogue::Plain
        | GemmEpilogue::Bias
        | GemmEpilogue::ResidualAdd
        | GemmEpilogue::BiasResidualAdd
        | GemmEpilogue::SwigluPacked
        | GemmEpilogue::GegluPacked => value,
    };
    b.output(value, Dtype::F32)?;
    b.finish()
}

/// Applies the fused epilogue `epilogue` names to FP32 register `val_f32` at `(row_u32, col_u32)`, as its
/// element program (`epilogue_program`, run by `hooks::emit`), then adds the element's initial accumulator
/// (`acc_in_ptr`) where given (caller guarantees `row_u32 < M && col_u32 < N` when loading
/// bias/residual/acc_in); a residual's and an accumulator's rows `ld_out_u32` apart.
///
/// Scratch registers used: the program's own (`hooks::emit::declared`) and, for `acc_in`, `%f_ep_tmp`,
/// `%rd_ep_ptr`, `%rd_ep_off`, `%uh0`, `%h0`, `%h1`, `%r_cvt`, `%b_qf16x2`.
#[allow(clippy::too_many_arguments)]
pub fn emit_epilogue_elem_f32(
    body: &mut ins::PtxBody,
    val_f32: &str,
    epilogue: GemmEpilogue,
    out_dtype: GemmOutputDType,
    accurate: bool,
    bias_ptr: Option<&str>,
    res_ptr: Option<&str>,
    acc_in_ptr: Option<&str>,
    row_u32: &str,
    col_u32: &str,
    ld_out_u32: &str,
) {
    let bias = bias_ptr.filter(|_| epilogue.has_bias());
    let residual = res_ptr.filter(|_| epilogue.has_residual());
    let sides: Vec<&str> = bias.into_iter().chain(residual).collect();
    let site = Site {
        lanes: &[val_f32],
        row: row_u32,
        col: col_u32,
        group: None,
        rows: "0",
        cols: ld_out_u32,
        sides: &sides,
        accurate,
    };
    // A program that cannot be built or run travels with the kernel as its defect (`hooks::emit::defect`).
    match epilogue_program(epilogue, out_dtype, bias.is_some(), residual.is_some()) {
        Ok(program) => match emit(body, &program, &site) {
            Ok(outputs) => body.emit(Line::scalar(Alu::MovF32, val_f32, [vreg_op(&outputs[0])])),
            Err(error) => defect(body, &error.to_string()),
        },
        Err(error) => defect(body, &error.to_string()),
    }
    if let Some(aptr) = acc_in_ptr {
        emit_accumulated(body, val_f32, out_dtype, aptr, row_u32, col_u32, ld_out_u32);
    }
}

/// Unpacks a packed 32-bit `Bf16` or `F16` pair from `word_reg` (low 16 bits -> `acc0`,
/// high 16 bits -> `acc1`) and adds both into `(acc0, acc1)` in FP32.
///
/// Scratch registers used: `%r_cvt`, `%f_ep_tmp`, `%f_ep_tmp2` (plus `%h0`, `%h1` for `F16`).
pub(crate) fn emit_unpack_add_f32_pair(
    body: &mut impl ins::EmitPtx, bf16: bool, pred: Option<&str>,
    word: &str, [lo, hi]: [&str; 2], repack: bool,
) {
    let mut emit = |inst| body.emit(Line::Op {
        guard: pred.map(|name| ins::Guard { pred: name.into(), negated: false }), inst,
    });
    let scalar = |op, dst: &str, srcs| Typed::Scalar { op, dst: dst.into(), srcs };
    if bf16 {
        emit(scalar(Alu::ShlB32, "%r_cvt", vec![vreg_op(word), imm(16)]));
        emit(scalar(Alu::MovB32, "%f_ep_tmp", vec![vreg_op("%r_cvt")]));
        emit(scalar(Alu::AndB32, "%r_cvt", vec![vreg_op(word), ins::Operand::Imm(ins::Imm::Hex(0xffff0000))]));
        emit(scalar(Alu::MovB32, "%f_ep_tmp2", vec![vreg_op("%r_cvt")]));
    } else {
        emit(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: word.into() });
        emit(scalar(Alu::CvtF32F16, "%f_ep_tmp", vec![vreg_op("%h0")]));
        emit(scalar(Alu::CvtF32F16, "%f_ep_tmp2", vec![vreg_op("%h1")]));
    }
    for (lane, value) in [(lo, "%f_ep_tmp"), (hi, "%f_ep_tmp2")] {
        emit(scalar(Alu::AddF32, lane, vec![vreg_op(lane), vreg_op(value)]));
    }
    if repack {
        let cast = if bf16 { Alu::CvtBf16x2F32 } else { Alu::CvtF16x2F32 };
        emit(scalar(cast, word, vec![vreg_op(hi), vreg_op(lo)]));
    }
}

/// Register scratch slots for [`emit_aligned_pair_op`] so Hopper (`%r_st0`/`%p_col_ok`/`%b_stm0`)
/// and `mma.sync` (`%r_tmp`/`%p_v`/`%b_qpair`) share one bounds/offset/alignment/tail emitter.
/// `tmp_u32` must not be `%r_cvt` when `emit_scalar` calls `emit_accumulated` before a store,
/// since BF16 scalar loads clobber `%r_cvt`.
#[derive(Clone, Copy)]
pub(crate) struct PairRegs<'a> {
    pub(crate) tmp_u32: &'a str,
    pub(crate) pred_align: &'a str,
    pub(crate) packed_b32: &'a str,
    pub(crate) off_u64: &'a str,
    pub(crate) ptr_u64: &'a str,
}

/// Shared aligned 2-column epilogue emitter (`col0`, `col0 + 1` of `row_u32`) for `Bf16`/`F16`/`F32`:
/// guards `row_ok && col0 + 1 < ld_out`, computes 64-bit byte offset `regs.off_u64`, checks
/// `pair_bytes` alignment of `primary_ptr` (into `regs.ptr_u64`) and optional `secondary_ptr` (into
/// `%rd_st_tmp`), runs `emit_pair` on the aligned fast path, and falls back to `emit_scalar` per
/// column on odd or unaligned tails.
#[allow(clippy::too_many_arguments)]
fn emit_aligned_pair_op(
    body: &mut ins::PtxBody,
    out_dtype: GemmOutputDType,
    row_u32: &str,
    row_ok: &str,
    col0_u32: &str,
    ld_out_u32: &str,
    primary_ptr: &str,
    secondary_ptr: Option<&str>,
    regs: PairRegs<'_>,
    tag: &str,
    emit_pair: impl FnOnce(&mut ins::PtxBody),
    mut emit_scalar: impl FnMut(&mut ins::PtxBody, usize, &str),
) {
    let eb = out_dtype.element_bytes();
    let pair_bytes = eb * 2;
    let tmp = regs.tmp_u32;
    let p_al = regs.pred_align;
    let off = regs.off_u64;
    let ptr = regs.ptr_u64;
    body.emit(Line::scalar(Alu::AddU32, tmp, [vreg_op(col0_u32), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLtU32, p_al, [vreg_op(tmp), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(&row_ok), vreg_op(&p_al)]));
    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_{tag}_SC") }));
    body.emit(Line::scalar(Alu::MulWideU32, off, [vreg_op(row_u32), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::CvtU64U32, ptr, [vreg_op(col0_u32)]));
    body.emit(Line::scalar(Alu::AddU64, &off, [vreg_op(off), vreg_op(&ptr)]));
    if eb > 1 {
        body.emit(Line::scalar(Alu::MulLoU64, off, [vreg_op(off), imm(eb as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU64, ptr, [vreg_op(primary_ptr), vreg_op(off)]));
    body.emit(Line::scalar(Alu::CvtU32U64, &tmp, [vreg_op(&ptr)]));
    body.emit(Line::scalar(Alu::AndB32, tmp, [vreg_op(tmp), imm((pair_bytes - 1) as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, p_al, [vreg_op(tmp), imm(0)]));
    body.emit(Line::guarded(p_al, true, Typed::Bra { target: format!("L_{tag}_SC") }));
    if let Some(sec) = secondary_ptr {
        body.emit(Line::scalar(Alu::AddU64, "%rd_st_tmp", [vreg_op(sec), vreg_op(off)]));
        body.emit(Line::scalar(Alu::CvtU32U64, tmp, [vreg_op("%rd_st_tmp")]));
        body.emit(Line::scalar(Alu::AndB32, tmp, [vreg_op(tmp), imm((pair_bytes - 1) as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, p_al, [vreg_op(tmp), imm(0)]));
        body.emit(Line::guarded(p_al, true, Typed::Bra { target: format!("L_{tag}_SC") }));
    }
    emit_pair(body);
    body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_DN") }));
    body.emit(Line::Label(format!("L_{tag}_SC")));
    body.emit(Line::scalar(Alu::SetpLtU32, p_al, [vreg_op(col0_u32), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(&row_ok), vreg_op(&p_al)]));
    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_{tag}_S1") }));
    emit_scalar(body, 0, col0_u32);
    body.emit(Line::Label(format!("L_{tag}_S1")));
    body.emit(Line::scalar(Alu::AddU32, tmp, [vreg_op(col0_u32), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLtU32, p_al, [vreg_op(tmp), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(&row_ok), vreg_op(&p_al)]));
    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_{tag}_DN") }));
    emit_scalar(body, 1, tmp);
    body.emit(Line::Label(format!("L_{tag}_DN")));
}

fn emit_load_add_pair_at(
    body: &mut ins::PtxBody,
    ptr_reg: &str,
    (val0, val1): (&str, &str),
    out_dtype: GemmOutputDType,
    packed_b32: &str,
) {
    match out_dtype {
        GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![packed_b32.into()], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
            emit_unpack_add_f32_pair(body, out_dtype == GemmOutputDType::Bf16, None, packed_b32, [val0, val1], false);
        }
        GemmOutputDType::F32 => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into(), "%f_ep_tmp2".into()], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
            body.emit(Line::scalar(Alu::AddF32, &val0, [vreg_op(&val0), vreg_op("%f_ep_tmp")]));
            body.emit(Line::scalar(Alu::AddF32, &val1, [vreg_op(&val1), vreg_op("%f_ep_tmp2")]));
        }
        _ => unreachable!("pair accumulate requires Bf16, F16, or F32"),
    }
}

/// Vectorized pair accumulate for adjacent columns `(col0_u32, col0_u32 + 1)` of `row_u32`
/// (`ld.global.b32` for `Bf16`/`F16`, `ld.global.v2.f32` for `F32`) with exact scalar tail
/// fallback on odd/unaligned edges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_accumulated_pair(
    body: &mut ins::PtxBody,
    (val0, val1): (&str, &str),
    out_dtype: GemmOutputDType,
    acc_in_ptr: &str,
    row_u32: &str,
    row_ok: &str,
    col0_u32: &str,
    ld_out_u32: &str,
    tmp_b32: &str,
    tag: &str,
) {
    let regs = PairRegs {
        tmp_u32: "%r_cvt",
        pred_align: "%p_col_ok",
        packed_b32: tmp_b32,
        off_u64: "%rd_ep_off",
        ptr_u64: "%rd_ep_ptr",
    };
    let vals = [val0, val1];
    emit_aligned_pair_op(
        body,
        out_dtype,
        row_u32,
        row_ok,
        col0_u32,
        ld_out_u32,
        acc_in_ptr,
        None,
        regs,
        tag,
        |body| emit_load_add_pair_at(body, "%rd_ep_ptr", (val0, val1), out_dtype, regs.packed_b32),
        |body, sub, col_reg| {
            emit_accumulated(body, vals[sub], out_dtype, acc_in_ptr, row_u32, col_reg, ld_out_u32);
        },
    );
}

/// Shared vectorized pair accumulate (optional `acc_in_ptr`) + store (`out_ptr`) for adjacent
/// columns `(col0_u32, col0_u32 + 1)` of `row_u32` (`Bf16`/`F16`/`F32`) with exact scalar tail
/// fallback, shared by Hopper raw `DeviceRet(0)` and `mma.sync` epilogues.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_plain_pair_acc_store(
    body: &mut ins::PtxBody,
    (val0, val1): (&str, &str),
    out_dtype: GemmOutputDType,
    out_ptr: &str,
    acc_in_ptr: Option<&str>,
    row_u32: &str,
    row_ok: &str,
    col0_u32: &str,
    ld_out_u32: &str,
    regs: PairRegs<'_>,
    tag: &str,
) {
    let vals = [val0, val1];
    let packed = regs.packed_b32;
    emit_aligned_pair_op(
        body,
        out_dtype,
        row_u32,
        row_ok,
        col0_u32,
        ld_out_u32,
        out_ptr,
        acc_in_ptr,
        regs,
        tag,
        |body| {
            if acc_in_ptr.is_some() {
                emit_load_add_pair_at(body, "%rd_st_tmp", (val0, val1), out_dtype, packed);
            }
            let store = if out_dtype == GemmOutputDType::F32 {
                Typed::write(ins::Space::Global, PtxTy::F32, regs.ptr_u64, &vals)
            } else {
                body.emit(Line::scalar(Alu::pack_16x2(out_dtype == GemmOutputDType::Bf16), packed, [vreg_op(val1), vreg_op(val0)]));
                Typed::write(ins::Space::Global, PtxTy::B32, regs.ptr_u64, &[packed])
            };
            body.emit(Line::instruction(store));
        },
        |body, sub, col_reg| {
            if let Some(acc_in) = acc_in_ptr {
                emit_accumulated(body, vals[sub], out_dtype, acc_in, row_u32, col_reg, ld_out_u32);
            }
            emit_epilogue_store_f32_to(
                body,
                vals[sub],
                out_dtype,
                out_ptr,
                (regs.off_u64, regs.ptr_u64),
                row_u32,
                col_reg,
                ld_out_u32,
            );
        },
    );
}

/// Formats a 4-register consecutive bank `[prefix{base}, prefix{base+1}, prefix{base+2}, prefix{base+3}]`.
pub(crate) fn reg_quad(prefix: &str, base: u32) -> [String; 4] {
    [
        format!("{prefix}{base}"),
        format!("{prefix}{}", base + 1),
        format!("{prefix}{}", base + 2),
        format!("{prefix}{}", base + 3),
    ]
}

/// Emits one `mma.sync` atom accumulating `a_slot` (`%r_fa[slot*4..+4]`) × `b_regs` into
/// `{acc_prefix}[acc_base..+4]`, with provided block scales `(%r_sfab{slot}, %r_sfb)` when
/// `block_scaled`, or constant unit scales `(%r_sfa, %r_sfb)` for unscaled FP4 (`NvFp4`/`MxFp4`).
pub(crate) fn emit_mma_sync_quad(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    acc_prefix: &str,
    acc_base: u32,
    a_slot: u32,
    b_regs: [&str; 2],
    block_scaled: bool,
) {
    let fa = reg_quad("%r_fa", a_slot * 4);
    let fd = reg_quad(acc_prefix, acc_base);
    let a_refs = [fa[0].as_str(), fa[1].as_str(), fa[2].as_str(), fa[3].as_str()];
    let d_refs = [fd[0].as_str(), fd[1].as_str(), fd[2].as_str(), fd[3].as_str()];
    let sfa_reg = format!("%r_sfab{a_slot}");
    let scale = if block_scaled {
        MmaSyncScale::BlockScaled { sfa: &sfa_reg, sfb: "%r_sfb" }
    } else if dtype.is_block_scaled_fp4() {
        MmaSyncScale::BlockScaled { sfa: "%r_sfa", sfb: "%r_sfb" }
    } else {
        MmaSyncScale::None
    };
    cute::emit_mma_sync_atom(body, dtype, &d_refs, &a_refs, &b_regs, &d_refs, scale);
}

/// Loads one `m16k16` (`ldmatrix.sync.aligned.m8n8.x4`) A fragment into `%r_fa[slot*4..slot*4+4]`
/// with optional TMA/XOR row swizzle and TF32 rounding (shared by dense and grouped `mma.sync`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mma_sync_load_a_x4(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    sbase: &str,
    swz_reg: &str,
    (uses_tma, swizzle, row_swz): (bool, SwizzleMode, (StageLayout, u32)),
    (a_in_atom, a_blk_off): (u32, u32),
    slot: u32,
) {
    let fa = reg_quad("%r_fa", slot * 4);
    body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_wm"), vreg_op("%r_la")]));
    if a_in_atom > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_in_atom as u64)]));
    }
    emit_mma_sync_row_swizzle(body, "%r_aaddr", swz_reg, uses_tma, swizzle, row_swz);
    if a_blk_off > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_blk_off as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), vreg_op(sbase)]));
    let refs = [fa[0].as_str(), fa[1].as_str(), fa[2].as_str(), fa[3].as_str()];
    cute::emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose: false }, &refs, "%r_aaddr");
    if dtype == MmaDType::Tf32 {
        crate::codegen::cute::mma::emit_tf32_nearest(body, &refs);
    }
}

/// Ping-pong B-fragment register bank for `mma.sync` double-buffering (`%r_fb0..1` / `%r_fb2..3`).
pub(crate) const fn mma_sync_fb_pair(bank: u32) -> [&'static str; 2] {
    if bank & 1 == 0 { ["%r_fb0", "%r_fb1"] } else { ["%r_fb2", "%r_fb3"] }
}

/// Ping-pong 4-register B-fragment bank for paired `ldmatrix.x4` (`n16k16`) double-buffering
/// (`%r_fb0..3` / `%r_fb4..7`), loading two consecutive `n_atoms` in one instruction.
pub(crate) const fn mma_sync_fb_quad(bank: u32) -> [&'static str; 4] {
    if bank & 1 == 0 {
        ["%r_fb0", "%r_fb1", "%r_fb2", "%r_fb3"]
    } else {
        ["%r_fb4", "%r_fb5", "%r_fb6", "%r_fb7"]
    }
}

/// Loads one `n8k16` (`ldmatrix.sync.aligned.m8n8.x2`) B fragment into `fb` with optional TMA/XOR
/// row swizzle (shared by dense and grouped `mma.sync` paths).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mma_sync_load_b_x2(
    body: &mut ins::PtxBody,
    sbase: &str,
    swz_reg: &str,
    (uses_tma, swizzle, row_swz): (bool, SwizzleMode, (StageLayout, u32)),
    (b_in_atom, b_blk_off): (u32, u32),
    fb: [&str; 2],
) {
    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_wn"), vreg_op("%r_lb")]));
    if b_in_atom > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(b_in_atom as u64)]));
    }
    emit_mma_sync_row_swizzle(body, "%r_baddr", swz_reg, uses_tma, swizzle, row_swz);
    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(b_blk_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
    cute::emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 2, transpose: false }, &fb, "%r_baddr");
}

/// Loads two consecutive `n8` B fragments (`ni = 2*pair` into `[fb[0], fb[2]]`, `ni + 1` into
/// `[fb[1], fb[3]]`) via one `ldmatrix.sync.aligned.m8n8.x4` using the 16-row `%r_la` lane map.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mma_sync_load_b_x4(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    sbase: &str,
    swz_reg: &str,
    (uses_tma, swizzle, row_swz): (bool, SwizzleMode, (StageLayout, u32)),
    (b_in_atom, b_blk_off): (u32, u32),
    fb: [&str; 4],
) {
    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_wn"), vreg_op("%r_la")]));
    if b_in_atom > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(b_in_atom as u64)]));
    }
    emit_mma_sync_row_swizzle(body, "%r_baddr", swz_reg, uses_tma, swizzle, row_swz);
    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(b_blk_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
    cute::emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose: false }, &fb, "%r_baddr");
    if dtype == MmaDType::Tf32 {
        crate::codegen::cute::mma::emit_tf32_nearest(body, &fb);
    }
}

/// Emits one `ldmatrix.x4` from a hoisted XOR-swizzled base register (`%r_aswz*` / `%r_bswz*`):
/// for power-of-two `row_bytes` and `sub_off = ks * 32`, `swizzle(base + sub_off) == swizzle(base) ^ sub_off`.
pub(crate) fn emit_mma_sync_load_hoisted_x4(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    addr_reg: &str,
    swz_base: &str,
    sbase: &str,
    sub_off: u32,
    dst: &[&str; 4],
) {
    if sub_off == 0 {
        body.emit(Line::scalar(Alu::AddU32, addr_reg, [vreg_op(swz_base), vreg_op(sbase)]));
    } else {
        body.emit(Line::scalar(Alu::XorB32, addr_reg, [vreg_op(swz_base), imm(sub_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, addr_reg, [vreg_op(addr_reg), vreg_op(sbase)]));
    }
    cute::emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose: false }, dst, addr_reg);
    if dtype == MmaDType::Tf32 {
        crate::codegen::cute::mma::emit_tf32_nearest(body, dst);
    }
}

/// Shared register double-buffered `mma.sync` K-subtile loop (`A` ping-pong across `%r_fa0..7` /
/// `%r_fa8..15` and `B` ping-pong across `%r_fb0..1` / `%r_fb2..3`) hiding `ldmatrix` SMEM latency
/// behind tensor-core issue across dense (`persistent.rs`) and grouped (`grouped.rs`) emitters.
pub(crate) fn emit_mma_sync_dbl_k_subtiles<FLoadA, FLoadB>(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    (m_atoms, n_atoms, k_subtiles): (u32, u32, u32),
    mut load_a: FLoadA,
    mut load_b: FLoadB,
) where
    FLoadA: FnMut(&mut ins::PtxBody, u32, u32, u32),
    FLoadB: FnMut(&mut ins::PtxBody, u32, u32, [&str; 2]),
{
    for mi in 0..m_atoms {
        load_a(body, 0, mi, mi);
    }
    for ks in 0..k_subtiles {
        let a_base = (ks & 1) * 2;
        load_b(body, ks, 0, mma_sync_fb_pair(0));
        for ni in 0..n_atoms {
            let cur_fb = mma_sync_fb_pair(ni);
            if ni + 1 < n_atoms {
                load_b(body, ks, ni + 1, mma_sync_fb_pair(ni + 1));
            } else if ks + 1 < k_subtiles {
                let next_a_base = ((ks + 1) & 1) * 2;
                for mi in 0..m_atoms {
                    load_a(body, ks + 1, mi, next_a_base + mi);
                }
            }
            for mi in 0..m_atoms {
                emit_mma_sync_quad(body, dtype, "%f", (mi * n_atoms + ni) * 4, a_base + mi, cur_fb, false);
            }
        }
    }
}

/// Paired `ldmatrix.x4` B-fragment `mma.sync` K-subtile loop: halves B `ldmatrix` instructions and
/// address ALU by loading two `n_atoms` per `ldmatrix.x4` into ping-pong `%r_fb0..3` / `%r_fb4..7`
/// banks, with optional A ping-pong across `ks` (`dbl_a`) when `m_atoms <= 2 && k_subtiles >= 2`.
pub(crate) fn emit_mma_sync_dbl_k_subtiles_x4<FLoadA, FLoadB>(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    dims: (u32, u32, u32, bool),
    load_a: FLoadA,
    load_b_x4: FLoadB,
) where
    FLoadA: FnMut(&mut ins::PtxBody, u32, u32, u32),
    FLoadB: FnMut(&mut ins::PtxBody, u32, u32, [&str; 4]),
{
    emit_mma_sync_dbl_k_subtiles_x4_with_step(body, dtype, dims, load_a, load_b_x4, |_, _| {});
}

/// Like [`emit_mma_sync_dbl_k_subtiles_x4`], invoking `on_step(body, step)` for every
/// `step in 0..(k_subtiles * (n_atoms / 2))`: `step = 0` runs after the first A `ldmatrix` and
/// before the first B `ldmatrix` (so zero B words of the current stage are consumed when the first
/// interleaved `cp.async.cg` opens its batch), and `step = ks * n_pairs + p + 1` runs after each
/// HMMA pair except the final one so every `cp.async.cg` is followed by Tensor Core compute before
/// `cp.async.commit_group`.
pub(crate) fn emit_mma_sync_dbl_k_subtiles_x4_with_step<FLoadA, FLoadB, FStep>(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    (m_atoms, n_atoms, k_subtiles, dbl_a): (u32, u32, u32, bool),
    mut load_a: FLoadA,
    mut load_b_x4: FLoadB,
    mut on_step: FStep,
) where
    FLoadA: FnMut(&mut ins::PtxBody, u32, u32, u32),
    FLoadB: FnMut(&mut ins::PtxBody, u32, u32, [&str; 4]),
    FStep: FnMut(&mut ins::PtxBody, u32),
{
    debug_assert!(n_atoms >= 2 && n_atoms.is_multiple_of(2));
    let n_pairs = n_atoms / 2;
    let total_steps = k_subtiles * n_pairs;
    if dbl_a {
        for mi in 0..m_atoms {
            load_a(body, 0, mi, mi);
        }
    }
    for ks in 0..k_subtiles {
        let a_base = if dbl_a { (ks & 1) * 2 } else { 0 };
        if !dbl_a {
            for mi in 0..m_atoms {
                load_a(body, ks, mi, mi);
            }
        }
        if ks == 0 {
            on_step(body, 0);
        }
        load_b_x4(body, ks, 0, mma_sync_fb_quad(0));
        for p in 0..n_pairs {
            let fb = mma_sync_fb_quad(p);
            if p + 1 < n_pairs {
                load_b_x4(body, ks, p + 1, mma_sync_fb_quad(p + 1));
            } else if dbl_a && ks + 1 < k_subtiles {
                let next_a_base = ((ks + 1) & 1) * 2;
                for mi in 0..m_atoms {
                    load_a(body, ks + 1, mi, next_a_base + mi);
                }
            }
            let ni0 = p * 2;
            let ni1 = ni0 + 1;
            for mi in 0..m_atoms {
                emit_mma_sync_quad(body, dtype, "%f", (mi * n_atoms + ni0) * 4, a_base + mi, [fb[0], fb[2]], false);
            }
            for mi in 0..m_atoms {
                emit_mma_sync_quad(body, dtype, "%f", (mi * n_atoms + ni1) * 4, a_base + mi, [fb[1], fb[3]], false);
            }
            let next_step = ks * n_pairs + p + 1;
            if next_step < total_steps {
                on_step(body, next_step);
            }
        }
    }
}

/// Shared eligibility and chunk width (`Some(ep_chunk_n ∈ {16, 32})`) for Ampere/Ada/SM120
/// coalesced warp-local SMEM staging of `mma.sync` Split-K `red.global.add.f32`
/// (`emit_mma_sync_smem_atomic_reduce_f32`), shared across `persistent.rs`, `grouped.rs`, and
/// `cost.rs` so emission and pricing never drift.
pub(crate) fn mma_sync_smem_atomic_reduce_chunk(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    has_hook: bool,
    has_input_scales: bool,
    ordered_planes: bool,
) -> Option<u32> {
    if !matches!(
        plan.exec_family(),
        ProductPath::MmaSync(_)
    ) || plan.splits <= 1
        || ordered_planes
        || has_hook
        || has_input_scales
        || !matches!(req.output_dtype, GemmOutputDType::F32)
    {
        return None;
    }
    let (warps, warp_n) = if req.kind.is_tgmm() {
        (plan.threads_per_block / 32, (plan.tile_n / 2).max(8))
    } else if req.kind.is_dense()
        && !plan.uses_tma
        && !req.accumulate
        && matches!(req.epilogue, GemmEpilogue::Plain)
    {
        let (warps_m, warps_n) = crate::codegen::gemm::plan::mma_sync_warp_grid(
            plan.tile_m,
            plan.tile_n,
            plan.warpgroups,
        );
        (warps_m * warps_n, (plan.tile_n / warps_n.max(1)).max(8))
    } else {
        return None;
    };
    let ep_chunk_n = warp_n.min(32);
    let ep_warp_bytes = 16 * ep_chunk_n * 4;
    if matches!(ep_chunk_n, 16 | 32)
        && warp_n.is_multiple_of(ep_chunk_n)
        && warps.saturating_mul(ep_warp_bytes) <= plan.smem_bytes
    {
        Some(ep_chunk_n)
    } else {
        None
    }
}

/// Coalesced warp-local SMEM staging for Ampere/Ada/SM120 Split-K `mma.sync` `red.global.add.f32`:
/// stages each `16 × ep_chunk_n` (`ep_chunk_n ∈ {16, 32}`) F32 accumulator slice through retired
/// mainloop SMEM using XOR-swizzled 8 B `st.shared.v2.f32` and rereads consecutive columns per warp
/// so every `red.global.add.f32` hits full 32-byte L2 cache sectors instead of scattered 8-row
/// fragments. Shared by Ampere/Ada dense Split-K (`persistent.rs`) and TGMM Split-K (`grouped.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mma_sync_smem_atomic_reduce_f32<FReduce>(
    body: &mut ins::PtxBody,
    (warp_m, warp_n, m_atoms, n_atoms, ep_chunk_n): (u32, u32, u32, u32, u32),
    (base_row, base_col, row_lim, col_lim): (&str, &str, &str, &str),
    (ep_base, ep_swz, slot): (&str, &str, &str),
    tag_prefix: &str,
    mut emit_reduce: FReduce,
) where
    FReduce: FnMut(&mut ins::PtxBody, &str, &str, &str, &str),
{
    debug_assert!(matches!(ep_chunk_n, 16 | 32));
    let ep_warp_bytes = 16 * ep_chunk_n * 4;
    let row_bytes_ep = ep_chunk_n * 4;
    let row_shift_ep = row_bytes_ep.trailing_zeros(); // 6 (64 B) or 7 (128 B)
    let swz_mask = (ep_chunk_n / 8) - 1; // 1 (16 cols) or 3 (32 cols)
    let chunk_atoms = ep_chunk_n / 8; // 2 or 4
    let n_chunks = warp_n / ep_chunk_n;
    body.emit(Line::scalar(Alu::MadLoU32, ep_base, [vreg_op("%r_w"), imm(ep_warp_bytes as u64), vreg_op("%r_smem")]));
    body.emit(Line::scalar(Alu::AndB32, ep_swz, [vreg_op("%r_grp"), imm(swz_mask as u64)]));
    body.emit(Line::scalar(Alu::ShlB32, &ep_swz, [vreg_op(ep_swz), imm(5)]));
    body.emit(Line::scalar(Alu::ShlB32, slot, [vreg_op("%r_grp"), imm(row_shift_ep as u64)]));
    body.emit(Line::scalar(Alu::AddU32, &slot, [vreg_op(&ep_base), vreg_op(&slot)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_rbase", [vreg_op("%r_wmi"), imm(warp_m as u64), vreg_op(&base_row)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase", [vreg_op("%r_wni"), imm(warp_n as u64), vreg_op(&base_col)]));
    for mi in 0..m_atoms {
        for nc in 0..n_chunks {
            for ai in 0..chunk_atoms {
                let ni = nc * chunk_atoms + ai;
                let fb = (mi * n_atoms + ni) * 4;
                body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_pr"), imm(2)]));
                if ai > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((ai * 32) as u64)]));
                }
                body.emit(Line::scalar(Alu::XorB32, "%r_dst", [vreg_op("%r_dst"), vreg_op(ep_swz)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(slot), vreg_op("%r_dst")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f{fb}")), vreg_op(&format!("%f{}", fb + 1))], addr: ins::Addr::from("%r_dst") }));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f{}", fb + 2)), vreg_op(&format!("%f{}", fb + 3))], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (8 * row_bytes_ep) as i64 } }));
            }
            body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            if ep_chunk_n == 32 {
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm((nc * 32) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), vreg_op("%r_ln")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op(&col_lim)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_ln"), imm(2)]));
                for r in 0..16u32 {
                    let swz_off = (r & 3) * 32;
                    if swz_off == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_dst", [vreg_op("%r_tmp")]));
                    } else {
                        body.emit(Line::scalar(Alu::XorB32, "%r_dst", [vreg_op("%r_tmp"), imm(swz_off as u64)]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(&ep_base), vreg_op("%r_dst")]));
                    let row_off = r * row_bytes_ep;
                    if row_off == 0 {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%r_dst") }));
                    } else {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr { base: vreg_op("%r_dst"), offset: row_off as i64 } }));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16 + r) as u64)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op(row_lim)]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op("%p_r0_ok"), vreg_op("%p_col_ok")]));
                    let tag = format!("L_{tag_prefix}_{mi}_{nc}_{r}");
                    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: tag.to_string() }));
                    emit_reduce(body, "%f_ep_tmp", "%r_gr0", "%r_gcol", &tag);
                    body.emit(Line::Label(tag.to_string()));
                }
            } else {
                body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_ln"), imm(4)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_ln"), imm(15)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm((nc * 16) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op(&col_lim)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(2)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_lr"), imm(5)]));
                body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_dst")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_lr"), imm(row_shift_ep as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_dst")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op(&ep_base), vreg_op("%r_tmp")]));
                for p in 0..8u32 {
                    let row_off = p * 2 * row_bytes_ep;
                    if row_off == 0 {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%r_tmp") }));
                    } else {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr { base: vreg_op("%r_tmp"), offset: row_off as i64 } }));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16 + p * 2) as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_lr")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op(row_lim)]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op("%p_r0_ok"), vreg_op("%p_col_ok")]));
                    let tag = format!("L_{tag_prefix}16_{mi}_{nc}_{p}");
                    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: tag.to_string() }));
                    emit_reduce(body, "%f_ep_tmp", "%r_gr0", "%r_gcol", &tag);
                    body.emit(Line::Label(tag.to_string()));
                }
            }
            body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        }
    }
    // Release retired epilogue SMEM before the next persistent tile writes into `smem_pool`.
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
}

/// Shared vectorized pair accumulate (optional `acc_in_ptr`) + store (`out_ptr`) for both
/// accumulator rows (`%r_gr0` / `%r_gr1`, registers `base_reg..base_reg + 4`) of one 8-column
/// WGMMA / `mma.sync` atom (`Bf16`/`F16`/`F32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_plain_pair_acc_store_rows(
    body: &mut ins::PtxBody,
    base_reg: u32,
    out_dtype: GemmOutputDType,
    out_ptr: &str,
    acc_in_ptr: Option<&str>,
    col0_u32: &str,
    ld_out_u32: &str,
    regs: PairRegs<'_>,
    tag_prefix: &str,
) {
    for (rreg, rok, r0, r1, rsub) in [
        ("%r_gr0", "%p_r0_ok", base_reg, base_reg + 1, 0u32),
        ("%r_gr1", "%p_r1_ok", base_reg + 2, base_reg + 3, 1u32),
    ] {
        let tag = format!("{tag_prefix}_{rsub}");
        emit_plain_pair_acc_store(
            body,
            (&format!("%f{r0}"), &format!("%f{r1}")),
            out_dtype,
            out_ptr,
            acc_in_ptr,
            rreg,
            rok,
            col0_u32,
            ld_out_u32,
            regs,
            &tag,
        );
    }
}

/// Whether Hopper's epilogue can emit paired global accumulate directly without per-element
/// hook/column-scale/bias/residual dispatch (shared across `grouped.rs`, `persistent.rs`, and `cost.rs`).
/// Scalar A/B tensor scales (`%f_ab_ts`) are applied in registers before paired accumulate.
pub(crate) fn hopper_plain_acc_pair_eligible(
    req: GemmPlanRequest,
    is_gated: bool,
    has_hook: bool,
    epilogue_scales: GemmEpilogueScales,
) -> bool {
    req.accumulate
        && !is_gated
        && !has_hook
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && !epilogue_scales.has_b_column_scales
        && matches!(
            req.output_dtype,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32
        )
}

/// Shared Hopper SMEM epilogue Phase A paired global accumulate over one subtile's
/// `g_start..g_start + ep_groups` WGMMA column groups (used by `grouped.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hopper_plain_acc_subtile(
    body: &mut ins::PtxBody,
    g_start: u32,
    ep_groups: u32,
    out_dtype: GemmOutputDType,
    has_tensor_scale: bool,
    acc_in: &str,
    (row0, row1): (&str, &str),
    tag_prefix: &str,
) {
    for g in g_start..g_start + ep_groups {
        let br = g * 4;
        if has_tensor_scale {
            for r in br..br + 4 {
                body.emit(Line::scalar(Alu::MulF32, &format!("%f{r}"), [vreg_op(&format!("%f{r}")), vreg_op("%f_ab_ts")]));
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gc0"), imm((g * 8) as u64)]));
        emit_accumulated_pair(
            body,
            (&format!("%f{br}"), &format!("%f{}", br + 1)),
            out_dtype,
            acc_in,
            row0,
            "%p_r0_ok",
            "%r_gcol",
            "%r_ldo",
            "%b_stm0",
            &format!("{tag_prefix}0_{g}"),
        );
        emit_accumulated_pair(
            body,
            (&format!("%f{}", br + 2), &format!("%f{}", br + 3)),
            out_dtype,
            acc_in,
            row1,
            "%p_r1_ok",
            "%r_gcol",
            "%r_ldo",
            "%b_stm0",
            &format!("{tag_prefix}1_{g}"),
        );
    }
}

/// Register-addressing and write mode for [`emit_hopper_smem_coalesced_subtile_stores`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HopperCoalescedStoreMode {
    /// Direct global store or accumulate via `%rd_ep_off` / `%rd_ep_ptr`.
    Direct,
    /// Ordered split-K plane store via dedicated `%rd_out_off` / `%rd_out_ptr` so scratch
    /// address provenance stays disjoint from operand/group addressing.
    IsolatedScratch,
    /// Atomic FP32 reduction (`red.global.add.v4.f32`) via `%rd_red_ptr` / `%r_red_al`.
    ReduceF32,
}

/// Shared Hopper SMEM coalesced 16-byte epilogue drain for `build_gmm_hopper`, `build_tgmm_hopper`,
/// and dense `build_ws_hopper_gemm_kernel` (`Launch::Sums`): stores one `ep.cols`-column subtile
/// from WGMMA Table 139 registers into XOR-swizzled SMEM (`stmatrix.m8n8.x{2,4}` for BF16/F16,
/// `st.shared.v2.f32` for F32), syncs the consumer warpgroup, then drains 16B coalesced global
/// stores (`st.global.v4.b32`), coalesced F32 accumulate (`ld.global.v4.f32 + add + st.global.v4.f32`
/// when `acc_ptr` is `Some`), or atomic reductions (`red.global.add.v4.f32` via
/// `%rd_red_ptr`/`%r_red_al` when `mode == ReduceF32`) with a scalar fallback for unaligned or
/// partial tail columns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hopper_smem_coalesced_subtile_stores(
    body: &mut ins::PtxBody,
    ep: HopperTmaEpilogue,
    subtile: u32,
    consumer_wgs: u32,
    out_dtype: GemmOutputDType,
    scatter: bool,
    mode: HopperCoalescedStoreMode,
    acc_ptr: Option<&str>,
    out_ptr: &str,
    bcol_reg: &str,
    row_lim_reg: &str,
    ldo_reg: &str,
    tag: &str,
) {
    let reduce_f32 = mode == HopperCoalescedStoreMode::ReduceF32;
    debug_assert!(acc_ptr.is_none() || (matches!(out_dtype, GemmOutputDType::F32) && !reduce_f32));
    let chunks_per_row = ep.atom_bytes / 16;
    let chunk_shift = chunks_per_row.trailing_zeros();
    let rows_per_iter = 128 / chunks_per_row;
    let iters = 64 / rows_per_iter;
    let out_elem = out_dtype.element_bytes();
    let elems_per_chunk = 16 / out_elem;
    let elem_shift = out_elem.trailing_zeros();
    let (off_reg, tmp_reg, ptr_reg) = match mode {
        HopperCoalescedStoreMode::IsolatedScratch => ("%rd_out_off", "%rd_out_ptr", "%rd_out_ptr"),
        HopperCoalescedStoreMode::ReduceF32 => ("%rd_ep_off", "%rd_ep_ptr", "%rd_red_ptr"),
        HopperCoalescedStoreMode::Direct => ("%rd_ep_off", "%rd_ep_ptr", "%rd_ep_ptr"),
    };
    let al_reg = if reduce_f32 { "%r_red_al" } else { "%r_st0" };

    emit_hopper_smem_store_subtile(
        body,
        out_dtype,
        ep,
        subtile,
        "%r_ep_wg_base",
        ("%r_ep_r0", "%r_ep_r1"),
    );
    emit_wg_bar_sync(body, consumer_wgs, &format!("{tag}POST_{subtile}"));
    body.emit(Line::scalar(Alu::AndB32, "%r_st1", [vreg_op("%r_twg"), imm((chunks_per_row - 1) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_st2", [vreg_op("%r_twg"), imm(chunk_shift as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_ep_col", [vreg_op("%r_st1"), imm(elems_per_chunk as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ep_col", [vreg_op(bcol_reg), vreg_op("%r_ep_col")]));
    if subtile > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_ep_col", [vreg_op("%r_ep_col"), imm((subtile * ep.cols) as u64)]));
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_ep_col"), vreg_op(ldo_reg)]));
    for iter in 0..iters {
        if iter == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_ev_lrow", [vreg_op("%r_st2")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_ev_lrow", [vreg_op("%r_st2"), imm((iter * rows_per_iter) as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_ev_row", [vreg_op("%r_ep_row"), vreg_op("%r_ev_lrow")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op("%r_ev_row"), vreg_op(row_lim_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op("%p_m_ok"), vreg_op("%p_col_ok")]));
        body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_{tag}V_{subtile}_{iter}") }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_stm_a", [vreg_op("%r_ev_lrow"), imm(ep.atom_bytes as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_st0", [vreg_op("%r_st1"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op("%r_stm_a"), vreg_op("%r_st0")]));
        emit_tma_swizzle(body, "%r_stm_a", "%r_st0", ep.swizzle);
        body.emit(Line::scalar(Alu::AddU32, "%r_stm_a", [vreg_op("%r_ep_wg_base"), vreg_op("%r_stm_a")]));
        let dst_row = emit_scattered_row(body, scatter, "%r_ev_row", None, "%r_ev_srow");
        if scatter {
            body.emit(Line::guarded("%p_sct", true, Typed::Bra { target: format!("L_{tag}V_{subtile}_{iter}") }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, &off_reg, [vreg_op(&dst_row), vreg_op(&ldo_reg)]));
        body.emit(Line::scalar(Alu::CvtU64U32, tmp_reg, [vreg_op("%r_ep_col")]));
        body.emit(Line::scalar(Alu::AddU64, off_reg, [vreg_op(off_reg), vreg_op(tmp_reg)]));
        body.emit(Line::scalar(Alu::ShlB64, off_reg, [vreg_op(off_reg), imm(elem_shift as u64)]));
        body.emit(Line::scalar(Alu::AddU64, ptr_reg, [vreg_op(out_ptr), vreg_op(off_reg)]));
        body.emit(Line::scalar(Alu::CvtU32U64, al_reg, [vreg_op(ptr_reg)]));
        if let Some(acc_base) = acc_ptr {
            body.emit(Line::scalar(Alu::AddU64, "%rd_acc_ptr", [vreg_op(acc_base), vreg_op(&off_reg)]));
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_cvt", [vreg_op("%rd_acc_ptr")]));
            body.emit(Line::scalar(Alu::OrB32, al_reg, [vreg_op(al_reg), vreg_op("%r_cvt")]));
        }
        body.emit(Line::scalar(Alu::AndB32, al_reg, [vreg_op(al_reg), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_ev_vec", [vreg_op(al_reg), imm(0)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_gcol", [vreg_op(ldo_reg), vreg_op("%r_ep_col")]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_gcol"), imm(elems_per_chunk as u64)]));
        body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_{tag}SC_{subtile}_{iter}") }));
        body.emit(Line::guarded("%p_ev_vec", true, Typed::Bra { target: format!("L_{tag}SC_{subtile}_{iter}") }));
        if reduce_f32 {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep0".into(), "%f_ep1".into(), "%f_ep2".into(), "%f_ep3".into()], addr: ins::Addr::from("%r_stm_a") }));
            body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddF32, addr: ptr_reg.into(),
                src: ["%f_ep0", "%f_ep1", "%f_ep2", "%f_ep3"].map(vreg_op).into() }));
        } else if acc_ptr.is_some() {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep0".into(), "%f_ep1".into(), "%f_ep2".into(), "%f_ep3".into()], addr: ins::Addr::from("%r_stm_a") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_acc0".into(), "%f_acc1".into(), "%f_acc2".into(), "%f_acc3".into()], addr: ins::Addr::from("%rd_acc_ptr") }));
            for j in 0..4 {
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_ep{j}"), [vreg_op(&format!("%f_ep{j}")), vreg_op(&format!("%f_acc{j}"))]));
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_ep0"), vreg_op("%f_ep1"), vreg_op("%f_ep2"), vreg_op("%f_ep3")], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%b_stm0".into(), "%b_stm1".into(), "%b_stm2".into(), "%b_stm3".into()], addr: ins::Addr::from("%r_stm_a") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_stm0"), vreg_op("%b_stm1"), vreg_op("%b_stm2"), vreg_op("%b_stm3")], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}V_{subtile}_{iter}") }));
        body.emit(Line::Label(format!("L_{tag}SC_{subtile}_{iter}")));
        body.emit(Line::scalar(Alu::MovU32, "%r_st0", [imm(0)]));
        body.emit(Line::Label(format!("L_{tag}SCL_{subtile}_{iter}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_st0"), imm(elems_per_chunk as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_{tag}V_{subtile}_{iter}") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_ep_col"), vreg_op("%r_st0")]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_gcol"), vreg_op(ldo_reg)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_{tag}V_{subtile}_{iter}") }));
        body.emit(Line::scalar(Alu::MulWideU32, &off_reg, [vreg_op(&dst_row), vreg_op(&ldo_reg)]));
        body.emit(Line::scalar(Alu::CvtU64U32, tmp_reg, [vreg_op("%r_gcol")]));
        body.emit(Line::scalar(Alu::AddU64, off_reg, [vreg_op(off_reg), vreg_op(tmp_reg)]));
        body.emit(Line::scalar(Alu::ShlB64, off_reg, [vreg_op(off_reg), imm(elem_shift as u64)]));
        body.emit(Line::scalar(Alu::AddU64, ptr_reg, [vreg_op(out_ptr), vreg_op(off_reg)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_st0"), imm(elem_shift as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cvt", [vreg_op("%r_stm_a"), vreg_op("%r_cvt")]));
        if reduce_f32 {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep0".into()], addr: ins::Addr::from("%r_cvt") }));
            body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddF32, addr: ptr_reg.into(), src: vec![vreg_op("%f_ep0")] }));
        } else if let Some(acc_base) = acc_ptr {
            body.emit(Line::scalar(Alu::AddU64, "%rd_acc_ptr", [vreg_op(acc_base), vreg_op(&off_reg)]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ep0".into()], addr: ins::Addr::from("%r_cvt") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_acc0".into()], addr: ins::Addr::from("%rd_acc_ptr") }));
            body.emit(Line::scalar(Alu::AddF32, "%f_ep0", [vreg_op("%f_ep0"), vreg_op("%f_acc0")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_ep0")], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
        } else if out_elem == 2 {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr::from("%r_cvt") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%b_stm0".into()], addr: ins::Addr::from("%r_cvt") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_stm0")], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_st0", [vreg_op("%r_st0"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}SCL_{subtile}_{iter}") }));
        body.emit(Line::Label(format!("L_{tag}V_{subtile}_{iter}")));
    }
    emit_wg_bar_sync(body, consumer_wgs, &format!("{tag}NEXT_{subtile}"));
}

/// `val_f32` plus the output it accumulates into (`acc_in_ptr`, of `out_dtype`) at `[row_u32, col_u32]`.
pub fn emit_accumulated(
    body: &mut ins::PtxBody,
    val_f32: &str,
    out_dtype: GemmOutputDType,
    acc_in_ptr: &str,
    row_u32: &str,
    col_u32: &str,
    ld_out_u32: &str,
) {
    let eb = epilogue_side_elem_bytes(out_dtype);
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(col_u32)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
    if eb > 1 {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(eb as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(acc_in_ptr), vreg_op("%rd_ep_off")]));
    emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", out_dtype);
    body.emit(Line::scalar(Alu::AddF32, val_f32, [vreg_op(val_f32), vreg_op("%f_ep_tmp")]));
}

/// Stores one FP32 epilogue value to `out_ptr[row_u32, col_u32]` (`F32`, `Bf16`, `F16`, or `F8E4M3`),
/// using dedicated scratch registers `(off_reg, ptr_reg)` so output/scratch stores never taint
/// input-staging address registers under static scratch provenance analysis.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_epilogue_store_f32_to(
    body: &mut ins::PtxBody,
    val_f32: &str,
    out_dtype: GemmOutputDType,
    out_ptr: &str,
    (off_reg, ptr_reg): (&str, &str),
    row_u32: &str,
    col_u32: &str,
    ld_out_u32: &str,
) {
    let eb = out_dtype.element_bytes();
    body.emit(Line::scalar(Alu::MulWideU32, off_reg, [vreg_op(row_u32), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::CvtU64U32, ptr_reg, [vreg_op(col_u32)]));
    body.emit(Line::scalar(Alu::AddU64, off_reg, [vreg_op(off_reg), vreg_op(ptr_reg)]));
    if eb > 1 {
        body.emit(Line::scalar(Alu::MulLoU64, off_reg, [vreg_op(off_reg), imm(eb as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU64, ptr_reg, [vreg_op(out_ptr), vreg_op(off_reg)]));
    match output_to_io_dtype(out_dtype) {
        Some(io) => emit_scalar_store_from_f32(body, ptr_reg, val_f32, io),
        None => {
            body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op(val_f32), vreg_op(val_f32)]));
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr { base: vreg_op(ptr_reg), offset: 0 } }));
        }
    }
}

/// Stores one FP32 epilogue value to `out_ptr[row_u32, col_u32]` (`F32`, `Bf16`, `F16`, or `F8E4M3`).
/// Caller must ensure `row_u32 < M && col_u32 < N` (via branch around this store).
pub fn emit_epilogue_store_f32(
    body: &mut ins::PtxBody,
    val_f32: &str,
    out_dtype: GemmOutputDType,
    out_ptr: &str,
    row_u32: &str,
    col_u32: &str,
    ld_out_u32: &str,
) {
    emit_epilogue_store_f32_to(
        body,
        val_f32,
        out_dtype,
        out_ptr,
        ("%rd_ep_off", "%rd_ep_ptr"),
        row_u32,
        col_u32,
        ld_out_u32,
    );
}

/// Quantizes a contiguous block of `16` (NVFP4) or `32` (MXFP8) FP32 registers owned by ONE thread
/// for row `row_u32` starting at column `col_base_u32`, storing packed codes to `out_ptr` and the
/// block scale byte to `scales_ptr` (linear or Blackwell 128×4 tiled layout).
fn emit_block_quantize_regs_peak(
    body: &mut ins::PtxBody,
    regs_f32: &[String],
    is_fp4: bool,
    accurate: bool,
    tscale: &str,
) {
    body.emit(Line::scalar(Alu::MovU32, "%r_qpeak", [imm(0)]));
    if is_fp4 && accurate {
        // Divide in place into each dead accumulator register so the store loop avoids a second
        // `div.rn.f32(val, tscale)` per lane.
        for reg in regs_f32 {
            emit_nvfp4_accurate_quotient_peak_entry(
                body, reg, tscale, reg, "%r_qabs", "%r_qbi", "%r_qtmp", "%p_qfin", "%p_qgt8",
                "%p_qinv",
            );
            body.emit(Line::scalar(Alu::MaxU32, "%r_qpeak", [vreg_op("%r_qpeak"), vreg_op("%r_qbi")]));
        }
    } else {
        for reg in regs_f32 {
            body.emit(Line::scalar(Alu::MovB32, "%r_qabs", [vreg_op(reg)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_qabs", [vreg_op("%r_qabs"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
            body.emit(Line::scalar(Alu::MaxU32, "%r_qpeak", [vreg_op("%r_qpeak"), vreg_op("%r_qabs")]));
        }
    }
}

fn emit_nvfp4_pair_pack_u8(
    body: &mut ins::PtxBody,
    even: &str,
    odd: &str,
    accurate: bool,
) {
    if accurate {
        emit_nvfp4_accurate_scale_lane(
            body, even, "%f_qden", "%p_qpos", "%f_qsc", "%r_qabs", "%p_qgt8",
        );
        emit_nvfp4_accurate_scale_lane(
            body, odd, "%f_qden", "%p_qpos", "%f_qodd", "%r_qabs", "%p_qgt8",
        );
    } else {
        body.emit(Line::scalar(Alu::MulF32, "%f_qsc", [vreg_op(even), vreg_op("%f_qinv")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_qsc", [vreg_op("%f_qsc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_qpos")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_qodd", [vreg_op(odd), vreg_op("%f_qinv")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_qodd", [vreg_op("%f_qodd"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_qpos")]));
    }
    body.emit(Line::scalar(Alu::CvtE2m1x2F32, "%b8_qp", [vreg_op("%f_qodd"), vreg_op("%f_qsc")]));
    body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_qpair".into(), srcs: vec!["%b8_qp".into(), "%b8_qp".into(), "%b8_qp".into(), "%b8_qp".into()] }));
    body.emit(Line::scalar(Alu::MovB32, "%r_cvt", [vreg_op("%b_qpair")]));
}

fn emit_nvfp4_scale_select(body: &mut ins::PtxBody, accurate: bool, tscale: &str) {
    if accurate {
        emit_nvfp4_accurate_scale_from_peak(
            body, "%r_qpeak", tscale, "%r_qst", "%f_qdec", "%f_qden", "%f_qsc", "%f_qheld6",
            "%r_qbi", "%r_qtmp", "%b_qf16x2", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos",
        );
    } else {
        emit_nvfp4_scale_from_peak(
            body, "%r_qpeak", tscale, "%r_qst", "%f_qinv", "%p_qpos", "%f_qenc", "%f_qheld",
            "%f_qheld6", "%f_qsc", "%f_qdec", "%f_qden", "%r_qtmp", "%b_qf16x2", "%p_qfin",
            "%p_qgt8", "%p_qinv", false,
        );
    }
}

fn emit_block_scale_store(
    body: &mut ins::PtxBody,
    tiled_scales: bool,
    row_u32: &str,
    scales_ptr: &str,
    pred: Option<&str>,
) {
    if tiled_scales {
        emit_place(body, "%rd_ep_off", (row_u32, "%r_qblk", "%r_qnblks"), ["%r_st0", "%r_st1"], "%rd_st_tmp");
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op("%r_qnblks")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_qblk")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(scales_ptr), vreg_op("%rd_ep_off")]));
    if let Some(p) = pred {
        body.emit(Line::guarded(p, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_qst")], addr: ins::Addr::from("%rd_ep_ptr") }));
    } else {
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_qst")], addr: ins::Addr::from("%rd_ep_ptr") }));
    }
}

fn emit_nvfp4_pair_pack_store(
    body: &mut ins::PtxBody,
    even: &str,
    odd: &str,
    accurate: bool,
    byte_off: usize,
) {
    emit_nvfp4_pair_pack_u8(body, even, odd, accurate);
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr { base: vreg_op("%rd_ep_ptr"), offset: byte_off as i64 } }));
}

#[allow(clippy::too_many_arguments)]
pub fn emit_thread_block_quantize_store(
    body: &mut ins::PtxBody,
    regs_f32: &[String],
    out_dtype: GemmOutputDType,
    tiled_scales: bool,
    accurate: bool,
    out_ptr: &str,
    scales_ptr: &str,
    tensor_scale_f32: Option<&str>,
    row_u32: &str,
    col_base_u32: &str,
    ld_out_u32: &str,
) {
    let is_fp4 = matches!(out_dtype, GemmOutputDType::NvFp4);
    let tscale = tensor_scale_f32.unwrap_or("0f3f800000");
    debug_assert_eq!(regs_f32.len(), if is_fp4 { 16 } else { 32 });
    emit_block_quantize_regs_peak(body, regs_f32, is_fp4, accurate, tscale);
    if !is_fp4 {
        emit_mxfp8_scale_from_peak(
            body, "%r_qpeak", "%r_qbi", "%r_qtmp", "%r_qib", "%r_qst", "%f_qinv", "%p_qfin",
            "%p_qgt8",
        );
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op(ld_out_u32)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(col_base_u32)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(out_ptr), vreg_op("%rd_ep_off")]));
        // 32 contiguous E4M3 codes (col_base and ld_out are multiples of 32 -> 16B aligned):
        // pack 4 bytes per b32 word and emit two 16-byte `st.global.v4.b32` vector stores.
        for chunk in 0..2usize {
            let base = chunk * 16;
            for w in 0..4usize {
                let b = base + w * 4;
                body.emit(Line::scalar(Alu::MulF32, "%f_qsc", [vreg_op(&regs_f32[b]), vreg_op("%f_qinv")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_qodd", [vreg_op(&regs_f32[b + 1]), vreg_op("%f_qinv")]));
                body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_qodd"), vreg_op("%f_qsc")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_qsc", [vreg_op(&regs_f32[b + 2]), vreg_op("%f_qinv")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_qodd", [vreg_op(&regs_f32[b + 3]), vreg_op("%f_qinv")]));
                body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h1", [vreg_op("%f_qodd"), vreg_op("%f_qsc")]));
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: format!("%r_pk{w}").into(), srcs: vec!["%h0".into(), "%h1".into()] }));
            }
            if chunk == 0 {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr::from("%rd_ep_ptr") }));
            } else {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1"), vreg_op("%r_pk2"), vreg_op("%r_pk3")], addr: ins::Addr { base: vreg_op("%rd_ep_ptr"), offset: 16 } }));
            }
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_qblk", [vreg_op(col_base_u32), imm(5)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qnblks", [vreg_op(ld_out_u32), imm(5)]));
    } else {
        emit_nvfp4_scale_select(body, accurate, tscale);
        body.emit(Line::scalar(Alu::ShrU32, "%r_qtmp", [vreg_op(ld_out_u32), imm(1)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qtmp", [vreg_op(col_base_u32), imm(1)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(out_ptr), vreg_op("%rd_ep_off")]));
        for w in 0..2usize {
            for sub in 0..4usize {
                let pair = w * 4 + sub;
                emit_nvfp4_pair_pack_u8(
                    body, &regs_f32[pair * 2], &regs_f32[pair * 2 + 1], accurate,
                );
                body.emit(Line::scalar(Alu::AndB32, "%r_cvt", [vreg_op("%r_cvt"), imm(255)]));
                if sub == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_qtmp", [vreg_op("%r_cvt")]));
                } else {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_cvt", [vreg_op("%r_cvt"), imm((sub * 8) as u64)]));
                    body.emit(Line::scalar(Alu::OrB32, "%r_qtmp", [vreg_op("%r_qtmp"), vreg_op("%r_cvt")]));
                }
            }
            body.emit(Line::scalar(Alu::MovB32, &format!("%r_pk{w}"), [vreg_op("%r_qtmp")]));
        }
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qblk", [vreg_op(col_base_u32), imm(4)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qnblks", [vreg_op(ld_out_u32), imm(4)]));
    }
    emit_block_scale_store(body, tiled_scales, row_u32, scales_ptr, None);
}

/// Quantizes the block each lane's FP32 `value` lies in, a lane a column of row `row_u32` (column `col_u32`, the
/// lane's own: a warp's 32 lanes 32 consecutive columns from a multiple of 32), storing its code to `out_ptr` and the
/// block's scale to `scales_ptr` (linear, or Blackwell's 128×4 tiles), as `emit_thread_block_quantize_store` lays them.
/// A block is 32 lanes (MXFP8) or 16 (NVFP4), its peak met by butterfly shuffles; an NVFP4 pair's two codes stored by
/// its even lane. Lanes past `in_pred` hold zero and store nothing, every lane of the warp shuffling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_warp_block_quantize_store(
    body: &mut ins::PtxBody,
    value: &str,
    out_dtype: GemmOutputDType,
    tiled_scales: bool,
    accurate: bool,
    (out_ptr, scales_ptr): (&str, &str),
    tensor_scale_f32: Option<&str>,
    (row_u32, col_u32, ld_out_u32): (&str, &str, &str),
    in_pred: &str,
) {
    let is_fp4 = matches!(out_dtype, GemmOutputDType::NvFp4);
    let tscale = tensor_scale_f32.unwrap_or("0f3f800000");
    let block = if is_fp4 { 16u32 } else { 32 };
    if is_fp4 && accurate {
        emit_nvfp4_accurate_quotient_peak_entry(
            body, value, tscale, "%f_qenc", "%r_qabs", "%r_qpeak", "%r_qtmp", "%p_qfin", "%p_qgt8",
            "%p_qinv",
        );
    } else {
        body.emit(Line::scalar(Alu::MovB32, "%r_qpeak", [vreg_op(value)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_qpeak", [vreg_op("%r_qpeak"), ins::Operand::Imm(ins::Imm::Hex(0x7fffffff))]));
    }
    for delta in (0..block.trailing_zeros()).rev().map(|bit| 1u32 << bit) {
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%r_qtmp".into(), src: "%r_qpeak".into(), lane: imm(delta as u64), limit: ins::Operand::Imm(ins::Imm::Hex(0x1f)), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MaxU32, "%r_qpeak", [vreg_op("%r_qpeak"), vreg_op("%r_qtmp")]));
    }
    if is_fp4 {
        emit_nvfp4_scale_select(body, accurate, tscale);
        if accurate {
            emit_nvfp4_accurate_scale_lane(
                body, "%f_qenc", "%f_qden", "%p_qpos", "%f_qsc", "%r_qabs", "%p_qgt8",
            );
        } else {
            body.emit(Line::scalar(Alu::MulF32, "%f_qsc", [vreg_op(value), vreg_op("%f_qinv")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_qsc", [vreg_op("%f_qsc"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_qpos")]));
        }
        // The odd lane's code beside the even lane's, which stores their byte.
        body.emit(Line::scalar(Alu::MovB32, "%r_qtmp", [vreg_op("%f_qsc")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Down, dst: "%r_qtmp".into(), src: "%r_qtmp".into(), lane: imm(1), limit: ins::Operand::Imm(ins::Imm::Hex(0x1f)), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_qodd", [vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::CvtE2m1x2F32, "%b8_qp", [vreg_op("%f_qodd"), vreg_op("%f_qsc")]));
        body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_qpair".into(), srcs: vec!["%b8_qp".into(), "%b8_qp".into(), "%b8_qp".into(), "%b8_qp".into()] }));
        body.emit(Line::scalar(Alu::MovB32, "%r_cvt", [vreg_op("%b_qpair")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_qtmp", [vreg_op(col_u32), imm(1)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_qinv", [vreg_op("%r_qtmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_qinv", [vreg_op("%p_qinv"), vreg_op(in_pred)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qtmp", [vreg_op(ld_out_u32), imm(1)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qtmp", [vreg_op(col_u32), imm(1)]));
    } else {
        emit_mxfp8_scale_from_peak(
            body, "%r_qpeak", "%r_qbi", "%r_qtmp", "%r_qib", "%r_qst", "%f_qinv", "%p_qfin", "%p_qgt8",
        );
        body.emit(Line::scalar(Alu::MulF32, "%f_qsc", [vreg_op(value), vreg_op("%f_qinv")]));
        body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_qsc"), vreg_op("%f_qsc")]));
        body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
        body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
        body.emit(Line::scalar(Alu::MovPred, "%p_qinv", [vreg_op(in_pred)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op(ld_out_u32)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_qtmp", [vreg_op(col_u32)]));
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_qtmp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(out_ptr), vreg_op("%rd_ep_off")]));
    body.emit(Line::guarded("%p_qinv", false, Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%rd_ep_ptr") }));
    // The block's first lane stores its scale.
    let shift = block.trailing_zeros();
    body.emit(Line::scalar(Alu::AndB32, "%r_qtmp", [vreg_op(col_u32), imm((block - 1) as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_qinv", [vreg_op("%r_qtmp"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_qinv", [vreg_op("%p_qinv"), vreg_op(in_pred)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_qblk", [vreg_op(col_u32), imm(shift as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_qnblks", [vreg_op(ld_out_u32), imm(shift as u64)]));
    emit_block_scale_store(body, tiled_scales, row_u32, scales_ptr, Some("%p_qinv"));
}

/// 4-lane warp-cooperative block quantization for Hopper `wgmma` (Table 139) and `mma.sync.m16n8`
/// accumulators where 4 lanes (`lane & 3 == 0..3`) share each 8-column group of one row:
/// - `MxFp8`: 4 groups = 32 columns (`8` FP32 regs/lane) -> 2 butterfly shuffles (`delta = 2, 1`).
/// - `NvFp4`: 2 groups = 16 columns (`4` FP32 regs/lane, 2 adjacent pairs) -> 2 butterfly shuffles.
///
/// Works identically for standard and `SwigluPacked` (`[gate | up]` concatenated halves) outputs.
#[allow(clippy::too_many_arguments)]
pub fn emit_quadlane_block_quantize_store(
    body: &mut ins::PtxBody,
    regs_f32: &[String],
    out_dtype: GemmOutputDType,
    tiled_scales: bool,
    accurate: bool,
    out_ptr: &str,
    scales_ptr: &str,
    tensor_scale_f32: Option<&str>,
    row_u32: &str,
    row_ok_pred: &str,
    block_col_base_u32: &str,
    pair_in_group_u32: &str,
    ld_out_u32: &str,
    tag: &str,
) {
    let is_fp4 = matches!(out_dtype, GemmOutputDType::NvFp4);
    let tscale = tensor_scale_f32.unwrap_or("0f3f800000");
    debug_assert_eq!(regs_f32.len(), if is_fp4 { 4 } else { 8 });
    emit_block_quantize_regs_peak(body, regs_f32, is_fp4, accurate, tscale);
    for delta in [2u32, 1] {
        body.emit(Line::scalar(Alu::MovB32, "%b_qsi", [vreg_op("%r_qpeak")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_qso".into(), src: "%b_qsi".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%r_qabs", [vreg_op("%b_qso")]));
        body.emit(Line::scalar(Alu::MaxU32, "%r_qpeak", [vreg_op("%r_qpeak"), vreg_op("%r_qabs")]));
    }
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op(block_col_base_u32), vreg_op(ld_out_u32)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(row_ok_pred), vreg_op("%p_col_ok")]));
    body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_QQ_{tag}") }));

    if !is_fp4 {
        emit_mxfp8_scale_from_peak(
            body, "%r_qpeak", "%r_qbi", "%r_qtmp", "%r_qib", "%r_qst", "%f_qinv", "%p_qfin",
            "%p_qgt8",
        );
        body.emit(Line::scalar(Alu::AddU32, "%r_qtmp", [vreg_op(block_col_base_u32), vreg_op(pair_in_group_u32)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op(ld_out_u32)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(out_ptr), vreg_op("%rd_ep_off")]));
        for g in 0..4usize {
            let r0 = &regs_f32[g * 2];
            let r1 = &regs_f32[g * 2 + 1];
            let off = g * 8;
            body.emit(Line::scalar(Alu::MulF32, "%f_qsc", [vreg_op(r0), vreg_op("%f_qinv")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_qodd", [vreg_op(r1), vreg_op("%f_qinv")]));
            body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%h0", [vreg_op("%f_qodd"), vreg_op("%f_qsc")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr { base: vreg_op("%rd_ep_ptr"), offset: off as i64 } }));
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_qblk", [vreg_op(block_col_base_u32), imm(5)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qnblks", [vreg_op(ld_out_u32), imm(5)]));
    } else {
        emit_nvfp4_scale_select(body, accurate, tscale);
        body.emit(Line::scalar(Alu::ShrU32, "%r_qtmp", [vreg_op(ld_out_u32), imm(1)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_u32), vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_qtmp", [vreg_op(block_col_base_u32), vreg_op(pair_in_group_u32)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qtmp", [vreg_op("%r_qtmp"), imm(1)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_qtmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(out_ptr), vreg_op("%rd_ep_off")]));
        for g in 0..2usize {
            emit_nvfp4_pair_pack_store(
                body, &regs_f32[g * 2], &regs_f32[g * 2 + 1], accurate, g * 4,
            );
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_qblk", [vreg_op(block_col_base_u32), imm(4)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_qnblks", [vreg_op(ld_out_u32), imm(4)]));
    }

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_qpos", [vreg_op(pair_in_group_u32), imm(0)]));
    body.emit(Line::guarded("%p_qpos", true, Typed::Bra { target: format!("L_QQ_{tag}") }));
    emit_block_scale_store(body, tiled_scales, row_u32, scales_ptr, None);
    body.emit(Line::Label(format!("L_QQ_{tag}")));
}

/// Emits coalesced in-kernel zero-fill (or zero-accumulator epilogue when `residual`/`accumulate`
/// is active) for unrouted `GroupedGmm` rows `[0, offsets[0]) ∪ [offsets[G], M_out)`. Each lies at the
/// row the call scatters it to where it scatters its rows (`grouped::GroupedCall::scatter`); where an epilogue
/// program runs (`hooked`), it runs there at a zero sum (each lane of a gated pair's zero), its group the
/// nearest one's: the first's before the groups, the last's past them, as the product's rows then the program
/// over them read it (a side of one value a group the last group's at a row past them).
///
/// Zero-cost early exit (`unrouted == 0`) when every output row belongs to a group.
/// Uses scratch registers `%r_ps0..%r_ps6`, `%r_gcol`, `%p_ps0`, `%f0`, plus
/// `emit_epilogue_elem_f32` / `emit_epilogue_store_f32` scratch registers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gmm_unrouted_tail_fill(
    body: &mut ins::PtxBody,
    req: super::plan::GemmPlanRequest,
    num_ctas: u32,
    local_tid_offset: u32,
    local_threads: u32,
    res_ptr: Option<&str>,
    acc_in_ptr: Option<&str>,
    hooked: Option<&Hooked<'_>>,
    scatter: bool,
) {
    let apply_epilogue =
        !req.epilogue.is_gated_packed() && (req.epilogue.has_residual() || req.accumulate);
    // Clamp `first = offsets[0]` and `last = max(first, offsets[G])` into `[0, M_out]`.
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_ps0".into()], addr: ins::Addr::from("%rd_off") }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_ps0", [vreg_op("%r_ps0"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_ps0", [imm(0), vreg_op("%r_ps0"), vreg_op("%p_ps0")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_ps0", [vreg_op("%r_ps0"), vreg_op("%r_M_out")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_G"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_off"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_ps1".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_ps0", [vreg_op("%r_ps1"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_ps1", [imm(0), vreg_op("%r_ps1"), vreg_op("%p_ps0")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_ps1", [vreg_op("%r_ps1"), vreg_op("%r_M_out")]));
    body.emit(Line::scalar(Alu::MaxU32, "%r_ps1", [vreg_op("%r_ps1"), vreg_op("%r_ps0")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ps2", [vreg_op("%r_M_out"), vreg_op("%r_ps1")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ps2", [vreg_op("%r_ps2"), vreg_op("%r_ps0")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_ps0", [vreg_op("%r_ps2"), imm(0)]));
    body.emit(Line::guarded("%p_ps0", false, Typed::Bra { target: "L_TAIL_DONE".into() }));

    if local_tid_offset == 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_ps5", [vreg_op("%r_tid")]));
    } else {
        body.emit(Line::scalar(Alu::SubU32, "%r_ps5", [vreg_op("%r_tid"), imm(local_tid_offset as u64)]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_ps3", [vreg_op("%r_cx")]));
    body.emit(Line::Label("L_TAIL_ROW".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_ps0", [vreg_op("%r_ps3"), vreg_op("%r_ps2")]));
    body.emit(Line::guarded("%p_ps0", false, Typed::Bra { target: "L_TAIL_DONE".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_ps0", [vreg_op("%r_ps3"), vreg_op("%r_ps0")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ps4", [vreg_op("%r_ps3"), vreg_op("%r_ps0")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ps4", [vreg_op("%r_ps4"), vreg_op("%r_ps1")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_ps4", [vreg_op("%r_ps3"), vreg_op("%r_ps4"), vreg_op("%p_ps0")]));
    if hooked.is_some() {
        body.emit(Line::scalar(Alu::SubU32, "%r_ps6", [vreg_op("%r_G"), imm(1)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_ps6", [imm(0), vreg_op("%r_ps6"), vreg_op("%p_ps0")]));
    }
    let stored = emit_scattered_row(body, scatter, "%r_ps4", None, "%r_srow");
    if scatter {
        // A row scattered where the output has none stores nothing.
        body.emit(Line::guarded("%p_sct", true, Typed::Bra { target: "L_TAIL_ROW_NEXT".into() }));
    }
    // A thread takes every `local_threads`-th column of the row; where the program sums runs of the row's
    // columns, every `local_threads`-th segment of whole runs (`Hooked::summed_segment`), its columns in order.
    let segment = hooked.and_then(Hooked::summed_segment);
    match segment {
        Some(segment) => body.emit(Line::scalar(Alu::MulLoU32, "%r_gcol", [vreg_op("%r_ps5"), imm(segment as u64)])),
        None => body.emit(Line::scalar(Alu::MovU32, "%r_gcol", [vreg_op("%r_ps5")])),
    }
    body.emit(Line::Label("L_TAIL_COL".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_ps0", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
    body.emit(Line::guarded("%p_ps0", false, Typed::Bra { target: "L_TAIL_ROW_NEXT".into() }));
    body.emit(Line::scalar(Alu::MovF32, "%f0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    match hooked {
        None if apply_epilogue => {
            emit_epilogue_elem_f32(
                body,
                "%f0",
                req.epilogue,
                req.output_dtype,
                req.accurate,
                None,
                res_ptr,
                None,
                "%r_ps4",
                "%r_gcol",
                "%r_ldo",
            );
            if let Some(acc_in) = acc_in_ptr {
                emit_accumulated(body, "%f0", req.output_dtype, acc_in, stored, "%r_gcol", "%r_ldo");
            }
        }
        None => {}
        Some(hooked) => {
            let lanes = vec!["%f0"; usize::from(hooked.program.lanes())];
            let element = Element {
                row: "%r_ps4",
                col: "%r_gcol",
                stored,
                group: Some("%r_ps6"),
                rows: "%r_M_out",
                cols: "%r_ldo",
            };
            let out = hooked.element(body, &lanes, element, req.accurate);
            body.emit(Line::scalar(Alu::MovF32, "%f0", [vreg_op(&out)]));
            if let Some(acc_in) = acc_in_ptr {
                emit_accumulated(body, "%f0", req.output_dtype, acc_in, stored, "%r_gcol", "%r_ldo");
            }
        }
    }
    emit_epilogue_store_f32(
        body,
        "%f0",
        req.output_dtype,
        "%rd_out",
        stored,
        "%r_gcol",
        "%r_ldo",
    );
    match segment {
        Some(segment) => {
            // The program's own index registers (`hooks::emit`), free past its element.
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(1)]));
            body.emit(Line::scalar(Alu::RemU32, "%hkr0", [vreg_op("%r_gcol"), imm(segment as u64)]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_ps0", [vreg_op("%hkr0"), imm(0)]));
            body.emit(Line::guarded("%p_ps0", false, Typed::Bra { target: "L_TAIL_COL".into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(((local_threads - 1) * segment) as u64)]));
        }
        None => body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(local_threads as u64)])),
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_TAIL_COL".into() }));
    body.emit(Line::Label("L_TAIL_ROW_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_ps3", [vreg_op("%r_ps3"), imm(num_ctas as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_TAIL_ROW".into() }));
    body.emit(Line::Label("L_TAIL_DONE".into()));
}

/// Exact tanh-GELU cubic coefficient (`0.044715`); forward and derivative derive from this single
/// constant (`3 * 0.044715 = 0.134145_f32`, bits `0x3e095a9c`).
const GELU_TANH_COEFF: f32 = 0.044715_f32;
const GELU_TANH_COEFF_3X: f32 = 3.0_f32 * GELU_TANH_COEFF;
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
const GELU_TWO_SQRT_2_OVER_PI: f32 = 2.0_f32 * GELU_SQRT_2_OVER_PI;

/// Emits forward tanh-GELU and optional exact derivative `d/dx gelu(x)` into `dst` (and `slope_dst`).
///
/// Uses the exact identity `gelu(x) = x * sigmoid(2 * u)` where `u = sqrt(2/pi) * (x + 0.044715 * x^3)`,
/// so `gelu'(x) = s + 2 * x * s * (1 - s) * sqrt(2/pi) * (1 + 3 * 0.044715 * x^2)`.
pub fn emit_gelu_f32(
    body: &mut ins::PtxBody,
    src: &str,
    dst: &str,
    slope_dst: Option<&str>,
    accurate: bool,
) {
    let c1 = GELU_TANH_COEFF.to_bits();
    let c3 = GELU_TANH_COEFF_3X.to_bits();
    let s2p = GELU_SQRT_2_OVER_PI.to_bits();
    let two_s2p = GELU_TWO_SQRT_2_OVER_PI.to_bits();
    body.emit(Line::scalar(Alu::MulF32, "%f_hk_x2", [vreg_op(src), vreg_op(src)]));
    body.emit(Line::scalar(Alu::MulF32, "%f_hk_t0", [vreg_op("%f_hk_x2"), vreg_op(src)]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_hk_t0", [vreg_op("%f_hk_t0"), ins::Operand::Imm(ins::Imm::F32(c1)), vreg_op(src)]));
    body.emit(Line::scalar(Alu::MulF32, "%f_hk_t0", [vreg_op("%f_hk_t0"), ins::Operand::Imm(ins::Imm::F32(s2p))]));
    body.emit(Line::scalar(Alu::MulF32, "%f_hk_t0", [vreg_op("%f_hk_t0"), ins::Operand::Imm(ins::Imm::F32(0x40000000))])); // 2 * u
    emit_gate_act_f32(
        body,
        "%f_hk_t0",
        "%f_hk_sig",
        None,
        GateActivation::Sigmoid,
        accurate,
    );
    if let Some(sd) = slope_dst {
        body.emit(Line::scalar(Alu::SubF32, "%f_hk_t1", [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%f_hk_sig")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_hk_t1", [vreg_op("%f_hk_sig"), vreg_op("%f_hk_t1")])); // s * (1 - s)
        body.emit(Line::scalar(Alu::FmaF32, "%f_hk_t0", [vreg_op("%f_hk_x2"), ins::Operand::Imm(ins::Imm::F32(c3)), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
        body.emit(Line::scalar(Alu::MulF32, "%f_hk_t0", [vreg_op("%f_hk_t0"), ins::Operand::Imm(ins::Imm::F32(two_s2p))]));
        body.emit(Line::scalar(Alu::MulF32, "%f_hk_t0", [vreg_op("%f_hk_t0"), vreg_op(src)]));
        body.emit(Line::scalar(Alu::FmaF32, sd, [vreg_op("%f_hk_t0"), vreg_op("%f_hk_t1"), vreg_op("%f_hk_sig")]));
    }
    body.emit(Line::scalar(Alu::MulF32, dst, [vreg_op(src), vreg_op("%f_hk_sig")]));
}

/// Mode for unified `StepScales1x128` promotion across Dense, GMM, and TGMM (`sm_80`..`sm_90a`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum StepPromoteMode<'a> {
    /// Dense: `sfa[k, row]` (`row < %r_M`), `sfb[k, col]` (`col < %r_N`).
    Dense { tiled: bool, is_gated: bool },
    /// Grouped GMM: `sfa[k, src_row]` (`row < %r_gend`, optional gather), `sfb[gw, k, col]`.
    Gmm { tiled: bool, is_gated: bool, has_gather: bool, gw_reg: &'a str },
    /// Grouped TGMM: `sfa[step, row]` (`row < %r_N`), `sfb[step, col]` (`col < %r_K`), `step = %r_t >> 7`.
    Tgmm,
}

/// Shared Hopper WGMMA Table-139 `StepScales1x128` promotion (`%f*` -> `%f_s*`), replacing 3
/// duplicated promotion loops across Dense (`persistent.rs`), GMM (`grouped.rs`), and TGMM (`grouped.rs`).
pub(crate) fn emit_hopper_step_scale_promote(
    body: &mut ins::PtxBody,
    n_groups: u32,
    mode: StepPromoteMode<'_>,
    setup_rows_and_cbase: impl FnOnce(&mut ins::PtxBody),
    cbase_reg: &str,
) {
    setup_rows_and_cbase(body);
    let (row_lim, col_lim, step_reg, sfa_stride, has_gather, is_gated, tiled, tag) = match mode {
        StepPromoteMode::Dense { tiled, is_gated } => ("%r_M", "%r_N", "%r_kidx", "%r_M", false, is_gated, tiled, "HD"),
        StepPromoteMode::Gmm { tiled, is_gated, has_gather, .. } => ("%r_gend", "%r_N", "%r_kidx", "%r_M_src", has_gather, is_gated, tiled, "HG"),
        StepPromoteMode::Tgmm => ("%r_N", "%r_K", "%r_step", "%r_N", false, false, false, "HT"),
    };
    if matches!(mode, StepPromoteMode::Tgmm) {
        body.emit(Line::scalar(Alu::ShrU32, "%r_step", [vreg_op("%r_t"), imm(7)]));
    }
    for (row, scale, ridx) in [("%r_gr0", "%f_rs0", 0u32), ("%r_gr1", "%f_rs1", 1)] {
        let lbl = format!("L_{tag}R{ridx}");
        body.emit(Line::scalar(Alu::MovF32, &scale, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op(&row), vreg_op(&row_lim)]));
        body.emit(Line::guarded("%p_m_ok", true, Typed::Bra { target: lbl.to_string() }));
        let src_row = if has_gather {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&row), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_gath"), vreg_op("%rd_ep_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op("%r_src_row"), vreg_op("%r_M_src")]));
            body.emit(Line::guarded("%p_m_ok", true, Typed::Bra { target: lbl.to_string() }));
            "%r_src_row"
        } else {
            row
        };
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&step_reg), vreg_op(sfa_stride)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(&src_row)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfa"), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![scale.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::Label(lbl.to_string()));
    }
    let sfb_row_base = match mode {
        StepPromoteMode::Dense { .. } => None,
        StepPromoteMode::Gmm { gw_reg, .. } => {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op(&gw_reg), vreg_op("%r_kt"), vreg_op("%r_kidx")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_tmp"), vreg_op(&step_scale_row(tiled))]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb_k", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
            Some("%rd_sfb_k")
        }
        StepPromoteMode::Tgmm => {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_step"), vreg_op("%r_K")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb_k", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
            Some("%rd_sfb_k")
        }
    };
    let emit_load_col_scale = |body: &mut ins::PtxBody, col_reg: &str, lbl: &str| {
        body.emit(Line::scalar(Alu::MovF32, "%f_cs", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op(&col_reg), vreg_op(&col_lim)]));
        body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: lbl.to_string() }));
        let col = emit_step_scale_column(body, col_reg, tiled && !matches!(mode, StepPromoteMode::Tgmm));
        if let Some(sfb_k) = sfb_row_base {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&col), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(sfb_k), vreg_op("%rd_ep_off")]));
        } else {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_kidx"), vreg_op(&step_scale_row(tiled))]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(&col)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_cs".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::Label(lbl.to_string()));
    };
    let hoist_tiled_b = tiled && !is_gated && 128u32.is_multiple_of(n_groups * 8);
    if hoist_tiled_b {
        emit_load_col_scale(body, cbase_reg, &format!("L_{tag}_HOIST_DONE"));
        body.emit(Line::scalar(Alu::MulF32, "%f_rs0", [vreg_op("%f_rs0"), vreg_op("%f_cs")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_rs1", [vreg_op("%f_rs1"), vreg_op("%f_cs")]));
    }
    let half = n_groups / 2;
    for g in 0..n_groups {
        let br = g * 4;
        if hoist_tiled_b {
            for (i, rs) in [(br, "%f_rs0"), (br + 1, "%f_rs0"), (br + 2, "%f_rs1"), (br + 3, "%f_rs1")] {
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{i}"), [vreg_op(&format!("%f{i}")), vreg_op(&rs), vreg_op(&format!("%f_s{i}"))]));
            }
            continue;
        }
        let (base_c, is_up) = if is_gated && g >= half { ((g - half) * 8, true) } else { (g * 8, false) };
        for (coff, even, odd, sub) in [(base_c, br, br + 2, 0u32), (base_c + 1, br + 1, br + 3, 1)] {
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op(&cbase_reg), imm(coff as u64)]));
            if is_up {
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
            }
            emit_load_col_scale(body, "%r_gcol", &format!("L_{tag}C_{g}_{sub}"));
            body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op(&format!("%f{even}")), vreg_op("%f_rs0")]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{even}"), [vreg_op("%f_ep_tmp"), vreg_op("%f_cs"), vreg_op(&format!("%f_s{even}"))]));
            body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op(&format!("%f{odd}")), vreg_op("%f_rs1")]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{odd}"), [vreg_op("%f_ep_tmp"), vreg_op("%f_cs"), vreg_op(&format!("%f_s{odd}"))]));
        }
    }
}

/// Grid/layout specialization for [`build_gemm_split_finish_kernel`], unifying dense, batched,
/// and grouped-TGMM split-K finish emitters behind ONE parameterized PTX kernel builder across
/// `sm_80`..`sm_120a`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SplitFinishMode {
    /// Dense `[ordered_splits?, M, N]` -> `[M, out_N]` with `col_blocks` along `grid.y`.
    Dense {
        req: GemmPlanRequest,
        scales: GemmEpilogueScales,
        b_parts: u8,
        round_pre_act: bool,
        col_blocks: u32,
        ordered_splits: u32,
        vec4: bool,
    },
    /// 3D Batched `[B, splits, M, N]` -> `[B, M, N]` with 2D `(col_threads, row_threads)` block
    /// and `grid = [col_blocks, M / row_threads, B]`.
    Batched {
        output_dtype: GemmOutputDType,
        n: u32,
        splits: u32,
        vec4: bool,
        col_blocks: u32,
        col_threads: u32,
        row_threads: u32,
        col_loop: bool,
    },
    /// Grouped TGMM `[G, N, K]` -> `[G, N, K]` with `grid = [N, G, 1]`.
    Tgmm {
        req: GemmPlanRequest,
        scales: GemmEpilogueScales,
    },
}

/// Emits one unified split-K finish / partial-plane reduction kernel for Dense, 3D Batched, and
/// Grouped TGMM across all NVIDIA targets (`sm_80`..`sm_120a`).
pub(crate) fn build_gemm_split_finish_kernel(
    mode: SplitFinishMode,
    hooks: Hooks<'_>,
    threads: u32,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let hooked = hooks.epilogue();
    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(128));
    let (
        req_opt,
        out_dtype,
        scales,
        ordered_splits,
        vec4,
        quantization,
        gated,
        minnctapersm,
        rows_reg,
        cols_reg,
        ldo_reg,
        group_reg,
    ) = match mode {
        SplitFinishMode::Dense { req, scales, col_blocks: _, ordered_splits, vec4, .. } => (
            Some(req),
            req.output_dtype,
            scales,
            ordered_splits,
            vec4,
            req.output_dtype.is_block_quant().then_some(req),
            req.epilogue.is_gated_packed(),
            None,
            "%r_M",
            "%r_N",
            "%r_ldo",
            None,
        ),
        SplitFinishMode::Batched { output_dtype, splits, vec4, .. } => (
            None,
            output_dtype,
            GemmEpilogueScales::default(),
            splits,
            vec4,
            None,
            false,
            None,
            "%r_M",
            "%r_N",
            "%r_N",
            None,
        ),
        SplitFinishMode::Tgmm { req, scales } => (
            Some(req),
            req.output_dtype,
            scales,
            1,
            false,
            None,
            false,
            Some(1),
            "%r_N",
            "%r_K",
            "%r_K",
            Some("%r_g"),
        ),
    };
    let quantized = quantization.is_some();
    let is_tgmm = matches!(mode, SplitFinishMode::Tgmm { .. });
    let is_batched = matches!(mode, SplitFinishMode::Batched { .. });
    let accumulate = req_opt.is_some_and(|r| r.accumulate);
    let epilogue = req_opt.map_or(GemmEpilogue::Plain, |r| r.epilogue);
    let bias_ptr = epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = accumulate.then_some("%rd_acc_in");

    if scales.any() {
        emit_load_epilogue_scales(&mut body, scales, is_tgmm);
    }
    let out_param = if is_tgmm { "p_dw" } else { "p_out" };
    for (reg, param) in [
        (Some("%rd_sums"), "p_sums"),
        (bias_ptr, "p_bias"),
        (res_ptr, "p_residual"),
        (acc_in_ptr, "p_acc_in"),
        (Some("%rd_out"), out_param),
    ] {
        if let Some(reg) = reg {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
        }
    }
    if let Some(hooked) = &hooked {
        hooked.loads(&mut body);
    }
    let out_tscale =
        (quantized && matches!(out_dtype, GemmOutputDType::NvFp4)).then_some("%f_otscale");
    if quantized {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_os".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_scales".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_os", [vreg_op("%rd_os")]));
        if out_tscale.is_some() && !scales.has_out_tensor_scale_buf {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_otscale".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_tscale".into()), offset: 0 } }));
        }
    }

    let out_eb = out_dtype.element_bytes();
    let out_shift = out_eb.trailing_zeros();
    let (exact_iters, col_loop, has_col_guard, col_step_elems) = match mode {
        SplitFinishMode::Dense { req, b_parts, col_blocks, .. } => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m".into()), offset: 0 } }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_n".into()), offset: 0 } }));
            emit_gated_rows(&mut body, gated, b_parts);
            body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
            if ordered_splits > 1 {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_stride", [vreg_op("%r_M"), vreg_op("%r_N")]));
                body.emit(Line::scalar(Alu::ShlB64, "%rd_plane_stride", [vreg_op("%rd_plane_stride"), imm(2)]));
            }
            if col_blocks > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_qtmp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
                body.emit(Line::scalar(Alu::MovU32, "%r_col", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_qtmp"), imm(threads as u64), vreg_op("%r_col")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_col", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
            }
            if vec4 {
                body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_col"), imm(2)]));
            }
            let stride = threads * col_blocks;
            let out_cols = req.n / (1 + u32::from(gated));
            let work_cols = if vec4 { out_cols / 4 } else { out_cols };
            let exact =
                (col_blocks > 1 && work_cols.is_multiple_of(stride)).then_some(work_cols / stride);
            (exact, exact != Some(1), exact.is_none(), stride * if vec4 { 4 } else { 1 })
        }
        SplitFinishMode::Batched {
            n,
            splits,
            col_blocks,
            col_threads,
            row_threads,
            col_loop,
            ..
        } => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m".into()), offset: 0 } }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_n".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_b", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_cy", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
            if col_blocks > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
                if row_threads == 1 {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_cx"), imm(col_threads as u64), vreg_op("%r_tid")]));
                    body.emit(Line::scalar(Alu::MovU32, "%r_row", [vreg_op("%r_cy")]));
                } else {
                    body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_tid"), imm((col_threads - 1) as u64)]));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_tid"), imm(col_threads.trailing_zeros() as u64)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_col", [vreg_op("%r_cx"), imm(col_threads as u64), vreg_op("%r_lc")]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_cy"), imm(row_threads as u64), vreg_op("%r_lr")]));
                }
            } else if row_threads == 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_col", [vreg_op("%r_tid")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_row", [vreg_op("%r_cy")]));
            } else {
                body.emit(Line::scalar(Alu::AndB32, "%r_col", [vreg_op("%r_tid"), imm((col_threads - 1) as u64)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_tid"), imm(col_threads.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_cy"), imm(row_threads as u64), vreg_op("%r_lr")]));
            }
            if vec4 {
                body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_col"), imm(2)]));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_elems", [vreg_op("%r_M"), vreg_op("%r_N")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_plane_stride", [vreg_op("%rd_plane_elems"), imm(2)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_tmp", [vreg_op("%r_b"), imm(splits as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_plane_stride")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sums", [vreg_op("%rd_sums"), vreg_op("%rd_off")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_b")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_plane_elems")]));
            if out_shift > 0 {
                body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(out_shift as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_out", [vreg_op("%rd_out"), vreg_op("%rd_off")]));
            let work_cols = if vec4 { n / 4 } else { n };
            let exact = (!col_loop && col_blocks.saturating_mul(col_threads) == work_cols).then_some(1);
            (exact, col_loop, exact.is_none() || col_loop, col_threads * if vec4 { 4 } else { 1 })
        }
        SplitFinishMode::Tgmm { .. } => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_G".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_groups".into()), offset: 0 } }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_n".into()), offset: 0 } }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_K".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_k".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_g", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_plane_elems", [vreg_op("%r_N"), vreg_op("%r_K")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_g")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_plane_elems")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sums", [vreg_op("%rd_sums"), vreg_op("%rd_off")]));
            if out_eb > 1 {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(out_eb as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_out", [vreg_op("%rd_out"), vreg_op("%rd_ep_off")]));
            if accumulate {
                body.emit(Line::scalar(Alu::AddU64, "%rd_acc_in", [vreg_op("%rd_acc_in"), vreg_op("%rd_ep_off")]));
            }
            if scales.has_b_column_scales {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_g"), vreg_op("%r_K")]));
                body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_b_col_s", [vreg_op("%rd_b_col_all"), vreg_op("%rd_ep_off")]));
            }
            body.emit(Line::scalar(Alu::MovU32, "%r_col", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
            (None, true, true, threads)
        }
    };

    // Column loop entry + bounds / exact-trip header.
    match exact_iters {
        Some(1) => {
            if quantized {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_col"), vreg_op("%r_col")]));
            }
        }
        Some(iters) => {
            body.emit(Line::scalar(Alu::MovU32, "%r_col_stride", [imm(0)]));
            body.emit(Line::Label("L_FIN_COL".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_col_stride"), imm(iters as u64)]));
            body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_FIN_EXIT".into() }));
            if quantized {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_col"), vreg_op("%r_col")]));
            }
        }
        None => {
            if col_loop {
                body.emit(Line::Label("L_FIN_COL".into()));
            }
            if has_col_guard {
                if quantized {
                    body.emit(Line::scalar(Alu::AndB32, "%r_wcol", [vreg_op("%r_col"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFE0))]));
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_wcol"), vreg_op(ldo_reg)]));
                    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_FIN_EXIT".into() }));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_col"), vreg_op(ldo_reg)]));
                    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_FIN_NO_VAL".into() }));
                } else {
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_col"), vreg_op(ldo_reg)]));
                    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_FIN_EXIT".into() }));
                }
            }
        }
    }

    let unroll_splits = is_batched && ordered_splits <= 32;
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), vreg_op(cols_reg)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_col")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_ptr", [vreg_op("%rd_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sums"), vreg_op("%rd_ptr")]));

    if vec4 {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_g".into(), "%f_u".into(), "%f_ep_tmp".into(), "%f_ep_tmp2".into()], addr: ins::Addr::from("%rd_ptr") }));
        if ordered_splits > 1 {
            let emit_v4_step = |body: &mut ins::PtxBody| {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_plane_stride")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v0".into(), "%f_v1".into(), "%f_v2".into(), "%f_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::AddF32, "%f_g", [vreg_op("%f_g"), vreg_op("%f_v0")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_u", [vreg_op("%f_u"), vreg_op("%f_v1")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_ep_tmp", [vreg_op("%f_ep_tmp"), vreg_op("%f_v2")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_ep_tmp2", [vreg_op("%f_ep_tmp2"), vreg_op("%f_v3")]));
            };
            if unroll_splits {
                for _ in 1..ordered_splits {
                    emit_v4_step(&mut body);
                }
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_sp", [imm(1)]));
                body.emit(Line::Label("L_FIN_SP".into()));
                emit_v4_step(&mut body);
                body.emit(Line::scalar(Alu::AddU32, "%r_sp", [vreg_op("%r_sp"), imm(1)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sp", [vreg_op("%r_sp"), imm(ordered_splits as u64)]));
                body.emit(Line::guarded("%p_sp", false, Typed::Bra { target: "L_FIN_SP".into() }));
            }
        }
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_off"), imm(out_shift as u64)]));
        if matches!(epilogue, GemmEpilogue::ResidualAdd) {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_res"), vreg_op("%rd_ep_off")]));
            match out_dtype {
                GemmOutputDType::F32 => {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v0".into(), "%f_v1".into(), "%f_v2".into(), "%f_v3".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                }
                GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
                    let unpack = if out_dtype == GemmOutputDType::F16 { Alu::CvtF32F16 } else { Alu::CvtF32Bf16 };
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%b_qf16x2".into(), "%b_qpair".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                    for (src, lo, hi) in [("%b_qf16x2", "%f_v0", "%f_v1"), ("%b_qpair", "%f_v2", "%f_v3")] {
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: src.into() }));
                        body.emit(Line::scalar(unpack, lo, [vreg_op("%h0")]));
                        body.emit(Line::scalar(unpack, hi, [vreg_op("%h1")]));
                    }
                }
                _ => unreachable!("vec4 split finish only admits F32/Bf16/F16"),
            }
            body.emit(Line::scalar(Alu::AddF32, "%f_g", [vreg_op("%f_g"), vreg_op("%f_v0")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_u", [vreg_op("%f_u"), vreg_op("%f_v1")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_ep_tmp", [vreg_op("%f_ep_tmp"), vreg_op("%f_v2")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_ep_tmp2", [vreg_op("%f_ep_tmp2"), vreg_op("%f_v3")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out"), vreg_op("%rd_ep_off")]));
        match out_dtype {
            GemmOutputDType::F32 => {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_g"), vreg_op("%f_u"), vreg_op("%f_ep_tmp"), vreg_op("%f_ep_tmp2")], addr: ins::Addr::from("%rd_ep_ptr") }));
            }
            GemmOutputDType::Bf16 | GemmOutputDType::F16 => {
                let pack = Alu::pack_16x2(out_dtype == GemmOutputDType::Bf16);
                body.emit(Line::scalar(pack, "%b_qf16x2", [vreg_op("%f_u"), vreg_op("%f_g")]));
                body.emit(Line::scalar(pack, "%b_qpair", [vreg_op("%f_ep_tmp2"), vreg_op("%f_ep_tmp")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_qf16x2"), vreg_op("%b_qpair")], addr: ins::Addr::from("%rd_ep_ptr") }));
            }
            _ => unreachable!("vec4 split finish only admits F32/Bf16/F16"),
        }
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_g".into()], addr: ins::Addr::from("%rd_ptr") }));
        let b_col_ptr = scales.has_b_column_scales.then_some("%rd_b_col_s");
        let lanes: &[&str] = if gated {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(ldo_reg), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_uptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_u".into()], addr: ins::Addr::from("%rd_uptr") }));
            if ordered_splits > 1 {
                body.emit(Line::scalar(Alu::MovU32, "%r_sp", [imm(1)]));
                body.emit(Line::Label("L_FIN_SP".into()));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_plane_stride")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_uptr", [vreg_op("%rd_uptr"), vreg_op("%rd_plane_stride")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v0".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v1".into()], addr: ins::Addr::from("%rd_uptr") }));
                body.emit(Line::scalar(Alu::AddF32, "%f_g", [vreg_op("%f_g"), vreg_op("%f_v0")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_u", [vreg_op("%f_u"), vreg_op("%f_v1")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_sp", [vreg_op("%r_sp"), imm(1)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sp", [vreg_op("%r_sp"), imm(ordered_splits as u64)]));
                body.emit(Line::guarded("%p_sp", false, Typed::Bra { target: "L_FIN_SP".into() }));
            }
            emit_apply_gated_input_scales_f32(&mut body, "%f_g", "%f_u", "%r_col", ldo_reg, scales, b_col_ptr);
            &["%f_g", "%f_u"]
        } else {
            if ordered_splits > 1 {
                let emit_s_step = |body: &mut ins::PtxBody| {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_plane_stride")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v0".into()], addr: ins::Addr::from("%rd_ptr") }));
                    body.emit(Line::scalar(Alu::AddF32, "%f_g", [vreg_op("%f_g"), vreg_op("%f_v0")]));
                };
                if unroll_splits {
                    for _ in 1..ordered_splits {
                        emit_s_step(&mut body);
                    }
                } else {
                    body.emit(Line::scalar(Alu::MovU32, "%r_sp", [imm(1)]));
                    body.emit(Line::Label("L_FIN_SP".into()));
                    emit_s_step(&mut body);
                    body.emit(Line::scalar(Alu::AddU32, "%r_sp", [vreg_op("%r_sp"), imm(1)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_sp", [vreg_op("%r_sp"), imm(ordered_splits as u64)]));
                    body.emit(Line::guarded("%p_sp", false, Typed::Bra { target: "L_FIN_SP".into() }));
                }
            }
            if scales.has_input_scales() {
                emit_apply_epilogue_input_scales_f32(&mut body, "%f_g", "%r_col", scales, b_col_ptr);
            }
            &["%f_g"]
        };
        let out = if let Some(req) = req_opt {
            let round_pre_act = match mode {
                SplitFinishMode::Dense { round_pre_act, .. } => round_pre_act,
                _ => false,
            };
            let element = Element {
                row: "%r_row",
                col: "%r_col",
                stored: "%r_row",
                group: group_reg,
                rows: rows_reg,
                cols: ldo_reg,
            };
            epilogue_element(
                &mut body,
                req,
                round_pre_act,
                hooked.as_ref(),
                lanes,
                element,
                None,
                bias_ptr,
                res_ptr,
                acc_in_ptr,
            )
        } else {
            "%f_g".to_string()
        };
        if let Some(req) = quantization {
            body.emit(Line::scalar(Alu::MovF32, "%f_qv", [vreg_op(&out)]));
            if exact_iters.is_none() {
                body.emit(Line::instruction(Typed::Bra { target: "L_FIN_VAL".into() }));
                body.emit(Line::Label("L_FIN_NO_VAL".into()));
                body.emit(Line::scalar(Alu::MovF32, "%f_qv", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::Label("L_FIN_VAL".into()));
            }
            emit_warp_block_quantize_store(
                &mut body,
                "%f_qv",
                out_dtype,
                req.tiled_scales,
                req.accurate,
                ("%rd_out", "%rd_os"),
                out_tscale,
                ("%r_row", "%r_col", ldo_reg),
                "%p_in",
            );
        } else {
            emit_epilogue_store_f32(&mut body, &out, out_dtype, "%rd_out", "%r_row", "%r_col", ldo_reg);
        }
    }

    if col_loop {
        body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), imm(col_step_elems as u64)]));
        if exact_iters.is_some() {
            body.emit(Line::scalar(Alu::AddU32, "%r_col_stride", [vreg_op("%r_col_stride"), imm(1)]));
        }
        body.emit(Line::instruction(Typed::Bra { target: "L_FIN_COL".into() }));
    }
    if has_col_guard || exact_iters.is_some_and(|it| it > 1) {
        body.emit(Line::Label("L_FIN_EXIT".into()));
    }
    body.emit(Line::instruction(Typed::Ret));

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_sp", "%p_sig_zero", "%p_in", "%p_qfin", "%p_qgt8", "%p_qinv", "%p_qpos"],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_qp"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2", "%b_qpair", "%r_pk0", "%r_pk1"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_M", "%r_N", "%r_K", "%r_ldo", "%r_g", "%r_b", "%r_tid", "%r_lc",
                "%r_lr", "%r_cx", "%r_cy", "%r_tmp", "%r_row", "%r_col", "%r_col_stride",
                "%r_wcol", "%r_cvt", "%r_qpeak", "%r_qabs", "%r_qbi", "%r_qtmp", "%r_qst",
                "%r_qib", "%r_qblk", "%r_qnblks", "%r_st0", "%r_st1", "%r_sp",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_sums", "%rd_bias", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_os",
                "%rd_b_col_all", "%rd_b_col_s", "%rd_off", "%rd_ptr", "%rd_uptr",
                "%rd_plane_elems", "%rd_plane_stride", "%rd_ep_off", "%rd_ep_ptr", "%rd_st_tmp",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_g", "%f_u", "%f_v0", "%f_v1", "%f_v2", "%f_v3", "%f_ab_ts", "%f_otscale",
                "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0",
                "%f_hk_t1", "%f_hk_sig", "%f_qv", "%f_qinv", "%f_qsc", "%f_qenc", "%f_qheld",
                "%f_qheld6", "%f_qdec", "%f_qden", "%f_qodd",
            ],
        ),
    ];
    let mut kernel = block_kernel(kernel_name, params, [threads, 1, 1], (None, None), None, reg_decls, body.into());
    kernel.directives.minnctapersm = minnctapersm;
    kernel
}

/// Shared gated `[gate | up]` fragment pre-pass for Hopper WGMMA (`m_idx = 0, stride = 0`) and
/// `mma.sync` (`m_idx = mi, stride = mi * n_atoms`), scaling both halves and running `emit_gated_pair_f32`
/// in place when unhooked.
pub(crate) fn emit_fragment_gated_prepass(
    body: &mut ins::PtxBody,
    (req, scales, round_pre_act, unhooked): (GemmPlanRequest, GemmEpilogueScales, bool, bool),
    (base_group, eff_groups): (u32, u32),
    cbase_reg: &str,
    b_col_ptr: Option<&str>,
    tag_prefix: &str,
) {
    for g in 0..eff_groups {
        let gb = (base_group + g) * 4;
        let ub = (base_group + g + eff_groups) * 4;
        for sub in 0..4u32 {
            let gr = format!("%f{}", gb + sub);
            let ur = format!("%f{}", ub + sub);
            if scales.has_input_scales() {
                let coff = g * 8 + (sub & 1);
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op(&cbase_reg), imm(coff as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: format!("{tag_prefix}_{g}_{sub}") }));
                emit_apply_gated_input_scales_f32(body, &gr, &ur, "%r_gcol", "%r_ldo", scales, b_col_ptr);
                body.emit(Line::Label(format!("{tag_prefix}_{g}_{sub}")));
            }
            if unhooked {
                emit_gated_pair_f32(body, req.epilogue, req.output_dtype, &gr, &ur, &gr, round_pre_act, req.accurate);
            }
        }
    }
}

pub(crate) fn keep_fragment_value(body: &mut ins::PtxBody, out: &str, reg: &str, _: &str, _: &str, _: &str) {
    if out != reg {
        body.emit(Line::scalar(Alu::MovF32, reg, [vreg_op(out)]));
    }
}

/// Shared 4-element `(r0, r0+1, r1, r1+1)` register-fragment epilogue loop across Hopper WGMMA
/// Table 139 and `mma.sync` `m16n8` (Dense, GMM, and TGMM). Calls `finish_elem(body, &out, reg,
/// rreg, sreg, &tag)` inside each valid element guard (`mov.f32 reg, out` for SMEM/TMA staging or
/// global store/reduce for direct drains).
pub(crate) fn emit_fragment_elem_quad<F>(
    body: &mut ins::PtxBody,
    (req, scales, round_pre_act, hooked): (GemmPlanRequest, GemmEpilogueScales, bool, Option<&Hooked<'_>>),
    (br, up_delta, g_col_base, gated_prepass_done): (u32, u32, u32, bool),
    (s0, s1, cbase_reg, col_lim_reg, rows_reg, cols_reg, group_reg): (
        &str,
        &str,
        &str,
        &str,
        &str,
        &str,
        Option<&str>,
    ),
    (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr): (
        Option<&str>,
        Option<&str>,
        Option<&str>,
        Option<&str>,
    ),
    tag_prefix: &str,
    mut finish_elem: F,
) where
    F: FnMut(&mut ins::PtxBody, &str, &str, &str, &str, &str),
{
    let is_gated = req.epilogue.is_gated_packed();
    for (rreg, sreg, rok, reg_i, coff, sub) in [
        ("%r_gr0", s0, "%p_r0_ok", br, g_col_base, 0u32),
        ("%r_gr0", s0, "%p_r0_ok", br + 1, g_col_base + 1, 1),
        ("%r_gr1", s1, "%p_r1_ok", br + 2, g_col_base, 2),
        ("%r_gr1", s1, "%p_r1_ok", br + 3, g_col_base + 1, 3),
    ] {
        let tag = format!("{tag_prefix}{sub}");
        let reg = format!("%f{reg_i}");
        let up = format!("%f{}", reg_i + up_delta);
        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op(&cbase_reg), imm(coff as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op(&col_lim_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(&rok), vreg_op("%p_col_ok")]));
        body.emit(Line::guarded("%p_store", true, Typed::Bra { target: tag.to_string() }));
        if is_gated {
            if !gated_prepass_done && scales.has_input_scales() {
                emit_apply_gated_input_scales_f32(body, &reg, &up, "%r_gcol", cols_reg, scales, b_col_ptr);
            }
        } else if scales.has_input_scales() {
            emit_apply_epilogue_input_scales_f32(body, &reg, "%r_gcol", scales, b_col_ptr);
        }
        let out = if is_gated && gated_prepass_done && hooked.is_none() {
            reg.clone()
        } else {
            let lanes = if is_gated { vec![reg.as_str(), up.as_str()] } else { vec![reg.as_str()] };
            let element = Element { row: rreg, col: "%r_gcol", stored: sreg, group: group_reg, rows: rows_reg, cols: cols_reg };
            epilogue_element(
                body,
                req,
                round_pre_act,
                hooked,
                &lanes,
                element,
                None,
                if is_gated { None } else { bias_ptr },
                if is_gated { None } else { res_ptr },
                if is_gated { None } else { acc_in_ptr },
            )
        };
        finish_elem(body, &out, &reg, rreg, sreg, &tag);
        body.emit(Line::Label(tag.to_string()));
    }
}

/// Shared quadlane MXFP8 / NVFP4 block-quantize fragment epilogue for Hopper WGMMA and `mma.sync`.
pub(crate) fn emit_fragment_block_quant_epilogue(
    body: &mut ins::PtxBody,
    (req, scales, round_pre_act, hooked): (GemmPlanRequest, GemmEpilogueScales, bool, Option<&Hooked<'_>>),
    (base_group, eff_groups): (u32, u32),
    cbase_tile_reg: &str,
    (bias_ptr, res_ptr, b_col_ptr, out_tscale): (
        Option<&str>,
        Option<&str>,
        Option<&str>,
        Option<&str>,
    ),
    tag_prefix: &str,
) {
    let is_swiglu = req.epilogue.is_gated_packed();
    let group_span = if matches!(req.output_dtype, GemmOutputDType::NvFp4) { 2u32 } else { 4u32 };
    let col_span = group_span * 8;
    let n_blks = eff_groups / group_span;
    let needs_elem_ep = hooked.is_some()
        || (!is_swiglu
            && (!matches!(req.epilogue, GemmEpilogue::Plain) || scales.has_input_scales()));
    for blk in 0..n_blks {
        body.emit(Line::scalar(Alu::AddU32, "%r_bcol_ep", [vreg_op(cbase_tile_reg), imm((blk * col_span) as u64)]));
        let mut r0_regs = Vec::with_capacity((group_span * 2) as usize);
        let mut r1_regs = Vec::with_capacity((group_span * 2) as usize);
        for sg in 0..group_span {
            let fb = (base_group + blk * group_span + sg) * 4;
            r0_regs.push(format!("%f{fb}"));
            r0_regs.push(format!("%f{}", fb + 1));
            r1_regs.push(format!("%f{}", fb + 2));
            r1_regs.push(format!("%f{}", fb + 3));
        }
        if needs_elem_ep {
            for (row_reg, rok, regs, rtag, roff) in [
                ("%r_gr0", "%p_r0_ok", &r0_regs, "r0", 0u32),
                ("%r_gr1", "%p_r1_ok", &r1_regs, "r1", 2u32),
            ] {
                for sg in 0..(group_span as usize) {
                    for sub in 0..2usize {
                        let reg = &regs[sg * 2 + sub];
                        let up = format!(
                            "%f{}",
                            (base_group + blk * group_span + sg as u32 + eff_groups) * 4
                                + roff
                                + sub as u32
                        );
                        let coff = sg * 8 + sub;
                        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_bcol_ep"), vreg_op("%r_pr")]));
                        if coff > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(coff as u64)]));
                        }
                        let lbl = format!("L_{tag_prefix}_{blk}_{rtag}_{sg}_{sub}");
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(&rok), vreg_op("%p_col_ok")]));
                        body.emit(Line::guarded("%p_store", true, Typed::Bra { target: lbl.to_string() }));
                        if !is_swiglu {
                            emit_apply_epilogue_input_scales_f32(body, reg, "%r_gcol", scales, b_col_ptr);
                        }
                        let lanes = if is_swiglu { vec![reg.as_str(), up.as_str()] } else { vec![reg.as_str()] };
                        let element = Element { row: row_reg, col: "%r_gcol", stored: row_reg, group: None, rows: "%r_M", cols: "%r_ldo" };
                        let out = epilogue_element(
                            body, req, round_pre_act, hooked, &lanes, element, None, bias_ptr, res_ptr, None,
                        );
                        if out != *reg {
                            body.emit(Line::scalar(Alu::MovF32, reg, [vreg_op(&out)]));
                        }
                        body.emit(Line::Label(lbl.to_string()));
                    }
                }
            }
        }
        for (row_reg, rok, regs, ridx) in [
            ("%r_gr0", "%p_r0_ok", &r0_regs, 0u32),
            ("%r_gr1", "%p_r1_ok", &r1_regs, 1),
        ] {
            emit_quadlane_block_quantize_store(
                body,
                regs,
                req.output_dtype,
                req.tiled_scales,
                req.accurate,
                "%rd_out",
                "%rd_os",
                out_tscale,
                row_reg,
                rok,
                "%r_bcol_ep",
                "%r_pr",
                "%r_ldo",
                &format!("{tag_prefix}_{ridx}_{blk}"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{StageLayout, mma_sync_row_swizzle};

    #[test]
    fn non_tma_row_swizzle_is_bank_conflict_free_and_self_inverse() {
        for row_bytes in [16u32, 32, 64, 128, 192, 256, 384, 512] {
            let layout = StageLayout::swizzled(row_bytes);
            let pieces = row_bytes / 16;
            for piece in 0..pieces {
                let mut banks = [false; 8];
                for row in 0..16u32 {
                    let raw = row * row_bytes + piece * 16;
                    let swizzled = match layout {
                        StageLayout::Swizzled { row_shl, byte_mask } => {
                            raw ^ ((row << row_shl) & byte_mask)
                        }
                        StageLayout::Rows => raw,
                        StageLayout::CoreMatrix => unreachable!(),
                    };
                    // Stays inside the same row and 16B-aligned.
                    assert_eq!(swizzled / row_bytes, row, "row_bytes={row_bytes} row={row} piece={piece}");
                    assert_eq!(swizzled % 16, 0);
                    // Producer and offset-based reader (`mma_sync_row_swizzle`) agree bit-for-bit.
                    if matches!(row_bytes, 32 | 64 | 128 | 256) {
                        let (r_layout, shift) = mma_sync_row_swizzle(row_bytes);
                        assert_eq!(r_layout, layout);
                        if let StageLayout::Swizzled { byte_mask, .. } = r_layout {
                            let reader = raw ^ ((raw >> shift) & byte_mask);
                            assert_eq!(reader, swizzled, "row_bytes={row_bytes} row={row} piece={piece}");
                            let inv = swizzled ^ ((swizzled >> shift) & byte_mask);
                            assert_eq!(inv, raw, "row_bytes={row_bytes} row={row} piece={piece}");
                        }
                    }
                    // Each 8-row `ldmatrix` half hits 8 distinct 16B bank groups (0..8).
                    if row < 8 {
                        let bank_group = ((swizzled / 16) % 8) as usize;
                        assert!(
                            !banks[bank_group],
                            "bank conflict at row_bytes={row_bytes} piece={piece} row={row} group={bank_group}",
                        );
                        banks[bank_group] = true;
                    }
                }
                assert!(banks.iter().all(|&b| b), "row_bytes={row_bytes} piece={piece} missed banks");
            }
        }
    }
}
