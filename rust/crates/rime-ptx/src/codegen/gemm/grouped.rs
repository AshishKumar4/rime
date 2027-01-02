//! Stage 4 MoE Ragged Grouped GEMM (`gmm`) & Split-K Weight-Gradient (`tgmm`) Direct PTX Emitters
//! across ALL NVIDIA GPU families (`sm_80`..`sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Hardware-native tensor-core dispatch:
//! - **Blackwell Datacenter (`sm_100a`/`sm_103a`)**: `tcgen05.mma.cta_group::1` + double-buffered
//!   TMEM (`tmem_turns ∈ {1, 2}`) + 3D TMA `W[G, N, K]` + 2D TMA `A` (ungathered) / core-matrix
//!   gathered `A` (`GatheredRows`) for `gmm`, and core-matrix on-the-fly transposed `dY^T`/`X^T` +
//!   `tcgen05.mma` + double-buffered TMEM for `tgmm`.
//! - **Hopper (`sm_90a`)**: warp-specialized `setmaxnreg` + 3D TMA `W[G, N, K]` + 2D TMA /
//!   producer-staged gathered `A` + `wgmma.mma_async` for `gmm`, and cooperative core-matrix
//!   transposed `dY^T`/`X^T` + `wgmma.mma_async` for `tgmm`.
//! - **Blackwell Consumer (`sm_120a`) & Ampere/Ada (`sm_80`/`86`/`89`)**: `2×2` warp-grid
//!   `mma.sync` (with 3D TMA `W` / 2D TMA `A` on `sm_120a`, dual-path `cp.async.cg`/scalar on
//!   Ampere/Ada/unaligned K).
//!
//! Preserves arbitrary ragged group sizes (`group_offsets[G + 1]`), optional zero-copy token
//! permutation (`gather_indices[M]`), split-K wave filling (`tgmm`), planar-snake L2 swizzle
//! (`grid_block_n = 1` on `GatheredSteps`), fused activations/bias/residual/`SwiGLU`/`GeGLU`,
//! and `FormalKernelAbi` v2.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
    GridDimRule, ScalarParamRule, ScratchFactor, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::{self, CopyAtom, TmaCopyMode};
use crate::codegen::cute::schedule::{Packing, WarpgroupStage};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    GemmAbiBuilder, GemmEpilogueScales, HopperCoalescedStoreMode, NMinorB, PlannedGemmKernel,
    SplitFinishMode, StageLayout, StepPromoteMode, TileRowSource, TmaLoadCluster,
    build_gemm_split_finish_kernel, emit_apply_epilogue_input_scales_f32,
    emit_apply_gated_input_scales_f32, emit_epilogue_load_f32, emit_epilogue_store_f32,
    emit_fragment_elem_quad, emit_fragment_gated_prepass, emit_gmm_group_f32_row_ptr,
    emit_gmm_group_strided_ptr, emit_gmm_unrouted_tail_fill,
    emit_hopper_smem_coalesced_subtile_stores, emit_hopper_step_scale_promote, emit_kbytes_from_k,
    emit_load_block_scale_word, emit_load_epilogue_scales, emit_load_global_ptr,
    emit_load_global_ptrs, emit_load_tma_or_ptr, emit_load_u32_params, emit_mma_sync_quad,
    emit_mma_sync_row_swizzle, emit_mma_sync_smem_atomic_reduce_f32, emit_pdl_barrier_exit,
    emit_pdl_consumer_exit, emit_planar_snake_coords, emit_resolve_tile_row_for_read,
    emit_stage_kn_b_tile_to_smem, emit_stage_rowmajor_tile_to_smem, emit_step_scale_column,
    emit_step_scale_row, emit_tma_kn_b_atoms, epilogue_side_elem_bytes, gemm_buf_1d, gemm_buf_2d,
    gemm_buf_3d, legalize_gemm_aux_request, legalize_gemm_isa_request, mma_sync_row_swizzle,
    mma_sync_smem_atomic_reduce_chunk, reg_quad, step_scale_registers,
    step_scale_row, validate_gemm_round_pre_act,
};
use crate::codegen::gemm::gemv::{emit_e2m1_nib_to_f32, emit_e4m3_byte_to_f32, emit_ue8m0_byte_to_f32};
use crate::codegen::gemm::hooked::{
    Element, Extents, Hooked, Hooks, Role, Stored, element_type, epilogue_element,
};
use crate::codegen::gemm::persistent::{
    SplitPair, b_rows, emit_gated_rows, emit_load_b_part,
    finish_threads, hopper_smem_epilogue, parts_taken, tma_up,
};
use crate::codegen::gemm::plan::GemmReads;
use crate::codegen::hooks::emit::{defect, emit_load_in, emit_load_s8_in};
use crate::codegen::hooks::{Dtype, Extent};
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanError,
    GemmPlanRequest, GemmScaleMode, check_gemm_grouped_caps, copy_bytes, derive_gemm_box_mn,
    derive_gemm_tma_box_mn, gemm_row_stride_tma_aligned, tgmm_gathers, weight_only_codes,
};
use crate::codegen::gemm::ring::{
    Arrival, Fetched, RawSlots, WsRing, build_ws_tcgen05_gmm_kernel, build_ws_tcgen05_tgmm_kernel,
    emit_pipelined_mma_sync_k_loop,
};
use crate::codegen::sync_check::Ring;
use crate::codegen::gemm::staging::{
    Coords, FETCH_LANES, Fragment, HOPPER_SETTLE_THREADS, ReadTile, SETTLE_THREADS, StagedRead,
    Staging, emit_issue_read_tile, emit_read_fragment, stage_atom_bytes, stage_lbo_sbo,
    staged_reads, with_tile_read_registers,
};
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType,
    SwizzleMode, core_matrix_lbo_sbo, encode_smem_matrix_desc, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};
use crate::codegen::tma::{BufferDType, emit_swizzle, tma_atom_bytes};

/// Initializes per-warpgroup Hopper epilogue SMEM base and `stmatrix`/row offsets.
fn emit_hopper_ep_smem_base(
    body: &mut ins::PtxBody,
    output_dtype: GemmOutputDType,
    ep: crate::codegen::gemm::persistent::HopperTmaEpilogue,
    consumer_wgs: u32,
) {
    if consumer_wgs > 1 {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_cwg1", [vreg_op("%r_cwg"), imm(1)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_ep_wg_base", [vreg_op("%r_smem"), imm(ep.base_offset as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_wg_base", [vreg_op("%r_cwg"), imm((ep.bufs * ep.sub_bytes) as u64), vreg_op("%r_ep_wg_base")]));
    if matches!(output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16) {
        body.emit(Line::scalar(Alu::ShlB32, "%r_stm_row", [vreg_op("%r_w4"), imm(4)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_st0", [vreg_op("%r_ln"), imm(15)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_stm_row", [vreg_op("%r_stm_row"), vreg_op("%r_st0")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_stm_base", [vreg_op("%r_stm_row"), imm(ep.atom_bytes as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_st0", [vreg_op("%r_ln"), imm(4)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_st0", [vreg_op("%r_st0"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_stm_base", [vreg_op("%r_stm_base"), vreg_op("%r_st0")]));
    } else {
        body.emit(Line::scalar(Alu::ShlB32, "%r_st1", [vreg_op("%r_w4"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_st1", [vreg_op("%r_st1"), vreg_op("%r_grp")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_ep_r0", [vreg_op("%r_st1"), imm(ep.atom_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ep_r1", [vreg_op("%r_ep_r0"), imm((8 * ep.atom_bytes) as u64)]));
    }
}

/// Complete Stage 4 MoE grouped GEMM (`gmm` or `tgmm`) specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedGemmSpec {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    /// When `true` (on `GroupedGmm`), `W` is N-minor `[G, K, N]` instead of K-minor `[G, N, K]`.
    pub b_kn: bool,
    /// The buffers `W` lies in side by side along N (`Stage4GemmSpec::b_parts`), each `[G, N_p, K]`.
    pub b_parts: u8,
    /// Optional traced device-buffer tensor/column epilogue scale operands.
    pub epilogue_scales: GemmEpilogueScales,
    /// When `true`, block-scaled input scale tensors use Blackwell 128×4 tiled layout
    /// (`[ceil(M / 128), ceil((K / blk) / 4), 32, 16]` for 2D inputs,
    /// `[G, ceil(N / 128), ceil((K / blk) / 4), 32, 16]` for 3D `W`).
    pub input_tiled_scales: bool,
    /// When `true` on `GroupedGmm` with packed gated epilogues (`SwigluPacked`/`GegluPacked`),
    /// rounds gate and up accumulators to `output_dtype` before applying SiLU/GeLU.
    pub round_pre_act: bool,
}

/// What a grouped GEMM call takes beyond its spec: its element programs (`Hooks`); whether its matrices
/// are a bank's from the device scalar `first` on (an `int32[1]` operand after every other but `scatter`):
/// group `g` multiplies the bank's matrix `first + g`, with that matrix's own block scales, bias and column
/// scales (a layer's experts in a stack of layers' banks), each other operand the call's own groups'; and
/// whether it scatters its rows (`scatter`, an `int32[M_out]` permutation after every other operand): the
/// product's row `r` lies at the output's row `scatter[r]`, every output of its epilogue's alike, its sides
/// read at `r`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GroupedCall<'a> {
    pub hooks: Hooks<'a>,
    pub first: bool,
    pub scatter: bool,
    /// When `true` (`!first`, `W.dims[0] == 1`, `G > 1`), all `G` logical groups share matrix `0`
    /// (`%r_gw = 0`) while keeping logical group `%r_g` for `offsets` and `[G, ...]` hook sides.
    pub shared_matrix: bool,
    /// When `true` on block-scaled `GroupedGmm`, weight block scales (`p_sfb`/`p_sfb1`) use
    /// Blackwell 128×4 tiled rank-5 layout `[G, ceil(N_p/128), ceil(K_blks/4), 32, 16]`
    /// independently of activation scales (`p_sfa`), which stay flat `[M, K_blks]` unless
    /// `spec.input_tiled_scales` is also `true`.
    pub b_tiled_scales: bool,
    /// When `true` on `GroupedGmm` with `GemmGatherMode::GatheredRows` and `hooks.a.is_some()`,
    /// `prologue_a` side operands span routed slots `[0, M_out)` (`gather.dim[0]`) and index by
    /// routed slot `slot` instead of source row `gather[slot]`.
    pub routed_prologue_a: bool,
    /// When `true` on Blackwell TMA `GroupedGmm`, multiplies two half-depth operand pairs
    /// `(A0, W0)` and `(A1, W1)` (each `[M, K/2]` × `[G, N, K/2]`) into one TMEM accumulator
    /// (`A0 @ W0^T + A1 @ W1^T`) with zero intermediate accumulation buffer.
    pub k_parted: bool,
}

/// How a grouped GEMM indexes its matrix bank (`W`, its block scales, bias, and column scales):
/// `PerGroup` uses `%r_g`, `Offset` (`first`) uses `%r_g + %r_first`, and `Shared`
/// (`shared_matrix`) reuses matrix `0` (`%r_gw = 0`) across all `G` logical groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BankGroup {
    #[default]
    PerGroup,
    Offset,
    Shared,
}

impl<'a> GroupedCall<'a> {
    pub(crate) const fn bank_group(self) -> BankGroup {
        if self.first {
            BankGroup::Offset
        } else if self.shared_matrix {
            BankGroup::Shared
        } else {
            BankGroup::PerGroup
        }
    }

    pub(crate) const fn bank_group_reg(self) -> (BankGroup, &'static str) {
        let bg = self.bank_group();
        (bg, bank_group(bg))
    }

    /// Resolves staged prologue reads for `GroupedGmm`, indexing `prologue_a` by routed slot
    /// (`%r_M_out`) when `routed_prologue_a` is set under `GatheredRows`.
    fn gmm_staged_reads(
        self,
        req: GemmPlanRequest,
        gw: &'static str,
    ) -> (Option<StagedRead<'a>>, Option<StagedRead<'a>>) {
        let a_routed =
            matches!(req.gather_mode, GemmGatherMode::GatheredRows) && self.routed_prologue_a;
        let (a_read, b_read) = staged_reads(
            self.hooks,
            (if a_routed { "%r_M_out" } else { "%r_M_src" }, "%r_N"),
            Some(("%r_g", gw)),
            req.accurate,
        );
        (a_read.map(|r| r.with_routed_rows(a_routed)), b_read)
    }
}

/// The register holding the bank's matrix group `%r_g` multiplies: `%r_gw` (`%r_g + %r_first`
/// for `Offset`, or constant `0` for `Shared`), else `%r_g` itself.
pub(crate) const fn bank_group(bg: BankGroup) -> &'static str {
    match bg {
        BankGroup::PerGroup => "%r_g",
        BankGroup::Offset | BankGroup::Shared => "%r_gw",
    }
}

/// Sets `%r_gw` at a group where the call's matrices are a bank's (`BankGroup::Offset`).
pub(crate) fn emit_bank_group(body: &mut ins::PtxBody, bg: BankGroup) {
    if bg == BankGroup::Offset {
        body.emit(Line::scalar(Alu::AddU32, "%r_gw", [vreg_op("%r_g"), vreg_op("%r_first")]));
    }
}

/// The registers a call reading a bank's matrices from `first` on holds them in (`emit_load_first`).
pub(crate) fn first_registers() -> [PtxRegDecl; 3] {
    [
        PtxRegDecl::named(PtxType::U32, &["%r_first", "%r_gw", "%r_room"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_first"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_first"]),
    ]
}

/// Appends the bank-group registers needed for `bg` (`first_registers()` for `Offset`, only
/// `%r_gw` for `Shared`).
pub(crate) fn extend_bank_group_registers(reg_decls: &mut Vec<PtxRegDecl>, bg: BankGroup) {
    match bg {
        BankGroup::PerGroup => {}
        BankGroup::Offset => reg_decls.extend(first_registers()),
        BankGroup::Shared => reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_gw"])),
    }
}

/// Loads the bank's first matrix `%r_first` from `p_first` (`BankGroup::Offset`), or initializes
/// `%r_gw = 0` once (`BankGroup::Shared`).
pub(crate) fn emit_load_first(body: &mut ins::PtxBody, bg: BankGroup) {
    match bg {
        BankGroup::PerGroup => {}
        BankGroup::Shared => {
            body.emit(Line::scalar(Alu::MovU32, "%r_gw", [imm(0)]));
        }
        BankGroup::Offset => {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_first".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_first".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_first", [vreg_op("%rd_first")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_first".into()], addr: ins::Addr::from("%rd_first") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_room".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_bank".into()), offset: 0 } }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_gw".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_groups".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::SubU32, "%r_room", [vreg_op("%r_room"), vreg_op("%r_gw")]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_first", [vreg_op("%r_first"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_first", [imm(0), vreg_op("%r_first"), vreg_op("%p_first")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_first", [vreg_op("%r_first"), vreg_op("%r_room")]));
        }
    }
}

/// The registers a call scattering its rows holds them in (`emit_scattered_row`).
pub(crate) fn scatter_registers() -> [PtxRegDecl; 3] {
    [
        PtxRegDecl::named(PtxType::U32, &["%r_sr0", "%r_sr1", "%r_srow"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_sct", "%rd_sct_at"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_sct"]),
    ]
}

/// Loads the scatter's address `%rd_sct` from `p_scatter` where the call scatters its rows
/// (`GroupedCall::scatter`).
pub(crate) fn emit_load_scatter(body: &mut ins::PtxBody, scatter: bool) {
    if scatter {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_sct".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_scatter".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_sct", [vreg_op("%rd_sct")]));
    }
}

/// The register holding the output row the product's `row` lies at: `scatter[row]`, loaded into `stored`
/// (where `ok` holds, when given), where the call scatters its rows; else `row` itself. A scattered row the
/// output does not have (a negative or past `%r_M_out`) clears `ok`, so that nothing is stored for it; with no
/// `ok`, `%p_sct` says whether it has it.
pub(crate) fn emit_scattered_row<'r>(
    body: &mut ins::PtxBody,
    scatter: bool,
    row: &'r str,
    ok: Option<&str>,
    stored: &'r str,
) -> &'r str {
    if !scatter {
        return row;
    }
    body.emit(Line::scalar(Alu::MovU32, stored, [vreg_op(row)]));
    body.emit(Line::predicated(ok, Typed::Scalar { op: Alu::MulWideU32, dst: "%rd_sct_at".into(), srcs: vec![vreg_op(row), imm(4)] }));
    body.emit(Line::predicated(ok, Typed::Scalar { op: Alu::AddU64, dst: "%rd_sct_at".into(), srcs: vec![vreg_op("%rd_sct"), vreg_op("%rd_sct_at")] }));
    body.emit(Line::predicated(ok, Typed::read(ins::Space::Global, PtxTy::U32, "%rd_sct_at", &[stored])));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_sct", [vreg_op(stored), vreg_op("%r_M_out")]));
    if let Some(ok) = ok {
        body.emit(Line::scalar(Alu::AndPred, ok, [vreg_op(ok), vreg_op("%p_sct")]));
    }
    stored
}

fn grouped_output_mask(out: GemmOutputDType) -> u16 {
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

/// Emits 2D TMA loads for ungathered `A` (when `load_a_tma`) and 3D TMA loads for expert `W[g]`
/// (`swiglu_b_segments ∈ {0, 2, 4}`), a gated pair's values from `up_map` `up_rows` rows past the gates'
/// (`emit_tma_2d_atoms_stage4`'s).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gmm_tma_atoms(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_k: u32,
    rows_a: u32,
    rows_b: u32,
    (load_a, load_b): (bool, bool),
    a_base_reg: &str,
    b_base_reg: &str,
    k_reg: &str,
    m_reg: &str,
    n_reg: &str,
    g_reg: &str,
    a_map: &str,
    b_map: &str,
    (up_map, up_rows): (&str, &str),
    bar_reg: &str,
    a_bytes: u32,
    swiglu_b_segments: u32,
    b_kn_swz: Option<SwizzleMode>,
    cluster: TmaLoadCluster<'_>,
    loop_tag: Option<&str>,
) {
    let tma_mode = TmaCopyMode::Load { bar: bar_reg, cluster: cluster.to_cute() };
    let k_row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, tile_k);
    let num_atoms = k_row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let tma_k_step = if dtype.is_block_scaled_fp4() {
        tile_k / 2
    } else {
        tile_k
    };
    let atom_elems = tma_k_step / num_atoms.max(1);
    let a_atom_bytes = rows_a * atom_bytes;
    let b_atom_bytes = rows_b * atom_bytes;
    body.emit(Line::scalar(Alu::AddU32, b_base_reg, [vreg_op(a_base_reg), imm(a_bytes as u64)]));
    if let Some(b_swz) = b_kn_swz.filter(|_| load_b) {
        emit_tma_kn_b_atoms(
            body,
            dtype,
            b_swz,
            tile_k,
            rows_b,
            b_map,
            b_base_reg,
            n_reg,
            k_reg,
            Some(g_reg),
            (up_map, up_rows),
            bar_reg,
            swiglu_b_segments == 2,
            cluster,
        );
    } else if swiglu_b_segments == 2 {
        body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_rows)]));
    } else if swiglu_b_segments == 4 {
        let q = rows_b / 4;
        body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u", [vreg_op(n_reg), vreg_op(up_rows)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bcol_g1", [vreg_op(n_reg), imm(q as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bcol_u1", [vreg_op("%r_bcol_g1"), vreg_op(up_rows)]));
    }
    let emit_atom_loads = |body: &mut ins::PtxBody, a_dst: crate::codegen::inst::Addr, b_dst: &str| {
        if load_a {
            cute::emit_tma_copy(body, 2, tma_mode, a_dst, a_map, &[k_reg, m_reg]);
        }
        if b_kn_swz.is_some() || !load_b {
            return;
        }
        if swiglu_b_segments == 2 {
            let seg_bytes = (rows_b / 2) * atom_bytes;
            let dst1 = (b_dst, seg_bytes);
            cute::emit_tma_copy(body, 3, tma_mode, b_dst, b_map, &[k_reg, n_reg, g_reg]);
            cute::emit_tma_copy(body, 3, tma_mode, dst1, up_map, &[k_reg, "%r_bcol_u", g_reg]);
        } else if swiglu_b_segments == 4 {
            let q_bytes = (rows_b / 4) * atom_bytes;
            for (sidx, row_r, map) in [
                (0u32, n_reg, b_map),
                (1, "%r_bcol_u", up_map),
                (2, "%r_bcol_g1", b_map),
                (3, "%r_bcol_u1", up_map),
            ] {
                let dst = (b_dst, sidx * q_bytes);
                cute::emit_tma_copy(body, 3, tma_mode, dst, map, &[k_reg, row_r, g_reg]);
            }
        } else {
            cute::emit_tma_copy(body, 3, tma_mode, b_dst, b_map, &[k_reg, n_reg, g_reg]);
        }
    };
    if !load_a && (b_kn_swz.is_some() || !load_b) {
        return;
    }
    if let Some(tag) = loop_tag.filter(|_| num_atoms > 1 && b_kn_swz.is_none() && (load_a || load_b)) {
        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [imm(0)]));
        if load_a {
            body.emit(Line::scalar(Alu::MovU32, "%r_dst", [vreg_op(a_base_reg)]));
        }
        body.emit(Line::Label(format!("L_GMMA_{tag}")));
        body.emit(Line::instruction(Typed::NoUnroll));
        emit_atom_loads(body, "%r_dst".into(), b_base_reg);
        body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
        if load_a {
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(a_atom_bytes as u64)]));
        }
        if load_b {
            body.emit(Line::scalar(Alu::AddU32, b_base_reg, [vreg_op(b_base_reg), imm(b_atom_bytes as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tmp"), imm(num_atoms as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_GMMA_{tag}") }));
        return;
    }
    for atom in 0..num_atoms {
        if atom > 0 {
            body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
            if b_kn_swz.is_none() && load_b {
                body.emit(Line::scalar(Alu::AddU32, b_base_reg, [vreg_op(b_base_reg), imm(b_atom_bytes as u64)]));
            }
        }
        let a_dst = (a_base_reg, atom * a_atom_bytes);
        emit_atom_loads(body, a_dst.into(), b_base_reg);
    }
}

/// Shared local (non-cluster) `emit_gmm_tma_atoms` wrapper for Hopper (`build_gmm_hopper`) and
/// Ampere/SM120 (`build_gmm_mma_sync`).
#[allow(clippy::too_many_arguments)]
fn emit_local_gmm_tma_atoms(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile: (u32, u32, u32),
    loads: (bool, bool),
    sbase: &str,
    gw: &str,
    b_parts: u8,
    bar: &str,
    a_bytes: u32,
    swiglu_b_segments: u32,
    b_kn_swz: Option<SwizzleMode>,
) {
    emit_gmm_tma_atoms(
        body,
        dtype,
        swizzle,
        tile.2,
        tile.0,
        tile.1,
        loads,
        sbase,
        "%r_bbase",
        "%r_kcoord",
        "%r_arow",
        "%r_bcol",
        gw,
        "%rd_tmap_a",
        "%rd_tmap_w",
        tma_up(b_parts, "%rd_tmap_w", "%rd_tmap_w1"),
        bar,
        a_bytes,
        swiglu_b_segments,
        b_kn_swz,
        TmaLoadCluster::Local,
        None,
    );
}

/// Operand index of the `[G+1]` group-offsets tensor in `rime.grouped_gmm` / `rime.grouped_tgmm`
/// (`[a, w, (w1), (a1, w1), offsets, ...]`). Shared across ABI construction, Stage 4 XLA planning,
/// and PJRT FLOP accounting.
pub const fn grouped_offsets_arg_index(b_parts: u8, k_parted: bool) -> u8 {
    2 + (b_parts == 2) as u8 + 2 * (k_parted as u8)
}

/// Shared eligibility rule for `k_parts=2` dual-pair `GroupedGmm` across launch planning and ABI
/// construction (`plan_grouped_gmm_called` and `build_gmm_abi_and_params`).
fn k_parted_supported(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    ef: ProductPath,
    hooks: Hooks<'_>,
) -> bool {
    let req = spec.req;
    ef.uses_tmem()
        && plan.uses_tma
        && plan.b_uses_tma
        && !spec.b_kn
        && spec.b_parts == 1
        && matches!(req.gather_mode, GemmGatherMode::None)
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && matches!(req.scale_mode, GemmScaleMode::None)
        && !req.accumulate
        && hooks.is_empty()
        && req.k >= 2 * plan.tile_k
        && req.k.is_multiple_of(2 * plan.tile_k)
}

/// Builds common `.param` list and `FormalKernelAbi` for Stage 4 MoE `GroupedGmm`.
fn build_gmm_abi_and_params(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    b_kn_swz: Option<SwizzleMode>,
    call: GroupedCall<'_>,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), EmitError<GemmPlanError>> {
    let (hooks, first, shared_matrix, k_parted) =
        (call.hooks, call.first, call.shared_matrix, call.k_parted);
    if shared_matrix && (first || spec.req.groups <= 1) {
        return Err(EmitError::Plan(GemmPlanError::InvalidDimensions));
    }
    if call.routed_prologue_a
        && (!matches!(spec.req.gather_mode, GemmGatherMode::GatheredRows) || hooks.a.is_none())
    {
        return Err(EmitError::Plan(GemmPlanError::InvalidDimensions));
    }
    let req = spec.req;
    let w_n_dim: u8 = if spec.b_kn { 2 } else { 1 };
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let a_gather4 = super::plan::blackwell_gmm_a_gather4(req, plan);
    let a_uses_tma = plan.uses_tma && (!has_gather || a_gather4);
    let w_uses_tma = plan.b_uses_tma;
    // W's second part where it lies in two (`b_parts == 2`, a gated pair's values apart): the next argument,
    // its offsets past it. When `k_parted`, `(a1, w1)` follow `(a0, w0)` before `offsets`.
    let parted = spec.b_parts == 2;
    if k_parted && !k_parted_supported(spec, plan, plan.exec_family(), hooks) {
        return Err(EmitError::Plan(GemmPlanError::TileUnsupportedOnFamily));
    }
    let offsets_arg = grouped_offsets_arg_index(spec.b_parts, k_parted);
    let (tma_box_m, tma_box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);

    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = grouped_output_mask(req.output_dtype);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let e4m3_u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E4M3Fn);
    let e8m0_u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E8M0Fnu);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_weight_only = req.scale_mode.is_weight_only();
    let is_weight_only_nvfp4 = matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4);
    let d_any = DimConstraint::AnyPos;
    // The product's columns: W's rows, or its two parts' (`parted`).
    let eq_n = if parted {
        DimConstraint::MulDivArgDim { arg: 1, dim: w_n_dim, mul: 2, div: 1 }
    } else {
        DimConstraint::EqArgDim { arg: 1, dim: w_n_dim }
    };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    // A gated pair's outputs half its product's columns: half W's rows, or a part's.
    let halved = u16::from(is_gated && !parted) + 1;
    let out_n = match (is_gated, parted) {
        (true, true) => DimConstraint::EqArgDim { arg: 1, dim: w_n_dim },
        (true, false) => DimConstraint::DivArgDim { arg: 1, dim: w_n_dim, div: 2 },
        (false, _) => eq_n,
    };
    let tma_k_align: u32 = match req.dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => 16,
        MmaDType::NvFp4 | MmaDType::MxFp4 => 32,
    };
    // A packed operand's K is the planned one (`Hooks::packed_depth`); a `k_parted` call pins each half's depth.
    let (_, wo_packed_stages) = super::plan::weight_only_tcgen05_plan_ep_and_packed(req, plan, facts);
    let k_rule = if k_parted {
        DimConstraint::LogicalFixed(u64::from(req.k / 2))
    } else {
        match (hooks.packed_depth(req), req.scale_mode) {
            (Some(planned), _) => planned,
            (None, GemmScaleMode::WeightOnlyNvFp4) if wo_packed_stages >= 2 => {
                DimConstraint::LogicalMultipleOf(64)
            }
            (
                None,
                GemmScaleMode::BlockScaledMxFp8
                    | GemmScaleMode::WeightOnlyMxFp8
                    | GemmScaleMode::WeightOnlyNvFp4,
            ) => {
                DimConstraint::LogicalMultipleOf(32)
            }
            (None, GemmScaleMode::BlockScaledNvFp4) => DimConstraint::LogicalMultipleOf(64),
            (None, _) => {
                if plan.loads_k_rows_by_tma(spec.b_kn) {
                    DimConstraint::LogicalMultipleOf(tma_k_align)
                } else if req.dtype.is_block_scaled_fp4() {
                    DimConstraint::LogicalMultipleOf(2)
                } else {
                    d_any
                }
            }
        }
    };

    let mut ab = GemmAbiBuilder::new(14);
    if a_uses_tma {
        let a_outer = if a_gather4 { 1 } else { tma_box_m };
        let tma = derive_expected_tma_spec(0, 2, a_outer, plan.tile_k, req.dtype, plan.swizzle)
            .map_err(EmitError::<GemmPlanError>::Internal)?;
        ab.push_tma_param("tmap_a", FormalParamRole::TmaInput(0), tma);
    } else {
        ab.push_ptr_param("p_a", FormalParamRole::DeviceArg(0));
    }
    if w_uses_tma {
        let tma_w = if let Some(b_swz) = b_kn_swz {
            derive_expected_tma_spec(1, 3, plan.tile_k, tma_box_n, req.dtype, b_swz)
        } else {
            derive_expected_tma_spec(1, 3, tma_box_n, plan.tile_k, req.dtype, plan.swizzle)
        }
        .map_err(EmitError::<GemmPlanError>::Internal)?;
        ab.push_tma_param("tmap_w", FormalParamRole::TmaInput(1), tma_w);
    } else {
        ab.push_ptr_param("p_w", FormalParamRole::DeviceArg(1));
    }
    if parted {
        if w_uses_tma {
            ab.push_tma_clone_param("tmap_w1", 2, ab.tma_expectations.len() - 1);
        } else {
            ab.push_ptr_param("p_w1", FormalParamRole::DeviceArg(2));
        }
    }
    if k_parted {
        ab.push_tma_clone_param("tmap_a1", 2, 0);
        ab.push_tma_clone_param("tmap_w1", 3, 1);
    }
    ab.push_ptr_param("p_offsets", FormalParamRole::DeviceArg(offsets_arg));

    let is_tcgen05_wo = super::plan::is_weight_only_tcgen05(req, plan);
    let is_tcgen05_wasa = super::plan::is_block_scaled_tcgen05_was_a(req, plan);
    let fixed_groups =
        is_tcgen05_wo || is_tcgen05_wasa || super::plan::blackwell_gmm_uses_prefix(req, plan);
    let (bank, offsets_len) = if first {
        let offsets_len = req.groups.checked_add(1).ok_or(GemmPlanError::InvalidDimensions)?;
        (DimConstraint::AtLeast(req.groups), DimConstraint::Fixed(offsets_len.into()))
    } else if shared_matrix {
        let offsets_len = if fixed_groups {
            DimConstraint::Fixed(req.groups.checked_add(1).ok_or(GemmPlanError::InvalidDimensions)?.into())
        } else {
            DimConstraint::AtLeast(3)
        };
        (DimConstraint::Fixed(1), offsets_len)
    } else if fixed_groups {
        let offsets_len = req.groups.checked_add(1).ok_or(GemmPlanError::InvalidDimensions)?;
        (DimConstraint::Fixed(req.groups.into()), DimConstraint::Fixed(offsets_len.into()))
    } else {
        (d_any, DimConstraint::AddArgDim { arg: 1, dim: 0, add: 1 })
    };
    let w_dims = if spec.b_kn {
        let n_rule = if w_uses_tma {
            DimConstraint::LogicalMultipleOf(tma_k_align)
        } else {
            NMinorB::planned(req, plan, true, hooks.b.is_some()).and_then(NMinorB::n_rule).unwrap_or(d_any)
        };
        [bank, eq_k, n_rule, d_any, d_any]
    } else {
        let w_k = match (is_weight_only_nvfp4, hooks.b) {
            (true, _) => DimConstraint::DivArgDim { arg: 0, dim: 1, div: 2 },
            (false, Some(read)) => read.stored.depth_rule(0, 1).ok_or(GemmPlanError::InvalidDimensions)?,
            (false, None) => eq_k,
        };
        let w_n_rule = if is_block_scaled_in && parted && !is_gated {
            DimConstraint::MultipleOf(plan.tile_n)
        } else {
            d_any
        };
        [bank, w_n_rule, w_k, d_any, d_any]
    };
    let a_mask = hooks.a.map_or(in_mask, |read| read.stored.buffer_mask());
    let (w_dtype_mask, w_same_as_arg) = match (is_weight_only, hooks.b, hooks.a) {
        (true, _, _) => (if is_weight_only_nvfp4 { dtype_bit(BufferDType::U8) } else { e4m3_u8_mask }, None),
        (false, Some(read), _) => (read.stored.buffer_mask(), None),
        (false, None, Some(_)) => (in_mask, None),
        (false, None, None) => (in_mask, Some(0)),
    };
    ab.arg_specs = vec![
        gemm_buf_2d(a_mask, d_any, k_rule),
        FormalBufferSpec { dtype_mask: w_dtype_mask, rank: Some(3), dims: w_dims, same_dtype_as_arg: w_same_as_arg },
    ];
    if parted {
        let mut dims = w_dims;
        dims[0] = DimConstraint::EqArgDim { arg: 1, dim: 0 };
        dims[usize::from(w_n_dim)] = DimConstraint::EqArgDim { arg: 1, dim: w_n_dim };
        ab.arg_specs.push(FormalBufferSpec { dtype_mask: w_dtype_mask, rank: Some(3), dims, same_dtype_as_arg: Some(1) });
    }
    if k_parted {
        ab.arg_specs.push(FormalBufferSpec { same_dtype_as_arg: Some(0), ..gemm_buf_2d(a_mask, DimConstraint::EqArgDim { arg: 0, dim: 0 }, eq_k) });
        ab.arg_specs.push(FormalBufferSpec {
            same_dtype_as_arg: Some(1),
            ..gemm_buf_3d(w_dtype_mask, DimConstraint::EqArgDim { arg: 1, dim: 0 }, DimConstraint::EqArgDim { arg: 1, dim: 1 }, eq_k)
        });
    }
    ab.arg_specs.push(gemm_buf_1d(s32_mask, offsets_len));

    let eq_w_g = DimConstraint::EqArgDim { arg: 1, dim: 0 };
    let eq_w_n = DimConstraint::EqArgDim { arg: 1, dim: w_n_dim };
    let flat_sfb = |mask: u16, n_dim: DimConstraint, k_blks: DimConstraint| gemm_buf_3d(mask, eq_w_g, n_dim, k_blks);
    if is_weight_only {
        let k_blocks = DimConstraint::DivArgDim { arg: 0, dim: 1, div: if is_weight_only_nvfp4 { 16 } else { 32 } };
        let sfb_mask = if is_weight_only_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
        let sfb0_idx = ab.push_device_arg("p_sfb", flat_sfb(sfb_mask, if parted { eq_w_n } else { eq_n }, k_blocks));
        if parted {
            ab.push_device_arg("p_sfb1", FormalBufferSpec { same_dtype_as_arg: Some(sfb0_idx), ..flat_sfb(sfb_mask, eq_w_n, k_blocks) });
        }
    } else if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
        let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: 128 };
        let columns = if spec.input_tiled_scales { DimConstraint::CeilDivArgDim { arg: 1, dim: w_n_dim, div: 128 } } else { eq_n };
        ab.push_device_arg("p_sfa", gemm_buf_2d(f32_mask, k_blocks, DimConstraint::EqArgDim { arg: 0, dim: 0 }));
        ab.push_device_arg("p_sfb", gemm_buf_3d(f32_mask, eq_w_g, k_blocks, columns));
    } else if is_block_scaled_in {
        let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
        let logical_div = if is_nvfp4 { 16u16 } else { 32u16 };
        let sf_mask = if is_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
        let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
        let k_scale_tiles = DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
        let sfa_spec = if spec.input_tiled_scales {
            FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(4),
                dims: [DimConstraint::CeilDivArgDim { arg: 0, dim: 0, div: 128 }, k_scale_tiles, DimConstraint::Fixed(32), DimConstraint::Fixed(16), d_any],
                same_dtype_as_arg: None,
            }
        } else {
            gemm_buf_2d(sf_mask, DimConstraint::EqArgDim { arg: 0, dim: 0 }, k_blocks)
        };
        ab.push_device_arg("p_sfa", sfa_spec);
        let sfb_spec = if spec.input_tiled_scales || call.b_tiled_scales {
            FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(5),
                dims: [eq_w_g, DimConstraint::CeilDivArgDim { arg: 1, dim: w_n_dim, div: 128 }, k_scale_tiles, DimConstraint::Fixed(32), DimConstraint::Fixed(16)],
                same_dtype_as_arg: None,
            }
        } else {
            flat_sfb(sf_mask, if parted { eq_w_n } else { eq_n }, k_blocks)
        };
        let sfb0_idx = ab.push_device_arg("p_sfb", sfb_spec);
        if parted {
            ab.push_device_arg("p_sfb1", FormalBufferSpec { same_dtype_as_arg: Some(sfb0_idx), ..sfb_spec });
        }
    }

    let gather_arg_idx = if has_gather {
        ab.push_device_arg("p_gather", gemm_buf_1d(s32_mask, d_any))
    } else {
        ab.arg_specs.len() as u8
    };
    ab.push_epilogue_scales(spec.epilogue_scales, gemm_buf_2d(f32_mask, eq_w_g, eq_n), false);
    if req.epilogue.has_bias() {
        ab.push_device_arg("p_bias", gemm_buf_2d(f32_mask, eq_w_g, eq_n));
    }
    let out_m = if has_gather { DimConstraint::EqArgDim { arg: gather_arg_idx, dim: 0 } } else { DimConstraint::EqArgDim { arg: 0, dim: 0 } };
    if req.epilogue.has_residual() {
        ab.push_device_arg("p_residual", gemm_buf_2d(out_mask, out_m, out_n));
    }
    if req.accumulate {
        ab.push_acc_in(gemm_buf_2d(out_mask, out_m, out_n), false);
    }

    ab.push_ret("p_out", gemm_buf_2d(out_mask, out_m, out_n));
    let p_k_rule = if k_parted {
        ScalarParamRule::Fixed(req.k)
    } else if req.dtype.is_block_scaled_fp4() {
        ScalarParamRule::EqArgLogicalDiv { arg: 0, dim: 1, div: 1 }
    } else {
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
    };
    let groups_rule = if fixed_groups {
        ScalarParamRule::Fixed(req.groups)
    } else if first || shared_matrix {
        ScalarParamRule::SubArgDim { arg: offsets_arg, dim: 0, sub: 1 }
    } else {
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 }
    };
    ab.push_scalar_u32s(&[
        ("p_groups", groups_rule),
        ("p_n", ScalarParamRule::EqArgDim { arg: 1, dim: w_n_dim }),
        ("p_k", p_k_rule),
        ("p_m_src", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_m_out", ScalarParamRule::EqArgDim { arg: if has_gather { gather_arg_idx } else { 0 }, dim: 0 }),
    ]);
    let groups = if first || shared_matrix {
        DimConstraint::SubMulArgDim { arg: offsets_arg, dim: 0, sub: 1, mul: 1 }
    } else {
        eq_w_g
    };
    if let Some(hooked) = hooks.epilogue() {
        let rows = Extent::of(if has_gather { gather_arg_idx } else { 0 }, 0);
        let cols = Extent::scaled(1, w_n_dim, if !is_gated && parted { 2 } else { 1 }, halved);
        let mut allowed_aliases = std::mem::take(&mut ab.allowed_aliases);
        hooked.declare_epilogue(&mut ab.declared(), Extents { rows, cols, groups }, &mut allowed_aliases, call.scatter)?;
        ab.allowed_aliases = allowed_aliases;
    }
    if let Some(read) = hooks.a {
        let rows = Extent::of(if has_gather && call.routed_prologue_a { gather_arg_idx } else { 0 }, 0);
        Hooked::of(read.program, Role::A).declare(&mut ab.declared(), Extents { rows, cols: Extent::of(0, 1), groups })?;
    }
    if let Some(read) = hooks.b {
        let extents = Extents { rows: Extent::of(1, w_n_dim), cols: Extent::of(0, 1), groups: eq_w_g };
        Hooked::of(read.program, Role::B).declare(&mut ab.declared(), extents)?;
    }
    if first {
        ab.push_device_arg("p_first", gemm_buf_1d(s32_mask, DimConstraint::Fixed(1)));
        ab.push_scalar_u32("p_bank", ScalarParamRule::EqArgDim { arg: 1, dim: 0 });
    }
    if call.scatter {
        ab.push_device_arg("p_scatter", gemm_buf_1d(s32_mask, out_m));
    }

    let grid = [GridDimRule::Fixed(plan.active_ctas), GridDimRule::Fixed(1), GridDimRule::Fixed(1)];
    let (params, abi) = ab.finish(
        (plan.threads_per_block, plan.cluster_ctas, grid, plan.smem_bytes),
        req.dtype.is_block_scaled_fp4(),
        Vec::new(),
    );
    abi.validate_wire_counts().map_err(|_| GemmPlanError::InvalidDimensions)?;
    Ok((params, abi))
}


/// Shared branch-free Hopper Phase A hook evaluator for pure single-output epilogues (`sides`
/// empty, single primary output) across `build_gmm_hopper` and `build_tgmm_hopper`.
#[allow(clippy::too_many_arguments)]
fn emit_hopper_pure_single_subtile(
    body: &mut ins::PtxBody,
    hook: &Hooked<'_>,
    g_start: u32,
    ep_groups: u32,
    gated_stride: Option<u32>,
    (stored0, stored1): (&str, &str),
    col_base: &str,
    (rows_extent, cols_extent): (&str, &str),
    accurate: bool,
) {
    let needs_coords = hook.reads_row_or_col();
    for g in g_start..g_start + ep_groups {
        let br = g * 4;
        for (rreg, sreg, reg_i, coff) in [
            ("%r_gr0", stored0, br, g * 8),
            ("%r_gr0", stored0, br + 1, g * 8 + 1),
            ("%r_gr1", stored1, br + 2, g * 8),
            ("%r_gr1", stored1, br + 3, g * 8 + 1),
        ] {
            let reg = format!("%f{reg_i}");
            let up = gated_stride.map(|stride| format!("%f{}", reg_i + stride));
            let col = if needs_coords {
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op(col_base), imm(coff as u64)]));
                "%r_gcol"
            } else {
                col_base
            };
            let lanes = match up.as_deref() {
                Some(u) => vec![reg.as_str(), u],
                None => vec![reg.as_str()],
            };
            let element = Element {
                row: rreg,
                col,
                stored: sreg,
                group: Some("%r_g"),
                rows: rows_extent,
                cols: cols_extent,
            };
            let out = hook.element(body, &lanes, element, accurate);
            if out != reg {
                body.emit(Line::scalar(Alu::MovF32, &reg, [vreg_op(&out)]));
            }
        }
    }
}

/// Shared persistent ragged group + planar-snake tile walk loop for Hopper WGMMA and
/// Ampere/Ada/SM120 `mma.sync` grouped GEMM (`gmm`) producer, aux, and consumer roles.
/// Emits labels `L_{p}G_LOOP`, `L_{p}T_LOOP`, `L_{p}T_NEXT`, `L_{p}G_ADV`, `L_{p}G_NEXT`.
fn emit_gmm_group_tile_walk<FG, FT>(
    body: &mut ins::PtxBody,
    (prefix, exit_lbl): (&str, &str),
    (tile_m, out_tile_n, grid_block_n, active_ctas): (u32, u32, u32, u32),
    bg: BankGroup,
    init_pstage: bool,
    mut on_group: FG,
    mut on_tile: FT,
) where
    FG: FnMut(&mut ins::PtxBody),
    FT: FnMut(&mut ins::PtxBody),
{
    body.emit(Line::scalar(Alu::MovU32, "%r_g", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_gtile_base", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_my_tile", [vreg_op("%r_cx")]));
    WsRing::start(body);
    if init_pstage {
        body.emit(Line::scalar(Alu::MovU32, "%r_pstage", [imm(0)]));
    }
    body.emit(Line::Label(format!("L_{prefix}G_LOOP")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_gdone", [vreg_op("%r_g"), vreg_op("%r_G")]));
    body.emit(Line::guarded("%p_gdone", false, Typed::Bra { target: exit_lbl.into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_g"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_off"), vreg_op("%rd_ep_off")]));
    for (dst, offset) in [("%r_gstart", 0), ("%r_gend", 4)] {
        body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::U32, ("%rd_ep_ptr", offset), &[dst])));
    }
    for dst in ["%r_gstart", "%r_gend"] {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_empty", [vreg_op(dst), imm(1 << 31)]));
        body.emit(Line::scalar(Alu::SelpU32, dst, [imm(0), vreg_op(dst), vreg_op("%p_empty")]));
        body.emit(Line::scalar(Alu::MinU32, dst, [vreg_op(dst), vreg_op("%r_M_out")]));
    }
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_empty", [vreg_op("%r_gstart"), vreg_op("%r_gend")]));
    body.emit(Line::guarded("%p_empty", false, Typed::Bra { target: format!("L_{prefix}G_NEXT") }));
    body.emit(Line::scalar(Alu::SubU32, "%r_glen", [vreg_op("%r_gend"), vreg_op("%r_gstart")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gtm", [vreg_op("%r_glen"), imm((tile_m - 1).into())]));
    let (op, divisor) = if tile_m.is_power_of_two() { (Alu::ShrU32, tile_m.trailing_zeros()) } else { (Alu::DivU32, tile_m) };
    body.emit(Line::scalar(op, "%r_gtm", [vreg_op("%r_gtm"), imm(divisor.into())]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_gtiles", [vreg_op("%r_gtm"), vreg_op("%r_tn")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gtile_end", [vreg_op("%r_gtile_base"), vreg_op("%r_gtiles")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_my_tile"), vreg_op("%r_gtile_end")]));
    body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: format!("L_{prefix}G_ADV") }));
    emit_bank_group(body, bg);
    on_group(body);
    body.emit(Line::Label(format!("L_{prefix}T_LOOP")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_my_tile"), vreg_op("%r_gtile_end")]));
    body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: format!("L_{prefix}G_ADV") }));
    body.emit(Line::scalar(Alu::SubU32, "%r_ltile", [vreg_op("%r_my_tile"), vreg_op("%r_gtile_base")]));
    if grid_block_n == 0 {
        body.emit(Line::scalar(Alu::DivU32, "%r_mt", [vreg_op("%r_ltile"), vreg_op("%r_tn")]));
        body.emit(Line::scalar(Alu::RemU32, "%r_nt", [vreg_op("%r_ltile"), vreg_op("%r_tn")]));
    } else {
        emit_planar_snake_coords(body, "%r_ltile", "%r_gtm", "%r_tn", grid_block_n, "%r_mt", "%r_nt");
    }
    body.emit(Line::scalar(Alu::MadLoU32, "%r_arow", [vreg_op("%r_mt"), imm(tile_m as u64), vreg_op("%r_gstart")]));
    if out_tile_n > 0 {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_bcol", [vreg_op("%r_nt"), imm(out_tile_n as u64)]));
    }
    on_tile(body);
    body.emit(Line::Label(format!("L_{prefix}T_NEXT")));
    body.emit(Line::scalar(Alu::AddU32, "%r_my_tile", [vreg_op("%r_my_tile"), imm(active_ctas as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_{prefix}T_LOOP") }));
    body.emit(Line::Label(format!("L_{prefix}G_ADV")));
    body.emit(Line::scalar(Alu::MovU32, "%r_gtile_base", [vreg_op("%r_gtile_end")]));
    body.emit(Line::Label(format!("L_{prefix}G_NEXT")));
    body.emit(Line::scalar(Alu::AddU32, "%r_g", [vreg_op("%r_g"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_{prefix}G_LOOP") }));
}

fn emit_group_inputs(
    body: &mut ins::PtxBody,
    spec: GroupedGemmSpec,
    call: GroupedCall<'_>,
    a_uses_tma: bool,
    w_uses_tma: bool,
) {
    let req = spec.req;
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_tma_or_ptr(body, a_uses_tma, ("%rd_tmap_a", "tmap_a"), ("%rd_a", "p_a"));
    emit_load_tma_or_ptr(body, w_uses_tma, ("%rd_tmap_w", "tmap_w"), ("%rd_w", "p_w"));
    emit_load_b_part(body, spec.b_parts, w_uses_tma, "w");
    emit_load_global_ptr(body, "%rd_off", "p_offsets");
    emit_load_first(body, call.bank_group());
    emit_load_scatter(body, call.scatter);
    if req.scale_mode.is_weight_only() {
        emit_load_global_ptr(body, "%rd_sfb_all", "p_sfb");
    } else if matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4) {
        emit_load_global_ptrs(body, &[("%rd_sfa", "p_sfa"), ("%rd_sfb_all", "p_sfb")]);
    } else if req.scale_mode.is_per_step() {
        emit_load_global_ptrs(body, &[("%rd_sfa", "p_sfa"), ("%rd_sfb", "p_sfb")]);
    }
    if matches!(req.gather_mode, GemmGatherMode::GatheredRows) {
        emit_load_global_ptr(body, "%rd_gath", "p_gather");
    }
    if req.epilogue.has_bias() {
        emit_load_global_ptr(body, "%rd_bias_all", "p_bias");
    }
    emit_load_epilogue_scales(body, spec.epilogue_scales, true);
    if req.epilogue.has_residual() {
        emit_load_global_ptr(body, "%rd_res", "p_residual");
    }
    if req.accumulate {
        emit_load_global_ptr(body, "%rd_acc_in", "p_acc_in");
    }
    emit_load_global_ptr(body, "%rd_out", "p_out");
    call.hooks.loads(body);
    emit_load_u32_params(
        body,
        &[("%r_G", "p_groups"), ("%r_N", "p_n"), ("%r_K", "p_k"), ("%r_M_src", "p_m_src"), ("%r_M_out", "p_m_out")],
    );
    emit_gated_rows(body, req.epilogue.is_gated_packed(), spec.b_parts);
    emit_step_scale_row(body, spec.input_tiled_scales && spec.req.scale_mode.is_per_step());
    emit_kbytes_from_k(body, req.dtype, "%r_K", "%r_kbytes");
}

fn emit_group_grad_inputs(body: &mut ins::PtxBody, spec: GroupedGemmSpec, hooks: Hooks<'_>, gathers: [bool; 2]) {
    emit_load_tgmm_gathers(body, gathers);
    emit_load_epilogue_scales(body, spec.epilogue_scales, true);
    if spec.req.accumulate {
        emit_load_global_ptr(body, "%rd_acc_in", "p_acc_in");
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_dw".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_dw".into()), offset: 0 } }));
    hooks.loads(body);
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_dw", [vreg_op("%rd_dw")]));
    emit_load_u32_params(
        body,
        &[("%r_G", "p_groups"), ("%r_N", "p_n"), ("%r_K", "p_k"), ("%r_M_tok", "p_m_tok"), ("%r_M_src", "p_m_src")],
    );
}

/// Hopper (`sm_90a`) warp-specialized `setmaxnreg` + 3D TMA `W[G, N, K]` + 2D TMA / gathered
/// producer `A` + `wgmma.mma_async` MoE grouped GEMM (`gmm`).
fn build_gmm_hopper(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> Result<PtxKernel, EmitError<GemmPlanError>> {
    let (bg, gw) = call.bank_group_reg();
    let (req, hooks, hooked) = (spec.req, call.hooks, call.hooks.epilogue());
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    // Blockwise FP8 (`StepScales1x128`): each 128-deep step's products summed apart, then scaled by its rows' and
    // columns' scales into the accumulators (`%f_s*`), as the dense GEMM does.
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let a_uses_tma = plan.uses_tma && !has_gather;
    let b_uses_tma = plan.b_uses_tma;
    // Gathered rows that start 16 bytes apart are copied right to their place, if TMA loads B. Others are staged.
    let a_copied = has_gather && plan.uses_tma;
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = u32::from(a_uses_tma) * a_bytes + u32::from(b_uses_tma) * b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let raw_bars = empty_bars + stages * 8;
    let mut staging = Staging::new(
        req.dtype,
        tile_k,
        "%r_K",
        spec.b_kn.then_some(b_rows(spec.b_parts)),
        stages,
        tx_bytes > 0,
        a_bytes + b_bytes,
    )
    .with_settle_threads(HOPPER_SETTLE_THREADS);
    let (a_read, b_read) = call.gmm_staged_reads(req, gw);
    if !plan.uses_tma {
        let rows = if has_gather {
            TileRowSource::Gathered {
                base_row: "%r_arow",
                row_lim: "%r_gend",
                gather_ptr: "%rd_gath",
                m_src: "%r_M_src",
            }
        } else {
            TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_gend" }
        };
        staging.add_k_minor("%rd_a", rows, tile_m, 0, plan.swizzle, "A", a_read);
    }
    // A gated pair's values, the group's matrix of them, where they lie apart from its gates (`b_parts`).
    let up = (spec.b_parts == 2).then_some("%rd_wg1");
    if !b_uses_tma && spec.b_kn {
        staging.add_n_minor(("%rd_wg", up), tile_n, is_gated, a_bytes, b_kn_swz, plan.swizzle, b_read);
    } else if !b_uses_tma {
        let rows = if is_gated {
            TileRowSource::SwigluHalves { base_out_col: "%r_bcol", ldo: "%r_ldo", up, warp_n: tile_n }
        } else {
            TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }
        };
        staging.add_k_minor("%rd_wg", rows, tile_n, a_bytes, plan.swizzle, "B", b_read);
    }
    let staging = staging;
    let active_ctas = plan.active_ctas;
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let gmm_ep = hopper_smem_epilogue(req, plan, ProductPath::Wgmma);
    let prod_hooked = !staging.is_empty() && (hooks.a.is_some() || hooks.b.is_some());
    let (prod_dec_regs, cons_inc_regs) = super::persistent::hopper_gemm_setmaxnreg_budgets(
        consumer_wgs,
        prod_hooked,
        has_step_scales,
        tile_n,
    );

    let k_minor_desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let desc_w = if let Some(b_swz) = b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swz, tile_k);
        encode_smem_matrix_desc(0, b_lbo, b_sbo, 0, b_swz)
    } else {
        k_minor_desc(tile_n)
    };
    let desc_a = if a_copied {
        let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, false);
        encode_smem_matrix_desc(0, lbo, sbo, 0, SwizzleMode::None)
    } else {
        k_minor_desc(tile_m)
    };
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_gated { tile_n / 2 } else { tile_n };
        stage_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let cwg_a_stride_bytes = if a_copied { 64 * row_bytes } else { 64 * atom_bytes };
    let n_acc_regs = tile_n / 2;
    let n_groups = tile_n / 8;
    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(480));
    emit_group_inputs(&mut body, spec, call, a_uses_tma, b_uses_tma);
    if !b_uses_tma {
        // Its matrices a W's rows apart as they lie, read through a program or not (a bank's alike).
        let w_row = match hooks.b {
            Some(read) => {
                read.emit_row_bytes(&mut body, "%r_K", "%r_sg_tmp");
                "%r_sg_tmp"
            }
            None => "%r_kbytes",
        };
        // A group's matrix: B's rows, or a part's where B lies in two (`b_parts`).
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_w_stride", [vreg_op(b_rows(spec.b_parts)), vreg_op(w_row)]));
    }
    staging.emit_setup(&mut body);
    emit_pos_ceil_div_u32(&mut body, "%r_tn", "%r_N", tile_n);
    emit_pos_ceil_div_u32(&mut body, "%r_kt", "%r_K", tile_k);

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_twg", [vreg_op("%r_tid"), imm(127)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rel", [vreg_op("%r_twg"), imm(1)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_tid"), imm(7)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(full_bars as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(empty_bars as u64)]));
    staging.emit_bars(&mut body, "%r_smem", raw_bars);

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
    let full_arrivals =
        staging.loaded_arrivals(tx_bytes > 0) + if a_copied { 2 * SETTLE_THREADS } else { 0 };
    staging.begin_producer(&mut body, stages, full_arrivals, consumer_wgs);

    // Producer warpgroup: lane 0 of warp 0 issues the TMA loads, all lanes of warp 0 fetch rows TMA
    // cannot load, and warps 1..3 (96 threads) settle fetched rows (or warps 2..3 copy gathered A).
    let staged = !staging.is_empty();
    let has_aux = a_copied || staged;
    let aux_base = if staged { FETCH_LANES } else { 64 };
    body.emit(Line::instruction(Typed::SetMaxNReg { raise: false, count: prod_dec_regs }));
    if has_aux {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_aux", [vreg_op("%r_tid"), imm(aux_base as u64)]));
        body.emit(Line::guarded("%p_aux", false, Typed::Bra { target: "L_PROD_AUX".into() }));
    }
    if !staged {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_wrap", [vreg_op("%r_tid"), imm(32)]));
        body.emit(Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }));
        body.emit(Line::instruction(Typed::ElectSync { dst: None, pred: "%p_wrap".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }));
    }
    // The ring the producers fill and the consumers drain, each side's walk the engine's (`WsRing`), a staged
    // operand's through raw slots of its own (`Staging`): every kernel is checked against the engine's templates
    // (`sync_check`), every side's walk claimed.
    let ring = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();
    // Goes through every group and tile of this CTA, `steps` printing each tile's walk of its K steps, which leaves to
    // `L_{p}T_NEXT`. `p` keeps the labels apart.
    let walk = |body: &mut ins::PtxBody,
                p: &str,
                steps: &mut dyn FnMut(&mut ins::PtxBody)| {
        emit_gmm_group_tile_walk(
            body,
            (p, "L_PROD_EXIT"),
            (tile_m, out_tile_n, plan.grid_block_n, active_ctas),
            bg,
            false,
            |body| {
                if !b_uses_tma {
                    emit_gmm_group_strided_ptr(body, gw, "%rd_w_stride", "%rd_w", "%rd_wg");
                    if spec.b_parts == 2 {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_wg1", [vreg_op("%rd_w1"), vreg_op("%rd_ep_off")]));
                    }
                }
            },
            steps,
        );
    };
    let tma_k_step = if req.dtype.is_block_scaled_fp4() { tile_k / 2 } else { tile_k };
    // A stage's TMA loads of its K step into the slot at `sbase`, completing the transactions on the barrier in `bar`.
    let load_tma = |body: &mut ins::PtxBody, kidx: &str, sbase: &str, bar: &str| {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(kidx), imm(tma_k_step as u64)]));
        emit_local_gmm_tma_atoms(
            body,
            req.dtype,
            plan.swizzle,
            (tile_m, tile_n, tile_k),
            (a_uses_tma, b_uses_tma),
            sbase,
            gw,
            spec.b_parts,
            bar,
            a_bytes,
            if is_gated { 2 } else { 0 },
            b_kn_swz,
        );
    };
    // A staged operand's rows come through raw slots beside the stages: the fetching lanes fill them (lane 0 having
    // TMA load the stage's other operands beside them), the aux warps move them into the stage.
    let raw = staging.raw_slots();
    if staged {
        walk(&mut body, "P", &mut |body: &mut ins::PtxBody| {
            let fetched = if tx_bytes > 0 { Fetched::BesideTma { bytes: tx_bytes, load: load_tma } } else { Fetched::Alone };
            rings.push(ring.fetch_staged(body, ("P", "L_PK_LOOP", "L_PT_NEXT"), raw, fetched,
                |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
                    staging.emit_copies(body, kidx, ("%r_bcol", "%r_ldo"), sbase, "%r_tid");
                }));
        });
    } else {
        // Unstaged, TMA loads B (staging takes it otherwise), so there are transactions to expect.
        walk(&mut body, "P", &mut |body: &mut ins::PtxBody| {
            rings.push(ring.produce(body, ("P", "L_PK_LOOP", "L_PT_NEXT"), Arrival::Transactions(tx_bytes), load_tma));
        });
    }
    if has_aux {
        body.emit(Line::Label("L_PROD_AUX".into()));
        body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(aux_base as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
        // Gathered rows copied right to their place in the slot at `sbase`, the K step's columns of each.
        let copy_rows = |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(kidx), imm(row_bytes as u64)]));
            emit_stage_rowmajor_tile_to_smem(
                body,
                req.dtype,
                tile_m,
                tile_k,
                SETTLE_THREADS,
                sbase,
                0,
                "%rd_a",
                "%r_kbytes",
                "%r_koff",
                TileRowSource::Gathered {
                    base_row: "%r_arow",
                    row_lim: "%r_gend",
                    gather_ptr: "%rd_gath",
                    m_src: "%r_M_src",
                },
                StageLayout::CoreMatrix,
                "HGA",
            );
        };
        if staged {
            // The aux warps settle the fetched rows into the stage. Gathered rows copied right to their place need TMA to
            // load the rest, which then leaves nothing staged (`a_copied`).
            let coords = Coords { step: "%r_kidx", b_col: "%r_bcol", half: "%r_ldo" };
            walk(&mut body, "A", &mut |body: &mut ins::PtxBody| {
                rings.push(ring.settle_staged(body, ("A", "L_AK_LOOP", "L_AT_NEXT"), raw,
                    |body: &mut ins::PtxBody, _kidx: &str, sbase: &str| {
                        staging.emit_moves(body, sbase, "%r_tid", Some(coords));
                    }));
            });
        } else {
            // Unstaged, the aux warps are there for the gathered rows alone.
            let arrival = Arrival::Copies { proxied: true };
            walk(&mut body, "A", &mut |body: &mut ins::PtxBody| {
                let copy = |body: &mut ins::PtxBody, kidx: &str, psbase: &str, _pbar: &str| copy_rows(body, kidx, psbase);
                rings.push(ring.produce(body, ("A", "L_AK_LOOP", "L_AT_NEXT"), arrival, copy));
            });
        }
    }
    // Consumer warpgroup(s): walk identical `(g, tile)` sequence, consume SMEM stages via WGMMA.
    let a_cwg_reg = crate::codegen::ir::emit_hopper_consumer_entry(
        &mut body,
        cons_inc_regs,
        consumer_wgs,
        cwg_a_stride_bytes,
        true,
    );
    if let Some(ep) = gmm_ep {
        emit_hopper_ep_smem_base(&mut body, req.output_dtype, ep, consumer_wgs);
    }

    let product = WarpgroupStage::plan(
        req.dtype, [tile_m, tile_n, tile_k], plan.threads_per_block,
        [if a_copied { Packing::Core } else { Packing::ContiguousK(atom_bytes) },
            b_kn_atom_bytes.map_or(Packing::ContiguousK(atom_bytes), Packing::ContiguousOuter)],
        (desc_a, desc_w), a_bytes,
    ).map_err(|e| EmitError::Internal(e.to_string()))?;
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_groups = if is_gated { n_groups / 2 } else { n_groups };

    emit_gmm_group_tile_walk(
        &mut body,
        ("C", "L_CONS_DONE"),
        (tile_m, out_tile_n, plan.grid_block_n, active_ctas),
        bg,
        false,
        |body| {
            if req.epilogue.has_bias() {
                emit_gmm_group_f32_row_ptr(body, gw, "%r_N", "%rd_bias_all", "%rd_bias");
            }
            if spec.epilogue_scales.has_b_column_scales {
                emit_gmm_group_f32_row_ptr(body, gw, "%r_N", "%rd_b_col_all", "%rd_b_col_s");
            }
        },
        |body| {
            for fi in 0..n_acc_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                if has_step_scales {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
            }
            let multiply = |body: &mut ins::PtxBody, _kidx: &str, sbase: &str| {
                product.emit(body, sbase, a_cwg_reg);
            };
            let promote = |body: &mut ins::PtxBody, _kidx: &str| {
                if has_step_scales {
                    emit_promote_step(body, n_groups, (is_gated, has_gather, bg, spec.input_tiled_scales));
                    for fi in 0..n_acc_regs {
                        body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    }
                }
            };
            let steps = hooks.packed_depth(req).map(|_| req.k.div_ceil(tile_k));
            rings.push(if has_step_scales {
                ring.consume_wgmma_read(body, a_copied, multiply, promote)
            } else {
                ring.consume_wgmma(body, a_copied, steps, multiply)
            });

            if has_step_scales {
                for fi in 0..n_acc_regs {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [vreg_op(&format!("%f_s{fi}"))]));
                }
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_arow")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_w4"), imm(16), vreg_op("%r_gr0")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_grp")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_gend")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_gend")]));
            let s0 = emit_scattered_row(body, call.scatter, "%r_gr0", Some("%p_r0_ok"), "%r_sr0");
            let s1 = emit_scattered_row(body, call.scatter, "%r_gr1", Some("%p_r1_ok"), "%r_sr1");
            body.emit(Line::scalar(Alu::AddU32, "%r_gc0", [vreg_op("%r_bcol"), vreg_op("%r_pr")]));
            if let Some(ep) = gmm_ep {
                if is_gated {
                    emit_fragment_gated_prepass(
                        body,
                        (req, spec.epilogue_scales, spec.round_pre_act, hooked.is_none()),
                        (0, eff_groups),
                        "%r_gc0",
                        b_col_ptr,
                        "L_HGSWSC",
                    );
                }
                let gmm_coalesced_acc = !is_gated
                    && !call.scatter
                    && req.accumulate
                    && matches!(req.output_dtype, GemmOutputDType::F32);
                let phase_a_acc = if gmm_coalesced_acc { None } else { acc_in_ptr };
                let single = hooked.as_ref().filter(|hook| hook.is_pure_single_output()
                    && !spec.epilogue_scales.has_input_scales() && (is_gated || phase_a_acc.is_none()));
                let needs_elem_ep = hooked.is_some()
                    || phase_a_acc.is_some()
                    || (!is_gated
                        && (!matches!(req.epilogue, GemmEpilogue::Plain)
                            || spec.epilogue_scales.has_input_scales()));
                let plain_acc_pair = phase_a_acc.filter(|_|
                    crate::codegen::gemm::epilogue::hopper_plain_acc_pair_eligible(
                        req,
                        is_gated,
                        hooked.is_some(),
                        spec.epilogue_scales,
                    ));
                let ep_groups = ep.cols / 8;
                body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_row", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_arow")]));
                for s in 0..ep.subtiles {
                    let g_start = s * ep_groups;
                    if let Some(acc) = plain_acc_pair {
                        crate::codegen::gemm::epilogue::emit_hopper_plain_acc_subtile(
                            body,
                            g_start,
                            ep_groups,
                            req.output_dtype,
                            spec.epilogue_scales.has_tensor_scale(),
                            acc,
                            (s0, s1),
                            "HGPA",
                        );
                    } else if let Some(hook) = single {
                        emit_hopper_pure_single_subtile(
                            body,
                            hook,
                            g_start,
                            ep_groups,
                            is_gated.then_some(eff_groups * 4),
                            (s0, s1),
                            "%r_gc0",
                            ("%r_M_out", "%r_ldo"),
                            req.accurate,
                        );
                    } else if needs_elem_ep {
                        for g in g_start..g_start + ep_groups {
                            emit_fragment_elem_quad(
                                body, (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                                (g * 4, eff_groups * 4, g * 8, true),
                                (s0, s1, "%r_gc0", "%r_ldo", "%r_M_out", "%r_ldo", Some("%r_g")),
                                (bias_ptr, res_ptr, phase_a_acc, b_col_ptr), &format!("L_HGV_{g}_"),
                                super::epilogue::keep_fragment_value,
                            );
                        }
                    }
                    emit_hopper_smem_coalesced_subtile_stores(
                        body,
                        ep,
                        s,
                        consumer_wgs,
                        req.output_dtype,
                        call.scatter,
                        HopperCoalescedStoreMode::Direct,
                        gmm_coalesced_acc.then_some("%rd_acc_in"),
                        "%rd_out",
                        "%r_bcol",
                        "%r_gend",
                        "%r_ldo",
                        "G",
                    );
                }
            } else {
                let col_lim = if is_gated { "%r_ldo" } else { "%r_N" };
                for g in 0..eff_groups {
                    emit_fragment_elem_quad(
                        body, (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                        (g * 4, eff_groups * 4, g * 8, false),
                        (s0, s1, "%r_gc0", col_lim, "%r_M_out", "%r_ldo", Some("%r_g")),
                        (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr), &format!("L_HGE_{g}_"),
                        |body, out, _, _, sreg, _| {
                            emit_epilogue_store_f32(body, out, req.output_dtype, "%rd_out", sreg, "%r_gcol", "%r_ldo");
                        },
                    );
                }
            }
        },
    );

    body.emit(Line::Label("L_CONS_DONE".into()));
    emit_gmm_unrouted_tail_fill(
        &mut body,
        req,
        active_ctas,
        128,
        consumer_threads,
        res_ptr,
        acc_in_ptr,
        hooked.as_ref(),
        call.scatter,
    );
    emit_pdl_consumer_exit(&mut body, req.uses_pdl, consumer_threads);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_rel", "%p_cwg1", "%p_m_ok", "%p_ev_vec", "%p_aux", "%p_a0", "%p_prod", "%p_gdone",
                "%p_empty", "%p_tdone", "%p_kdone", "%p_wait", "%p_held", "%p_wrap", "%p_r0_ok", "%p_r1_ok",
                "%p_col_ok", "%p_store", "%p_ps0", "%p_sig_zero", "%p_v", "%p_r_in", "%p_k_in",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2", "%b_stm0", "%b_stm1", "%b_stm2", "%b_stm3"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_tn",
                "%r_kt", "%r_tid", "%r_wg", "%r_cwg", "%r_cwg_a", "%r_cx", "%r_smem", "%r_t16",
                "%r_full_bars", "%r_empty_bars", "%r_g", "%r_gtile_base", "%r_gtile_end",
                "%r_my_tile", "%r_stage", "%r_astage", "%r_rem", "%r_par", "%r_epar", "%r_pbar",
                "%r_psbase", "%r_gstart",
                "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt", "%r_nt",
                "%r_arow", "%r_bcol", "%r_bcol_u", "%r_kidx", "%r_boff", "%r_hoff", "%r_fbar",
                "%r_sbase", "%r_bbase", "%r_kcoord", "%r_koff", "%r_off", "%r_lr", "%r_lc",
                "%r_src_row", "%r_dst", "%r_remk", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_twg", "%r_w4", "%r_ln",
                "%r_grp", "%r_lquad", "%r_pr", "%r_gr0", "%r_gr1", "%r_gc0", "%r_gcol", "%r_cvt",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
                "%r_ep_wg_base", "%r_ep_row", "%r_ep_col", "%r_ep_r0", "%r_ep_r1", "%r_stm_row",
                "%r_stm_base", "%r_stm_a", "%r_st0", "%r_st1", "%r_st2", "%r_ev_lrow", "%r_ev_row",
                "%r_ev_srow",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_w", "%rd_tmap_w1", "%rd_a", "%rd_off", "%rd_gath", "%rd_bias_all",
                "%rd_bias", "%rd_b_col_all", "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out",
                "%rd_smem", "%rd_da", "%rd_db", "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2",
                "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];
    if !staging.is_empty() {
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_w", "%rd_wg", "%rd_w1", "%rd_wg1", "%rd_w_stride"]));
    }
    extend_bank_group_registers(&mut reg_decls, bg);
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }
    if has_step_scales {
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_s", n_acc_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_rs0", "%f_rs1", "%f_cs"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_sfa", "%rd_sfb", "%rd_sfb_k"]),
            PtxRegDecl::named(PtxType::U32, &["%r_tmp"]),
            step_scale_registers(),
        ]);
    }
    if gmm_ep.is_some()
        && !is_gated
        && !call.scatter
        && req.accumulate
        && matches!(req.output_dtype, GemmOutputDType::F32)
    {
        reg_decls.extend([
            PtxRegDecl::named(PtxType::U64, &["%rd_acc_ptr"]),
            PtxRegDecl::named(
                PtxType::F32,
                &["%f_ep0", "%f_ep1", "%f_ep2", "%f_ep3", "%f_acc0", "%f_acc1", "%f_acc2", "%f_acc3"],
            ),
        ]);
    }
    let reg_decls = staging.with_registers(reg_decls);

    Ok(block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(1), None), Some("smem_pool".into()),
        reg_decls, crate::codegen::sync_check::checked(body, &rings),
    ))
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` MoE grouped GEMM (`gmm`), supporting 3D TMA
/// `W` (and 2D TMA ungathered `A`) on `sm_120a` and dual-path `cp.async.cg`/scalar everywhere.
/// A grouped Hopper consumer's step of blockwise FP8 (`StepScales1x128`) added into its sums: each accumulator of the
/// step (Table 139: rows `g` and `g + 8` of its warp's 16, columns `2t`, `2t + 1` of each 8) times its row's scale
/// of the step (`sfa[k][row]`, a gathered row's its source row's) and its column's (`sfb[group][k][col]`, a bank's
/// group its matrix's, `bank_group`; a gated pair's up half at `ldo` past its gate's), into `%f_s*`; rows past the
/// group, gathered rows past the source's (a table's -1 or `M_src`, whose A the copies zero) and columns past N add
/// nothing. `tiled`: the column scales one each 128 columns (`step_scale_row`).
fn emit_promote_step(
    body: &mut ins::PtxBody,
    n_groups: u32,
    (is_gated, has_gather, bg, tiled): (bool, bool, BankGroup, bool),
) {
    emit_hopper_step_scale_promote(
        body,
        n_groups,
        StepPromoteMode::Gmm { tiled, is_gated, has_gather, gw_reg: bank_group(bg) },
        |body| {
            body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_twg"), imm(5)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_twg"), imm(31)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_pr", [vreg_op("%r_ln"), imm(3)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_pr"), imm(1)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_arow")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_w4"), imm(16), vreg_op("%r_gr0")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_grp")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gc0", [vreg_op("%r_bcol"), vreg_op("%r_pr")]));
        },
        "%r_gc0",
    );
}

fn build_gmm_mma_sync(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> PtxKernel {
    let (bg, gw) = call.bank_group_reg();
    let (req, hooks, hooked) = (spec.req, call.hooks, call.hooks.epilogue());
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let (a_read, b_read) = call.gmm_staged_reads(req, gw);
    let is_gated = req.epilogue.is_gated_packed();
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let (blk_shift, blk_size, scale_vec, unit_byte) = if matches!(req.dtype, MmaDType::NvFp4) {
        (4u32, 16u32, 4u32, 0x38u8)
    } else if matches!(req.dtype, MmaDType::MxFp4) {
        (5u32, 32u32, 2u32, 0x7Fu8)
    } else {
        (5u32, 32u32, 1u32, 0x7Fu8)
    };
    let fast_u32_scales = true;
    // Blockwise FP8 (`StepScales1x128`, a stage one 128-deep step): the stage's products summed apart (`%f_p*`),
    // then added into the accumulators times their rows' and columns' scales (`emit_promote_mma_sync_step`).
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let a_uses_tma = plan.uses_tma && !has_gather;
    let w_uses_tma = plan.b_uses_tma;
    // An N-minor B whose stage `ldmatrix.trans` reads as it lies (`NMinorB`): copied row by row, not transposed.
    let n_minor = NMinorB::planned(req, plan, spec.b_kn, b_read.is_some());
    // A warpgroup of its own copies the operands with `cp.async` (`plan::copies_beside`), streaming a CTA's tiles
    // through the ring without draining it between them; the other multiplies.
    let ws_cp = !w_uses_tma && plan.threads_per_block == 256;
    let copy_threads = if ws_cp { 128 } else { plan.threads_per_block };
    // The barriers' operations as the family has them: Ampere/Ada's `mbarrier` waits by test and arrives without a
    // scope (its `cp.async` writes are the generic proxy's); Blackwell's consumer parts by `try_wait.acquire`.
    let scope = if ws_cp { ins::Scope::Plain } else { ins::Scope::Cta };
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    // An operand read through its program lies in its stage as its copy (`plan::gemm_stages`), B's after A's.
    let a_region = a_read.map_or(a_bytes, |read| copy_bytes(read.stored.raw(), tile_m, tile_k).unwrap_or(a_bytes));
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes_w = if w_uses_tma {
        tma_atom_bytes(req.dtype, plan.swizzle, tile_k)
    } else {
        row_bytes
    };
    let atom_bytes_a = if a_uses_tma { atom_bytes_w } else { row_bytes };
    let swizzle_w = if w_uses_tma { plan.swizzle } else { SwizzleMode::None };
    let swizzle_a = if a_uses_tma { plan.swizzle } else { SwizzleMode::None };
    let a_row_swz = if !a_uses_tma && a_read.is_none() {
        mma_sync_row_swizzle(row_bytes)
    } else {
        (StageLayout::Rows, 0)
    };
    let w_row_swz = if !w_uses_tma && b_read.is_none() && !spec.b_kn {
        mma_sync_row_swizzle(row_bytes)
    } else {
        (StageLayout::Rows, 0)
    };
    let tx_bytes = if a_uses_tma { a_bytes + b_bytes } else { b_bytes };
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bar_off = stage_stride * stages;
    let threads_per_block = plan.threads_per_block;
    let active_ctas = plan.active_ctas;

    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let subtiles_per_atom_a = (atom_bytes_a / k_sub_stride_bytes.max(1)).max(1);
    let subtiles_per_atom_w = (atom_bytes_w / k_sub_stride_bytes.max(1)).max(1);
    let a_swz_atom_bytes = tile_m * atom_bytes_a;
    let b_swz_atom_bytes = tile_n * atom_bytes_w;
    let m_atoms = ((tile_m / 2) / 16).max(1);
    let n_atoms = ((tile_n / 2) / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m = (tile_m / 2).max(16);
    let warp_n = (tile_n / 2).max(8);
    let warp_m_bytes = warp_m * atom_bytes_a;
    let warp_n_bytes = warp_n * atom_bytes_w;

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(440));
    let mut rings = Vec::new();
    emit_group_inputs(&mut body, spec, call, a_uses_tma, w_uses_tma);
    if !w_uses_tma {
        // Its matrices a W's rows apart as they lie, read through a program or not (a bank's alike).
        let w_row = match hooks.b {
            Some(read) => {
                read.emit_row_bytes(&mut body, "%r_K", "%r_sg_tmp");
                "%r_sg_tmp"
            }
            None => "%r_kbytes",
        };
        // A group's matrix: B's rows, or a part's where B lies in two (`b_parts`).
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_w_stride", [vreg_op(b_rows(spec.b_parts)), vreg_op(w_row)]));
    }
    emit_gmm_tile_and_smem_setup(&mut body, tile_n, tile_k);
    body.emit(Line::scalar(Alu::AddU32, "%r_bars", [vreg_op("%r_smem"), imm(bar_off as u64)]));
    if w_uses_tma || ws_cp {
        let ebar_off = bar_off + stages * 8;
        // TMA's, and two of each thread that copies (gathered rows beside TMA, or every operand's): for its copies,
        // and for what it wrote itself.
        let full_arrivals: u32 = if ws_cp { 2 * copy_threads } else if a_uses_tma { 1 } else { 1 + 2 * 64 };
        body.emit(Line::scalar(Alu::AddU32, "%r_ebars", [vreg_op("%r_smem"), imm(ebar_off as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
        for s in 0..stages {
            let off = s * 8;
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_bars"), offset: (off) as i64 }, arrivals: imm(full_arrivals as u64) }));
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_ebars"), offset: off as i64 }, arrivals: imm(1) }));
        }
        body.emit(Line::Label("L_MBAR_DONE".into()));
        if !ws_cp {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.emit(Line::scalar(Alu::MovB32, "%r_sfa", [ins::Operand::Imm(ins::Imm::Hex(unit_sf as u64))]));
        body.emit(Line::scalar(Alu::MovB32, "%r_sfb", [ins::Operand::Imm(ins::Imm::Hex(unit_sf as u64))]));
    }

    body.emit(Line::scalar(Alu::ShrU32, "%r_w", [vreg_op("%r_tid"), imm(5)]));
    if w_uses_tma || ws_cp {
        // Warp-specialized grouped GEMM: warps 0..3 run `ldmatrix` + `mma.sync` + epilogue; on `sm_120a` warp 4 lane 0
        // continuously prefetches TMA stages across group/tile boundaries (with warps 6..7 staging gathered `A` via
        // `cp.async.mbarrier.arrive.noinc` when needed), elsewhere warps 4..7 copy every stage that way.
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_prod", [vreg_op("%r_w"), imm(4)]));
        body.emit(Line::guarded("%p_prod", false, Typed::Bra { target: if ws_cp { "L_CP_PROD" } else { "L_SM120_PROD" }.into() }));
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_wmi", [vreg_op("%r_w"), imm(1)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_wni", [vreg_op("%r_w"), imm(1)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wm", [vreg_op("%r_wmi"), imm(warp_m_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wn", [vreg_op("%r_wni"), imm(warp_n_bytes as u64)]));
    if let Some(n_minor) = n_minor {
        n_minor.emit_lanes(&mut body, "%r_wni");
    }
    super::epilogue::emit_matrix_byte_offsets(&mut body, [atom_bytes_a, atom_bytes_w]);

    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };
    let a_tile = a_read.map(|read| ReadTile::of(read.stored, tile_k, 0));
    let b_tile = b_read.map(|read| ReadTile::of(read.stored, tile_k, a_region));
    let a_row_src = if has_gather {
        TileRowSource::Gathered { base_row: "%r_arow", row_lim: "%r_gend", gather_ptr: "%rd_gath", m_src: "%r_M_src" }
    } else {
        TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_gend" }
    };
    let b_row_src = if is_gated {
        let up = (spec.b_parts == 2).then_some("%rd_wg1");
        TileRowSource::SwigluHalves { base_out_col: "%r_bcol", ldo: "%r_ldo", up, warp_n }
    } else {
        TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }
    };
    let dbl_a = !has_step_scales
        && !is_block_scaled_in
        && a_read.is_none()
        && b_read.is_none()
        && m_atoms <= 2
        && n_atoms >= 2
        && k_subtiles >= 2;
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_atoms = if is_gated { n_atoms / 2 } else { n_atoms };
    let ws_ring = WsRing {
        stages,
        stride: stage_stride,
        full: "%r_bars",
        empty: "%r_ebars",
        scope,
        cluster_peer: None,
        turns: None,
    };
    let mut issue_stage = |body: &mut ins::PtxBody, pk: &str, psbase: &str, _pbar: &str, itag: &str| {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(pk), imm(row_bytes as u64)]));
        if let (Some(read), Some(tile)) = (a_read, a_tile) {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(pk), imm(tile_k as u64)]));
            emit_issue_read_tile(
                body, read.stored, tile, tile_m, copy_threads, psbase, "%rd_a",
                ("%r_K", "%r_kcoord"), a_row_src, &format!("GA_{itag}"),
            );
        } else {
            emit_stage_rowmajor_tile_to_smem(
                body, req.dtype, tile_m, tile_k, copy_threads, psbase, 0,
                "%rd_a", "%r_kbytes", "%r_koff", a_row_src, a_row_swz.0, &format!("GA_{itag}"),
            );
        }
        if let Some(n_minor) = n_minor {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(pk), imm(tile_k as u64)]));
            n_minor.emit_copy(
                body, req.dtype, tile_k, copy_threads, (psbase, a_region), "%rd_wg", ("%r_N", "%r_bcol"),
                ("%r_K", "%r_kcoord"), &format!("GB_{itag}"),
            );
        } else if spec.b_kn {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(pk), imm(tile_k as u64)]));
            emit_stage_kn_b_tile_to_smem(
                body, req.dtype, tile_n, tile_k, copy_threads, psbase, a_region,
                "%rd_wg", b_rows(spec.b_parts), "%r_K", "%r_kcoord", b_row_src, false, &format!("GB_{itag}"),
            );
        } else if let (Some(read), Some(tile)) = (b_read, b_tile) {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(pk), imm(tile_k as u64)]));
            emit_issue_read_tile(
                body, read.stored, tile, tile_n, copy_threads, psbase, "%rd_wg",
                ("%r_K", "%r_kcoord"), b_row_src, &format!("GB_{itag}"),
            );
        } else {
            emit_stage_rowmajor_tile_to_smem(
                body, req.dtype, tile_n, tile_k, copy_threads, psbase, a_region,
                "%rd_wg", "%r_kbytes", "%r_koff", b_row_src, w_row_swz.0, &format!("GB_{itag}"),
            );
        }
    };

    emit_gmm_group_tile_walk(
        &mut body,
        ("MC", "L_CONS_DONE"),
        (tile_m, out_tile_n, plan.grid_block_n, active_ctas),
        bg,
        true,
        |body| {
            if !w_uses_tma {
                emit_gmm_group_strided_ptr(body, gw, "%rd_w_stride", "%rd_w", "%rd_wg");
                if spec.b_parts == 2 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_wg1", [vreg_op("%rd_w1"), vreg_op("%rd_ep_off")]));
                }
            }
            if req.epilogue.has_bias() {
                emit_gmm_group_f32_row_ptr(body, gw, "%r_N", "%rd_bias_all", "%rd_bias");
            }
            if spec.epilogue_scales.has_b_column_scales {
                emit_gmm_group_f32_row_ptr(body, gw, "%r_N", "%rd_b_col_all", "%rd_b_col_s");
            }
            if is_block_scaled_in {
                body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(blk_shift as u64)]));
                if spec.input_tiled_scales || call.b_tiled_scales {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_N"), imm(127)]));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_tmp"), imm(7)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_sb_k", [vreg_op("%r_kblks"), imm(3)]));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_sb_k", [vreg_op("%r_sb_k"), imm(2)]));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_tmp"), vreg_op("%r_sb_k")]));
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(9)]));
                } else {
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_N"), vreg_op("%r_kblks")]));
                }
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(&gw)]));
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_sfb", [vreg_op("%rd_sfb_all"), vreg_op("%rd_ep_off")]));
            }
        },
        |body| {
            for fi in 0..n_acc_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            let emit_compute_stage = |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
                if a_read.is_some() || b_read.is_some() {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(kidx), imm(tile_k as u64)]));
                }
                if has_step_scales {
                    for fi in 0..n_acc_regs {
                        body.emit(Line::scalar(Alu::MovF32, &format!("%f_p{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    }
                }
                if is_block_scaled_in {
                    body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_lquad", [vreg_op("%r_ln"), imm(3)]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_a_lane_hi", [vreg_op("%r_lquad"), imm(3)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_a_lane_hi", [vreg_op("%r_a_lane_hi"), imm(8)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_rbase", [vreg_op("%r_wmi"), imm(warp_m as u64), vreg_op("%r_grp")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_rbase", [vreg_op("%r_arow"), vreg_op("%r_rbase")]));
                    let warp_out_n_s = if is_gated { warp_n / 2 } else { warp_n };
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase_tile", [vreg_op("%r_wni"), imm(warp_out_n_s as u64), vreg_op("%r_bcol")]));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(blk_shift as u64)]));
                }
                if dbl_a {
                    let load_a = |body: &mut ins::PtxBody, ks: u32, mi: u32, slot: u32| {
                        let a_in = mi * 16 * atom_bytes_a + (ks % subtiles_per_atom_a) * k_sub_stride_bytes;
                        let a_atom_off = (ks / subtiles_per_atom_a) * a_swz_atom_bytes;
                        crate::codegen::gemm::epilogue::emit_mma_sync_load_a_x4(
                            body, req.dtype, sbase, "%r_swz_r", (a_uses_tma, swizzle_a, a_row_swz), (a_in, a_atom_off), slot,
                        );
                    };
                    let use_gmm_b_x4 = n_minor.is_none()
                        && atom_bytes_a == atom_bytes_w
                        && n_atoms >= 2
                        && n_atoms.is_multiple_of(2);
                    if use_gmm_b_x4 {
                        let load_b_x4 = |body: &mut ins::PtxBody, ks: u32, p: u32, fb: [&str; 4]| {
                            let b_atom_idx = ks / subtiles_per_atom_w;
                            let b_sub = (ks % subtiles_per_atom_w) * k_sub_stride_bytes;
                            let b_atom_off = a_region + b_atom_idx * b_swz_atom_bytes;
                            let b_in = p * 16 * atom_bytes_w + b_sub;
                            crate::codegen::gemm::epilogue::emit_mma_sync_load_b_x4(
                                body, req.dtype, sbase, "%r_swz_r", (w_uses_tma, swizzle_w, w_row_swz), (b_in, b_atom_off), fb,
                            );
                        };
                        crate::codegen::gemm::epilogue::emit_mma_sync_dbl_k_subtiles_x4(
                            body, req.dtype, (m_atoms, n_atoms, k_subtiles, true), load_a, load_b_x4,
                        );
                    } else {
                        let load_b = |body: &mut ins::PtxBody, ks: u32, ni: u32, fb: [&str; 2]| {
                            let b_atom_idx = ks / subtiles_per_atom_w;
                            let b_sub = (ks % subtiles_per_atom_w) * k_sub_stride_bytes;
                            let b_atom_off = a_region + b_atom_idx * b_swz_atom_bytes;
                            if let Some(n_minor) = n_minor {
                                n_minor.emit_fragment(body, (sbase, a_region), (ks, ni), fb);
                            } else {
                                let b_in = ni * 8 * atom_bytes_w + b_sub;
                                crate::codegen::gemm::epilogue::emit_mma_sync_load_b_x2(
                                    body, sbase, "%r_swz_r", (w_uses_tma, swizzle_w, w_row_swz), (b_in, b_atom_off), fb,
                                );
                            }
                            if req.dtype == MmaDType::Tf32 {
                                crate::codegen::cute::mma::emit_tf32_nearest(body, &fb);
                            }
                        };
                        crate::codegen::gemm::epilogue::emit_mma_sync_dbl_k_subtiles(
                            body, req.dtype, (m_atoms, n_atoms, k_subtiles), load_a, load_b,
                        );
                    }
                    return;
                }
                let m_blk = m_atoms.min(4);
                for ks in 0..k_subtiles {
                    if is_block_scaled_in {
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_kblk", [vreg_op(kidx), imm((tile_k / blk_size) as u64)]));
                        let ks_blks = ks * scale_vec;
                        if ks_blks > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_kblk", [vreg_op("%r_kblk"), imm(ks_blks as u64)]));
                        }
                    }
                    let a_atom_idx = ks / subtiles_per_atom_a;
                    let a_sub = (ks % subtiles_per_atom_a) * k_sub_stride_bytes;
                    let a_atom_off = a_atom_idx * a_swz_atom_bytes;
                    let b_atom_idx = ks / subtiles_per_atom_w;
                    let b_sub = (ks % subtiles_per_atom_w) * k_sub_stride_bytes;
                    let b_atom_off = a_region + b_atom_idx * b_swz_atom_bytes;
                    let mut mi0 = 0u32;
                    while mi0 < m_atoms {
                        let mi1 = (mi0 + m_blk).min(m_atoms);
                        for mi in mi0..mi1 {
                            let slot = mi - mi0;
                            let fa_regs = reg_quad("%r_fa", slot * 4);
                            let sfa_reg = format!("%r_sfab{slot}");
                            if is_block_scaled_in {
                                body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
                                body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_a_lane_hi")]));
                                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_gend")]));
                                let (sfa_row, sfa_pred) = if has_gather {
                                    body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [imm(0)]));
                                    body.emit(Line::scalar(Alu::AndPred, "%p_sfa_ok", [vreg_op("%p_r0_ok"), vreg_op("%p_r0_ok")]));
                                    body.emit(Line::guarded("%p_sfa_ok", true, Typed::Bra { target: format!("L_GSG_{ks}_{mi}") }));
                                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_gr0"), imm(4)]));
                                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_gath"), vreg_op("%rd_ep_off")]));
                                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_kb_ok", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
                                    body.emit(Line::scalar(Alu::AndPred, "%p_sfa_ok", [vreg_op("%p_sfa_ok"), vreg_op("%p_kb_ok")]));
                                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_kb_ok", [vreg_op("%r_src_row"), vreg_op("%r_M_src")]));
                                    body.emit(Line::scalar(Alu::AndPred, "%p_sfa_ok", [vreg_op("%p_sfa_ok"), vreg_op("%p_kb_ok")]));
                                    body.emit(Line::Label(format!("L_GSG_{ks}_{mi}")));
                                    ("%r_src_row", "%p_sfa_ok")
                                } else {
                                    ("%r_gr0", "%p_r0_ok")
                                };
                                emit_load_block_scale_word(
                                    body, "%rd_sfa", sfa_row, sfa_pred, "%r_kblk", "%r_kblks", None,
                                    scale_vec, fast_u32_scales, spec.input_tiled_scales, unit_byte,
                                    &sfa_reg, &format!("gsa_{ks}_{mi}"),
                                );
                            }
                            if let (Some(read), Some(tile)) = (a_read, a_tile) {
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_fr_first", [vreg_op("%r_wmi"), imm(warp_m as u64), imm((mi * 16) as u64)]));
                                let refs = [fa_regs[0].as_str(), fa_regs[1].as_str(), fa_regs[2].as_str(), fa_regs[3].as_str()];
                                emit_read_fragment(
                                    body, read, tile, req.dtype, Fragment::A, (sbase, "%r_fr_first"), ks * mk,
                                    ("%r_K", "%r_kcoord"), a_row_src, &refs,
                                );
                            } else {
                                let a_in = mi * 16 * atom_bytes_a + a_sub;
                                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_wm"), vreg_op("%r_la")]));
                                if a_in > 0 {
                                    body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_in as u64)]));
                                }
                                emit_mma_sync_row_swizzle(body, "%r_aaddr", "%r_swz_r", a_uses_tma, swizzle_a, a_row_swz);
                                if a_atom_off > 0 {
                                    body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_atom_off as u64)]));
                                }
                                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), vreg_op(sbase)]));
                                cute::emit_ldmatrix(
                                    body,
                                    CopyAtom::LdMatrix { matrices: 4, transpose: false },
                                    &[fa_regs[0].as_str(), fa_regs[1].as_str(), fa_regs[2].as_str(), fa_regs[3].as_str()],
                                    "%r_aaddr",
                                );
                            }
                            if req.dtype == MmaDType::Tf32 {
                                let refs = [fa_regs[0].as_str(), fa_regs[1].as_str(), fa_regs[2].as_str(), fa_regs[3].as_str()];
                                crate::codegen::cute::mma::emit_tf32_nearest(body, &refs);
                            }
                        }
                        for ni in 0..n_atoms {
                            if is_block_scaled_in {
                                super::epilogue::scale_column(body, ni, n_atoms, is_gated);
                                emit_load_block_scale_word(
                                    body, "%rd_sfb", "%r_gcol", "%p_col_ok", "%r_kblk", "%r_kblks", None,
                                    scale_vec, fast_u32_scales, spec.input_tiled_scales || call.b_tiled_scales,
                                    unit_byte, "%r_sfb", &format!("gsb_{ks}_{mi0}_{ni}"),
                                );
                            }
                            if let Some(n_minor) = n_minor {
                                n_minor.emit_fragment(body, (sbase, a_region), (ks, ni), ["%r_fb0", "%r_fb1"]);
                            } else if let (Some(read), Some(tile)) = (b_read, b_tile) {
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_fr_first", [vreg_op("%r_wni"), imm(warp_n as u64), imm((ni * 8) as u64)]));
                                emit_read_fragment(
                                    body, read, tile, req.dtype, Fragment::B, (sbase, "%r_fr_first"), ks * mk,
                                    ("%r_K", "%r_kcoord"), b_row_src, &["%r_fb0", "%r_fb1"],
                                );
                            } else {
                                let b_in = ni * 8 * atom_bytes_w + b_sub;
                                crate::codegen::gemm::epilogue::emit_mma_sync_load_b_x2(
                                    body, sbase, "%r_swz_r", (w_uses_tma, swizzle_w, w_row_swz), (b_in, b_atom_off), ["%r_fb0", "%r_fb1"],
                                );
                            }
                            if req.dtype == MmaDType::Tf32 {
                                crate::codegen::cute::mma::emit_tf32_nearest(body, &["%r_fb0", "%r_fb1"]);
                            }
                            for mi in mi0..mi1 {
                                let acc = if has_step_scales { "%f_p" } else { "%f" };
                                emit_mma_sync_quad(
                                    body, req.dtype, acc, (mi * n_atoms + ni) * 4, mi - mi0, ["%r_fb0", "%r_fb1"], is_block_scaled_in,
                                );
                            }
                        }
                        mi0 = mi1;
                    }
                }
                if has_step_scales {
                    emit_promote_mma_sync_step(
                        body, kidx, (m_atoms, n_atoms), (warp_m, if is_gated { warp_n / 2 } else { warp_n }), is_gated,
                        (has_gather, bg, spec.input_tiled_scales),
                    );
                }
            };
            if w_uses_tma || ws_cp {
                rings.push(ws_ring.consume(body, !ws_cp, emit_compute_stage));
            } else {
                rings.push(Ring::Pipelined(emit_pipelined_mma_sync_k_loop(
                    body,
                    stages,
                    stage_stride,
                    ("%r_kt", hooks.packed_depth(req).map(|_| req.k.div_ceil(tile_k))),
                    "GM",
                    &mut issue_stage,
                    emit_compute_stage,
                )));
            }

            body.emit(Line::Label("L_EPILOGUE".into()));
            body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_pr", [vreg_op("%r_ln"), imm(3)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_pr"), imm(1)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_rbase", [vreg_op("%r_wmi"), imm(warp_m as u64), vreg_op("%r_grp")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_rbase", [vreg_op("%r_arow"), vreg_op("%r_rbase")]));
            let warp_out_n = if is_gated { warp_n / 2 } else { warp_n };
            body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase", [vreg_op("%r_wni"), imm(warp_out_n as u64), vreg_op("%r_pr")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_bcol"), vreg_op("%r_cbase")]));
            let col_lim = if is_gated { "%r_ldo" } else { "%r_N" };
            for mi in 0..m_atoms {
                body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_gend")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_gend")]));
                let s0 = emit_scattered_row(body, call.scatter, "%r_gr0", Some("%p_r0_ok"), "%r_sr0");
                let s1 = emit_scattered_row(body, call.scatter, "%r_gr1", Some("%p_r1_ok"), "%r_sr1");
                for ni in 0..eff_atoms {
                    emit_fragment_elem_quad(
                        body, (req, spec.epilogue_scales, spec.round_pre_act, hooked.as_ref()),
                        ((mi * n_atoms + ni) * 4, eff_atoms * 4, ni * 8, false),
                        (s0, s1, "%r_cbase", col_lim, "%r_M_out", "%r_ldo", Some("%r_g")),
                        (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr), &format!("L_GM_{mi}_{ni}_"),
                        |body, out, _, _, sreg, _| {
                            emit_epilogue_store_f32(body, out, req.output_dtype, "%rd_out", sreg, "%r_gcol", "%r_ldo");
                        },
                    );
                }
            }
        },
    );

    body.emit(Line::Label("L_CONS_DONE".into()));
    emit_gmm_unrouted_tail_fill(
        &mut body,
        req,
        active_ctas,
        0,
        128,
        res_ptr,
        acc_in_ptr,
        hooked.as_ref(),
        call.scatter,
    );
    if ws_cp {
        body.emit(Line::instruction(Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::Label("L_CP_PROD".into()));
        body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(128)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
        emit_gmm_group_tile_walk(
            &mut body,
            ("CP", "L_EXIT"),
            (tile_m, out_tile_n, plan.grid_block_n, active_ctas),
            bg,
            false,
            |body| {
                emit_gmm_group_strided_ptr(body, gw, "%rd_w_stride", "%rd_w", "%rd_wg");
                if spec.b_parts == 2 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_wg1", [vreg_op("%rd_w1"), vreg_op("%rd_ep_off")]));
                }
            },
            |body| {
                let copy = |body: &mut ins::PtxBody, kidx: &str, psbase: &str, pbar: &str| issue_stage(body, kidx, psbase, pbar, "CP");
                rings.push(ws_ring.produce(body, ("CP", "L_CPK_LOOP", "L_CPT_NEXT"), Arrival::Copies { proxied: false }, copy));
            },
        );
    }
    if w_uses_tma {
        body.emit(Line::instruction(Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::Label("L_SM120_PROD".into()));
        if !a_uses_tma {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_aux", [vreg_op("%r_tid"), imm(192)]));
            body.emit(Line::guarded("%p_aux", false, Typed::Bra { target: "L_SM120_AUX".into() }));
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_p0", [vreg_op("%r_w"), imm(4)]));
        body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::instruction(Typed::ElectSync { dst: None, pred: "%p_p0".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::guarded("%p_p0", true, Typed::Bra { target: "L_EXIT".into() }));
        emit_gmm_group_tile_walk(
            &mut body,
            ("P", "L_EXIT"),
            (tile_m, out_tile_n, plan.grid_block_n, active_ctas),
            bg,
            false,
            |_| {},
            |body| {
                let tma_k_step = if req.dtype.is_block_scaled_fp4() { tile_k / 2 } else { tile_k };
                let load_tma = |body: &mut ins::PtxBody, kidx: &str, psbase: &str, pbar: &str| {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_kcoord", [vreg_op(kidx), imm(tma_k_step as u64)]));
                    emit_local_gmm_tma_atoms(
                        body, req.dtype, plan.swizzle, (tile_m, tile_n, tile_k), (a_uses_tma, w_uses_tma),
                        psbase, gw, spec.b_parts, pbar, a_region, if is_gated { 4 } else { 0 }, None,
                    );
                };
                rings.push(ws_ring.produce(body, ("P", "L_PK_LOOP", "L_PT_NEXT"), Arrival::Transactions(tx_bytes), load_tma));
            },
        );
        if !a_uses_tma {
            body.emit(Line::Label("L_SM120_AUX".into()));
            body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(192)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
            emit_gmm_group_tile_walk(
                &mut body,
                ("A", "L_EXIT"),
                (tile_m, 0, plan.grid_block_n, active_ctas),
                bg,
                false,
                |_| {},
                |body| {
                    let gathered = |body: &mut ins::PtxBody, kidx: &str, psbase: &str, _pbar: &str| {
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(kidx), imm(row_bytes as u64)]));
                        emit_stage_rowmajor_tile_to_smem(
                            body, req.dtype, tile_m, tile_k, 64, psbase, 0,
                            "%rd_a", "%r_kbytes", "%r_koff",
                            TileRowSource::Gathered {
                                base_row: "%r_arow", row_lim: "%r_gend", gather_ptr: "%rd_gath", m_src: "%r_M_src",
                            },
                            a_row_swz.0, "GMA",
                        );
                    };
                    rings.push(ws_ring.produce(body, ("A", "L_AK_LOOP", "L_AT_NEXT"), Arrival::Copies { proxied: false }, gathered));
                },
            );
        }
    }

    body.emit(Line::Label("L_EXIT".into()));
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_prod", "%p_p0", "%p_aux", "%p_gdone", "%p_empty", "%p_tdone",
                "%p_kdone", "%p_wait", "%p_wrap", "%p_pref", "%p_v", "%p_r_in", "%p_k_in",
                "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store", "%p_sig_zero", "%p_ps0",
                "%p_kb_ok", "%p_sfa_ok", "%p_tf_nan",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::bank(
            PtxType::B32,
            "%r_fa",
            if dbl_a { 16 } else { (m_atoms.min(4) * 4).max(4) },
        ),
        PtxRegDecl::bank(PtxType::B32, "%r_sfab", m_atoms.clamp(1, 4)),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fb0", "%r_fb1", "%r_fb2", "%r_fb3", "%r_fb4", "%r_fb5", "%r_fb6", "%r_fb7",
                "%r_sfa", "%r_sfb", "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_tn",
                "%r_kt", "%r_tid", "%r_cx", "%r_smem", "%r_t16", "%r_bars", "%r_ebars", "%r_w",
                "%r_wmi", "%r_wni", "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb", "%r_g",
                "%r_gtile_base", "%r_gtile_end", "%r_my_tile", "%r_stage", "%r_par", "%r_epar",
                "%r_pstage", "%r_pk", "%r_plim", "%r_psbase", "%r_pbar", "%r_gstart",
                "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt", "%r_nt",
                "%r_arow", "%r_bcol", "%r_bcol_u", "%r_bcol_g1", "%r_bcol_u1", "%r_kidx",
                "%r_sbase", "%r_bbase", "%r_boff", "%r_fbar", "%r_kcoord", "%r_koff", "%r_off",
                "%r_lr", "%r_lc", "%r_src_row", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr",
                "%r_swz_r", "%r_ln", "%r_grp", "%r_lquad", "%r_pr", "%r_a_lane_hi", "%r_rbase",
                "%r_cbase_tile", "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol", "%r_cvt", "%r_kblks",
                "%r_kblk", "%r_sb_acc", "%r_sb_k", "%r_sb_u", "%r_tmp", "%r_ps0", "%r_ps1",
                "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_w", "%rd_a", "%rd_w", "%rd_wg", "%rd_off", "%rd_sfa",
                // B's second part (`b_parts`): its map, its address, a group's matrix of it.
                "%rd_tmap_w1", "%rd_w1", "%rd_wg1",
                "%rd_sfb_all", "%rd_sfb", "%rd_gath", "%rd_bias_all", "%rd_bias", "%rd_b_col_all",
                "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_w_stride",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2",
                "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];
    if has_step_scales {
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_p", n_acc_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_rs0", "%f_rs1", "%f_cs0", "%f_cs1"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_sfb_k"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_m_ok"]),
            step_scale_registers(),
        ]);
    }
    extend_bank_group_registers(&mut reg_decls, bg);
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }
    if a_read.is_some() || b_read.is_some() {
        reg_decls = with_tile_read_registers(reg_decls);
    }
    if n_minor.is_some() {
        reg_decls.push(NMinorB::registers());
    }

    block_kernel(
        kernel_name, params, [threads_per_block, 1, 1],
        (Some(1), None), Some("smem_pool".into()),
        reg_decls, crate::codegen::sync_check::checked(body, &rings),
    )
}

/// A grouped `mma.sync` stage of blockwise FP8 (`StepScales1x128`, one 128-deep step a stage) added into its sums:
/// each partial (`%f_p*`, the m16n8 fragment: rows `g`, `g + 8` of each 16, columns `2t`, `2t + 1` of each 8) times
/// its row's scale of the step (`sfa[k][row]`, a gathered row's its source row's) and its column's
/// (`sfb[group][k][col]`, a bank's group its matrix's, `bank_group`; a gated pair's up half at `ldo` past its
/// gate's), into `%f*`; rows past the group, gathered rows past the source's (a table's -1 or `M_src`, whose A the
/// copies zero) and columns past N add nothing. `tiled`: the column scales one each 128 columns (`step_scale_row`).
fn emit_promote_mma_sync_step(
    body: &mut ins::PtxBody,
    kidx: &str,
    (m_atoms, n_atoms): (u32, u32),
    (warp_m, warp_out_n): (u32, u32),
    is_gated: bool,
    (has_gather, bg, tiled): (bool, BankGroup, bool),
) {
    body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lquad", [vreg_op("%r_ln"), imm(3)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_rbase", [vreg_op("%r_wmi"), imm(warp_m as u64), vreg_op("%r_grp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_rbase", [vreg_op("%r_arow"), vreg_op("%r_rbase")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase_tile", [vreg_op("%r_wni"), imm(warp_out_n as u64), vreg_op("%r_bcol")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_lquad"), imm(1)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_cbase_tile", [vreg_op("%r_cbase_tile"), vreg_op("%r_tmp")]));
    // The step's row of each matrix's column scales: `sfb[group][k]`, `N` long, a bank's group its matrix's.
    body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op(&bank_group(bg)), vreg_op("%r_kt"), vreg_op(&kidx)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_tmp"), vreg_op(&step_scale_row(tiled))]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sfb_k", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
    let hoist_tiled_b_scale = tiled && !is_gated && 128u32.is_multiple_of(n_atoms * 8);
    if hoist_tiled_b_scale {
        body.emit(Line::scalar(Alu::MovF32, "%f_cs0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_cbase_tile"), vreg_op("%r_N")]));
        body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: "L_PM_HOIST_DONE".into() }));
        let col = emit_step_scale_column(body, "%r_cbase_tile", true);
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&col), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb_k"), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_cs0".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::Label("L_PM_HOIST_DONE".into()));
    }
    let half = n_atoms / 2;
    for mi in 0..m_atoms {
        for (half_row, scale) in [(0, "%f_rs0"), (8, "%f_rs1")] {
            let label = format!("L_PM_R{mi}_{half_row}");
            body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16 + half_row) as u64)]));
            body.emit(Line::scalar(Alu::MovF32, scale, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op("%r_gr0"), vreg_op("%r_gend")]));
            body.emit(Line::guarded("%p_m_ok", true, Typed::Bra { target: label.to_string() }));
            body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [vreg_op("%r_gr0")]));
            if has_gather {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_gr0"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_gath"), vreg_op("%rd_ep_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op("%r_src_row"), vreg_op("%r_M_src")]));
                body.emit(Line::guarded("%p_m_ok", true, Typed::Bra { target: label.to_string() }));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(kidx), vreg_op("%r_M_src")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_src_row")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfa"), vreg_op("%rd_ep_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![scale.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::Label(label.to_string()));
        }
        if hoist_tiled_b_scale {
            body.emit(Line::scalar(Alu::MulF32, "%f_rs0", [vreg_op("%f_rs0"), vreg_op("%f_cs0")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_rs1", [vreg_op("%f_rs1"), vreg_op("%f_cs0")]));
        }
        for ni in 0..n_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            if hoist_tiled_b_scale {
                for (offset, row_scale) in [(0, "%f_rs0"), (1, "%f_rs0"), (2, "%f_rs1"), (3, "%f_rs1")] {
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fb + offset), [vreg_op(&format!("%f_p{}", fb + offset)), vreg_op(&row_scale), vreg_op(&format!("%f{}", fb + offset))]));
                }
                continue;
            }
            let (column, up) = if is_gated && ni >= half { ((ni - half) * 8, true) } else { (ni * 8, false) };
            for (pair, scale) in [(0, "%f_cs0"), (1, "%f_cs1")] {
                let label = format!("L_PM_C{mi}_{ni}_{pair}");
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase_tile"), imm((column + pair) as u64)]));
                if up {
                    body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                }
                body.emit(Line::scalar(Alu::MovF32, scale, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_N")]));
                body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: label.to_string() }));
                let col = emit_step_scale_column(body, "%r_gcol", tiled);
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&col), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb_k"), vreg_op("%rd_ep_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![scale.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                body.emit(Line::Label(label.to_string()));
            }
            for (offset, row_scale, col_scale) in [(0, "%f_rs0", "%f_cs0"), (1, "%f_rs0", "%f_cs1"), (2, "%f_rs1", "%f_cs0"), (3, "%f_rs1", "%f_cs1")] {
                body.emit(Line::scalar(Alu::MulF32, "%f_ep_tmp", [vreg_op(&format!("%f_p{}", fb + offset)), vreg_op(&row_scale)]));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f{}", fb + offset), [vreg_op("%f_ep_tmp"), vreg_op(&col_scale), vreg_op(&format!("%f{}", fb + offset))]));
            }
        }
    }
}

/// Skinny `BLOCK_M=16` valid-route weight-only OCP MXFP8 (`mxfp8_w`) / NVFP4 (`nvfp4_w`) grouped
/// GEMM across ALL NVIDIA GPU families (`sm_80`..`sm_120a`): reads K-major packed weight codes +
/// untiled block scales via multi-stage overlapped `cp.async.cg`, decodes straight into
/// `mma.sync.aligned.m16n8k16` B-fragment registers with zero 128-row padding waste, supports
/// `gather`, `first` bank offset, `scatter`, `bias`, `residual`, `accumulate`,
/// `SwigluPacked` / `GegluPacked` + `round_pre_act`, `epilogue_scales`, and unrouted tail zero-fill.
fn build_gmm_weight_only(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> PtxKernel {
    let (bg, gw) = call.bank_group_reg();
    let (hooks, req) = (call.hooks, spec.req);
    let hooked = hooks.epilogue();
    let is_nvfp4 = matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4);
    let supports_fp8 = facts.supports_fp8;
    // BF16 activations decode two E2M1 weights per single `fma.rn.bf16x2`:
    // - On Blackwell (`facts.supports_fp4`), hardware `cvt.rn.f16x2.e2m1x2` + `2^112` scale lift
    //   is bit-exact with no epilogue rescale.
    // - On earlier families, bit-shifted nibbles with `scale * 2^118` (`448 * 2^118 < 2^127`)
    //   decode to `e2m1 * scale * 2^-8` and the epilogue restores `* 2^8` once per accumulator.
    let use_bf16x2_fma = is_nvfp4 && matches!(req.dtype, MmaDType::Bf16);
    let use_hw_e2m1 = use_bf16x2_fma && facts.supports_fp4;
    let nvfp4_scale_lift = if use_hw_e2m1 { 0x77800000 } else { 0x7A800000 };
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let tile_m = plan.tile_m; // 16, 32, or 64
    let tile_n = plan.tile_n; // 32, 64, or 128
    let tile_k = plan.tile_k; // 32 or 64
    let (warps_m, warps_n, threads_per_block) = super::plan::weight_only_warps(tile_m, tile_n);
    debug_assert_eq!(threads_per_block, plan.threads_per_block);
    let warp_m = tile_m / warps_m; // 16 or 32
    let m_atoms = warp_m / 16; // 1 or 2
    let warp_n = tile_n / warps_n; // 8, 16, or 32
    let n_atoms = warp_n / 8; // 1, 2, or 4
    let n_acc_regs = m_atoms * n_atoms * 4;
    let ctas_per_sm =
        super::plan::weight_only_cta_occupancy(facts, plan.smem_bytes, threads_per_block);
    let k_subtiles = tile_k / 16; // 2 or 4
    // The weights' codes and the depths a scale covers (`weight_only_codes`), as the plan budgets their stages.
    let (code_bits, block) = weight_only_codes(req.scale_mode);
    let k_grps = tile_k / block; // 1, 2, or 4
    let pack_scales_u32 = is_nvfp4 && k_grps == 4;
    let hoist_nvfp4_scales = pack_scales_u32 && use_bf16x2_fma && supports_fp8 && n_atoms <= 4;
    let hoist_mxfp8_scales = !is_nvfp4 && k_grps == 2;
    let kg_shift = k_grps.trailing_zeros();
    let kg_mask = k_grps - 1;
    let a_row_bytes = tile_k * 2;
    let w_row_tile_bytes = tile_k * code_bits / 8;
    let (a_bytes, w_smem_row_bytes, w_codes_bytes, scale_slot_stride, _w_scales_slot_bytes) =
        super::plan::weight_only_stage_layout(req.scale_mode, tile_m, tile_n, tile_k);
    let async_scale_bytes: u32 = if is_nvfp4 && scale_slot_stride == 16 {
        16
    } else if !is_nvfp4 && scale_slot_stride == 8 {
        8
    } else {
        0
    };
    let async_scales = async_scale_bytes > 0;
    let async_scale_shift = if async_scales { async_scale_bytes.trailing_zeros() } else { 0 };
    let w_scales_raw_bytes = tile_n * k_grps;
    let scale_iters = w_scales_raw_bytes.div_ceil(threads_per_block);
    let default_scale_byte: u32 = if is_nvfp4 { 0 } else { 127 };
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let gather_smem_off = stages * stage_stride;
    debug_assert!(!has_gather || gather_smem_off + tile_m * 4 <= plan.smem_bytes);
    // Keep `stages >= 3` (single-barrier `S-1` ring) stage-local in `psbase` so every stage owns a
    // disjoint SMEM slice without writing stage-2 scales into stage-0's scale buffer.
    let reuse_scales_4 = async_scales && stages == 2;
    let pack_op = Alu::pack_16x2(req.dtype == MmaDType::Bf16);

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(512));
    let mut rings = Vec::new();
    emit_group_inputs(&mut body, spec, call, false, false);
    if is_nvfp4 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_wkbytes", [vreg_op("%r_K"), imm(1)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(4)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_wkbytes", [vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(5)]));
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_w_stride", [vreg_op("%r_N"), vreg_op("%r_wkbytes")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf_stride", [vreg_op("%r_N"), vreg_op("%r_kblks")]));
    emit_gmm_tile_and_smem_setup(&mut body, tile_n, tile_k);

    // `warps_m × warps_n` warp grid; precompute `ldmatrix.x4` A-lane address and `m16n8k16` B coords.
    body.emit(Line::scalar(Alu::ShrU32, "%r_w", [vreg_op("%r_tid"), imm(5)]));
    if warps_m == 2 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_wm", [vreg_op("%r_w"), imm(2)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_wn_idx", [vreg_op("%r_w"), imm(3)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_wm_off", [vreg_op("%r_wm"), imm(warp_m as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_wm", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_wn_idx", [vreg_op("%r_w")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_wm_off", [imm(0)]));
    }
    body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_pr_half", [vreg_op("%r_ln"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_pr_half"), imm(1)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wn", [vreg_op("%r_wn_idx"), imm(warp_n as u64)]));
    let a_layout = StageLayout::swizzled(a_row_bytes);
    body.emit(Line::scalar(Alu::AndB32, "%r_l0", [vreg_op("%r_ln"), imm(15)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_l1", [vreg_op("%r_ln"), imm(16)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_la", [vreg_op("%r_l0"), imm(a_row_bytes as u64), vreg_op("%r_l1")]));
    if warps_m == 2 {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_la", [vreg_op("%r_wm_off"), imm(a_row_bytes as u64), vreg_op("%r_la")]));
    }
    match a_layout {
        StageLayout::Swizzled { row_shl, byte_mask } => {
            body.emit(Line::scalar(Alu::ShlB32, "%r_l1", [vreg_op("%r_l0"), imm(row_shl as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_l1", [vreg_op("%r_l1"), imm(byte_mask as u64)]));
        }
        _ => body.emit(Line::scalar(Alu::MovU32, "%r_l1", [imm(0)])),
    }
    if async_scales {
        // 8B `cp.async.ca` async scale staging is legal whenever `k_blks` and `sfb_all` are 8-byte
        // aligned (`K % 128 == 0` for NVFP4; `K % 256 == 0` for MXFP8).
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_kblks"), imm(7)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_sc16", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_sfb_all")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(7)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_sc16", [vreg_op("%p_sc16"), vreg_op("%p_v")]));
    }
    if use_bf16x2_fma {
        // `-0.0` in both BF16 halves preserves signed zero on `fma.rn.bf16x2`.
        body.emit(Line::scalar(Alu::MovB32, "%b_pz", [ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
    }

    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    emit_gmm_group_tile_walk(
        &mut body,
        ("W", "L_EXIT"),
        (tile_m, out_tile_n, 0, plan.active_ctas),
        bg,
        true,
        |body| {
            emit_gmm_group_strided_ptr(body, gw, "%rd_w_stride", "%rd_w", "%rd_wg");
            emit_gmm_group_strided_ptr(body, gw, "%rd_sf_stride", "%rd_sfb_all", "%rd_sfb");
            if req.epilogue.has_bias() {
                emit_gmm_group_f32_row_ptr(body, gw, "%r_N", "%rd_bias_all", "%rd_bias");
            }
            if spec.epilogue_scales.has_b_column_scales {
                emit_gmm_group_f32_row_ptr(body, gw, "%r_N", "%rd_b_col_all", "%rd_b_col_s");
            }
        },
        |body| {
            if warps_m == 2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_wm_arow", [vreg_op("%r_arow"), vreg_op("%r_wm_off")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_m0", [vreg_op("%r_wm_arow"), vreg_op("%r_gend")]));
                body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_gend"), vreg_op("%r_wm_arow")]));
                body.emit(Line::scalar(Alu::SetpGtU32, "%p_m1", [vreg_op("%r_tmp"), imm(16)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_m1", [vreg_op("%p_m0"), vreg_op("%p_m1")]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_wm_arow", [vreg_op("%r_arow")]));
                if m_atoms == 2 {
                    body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_gend"), vreg_op("%r_arow")]));
                    body.emit(Line::scalar(Alu::SetpGtU32, "%p_m1", [vreg_op("%r_tmp"), imm(16)]));
                }
            }
            for fi in 0..n_acc_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }

            if has_gather {
                // Cache all `tile_m` resolved gather row indices once per tile in the SMEM trailer.
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tid"), imm(tile_m as u64)]));
                body.emit(Line::guarded("%p_v", true, Typed::Bra { target: "L_GATH_CACHE_DONE".into() }));
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_arow"), vreg_op("%r_tid")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_lr"), vreg_op("%r_gend")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_gath"), vreg_op("%rd_ep_off")]));
                body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
                body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), vreg_op("%r_M_src")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_src_row", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF)), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_tid"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_smem")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_src_row")], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (gather_smem_off) as i64 } }));
                body.emit(Line::Label("L_GATH_CACHE_DONE".into()));
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            }

            rings.push(Ring::Pipelined(emit_pipelined_mma_sync_k_loop(
                body,
        stages,
        stage_stride,
        ("%r_kt", None),
        "WM",
        |body, pk, psbase, _pbar, itag| {
            // 1. Stage `A[16, tile_k]` (`Bf16`/`F16`) via 16B `cp.async.cg`.
            body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(pk), imm(a_row_bytes as u64)]));
            let a_src = if has_gather {
                TileRowSource::GatheredCached { smem_base: "%r_smem", smem_off: gather_smem_off }
            } else {
                TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_gend" }
            };
            emit_stage_rowmajor_tile_to_smem(
                body,
                req.dtype,
                tile_m,
                tile_k,
                threads_per_block,
                psbase,
                0,
                "%rd_a",
                "%r_kbytes",
                "%r_koff",
                a_src,
                a_layout,
                &format!("WMA_{itag}"),
            );
            // 2. Stage `W_codes[tile_n, w_row_tile_bytes]` (`u8`) via 16B `cp.async.cg`.
            body.emit(Line::scalar(Alu::MulLoU32, "%r_koff", [vreg_op(pk), imm(w_row_tile_bytes as u64)]));
            let b_src = if is_gated {
                TileRowSource::SwigluHalves { base_out_col: "%r_bcol", ldo: "%r_ldo", up: None, warp_n }
            } else {
                TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_N" }
            };
            if w_smem_row_bytes != w_row_tile_bytes {
                // Padded 48B NVFP4 weight rows: 2x 16B `cp.async.cg` per row (`tile_n * 2 <= threads_per_block`),
                // zero loop and zero SMEM bank conflicts on `ld.shared.u8`.
                let total_vecs = tile_n * 2;
                let need_w_guard = total_vecs < threads_per_block;
                if need_w_guard {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tid"), imm(total_vecs as u64)]));
                    body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_WMW_{itag}") }));
                }
                body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_tid"), imm(1)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_tid"), imm(1)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_koff"), vreg_op("%r_lc")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_tmp"), vreg_op("%r_wkbytes")]));
                emit_resolve_tile_row_for_read(body, b_src, "%r_lr", false);
                body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op("%r_wkbytes"), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::MinU32, "%r_remk", [vreg_op("%r_remk"), imm(16)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_remk"), imm(0), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [vreg_op("%r_tmp"), imm(0), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op("%r_wkbytes")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_wg"), vreg_op("%rd_ep_off")]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_tid"), imm(1)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_dst", [vreg_op("%r_lr"), imm(w_smem_row_bytes as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_lc")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(a_bytes as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op(&psbase)]));
                cute::emit_cp_async(body, CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_dst", "%rd_ep_ptr", Some("%r_remk"));
                if need_w_guard {
                    body.emit(Line::Label(format!("L_WMW_{itag}")));
                }
            } else {
                emit_stage_rowmajor_tile_to_smem(
                    body,
                    MmaDType::F8E4M3,
                    tile_n,
                    w_row_tile_bytes,
                    threads_per_block,
                    psbase,
                    a_bytes,
                    "%rd_wg",
                    "%r_wkbytes",
                    "%r_koff",
                    b_src,
                    StageLayout::Rows,
                    &format!("WMW_{itag}"),
                );
            }
            // 3. Stage `W_scales`: 8B `cp.async.ca` when 8B-aligned (`%p_sc16`: every 2 K-steps for NVFP4,
            //    every 4 K-steps for MXFP8), else byte-wise fallback.
            if async_scales {
                body.emit(Line::guarded("%p_sc16", true, Typed::Bra { target: format!("L_WMS_SLOW_{itag}") }));
                if reuse_scales_4 {
                    let skip_mask = if is_nvfp4 { 1 } else { 3 };
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(pk), imm(skip_mask as u64)]));
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
                    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_WMS_DONE_{itag}") }));
                }
                let need_s_guard = tile_n < threads_per_block;
                if need_s_guard {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tid"), imm(tile_n as u64)]));
                    body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_WMS_DONE_{itag}") }));
                }
                body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_tid")]));
                let align_mask = if is_nvfp4 { 0xfffffffe } else { 0xfffffffc };
                body.emit(Line::scalar(Alu::AndB32, "%r_kblk", [vreg_op(pk), ins::Operand::Imm(ins::Imm::Hex(align_mask))]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_kblk", [vreg_op("%r_kblk"), imm(kg_shift as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kblk"), vreg_op("%r_kblks")]));
                emit_resolve_tile_row_for_read(body, b_src, "%r_lr", false);
                body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [imm(8), imm(0), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_kblk", [vreg_op("%r_kblk"), imm(0), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op("%r_kblks")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_kblk")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
                if reuse_scales_4 {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op(pk), imm(2)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_dst", [vreg_op("%r_tmp"), imm(stage_stride as u64), vreg_op("%r_smem")]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tid"), imm(async_scale_shift as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                    if is_nvfp4 {
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(pk), imm(2)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((a_bytes + w_codes_bytes) as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_tid"), imm(async_scale_shift as u64)]));
                    if is_nvfp4 {
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(pk), imm(2)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((a_bytes + w_codes_bytes) as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op(&psbase)]));
                }
                cute::emit_cp_async(body, CopyAtom::CpAsync { bytes: 8, cache_global: false }, "%r_dst", "%rd_ep_ptr", Some("%r_remk"));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_WMS_DONE_{itag}") }));
                body.emit(Line::Label(format!("L_WMS_SLOW_{itag}")));
            }
            for si in 0..scale_iters {
                let s_off = si * threads_per_block;
                if s_off == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_off", [vreg_op("%r_tid")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_tid"), imm(s_off as u64)]));
                }
                let need_guard = w_scales_raw_bytes < (si + 1) * threads_per_block;
                if need_guard {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_off"), imm(w_scales_raw_bytes as u64)]));
                    body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_WMS_{itag}_{si}") }));
                }
                if k_grps > 1 {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_off"), imm(kg_shift as u64)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_off"), imm(kg_mask as u64)]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_kblk", [vreg_op(pk), imm(kg_shift as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_kblk", [vreg_op("%r_kblk"), vreg_op("%r_lc")]));
                } else {
                    body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_off")]));
                    body.emit(Line::scalar(Alu::MovU32, "%r_kblk", [vreg_op(pk)]));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kblk"), vreg_op("%r_kblks")]));
                emit_resolve_tile_row_for_read(body, b_src, "%r_lr", false);
                body.emit(Line::scalar(Alu::MovU32, "%r_cvt", [imm(default_scale_byte as u64)]));
                body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_WMST_{itag}_{si}") }));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op("%r_kblks")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_kblk")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_cvt".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                body.emit(Line::Label(format!("L_WMST_{itag}_{si}")));
                if async_scales {
                    // Place slow-path bytes into the same `[row * async_scale_bytes + (pk & 3) * k_grps + lc]` slot.
                    if reuse_scales_4 {
                        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op(pk), imm(2)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_dst", [vreg_op("%r_tmp"), imm(stage_stride as u64), vreg_op("%r_smem")]));
                        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_off"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(async_scale_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(pk), imm(3)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_lc")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((a_bytes + w_codes_bytes) as u64)]));
                    } else {
                        body.emit(Line::scalar(Alu::ShrU32, "%r_dst", [vreg_op("%r_off"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_dst"), imm(async_scale_shift as u64)]));
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(pk), imm(3)]));
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_lc")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((a_bytes + w_codes_bytes) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op(&psbase)]));
                    }
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(psbase), imm((a_bytes + w_codes_bytes).into())]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_off")]));
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![vreg_op("%r_cvt")], addr: ins::Addr::from("%r_dst") }));
                if need_guard {
                    body.emit(Line::Label(format!("L_WMS_{itag}_{si}")));
                }
            }
            if async_scales {
                body.emit(Line::Label(format!("L_WMS_DONE_{itag}")));
            }
        },
        |body, kidx, sbase| {
            if warps_m == 2 {
                body.emit(Line::guarded("%p_m0", true, Typed::Bra { target: "L_WM_CONSUME_DONE".into() }));
            }
            // Hoist packed scale loads (+ decode) outside `ks` for both NVFP4 (`k_grps=4`) and MXFP8 (`k_grps=2`).
            if reuse_scales_4 {
                body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op(kidx), imm(2)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_baddr", [vreg_op("%r_tmp"), imm(stage_stride as u64), vreg_op("%r_smem")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(kidx), imm(3)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(kg_shift as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_baddr"), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm((a_bytes + w_codes_bytes) as u64)]));
            } else if async_scales {
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(kidx), imm(3)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(kg_shift as u64)]));
            }
            if pack_scales_u32 {
                for ni in 0..n_atoms {
                    body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_wn"), vreg_op("%r_grp")]));
                    if ni > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_brow"), imm((ni * 8) as u64)]));
                    }
                    if reuse_scales_4 {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(4)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_tmp")]));
                    } else if async_scales {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(4)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_tmp")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm((a_bytes + w_codes_bytes) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                    } else {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm((a_bytes + w_codes_bytes) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                    }
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec![format!("%r_ws_pack{ni}").into()], addr: ins::Addr::from("%r_baddr") }));
                    if hoist_nvfp4_scales {
                        // Decode all 4 E4M3 scales for this `(ni)` row using 2 packed `cvt.rn.f16x2.e4m3x2` ops,
                        // raised by `2^112` (HW `e2m1x2`) or `2^118` (SW bit-shift) for single-FMA decode.
                        let ps_base = ni * 4;
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_ws_pack{ni}").into() }));
                        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h0")]));
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h2".into()], src: "%b_qf16x2".into() }));
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h0")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(nvfp4_scale_lift))]));
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%b_ps_h{ps_base}"), [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h2")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(nvfp4_scale_lift))]));
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%b_ps_h{}", ps_base + 1), [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h1")]));
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h2".into()], src: "%b_qf16x2".into() }));
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h0")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(nvfp4_scale_lift))]));
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%b_ps_h{}", ps_base + 2), [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h2")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(nvfp4_scale_lift))]));
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%b_ps_h{}", ps_base + 3), [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                    }
                    body.emit(Line::scalar(Alu::MulLoU32, &format!("%r_wbaddr{ni}"), [vreg_op("%r_brow"), imm(w_smem_row_bytes as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, &format!("%r_wbaddr{ni}"), [vreg_op(&format!("%r_wbaddr{ni}")), vreg_op("%r_pr_half")]));
                    body.emit(Line::scalar(Alu::AddU32, &format!("%r_wbaddr{ni}"), [vreg_op(&format!("%r_wbaddr{ni}")), imm(a_bytes as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, &format!("%r_wbaddr{ni}"), [vreg_op(&format!("%r_wbaddr{ni}")), vreg_op(sbase)]));
                }
            } else if hoist_mxfp8_scales {
                // Load both UE8M0 scale bytes per row with one `ld.shared.u16` and decode once for both subtiles.
                for ni in 0..n_atoms {
                    body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_wn"), vreg_op("%r_grp")]));
                    if ni > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_brow"), imm((ni * 8) as u64)]));
                    }
                    if reuse_scales_4 {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(async_scale_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_tmp")]));
                    } else if async_scales {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(async_scale_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_tmp")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm((a_bytes + w_codes_bytes) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                    } else {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(kg_shift as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm((a_bytes + w_codes_bytes) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                    }
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U16, dst: vec!["%uh0".into()], addr: ins::Addr::from("%r_baddr") }));
                    body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_wb", [vreg_op("%r_cvt"), imm(255)]));
                    emit_ue8m0_byte_to_f32(body, "%r_wb", &format!("%f_mx_sc{}", ni * 2));
                    body.emit(Line::scalar(Alu::ShrU32, "%r_wb", [vreg_op("%r_cvt"), imm(8)]));
                    emit_ue8m0_byte_to_f32(body, "%r_wb", &format!("%f_mx_sc{}", ni * 2 + 1));
                }
            }
            for ks in 0..k_subtiles {
                let a_sub_off = ks * 32;
                for mi in 0..m_atoms {
                    if m_atoms == 2 && mi == 1 {
                        body.emit(Line::guarded("%p_m1", true, Typed::Bra { target: format!("L_WM_LMA1_{ks}") }));
                    }
                    let mi_off = mi * 16 * a_row_bytes + a_sub_off;
                    if mi_off > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_la"), imm(mi_off as u64)]));
                    } else {
                        body.emit(Line::scalar(Alu::MovU32, "%r_aaddr", [vreg_op("%r_la")]));
                    }
                    body.emit(Line::scalar(Alu::XorB32, "%r_aaddr", [vreg_op("%r_aaddr"), vreg_op("%r_l1")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op(sbase), vreg_op("%r_aaddr")]));
                    let fa_regs = reg_quad("%r_fa", mi * 4);
                    cute::emit_ldmatrix(
                        body,
                        CopyAtom::LdMatrix { matrices: 4, transpose: false },
                        &[fa_regs[0].as_str(), fa_regs[1].as_str(), fa_regs[2].as_str(), fa_regs[3].as_str()],
                        "%r_aaddr",
                    );
                    if m_atoms == 2 && mi == 1 {
                        body.emit(Line::Label(format!("L_WM_LMA1_{ks}")));
                    }
                }
                let kg = if is_nvfp4 { ks } else { ks / 2 };
                for ni in 0..n_atoms {
                    if !hoist_nvfp4_scales && !hoist_mxfp8_scales {
                        body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_wn"), vreg_op("%r_grp")]));
                        if ni > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_brow"), imm((ni * 8) as u64)]));
                        }
                        // Load single block scale byte for `(row_in_tile, kg)` -> `%f_sc`.
                        if pack_scales_u32 {
                            if kg == 0 {
                                body.emit(Line::scalar(Alu::AndB32, "%r_wb", [vreg_op(&format!("%r_ws_pack{ni}")), imm(255)]));
                            } else {
                                body.emit(Line::scalar(Alu::ShrU32, "%r_wb", [vreg_op(&format!("%r_ws_pack{ni}")), imm((kg * 8) as u64)]));
                                if kg < 3 {
                                    body.emit(Line::scalar(Alu::AndB32, "%r_wb", [vreg_op("%r_wb"), imm(255)]));
                                }
                            }
                        } else {
                            if k_grps > 1 {
                                body.emit(Line::scalar(Alu::ShlB32, "%r_baddr", [vreg_op("%r_brow"), imm(kg_shift as u64)]));
                                if kg > 0 {
                                    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(kg as u64)]));
                                }
                            } else {
                                body.emit(Line::scalar(Alu::MovU32, "%r_baddr", [vreg_op("%r_brow")]));
                            }
                            body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm((a_bytes + w_codes_bytes) as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_wb".into()], addr: ins::Addr::from("%r_baddr") }));
                        }
                    } else if hoist_mxfp8_scales {
                        body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_wn"), vreg_op("%r_grp")]));
                        if ni > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_brow", [vreg_op("%r_brow"), imm((ni * 8) as u64)]));
                        }
                    }
                    if is_nvfp4 {
                        let ps_reg = if hoist_nvfp4_scales {
                            format!("%b_ps_h{}", ni * 4 + ks)
                        } else {
                            if supports_fp8 {
                                body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_wb")]));
                                body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%uh0")]));
                                body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h0")]));
                                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf16x2".into() }));
                                body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h0")]));
                            } else {
                                emit_e4m3_byte_to_f32(body, "%r_wb", "%f_sc");
                            }
                            if use_bf16x2_fma {
                                body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(nvfp4_scale_lift))]));
                                body.emit(Line::scalar(Alu::CvtBf16x2F32, "%b_ps", [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                            }
                            "%b_ps".to_string()
                        };
                        // Decode 4 E2M1 nibbles (`k = ks*16 + pr..+1` at `+0`, `+8..+9` at `+4`) -> `(%r_fb0, %r_fb1)`.
                        let wb_base = if pack_scales_u32 {
                            format!("%r_wbaddr{ni}")
                        } else {
                            body.emit(Line::scalar(Alu::MulLoU32, "%r_baddr", [vreg_op("%r_brow"), imm(w_smem_row_bytes as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_pr_half")]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(a_bytes as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                            "%r_baddr".to_string()
                        };
                        for (byte_off, fb_reg) in [(ks * 8, "%r_fb0"), (ks * 8 + 4, "%r_fb1")] {
                            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::U8, (wb_base.as_str(), byte_off), &["%r_wb"])));
                            if use_hw_e2m1 {
                                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%b8_0".into(), "%b8_1".into(), "%b8_2".into(), "%b8_3".into()], src: "%r_wb".into() }));
                                super::weight_only::emit_nvfp4_hw_bf16x2_pair(body, "%b8_0", &ps_reg, fb_reg);
                            } else if use_bf16x2_fma {
                                body.emit(Line::scalar(Alu::AndB32, "%b_pa", [vreg_op("%r_wb"), imm(15)]));
                                body.emit(Line::scalar(Alu::ShlB32, "%b_pb", [vreg_op("%r_wb"), imm(12)]));
                                body.emit(Line::scalar(Alu::AndB32, "%b_pb", [vreg_op("%b_pb"), ins::Operand::Imm(ins::Imm::Hex(0x000F0000))]));
                                body.emit(Line::scalar(Alu::OrB32, "%b_pa", [vreg_op("%b_pa"), vreg_op("%b_pb")]));
                                body.emit(Line::scalar(Alu::ShlB32, "%b_pb", [vreg_op("%b_pa"), imm(12)]));
                                body.emit(Line::scalar(Alu::AndB32, "%b_pb", [vreg_op("%b_pb"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
                                body.emit(Line::scalar(Alu::ShlB32, "%b_pa", [vreg_op("%b_pa"), imm(6)]));
                                body.emit(Line::scalar(Alu::AndB32, "%b_pa", [vreg_op("%b_pa"), ins::Operand::Imm(ins::Imm::Hex(0x01C001C0))]));
                                body.emit(Line::scalar(Alu::OrB32, "%b_pa", [vreg_op("%b_pa"), vreg_op("%b_pb")]));
                                body.emit(Line::scalar(Alu::FmaBf16x2, fb_reg, [vreg_op("%b_pa"), vreg_op(&ps_reg), vreg_op("%b_pz")]));
                            } else {
                                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_wb"), imm(15)]));
                                emit_e2m1_nib_to_f32(body, "%r_tmp", "%f_w0");
                                body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_wb"), imm(4)]));
                                emit_e2m1_nib_to_f32(body, "%r_tmp", "%f_w1");
                                body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op("%f_w0"), vreg_op("%f_sc")]));
                                body.emit(Line::scalar(Alu::MulF32, "%f_w1", [vreg_op("%f_w1"), vreg_op("%f_sc")]));
                                body.emit(Line::scalar(pack_op, fb_reg, [vreg_op("%f_w1"), vreg_op("%f_w0")]));
                            }
                        }
                    } else {
                        let mx_sc = if hoist_mxfp8_scales {
                            format!("%f_mx_sc{}", ni * 2 + kg)
                        } else {
                            emit_ue8m0_byte_to_f32(body, "%r_wb", "%f_sc");
                            "%f_sc".to_string()
                        };
                        // Decode 4 E4M3 weights (`k = ks*16 + pr..+1` and `+8..+9`) -> `(%r_fb0, %r_fb1)`.
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_baddr", [vreg_op("%r_brow"), imm(tile_k as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_pr")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm((a_bytes + ks * 16) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op(sbase)]));
                        for (byte_off, fb_reg) in [(0u32, "%r_fb0"), (8u32, "%r_fb1")] {
                            if supports_fp8 {
                                if byte_off == 0 {
                                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr::from("%r_baddr") }));
                                } else {
                                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr { base: vreg_op("%r_baddr"), offset: byte_off as i64 } }));
                                }
                                body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf16x2", [vreg_op("%h0")]));
                                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf16x2".into() }));
                                body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
                                body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h1")]));
                            } else {
                                if byte_off == 0 {
                                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_wb".into()], addr: ins::Addr::from("%r_baddr") }));
                                } else {
                                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_wb".into()], addr: ins::Addr { base: vreg_op("%r_baddr"), offset: byte_off as i64 } }));
                                }
                                emit_e4m3_byte_to_f32(body, "%r_wb", "%f_w0");
                                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_wb".into()], addr: ins::Addr { base: vreg_op("%r_baddr"), offset: (byte_off + 1) as i64 } }));
                                emit_e4m3_byte_to_f32(body, "%r_wb", "%f_w1");
                            }
                            body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op("%f_w0"), vreg_op(&mx_sc)]));
                            body.emit(Line::scalar(Alu::MulF32, "%f_w1", [vreg_op("%f_w1"), vreg_op(&mx_sc)]));
                            body.emit(Line::scalar(pack_op, fb_reg, [vreg_op("%f_w1"), vreg_op("%f_w0")]));
                        }
                    }

                    for mi in 0..m_atoms {
                        if m_atoms == 2 && mi == 1 {
                            body.emit(Line::guarded("%p_m1", true, Typed::Bra { target: format!("L_WM_MMA1_{ks}_{ni}") }));
                        }
                        emit_mma_sync_quad(
                            body, req.dtype, "%f", (mi * n_atoms + ni) * 4, mi, ["%r_fb0", "%r_fb1"], false,
                        );
                        if m_atoms == 2 && mi == 1 {
                            body.emit(Line::Label(format!("L_WM_MMA1_{ks}_{ni}")));
                        }
                    }
                }
            }
            if warps_m == 2 {
                body.emit(Line::Label("L_WM_CONSUME_DONE".into()));
            }
        },
    )));

            // Ragged-bounded epilogue (`row < gend && col < ldo`).
            let warp_out_n = if is_gated { warp_n / 2 } else { warp_n };
            body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase", [vreg_op("%r_wn_idx"), imm(warp_out_n as u64), vreg_op("%r_pr")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_bcol"), vreg_op("%r_cbase")]));
            if warps_m == 2 {
                body.emit(Line::guarded("%p_m0", true, Typed::Bra { target: "L_WME_SKIP_WM".into() }));
            }
            for mi in 0..m_atoms {
                if m_atoms == 2 && mi == 1 {
                    body.emit(Line::guarded("%p_m1", true, Typed::Bra { target: "L_WME_SKIP_M1".into() }));
                }
                if mi == 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_wm_arow"), vreg_op("%r_grp")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_wm_arow"), imm((mi * 16) as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_grp")]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_gend")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_gend")]));
                let s0 = emit_scattered_row(body, call.scatter, "%r_gr0", Some("%p_r0_ok"), "%r_sr0");
                let s1 = emit_scattered_row(body, call.scatter, "%r_gr1", Some("%p_r1_ok"), "%r_sr1");
                if is_gated {
                    let base = mi * n_atoms * 4;
                    for sub in 0..4u32 {
                        let gr = format!("%f{}", base + sub);
                        let ur = format!("%f{}", base + 4 + sub);
                        let (r_reg, s_reg) = if sub < 2 { ("%r_gr0", s0) } else { ("%r_gr1", s1) };
                        let r_ok = if sub < 2 { "%p_r0_ok" } else { "%p_r1_ok" };
                        let coff = sub & 1;
                        body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm(coff as u64)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(r_ok), vreg_op("%p_col_ok")]));
                        body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_WME_G_{mi}_{sub}") }));
                        if use_bf16x2_fma && !use_hw_e2m1 {
                            body.emit(Line::scalar(Alu::MulF32, &gr, [vreg_op(&gr), ins::Operand::Imm(ins::Imm::F32(0x43800000))]));
                            body.emit(Line::scalar(Alu::MulF32, &ur, [vreg_op(&ur), ins::Operand::Imm(ins::Imm::F32(0x43800000))]));
                        }
                        emit_apply_gated_input_scales_f32(
                            body, &gr, &ur, "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                        );
                        let element = Element { row: r_reg, col: "%r_gcol", stored: s_reg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                        let out = epilogue_element(
                            body, req, spec.round_pre_act, hooked.as_ref(), &[gr.as_str(), ur.as_str()], element, None, None, None, None,
                        );
                        emit_epilogue_store_f32(body, &out, req.output_dtype, "%rd_out", s_reg, "%r_gcol", "%r_ldo");
                        body.emit(Line::Label(format!("L_WME_G_{mi}_{sub}")));
                    }
                } else {
                    for ni in 0..n_atoms {
                        let fb = (mi * n_atoms + ni) * 4;
                        for sub in 0..4u32 {
                            let reg = format!("%f{}", fb + sub);
                            let (r_reg, s_reg) = if sub < 2 { ("%r_gr0", s0) } else { ("%r_gr1", s1) };
                            let r_ok = if sub < 2 { "%p_r0_ok" } else { "%p_r1_ok" };
                            let coff = ni * 8 + (sub & 1);
                            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm(coff as u64)]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                            body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op(r_ok), vreg_op("%p_col_ok")]));
                            body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_WME_{mi}_{ni}_{sub}") }));
                            if use_bf16x2_fma && !use_hw_e2m1 {
                                body.emit(Line::scalar(Alu::MulF32, &reg, [vreg_op(&reg), ins::Operand::Imm(ins::Imm::F32(0x43800000))]));
                            }
                            emit_apply_epilogue_input_scales_f32(
                                body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                            );
                            let element =
                                Element { row: r_reg, col: "%r_gcol", stored: s_reg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                            let out = epilogue_element(
                                body, req, spec.round_pre_act, hooked.as_ref(), &[reg.as_str()], element, None, bias_ptr, res_ptr,
                                acc_in_ptr,
                            );
                            emit_epilogue_store_f32(body, &out, req.output_dtype, "%rd_out", s_reg, "%r_gcol", "%r_ldo");
                            body.emit(Line::Label(format!("L_WME_{mi}_{ni}_{sub}")));
                        }
                    }
                }
                if m_atoms == 2 && mi == 1 {
                    body.emit(Line::Label("L_WME_SKIP_M1".into()));
                }
            }
            if warps_m == 2 {
                body.emit(Line::Label("L_WME_SKIP_WM".into()));
            }
        },
    );

    body.emit(Line::Label("L_EXIT".into()));
    emit_gmm_unrouted_tail_fill(
        &mut body, req, plan.active_ctas, 0, threads_per_block, res_ptr, acc_in_ptr, hooked.as_ref(), call.scatter,
    );
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_gdone", "%p_empty", "%p_tdone", "%p_kdone", "%p_wrap", "%p_pref", "%p_v",
                "%p_r_in", "%p_k_in", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_store",
                "%p_sig_zero", "%p_ps0", "%p_n0", "%p_m0", "%p_m1", "%p_sc16",
            ],
        ),
        PtxRegDecl::named(PtxType::B8, &["%b8_0", "%b8_1", "%b8_2", "%b8_3"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2"]),
        PtxRegDecl::bank(PtxType::B32, "%r_fa", m_atoms * 4),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fb0", "%r_fb1", "%b_qf16x2",
                "%b_pa", "%b_pb", "%b_ps", "%b_pz", "%b_h", "%b_sgn", "%b_mag", "%b_t",
            ],
        ),
        PtxRegDecl::bank(PtxType::U32, "%r_ws_pack", n_atoms),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_wkbytes",
                "%r_kblks", "%r_tn", "%r_kt", "%r_tid", "%r_cx", "%r_smem", "%r_t16", "%r_bars",
                "%r_w", "%r_wm", "%r_wn_idx", "%r_wm_off", "%r_wm_arow", "%r_wn", "%r_ln", "%r_grp",
                "%r_pr", "%r_pr_half", "%r_l0", "%r_l1", "%r_la",
                "%r_g", "%r_gtile_base", "%r_gtile_end", "%r_my_tile", "%r_stage", "%r_par",
                "%r_pstage", "%r_pk", "%r_plim", "%r_psbase", "%r_pbar", "%r_gstart", "%r_gend",
                "%r_glen", "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt", "%r_nt", "%r_arow", "%r_bcol",
                "%r_kidx", "%r_sbase", "%r_boff", "%r_fbar", "%r_koff", "%r_kblk", "%r_off",
                "%r_lr", "%r_lc", "%r_src_row", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr",
                "%r_brow", "%r_wb", "%r_nmag", "%r_nsgn", "%r_nbits", "%r_tmp",
                "%r_gr0", "%r_gr1", "%r_cbase", "%r_gcol", "%r_cvt", "%r_ps0", "%r_ps1",
                "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_a", "%rd_w", "%rd_wg", "%rd_off", "%rd_sfb_all", "%rd_sfb", "%rd_gath",
                "%rd_bias_all", "%rd_bias", "%rd_b_col_all", "%rd_b_col_s", "%rd_res",
                "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_w_stride", "%rd_sf_stride",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_sc", "%f_w0", "%f_w1", "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2",
                "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];
    if hoist_nvfp4_scales {
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%b_ps_h", n_atoms * 4));
    }
    if hoist_mxfp8_scales {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_mx_sc", n_atoms * 2));
    }
    if pack_scales_u32 {
        reg_decls.push(PtxRegDecl::bank(PtxType::U32, "%r_wbaddr", n_atoms));
    }
    extend_bank_group_registers(&mut reg_decls, bg);
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }

    block_kernel(
        kernel_name, params, [threads_per_block, 1, 1],
        (Some(ctas_per_sm), None), Some("smem_pool".into()),
        reg_decls, crate::codegen::sync_check::checked(body, &rings),
    )
}

/// Emits ragged MoE forward / input-gradient grouped GEMM (`emit_grouped_gmm_ptx`):
/// `Y[t, n] = sum_k A[row_of(t), k] * W[g(t), n, k]` across `G` experts given `group_offsets[G+1]`,
/// optional zero-copy `gather_indices[M_total]` (`GatheredRows`), arbitrary ragged token counts,
/// and fused epilogues (`SwiGLU`/`GeGLU`/bias/residual/activations) across `sm_80`..`sm_120a`.
pub fn emit_grouped_gmm_ptx(spec: GroupedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_grouped_gmm_ptx_with_facts(spec, facts)
}

/// Plans a Stage 4 MoE ragged grouped GEMM (`gmm`) kernel under explicit [`NvidiaTargetFacts`]
/// without emitting PTX or running `audit_protocol`.
pub fn plan_grouped_gmm_with_facts(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    plan_grouped_gmm_called(spec, facts, GroupedCall::default())
}

/// Plans a Stage 4 MoE ragged grouped GEMM (`gmm`) kernel for `call` (`GroupedCall`) without emitting PTX: its
/// hooks (`gemm::hooked`), an epilogue's program at each element of the output, its lanes the accumulator or a
/// gated pair's gate and up (the request's gated epilogue naming the pair alone), in place of the fused
/// epilogue the request names, which is then `Plain` or a gated pair's, and an operand's at each element of
/// A or W as threads stage it; its matrices a bank's from `first` on where it reads one; its rows scattered
/// where it scatters them.
pub fn plan_grouped_gmm_called(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    call: GroupedCall<'_>,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    let hooks = call.hooks;
    hooks.admitted(spec.req, spec.round_pre_act, facts)?;
    hooks.lies(spec.b_kn)?;
    if !matches!(spec.req.kind, GemmKernelKind::GroupedGmm)
        || spec.epilogue_scales.has_out_tensor_scale_buf
        || facts.target_sm != spec.target_sm
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let is_block_scaled_in = matches!(
        spec.req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_weight_only = spec.req.scale_mode.is_weight_only();
    if (spec.b_kn && (is_block_scaled_in || is_weight_only))
        // Input scales in tiles: block-scaled inputs', or each matrix's step scales one each 128 columns.
        || (spec.input_tiled_scales && !is_block_scaled_in && !spec.req.scale_mode.is_per_step())
        || (call.b_tiled_scales && !is_block_scaled_in)
        || (call.routed_prologue_a
            && (!matches!(spec.req.gather_mode, GemmGatherMode::GatheredRows) || hooks.a.is_none()))
        || !validate_gemm_round_pre_act(spec.req.epilogue, spec.req.output_dtype, spec.round_pre_act)
        || !parts_taken(spec.b_parts, spec.req, hooks.b.is_some())
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let admit_plan = |plan: &GemmLaunchPlan, b_kn_swz: Option<SwizzleMode>| -> Result<(), GemmPlanError> {
        let ef = if is_weight_only && plan.tmem_columns == 0 {
            ProductPath::MmaSync(false)
        } else {
            plan.exec_family()
        };
        if is_weight_only
            && spec.b_parts == 2
            && (!req.epilogue.is_gated_packed() || !super::plan::is_weight_only_tcgen05(req, *plan))
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        if !super::persistent::plain_parted_bs_admitted(spec.b_parts, req, ef, *plan) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        if call.k_parted && !k_parted_supported(spec, *plan, ef, hooks) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        if super::plan::is_block_scaled_tcgen05_was_a(req, *plan)
            && (hooks.a.is_some() || hooks.b.is_some())
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        hooks.sums_on(ef, plan, req)?;
        hooks.read_on(!spec.b_kn || b_kn_swz.is_some())?;
        // Single-warpgroup `cp.async` rings drain between tiles, which fails protocol audit on deep packed stages.
        let own_ring = matches!(ef, ProductPath::MmaSync(_))
            && !plan.b_uses_tma
            && plan.threads_per_block < 256;
        if own_ring && hooks.packed_depth(req).is_some() {
            return Err(GemmPlanError::ProgramUnfit);
        }
        if own_ring && matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        let (tma_box_m, tma_box_n) = derive_gemm_tma_box_mn(*plan, req.epilogue);
        if plan.uses_tma && !has_gather {
            derive_expected_tma_spec(0, 2, tma_box_m, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
        }
        if plan.b_uses_tma {
            let tma_w = if let Some(b_swz) = b_kn_swz {
                derive_expected_tma_spec(1, 3, plan.tile_k, tma_box_n, req.dtype, b_swz)
            } else {
                derive_expected_tma_spec(1, 3, tma_box_n, plan.tile_k, req.dtype, plan.swizzle)
            };
            tma_w.map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
        }
        legalize_gemm_isa_request(spec.target_sm, req, *plan, ef, facts)?;
        Ok(())
    };
    let (_, mut plan, b_kn_swz) = crate::codegen::cost::cheapest_gemm_launch(
        req,
        &facts,
        (spec.b_kn, spec.b_parts),
        hooks.reads(),
        crate::codegen::cost::OperandReadHooks::from_hooks(hooks),
        crate::codegen::cost::DrainMode::from_epilogue(
            spec.epilogue_scales,
            hooks,
            crate::codegen::cost::PairMode::Whole,
        )
        .with_tiled_scales(spec.input_tiled_scales, spec.input_tiled_scales || call.b_tiled_scales),
        None,
        admit_plan,
    )?;
    let expanded_ep128 = super::ring::blackwell_gmm_expand_epilogue_smem(
        &mut plan,
        req,
        spec.epilogue_scales.has_b_column_scales || hooks.epilogue.is_some(),
        facts,
    );
    let exec_family = if is_weight_only && plan.tmem_columns == 0 {
        ProductPath::MmaSync(false)
    } else {
        plan.exec_family()
    };
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;

    let bs_tag = if !matches!(req.scale_mode, GemmScaleMode::None) {
        format!("_{}", req.scale_mode.tag())
    } else {
        String::new()
    };
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let hook_tag = format!(
        "{}{}{}{}{}{}",
        hooks.tag(),
        if call.routed_prologue_a { "_rpro" } else { "" },
        if call.first { "_bank" } else { "" },
        if call.shared_matrix { "_sm" } else { "" },
        if call.scatter { "_sct" } else { "" },
        if call.k_parted { "_kp2" } else { "" }
    );
    let is_tcgen05_wo = super::plan::is_weight_only_tcgen05(req, plan);
    let is_tcgen05_wasa = super::plan::is_block_scaled_tcgen05_was_a(req, plan);
    let fixed_groups =
        is_tcgen05_wo || is_tcgen05_wasa || super::plan::blackwell_gmm_uses_prefix(req, plan);
    let (wo_ep_rows, wo_packed_stages) =
        super::plan::weight_only_tcgen05_plan_ep_and_packed(req, plan, facts);
    let fast_wo_k32 = is_tcgen05_wo
        && matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4)
        && (plan.tile_k == 128 || (plan.tile_k == 64 && plan.tile_n == 128))
        && req.k.is_multiple_of(32);
    let grp_tag = if is_tcgen05_wo {
        let ep_tag = if wo_ep_rows < plan.tile_m { format!("_ep{wo_ep_rows}") } else { String::new() };
        if wo_packed_stages >= 2 {
            format!("_g{}{}_ap{}", req.groups, ep_tag, wo_packed_stages)
        } else {
            format!("_g{}{}{}", req.groups, ep_tag, if fast_wo_k32 { "_k32" } else { "" })
        }
    } else if is_tcgen05_wasa {
        let ep_elem = super::plan::block_scaled_was_a_ep_elem_bytes(
            req,
            spec.epilogue_scales.has_b_column_scales || hooks.epilogue.is_some(),
        );
        let ep_rows = super::plan::block_scaled_was_a_resolved_layout(
            plan.tile_m,
            plan.stages,
            plan.stage_stride_bytes,
            req.groups,
            plan.tmem_columns,
            plan.cluster_ctas,
            ep_elem,
            facts,
        )
        .map_or(plan.tile_m, |v| v.0);
        if ep_rows < plan.tile_m {
            format!("_wasa_g{}_s{}_ep{ep_rows}", req.groups, plan.stages)
        } else {
            format!("_wasa_g{}_s{}", req.groups, plan.stages)
        }
    } else if fixed_groups {
        format!("_g{}", req.groups)
    } else {
        String::new()
    };
    let cl_tag = if plan.cluster_ctas > 1 { format!("_cl{}", plan.cluster_ctas) } else { String::new() };
    let narrow_ep = super::ring::blackwell_epilogue_narrow(req, plan);
    let spec_key = format!(
        "rime_gmm_{}_{}_{}_{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}_{}x{}x{}s{}_{}",
        req.dtype.ptx_elem(),
        req.output_dtype.tag(),
        req.epilogue.tag(),
        if has_gather { "gath" } else { "seq" },
        bs_tag,
        if spec.input_tiled_scales {
            "_its"
        } else if call.b_tiled_scales {
            "_bts"
        } else {
            ""
        },
        if plan.uses_cta_group_2 { "_cg2" } else { "" },
        cl_tag,
        if spec.b_kn { "_kn" } else { "" },
        if spec.b_parts == 2 { "_p2" } else { "" },
        if spec.round_pre_act { "_rpa" } else { "" },
        sc_tag,
        if req.accumulate { "_accum" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        if expanded_ep128 { "_ep128" } else { "" },
        if narrow_ep { "_nrw" } else { "" },
        hook_tag,
        grp_tag,
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_gmm_{}", req.dtype.tag()),
        &spec_key,
    );

    let abi = build_gmm_abi_and_params(spec, plan, facts, b_kn_swz, call)?;
    Ok(PlannedGemmKernel::for_plan(
        spec.target_sm, isa_plan, plan, exec_family, b_kn_swz, kernel_name, abi,
    ))
}

/// Emits a Stage 4 MoE ragged grouped GEMM (`gmm`) kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_grouped_gmm_ptx_with_facts(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    emit_grouped_gmm_ptx_called(spec, facts, GroupedCall::default())
}

/// Emits a Stage 4 MoE ragged grouped GEMM (`gmm`) kernel for `call`, as `plan_grouped_gmm_called` plans it.
pub fn emit_grouped_gmm_ptx_called(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    call: GroupedCall<'_>,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_grouped_gmm_called(spec, facts, call)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let (b_kn_swz, kernel_name, params) = (planned.b_kn_swz, planned.kernel_name, planned.params);
    let kernel = if spec.req.scale_mode.is_weight_only() {
        if super::plan::is_weight_only_tcgen05(spec.req, plan) {
            super::weight_only::build_tcgen05_weight_only(spec, plan, facts, kernel_name, params, call)?
        } else {
            build_gmm_weight_only(spec, plan, facts, kernel_name, params, call)
        }
    } else if super::plan::is_block_scaled_tcgen05_was_a(spec.req, plan) {
        super::weight_only::build_tcgen05_block_scaled_was_a(spec, plan, facts, kernel_name, params, call)?
    } else {
        match planned.exec_family {
            ProductPath::Tcgen05 => {
                build_ws_tcgen05_gmm_kernel(facts, spec, plan, b_kn_swz, kernel_name, params, call)
            }
            ProductPath::Wgmma => build_gmm_hopper(spec, plan, b_kn_swz, kernel_name, params, call)?,
            ProductPath::MmaSync(_) => {
                build_gmm_mma_sync(spec, plan, kernel_name, params, call)
            }
        }
    };
    let mut generated = certify_kernel(
        Emitter::GroupedGmm,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )?;
    // Cycle-validated on Blackwell (`sm_100a` / `sm_103a`): `.pragma "mma_throughput";` removes
    // epilogue dependency barriers on unscaled BF16->BF16 hooked GeGLU-packed grouped GEMMs with
    // side-reading multi-output epilogue hooks (non-scattered, non-accumulating, `b_parts == 1`).
    generated.prefers_mma_throughput = spec.target_sm.supports_tcgen05()
        && spec.req.dtype == MmaDType::Bf16
        && spec.req.output_dtype == GemmOutputDType::Bf16
        && spec.req.scale_mode == GemmScaleMode::None
        && spec.req.epilogue == GemmEpilogue::GegluPacked
        && !spec.req.accumulate
        && !spec.b_kn
        && spec.b_parts == 1
        && !call.scatter
        && call.hooks.a.is_none()
        && call.hooks.b.is_none()
        && call
            .hooks
            .epilogue
            .is_some_and(|p| !p.sides().is_empty() && p.outputs().len() > 1);
    Ok(generated)
}

/// Loads a `tgmm`'s operands as `loads` reads them: the tensor map of each TMA loads (`tmap_a` of `dY` to
/// `%rd_tmap_a`, `tmap_b` of `X` to `%rd_tmap_b`), the address of each other (`p_dy` to `%rd_dy`, `p_x` to `%rd_x`).
pub(crate) fn emit_load_tgmm_operands_kind(body: &mut ins::PtxBody, loads: TgmmLoads, want_tma: Option<bool>) {
    let [a_tma, b_tma] = match loads {
        TgmmLoads::KMajor => [true; 2],
        TgmmLoads::MnMajor { a, b } => [a.tma, b.tma],
        TgmmLoads::Transposed => [false; 2],
    };
    for (tma, map, pointer) in [(a_tma, "a", "dy"), (b_tma, "b", "x")] {
        if want_tma.is_some_and(|w| w != tma) {
            continue;
        }
        if tma {
            body.emit(Line::scalar(Alu::MovU64, &format!("%rd_tmap_{map}"), [ins::Operand::Symbol(format!("tmap_{map}"))]));
            body.emit(Line::scalar(Alu::CvtaParamU64, &format!("%rd_tmap_{map}"), [vreg_op(&format!("%rd_tmap_{map}"))]));
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![format!("%rd_{pointer}").into()], addr: ins::Addr { base: ins::Operand::Symbol(format!("p_{pointer}")), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, &format!("%rd_{pointer}"), [vreg_op(&format!("%rd_{pointer}"))]));
        }
    }
}

pub(crate) fn emit_load_tgmm_operands(body: &mut ins::PtxBody, loads: TgmmLoads) {
    emit_load_tgmm_operands_kind(body, loads, None);
}

/// A `tgmm`'s MN-major operands `(a, b)` (`TgmmLoads::MnMajor`) as the staging threads copy them
/// (`emit_tgmm_mn_rows_copy`), each with its rows and a mark of it: `dY`'s `columns.0` columns from `first.0` on at the
/// stage's first byte, `X`'s `columns.1` from `first.1` on past `dY`'s `a_bytes`, each through its table where one
/// gathers it (`gathers`).
/// Byte alignment of one row (`width * elem_bytes`), clamped to powers of two in `{1, 2, 4, 8, 16}`.
pub(crate) fn mn_row_byte_align(dtype: MmaDType, width: u32) -> u32 {
    let eb = dtype.checked_tile_bytes(1).unwrap_or(1);
    let row_bytes = width.saturating_mul(eb);
    if row_bytes == 0 {
        1
    } else {
        1u32 << row_bytes.trailing_zeros().min(4)
    }
}

pub(crate) fn tgmm_mn_copies<'a>(
    req: GemmPlanRequest,
    (a, b): (MnRows, MnRows),
    columns: (u32, u32),
    a_bytes: u32,
    [gather_a, gather_b]: [bool; 2],
    (read_a, read_b): (Option<StagedRead<'a>>, Option<StagedRead<'a>>),
    first: (&'a str, &'a str),
) -> [(MnRows, MnCopy<'a>, char); 2] {
    let atom32b = matches!(req.dtype, MmaDType::Tf32);
    [
        (a, MnCopy {
            src: "%rd_dy",
            extent: "%r_N",
            gathered: gather_a.then_some(("%rd_gath_a", "%r_M_a")),
            read: read_a,
            first: first.0,
            columns: columns.0,
            swizzle: a.swizzle,
            atom32b,
            at: 0,
            aligned: gemm_row_stride_tma_aligned(req.dtype, req.n),
            row_align: mn_row_byte_align(req.dtype, req.n),
        }, 'A'),
        (b, MnCopy {
            src: "%rd_x",
            extent: "%r_K",
            gathered: gather_b.then_some(("%rd_gath", "%r_M_src")),
            read: read_b,
            first: first.1,
            columns: columns.1,
            swizzle: b.swizzle,
            atom32b,
            at: a_bytes,
            aligned: gemm_row_stride_tma_aligned(req.dtype, req.k),
            row_align: mn_row_byte_align(req.dtype, req.k),
        }, 'B'),
    ]
}

/// Loads a `tgmm`'s tables where it gathers (`tgmm_gathers`): `dY`'s (`p_gather_a` to `%rd_gath_a`, its own rows
/// `p_m_a` to `%r_M_a`) and `X`'s (`p_gather` to `%rd_gath`, its rows `%r_M_src`).
pub(crate) fn emit_load_tgmm_gathers(body: &mut ins::PtxBody, [gather_a, gather_b]: [bool; 2]) {
    if gather_a {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_gath_a".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_gather_a".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_gath_a", [vreg_op("%rd_gath_a")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M_a".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m_a".into()), offset: 0 } }));
    }
    if gather_b {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_gath".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_gather".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_gath", [vreg_op("%rd_gath")]));
    }
}

/// The registers `emit_load_tgmm_gathers` loads beyond the kernel's own (`%rd_gath`), and the one
/// `emit_tgmm_transpose_stage` widens an element read through a program into.
pub(crate) fn tgmm_stage_registers() -> [PtxRegDecl; 4] {
    [
        PtxRegDecl::named(PtxType::U64, &["%rd_gath_a"]),
        PtxRegDecl::named(PtxType::U32, &["%r_M_a"]),
        PtxRegDecl::named(PtxType::F32, &["%f_tg_e"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_tf_nan"]),
    ]
}

/// A `tgmm`'s operands read through programs (`Hooks::a`, `Hooks::b`), each staged through its program by
/// `emit_tgmm_transpose_stage`: `dY`'s sides over its own rows (`%r_M_a` where a table gathers them, else the
/// call's) and `N`, `X`'s over its rows and `K`, each by the tile's group.
pub(crate) fn tgmm_reads<'a>(
    hooks: Hooks<'a>,
    [gather_a, _]: [bool; 2],
    accurate: bool,
) -> (Option<StagedRead<'a>>, Option<StagedRead<'a>>) {
    let a_rows = if gather_a { "%r_M_a" } else { "%r_M_tok" };
    staged_reads(hooks, (a_rows, "%r_M_src"), Some(("%r_g", "%r_g")), accurate)
}

/// The element a `tgmm` operand's program made (`made`, its FP32 register) rounded to the program's type, the
/// product's (`Read::fits`), where the staging store reads it: `%uh0` for a 2-byte element, `%r_val` else.
fn emit_tgmm_made_element(body: &mut ins::PtxBody, made_as: Dtype, made: &str) {
    match made_as {
        Dtype::Bf16 | Dtype::F16 => {
            let to = if made_as == Dtype::Bf16 { Alu::CvtBf16F32 } else { Alu::CvtF16F32 };
            body.emit(Line::scalar(to, "%hkh0", [vreg_op(made)]));
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%hkh0")]));
        }
        // A TF32 product reads the FP32 value's leading bits, as it reads one TMA loads.
        Dtype::F32 => body.emit(Line::scalar(Alu::MovB32, "%r_val", [vreg_op(made)])),
        Dtype::F8E4M3 => {
            body.emit(Line::scalar(Alu::CvtE4m3x2F32, "%hkh0", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(made)]));
            body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%hkh0")]));
            body.emit(Line::scalar(Alu::CvtU32U16, "%r_val", [vreg_op("%uh0")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_val", [vreg_op("%r_val"), imm(255)]));
        }
        Dtype::F8E5M2 => {
            crate::codegen::hooks::emit::emit_e5m2_nonsat_byte(body, made, "%r_val");
        }
        other => defect(body, &format!("a tgmm operand's program makes {other:?}, no product's element")),
    }
}

/// Emits cooperative on-the-fly transpose staging of `dY^T[tile_m, tile_k]` and `X^T[tile_n, tile_k]`
/// into the stage at `stage` (a register), either core-matrix SMEM (`core_matrix_layout = true`, for Blackwell `tcgen05` & Hopper
/// `wgmma`) or flat row-major SMEM (`core_matrix_layout = false`, for Ampere/Ada/SM120 `ldmatrix`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tgmm_transpose_stage(
    body: &mut ins::PtxBody,
    elem_bytes: u32,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    a_bytes: u32,
    row_bytes: u32,
    threads_per_block: u32,
    [gather_a, gather_b]: [bool; 2],
    (read_a, read_b): (Option<StagedRead<'_>>, Option<StagedRead<'_>>),
    core_matrix_layout: bool,
    dy_base_reg: &str,
    x_base_reg: &str,
    stage: &str,
) {
    let a_elems = tile_m * tile_k;
    let b_elems = tile_n * tile_k;
    // Each operand's table and the rows it names where its rows are gathered (`tgmm_gathers`), and its program
    // where it is read through one (`tgmm_reads`).
    for (total_el, tile_cols, base_c_reg, lim_c_reg, gptr, s_off, gathered, read, pfx) in [
        (a_elems, tile_m, dy_base_reg, "%r_N", "%rd_dy", 0u32, gather_a.then_some(("%rd_gath_a", "%r_M_a")), read_a, "DY"),
        (b_elems, tile_n, x_base_reg, "%r_K", "%rd_x", a_bytes, gather_b.then_some(("%rd_gath", "%r_M_src")), read_b, "X"),
    ] {
        // An element read through a program lies as its own type, the program making the product's.
        let stored = read.and_then(|read| match read.stored {
            Stored::Elements(dtype) => element_type(dtype).map(Some),
            Stored::SignedI8 => Some(None),
            Stored::Packed(_) => None,
        });
        let load_bytes = stored.map_or(elem_bytes, |dtype| dtype.map_or(1, Dtype::bytes));
        let vec_cols: u32 = if read.is_none()
            && elem_bytes < 4
            && tile_cols.is_multiple_of(4 / elem_bytes)
        {
            4 / elem_bytes // 4 contiguous FP8 bytes or 2 contiguous BF16/F16 elems = 1 u32 load
        } else {
            1
        };
        let smem_col_stride: u32 = if core_matrix_layout { 16 } else { tile_k * elem_bytes };
        let emit_smem_dst = |body: &mut ins::PtxBody| {
            if core_matrix_layout {
                // Core matrix (8 rows × 16B = 128B, LBO = 128, SBO = 8 * row_bytes).
                body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_lt"), imm(elem_bytes as u64)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_dst", [vreg_op("%r_lr"), imm(3)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_dst", [vreg_op("%r_dst"), imm((8 * row_bytes) as u64)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_soff"), imm(4)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(7)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_lr"), imm(7)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_soff"), imm(15)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(stage), vreg_op("%r_dst")]));
                if s_off > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(s_off as u64)]));
                }
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_lr"), imm(tile_k as u64), vreg_op("%r_lt")]));
                if elem_bytes > 1 {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_soff"), imm(elem_bytes as u64)]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(stage), imm(s_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_soff")]));
            }
        };
        if vec_cols > 1 {
            let total_grps = total_el / vec_cols;
            let cols_grp = tile_cols / vec_cols;
            let vec_shift = vec_cols.trailing_zeros();
            body.emit(Line::scalar(Alu::MovU32, "%r_el", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_LD_{pfx}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_el"), imm(total_grps as u64)]));
            body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_LDE_{pfx}") }));
            if cols_grp.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_lt", [vreg_op("%r_el"), imm(cols_grp.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_lr", [vreg_op("%r_el"), imm((cols_grp - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_lt", [vreg_op("%r_el"), imm(cols_grp as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_lr", [vreg_op("%r_el"), imm(cols_grp as u64)]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_lr", [vreg_op("%r_lr"), imm(vec_shift as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gc", [vreg_op(base_c_reg), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gt", [vreg_op("%r_t"), vreg_op("%r_lt")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_val", [imm(0)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gt"), vreg_op("%r_send")]));
            body.emit(Line::guarded("%p_k_in", true, Typed::Bra { target: format!("L_ST_{pfx}") }));
            if let Some((table, rows)) = gathered {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_gt"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(table), vreg_op("%rd_ep_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_gt".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gt"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_gt"), vreg_op(rows)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_k_in", [vreg_op("%p_k_in"), vreg_op("%p_r_in")]));
                body.emit(Line::guarded("%p_k_in", true, Typed::Bra { target: format!("L_ST_{pfx}") }));
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_gt"), vreg_op(lim_c_reg)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_gc")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            if elem_bytes > 1 {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(elem_bytes as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(gptr), vreg_op("%rd_ep_off")]));
            emit_aligned_vec_in_bounds(body, "%p_r_in", "%r_tmp", "%r_gc", vec_cols, lim_c_reg);
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(3)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_k_in", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_LDSC_{pfx}") }));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_val".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_ST_{pfx}") }));
            body.emit(Line::Label(format!("L_LDSC_{pfx}")));
            for j in 0..vec_cols {
                if j == 0 {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_gc"), vreg_op(lim_c_reg)]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_gc"), imm(j as u64)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_tmp"), vreg_op(lim_c_reg)]));
                }
                body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_LDS_{pfx}_{j}") }));
                let addr = ("%rd_ep_ptr", j * elem_bytes);
                if elem_bytes == 2 {
                    body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::U16, addr, &["%uh0"])));
                    body.emit(Line::scalar(Alu::CvtU32U16, "%r_tmp", [vreg_op("%uh0")]));
                } else {
                    body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::U8, addr, &["%r_tmp"])));
                }
                if j > 0 {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm((j * elem_bytes * 8) as u64)]));
                }
                body.emit(Line::scalar(Alu::OrB32, "%r_val", [vreg_op("%r_val"), vreg_op("%r_tmp")]));
                body.emit(Line::Label(format!("L_LDS_{pfx}_{j}")));
            }
            body.emit(Line::Label(format!("L_ST_{pfx}")));
            emit_smem_dst(body);
            for j in 0..vec_cols {
                let dst = ("%r_dst", j * smem_col_stride);
                if elem_bytes == 2 {
                    if j == 0 {
                        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_val")]));
                    } else {
                        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_val"), imm(16)]));
                        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_tmp")]));
                    }
                    body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::U16, dst, &["%uh0"])));
                } else if j == 0 {
                    body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::U8, dst, &["%r_val"])));
                } else {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_val"), imm((j * 8) as u64)]));
                    body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::U8, dst, &["%r_tmp"])));
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_el", [vreg_op("%r_el"), imm(threads_per_block as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_LD_{pfx}") }));
            body.emit(Line::Label(format!("L_LDE_{pfx}")));
            continue;
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_el", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_LD_{pfx}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_el"), imm(total_el as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_LDE_{pfx}") }));
        // Coalesced global reads: neighboring lanes walk contiguous columns (`%r_lr`) within the
        // same token row (`%r_lt`), sharing 1 cache line + 1 broadcast `gather[gt]` per warp.
        if tile_cols.is_power_of_two() {
            body.emit(Line::scalar(Alu::ShrU32, "%r_lt", [vreg_op("%r_el"), imm(tile_cols.trailing_zeros() as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_lr", [vreg_op("%r_el"), imm((tile_cols - 1) as u64)]));
        } else {
            body.emit(Line::scalar(Alu::DivU32, "%r_lt", [vreg_op("%r_el"), imm(tile_cols as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_lr", [vreg_op("%r_el"), imm(tile_cols as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_gc", [vreg_op(base_c_reg), vreg_op("%r_lr")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gt", [vreg_op("%r_t"), vreg_op("%r_lt")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_gc"), vreg_op(lim_c_reg)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gt"), vreg_op("%r_send")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_val", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU16, "%uh0", [imm(0)]));
        body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_ST_{pfx}") }));
        if let Some((table, rows)) = gathered {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_gt"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(table), vreg_op("%rd_ep_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_gt".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gt"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gt"), vreg_op(rows)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_ST_{pfx}") }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_gt"), vreg_op(lim_c_reg)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_gc")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        if load_bytes > 1 {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(load_bytes as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(gptr), vreg_op("%rd_ep_off")]));
        match (read, stored) {
            (Some(read), Some(stored)) => {
                // The element widened, its program at its row (where it lies, a table's entry where gathered)
                // and column, the made element rounded to the product's type.
                match stored {
                    Some(dt) => emit_load_in(body, ins::Space::Global, dt, "%rd_ep_ptr", "%f_tg_e"),
                    None => emit_load_s8_in(body, ins::Space::Global, "%rd_ep_ptr", "%f_tg_e"),
                }
                let element = Element {
                    row: "%r_gt",
                    col: "%r_gc",
                    stored: "%r_gt",
                    group: read.group,
                    rows: read.rows,
                    cols: lim_c_reg,
                };
                let made = read.hooked.element(body, &["%f_tg_e"], element, read.accurate);
                let made_as = read.hooked.program.outputs().first().map_or(Dtype::F32, |output| output.dtype);
                emit_tgmm_made_element(body, made_as, &made);
            }
            _ => match elem_bytes {
                4 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_val".into()], addr: ins::Addr::from("%rd_ep_ptr") })),
                2 => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec!["%uh0".into()], addr: ins::Addr::from("%rd_ep_ptr") })),
                _ => body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_val".into()], addr: ins::Addr::from("%rd_ep_ptr") })),
            },
        }
        body.emit(Line::Label(format!("L_ST_{pfx}")));
        emit_smem_dst(body);
        match elem_bytes {
            4 => {
                // Round FP32 to nearest TF32 (RNA, matching cuBLAS/TMA) before tensor-core truncation.
                body.emit(Line::scalar(Alu::MovB32, "%f_tg_e", [vreg_op("%r_val")]));
                body.emit(Line::scalar(Alu::SetpNanF32, "%p_tf_nan", [vreg_op("%f_tg_e"), vreg_op("%f_tg_e")]));
                body.emit(Line::guarded("%p_tf_nan", true, Typed::Scalar { op: Alu::AddU32, dst: "%r_val".into(), srcs: vec![vreg_op("%r_val"), imm(4096)] }));
                body.emit(Line::guarded("%p_tf_nan", true, Typed::Scalar { op: Alu::AndB32, dst: "%r_val".into(), srcs: vec![vreg_op("%r_val"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFE000))] }));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_val")], addr: ins::Addr::from("%r_dst") }));
            }
            2 => {
                body.emit(Line::scalar(Alu::SelpU16, "%uh0", [vreg_op("%uh0"), imm(0), vreg_op("%p_r_in")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: ins::Addr::from("%r_dst") }));
            }
            _ => body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U8, src: vec![vreg_op("%r_val")], addr: ins::Addr::from("%r_dst") })),
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_el", [vreg_op("%r_el"), imm(threads_per_block as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_LD_{pfx}") }));
        body.emit(Line::Label(format!("L_LDE_{pfx}")));
    }
}

/// How a `tgmm`'s operands reach its stages: loaded by TMA K-major, as block-scaled codes lie transposed (`KMajor`);
/// `[tile_k, columns]` MN-major boxes (`MnMajor`, read untransposed by tensor-core descriptors),
/// loaded via TMA (`MnRows::tma`) or staged verbatim (`emit_tgmm_mn_rows_copy`), or staged through
/// a transpose (`Transposed`) for hooked operands or dtypes without MN-major descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TgmmLoads {
    KMajor,
    MnMajor { a: MnRows, b: MnRows },
    Transposed,
}

/// A `tgmm` operand's MN-major atoms (`TgmmLoads::MnMajor`): their swizzle, and whether TMA loads them, which the plan
/// says (`GemmLaunchPlan::uses_tma` of `dY`, `b_uses_tma` of `X`: `plan::tgmm_operand_lies`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MnRows {
    pub(crate) swizzle: SwizzleMode,
    pub(crate) tma: bool,
    pub(crate) gather4: bool,
}

impl TgmmLoads {
    /// Whether TMA loads an operand.
    pub(crate) const fn tma(self) -> bool {
        match self {
            Self::KMajor => true,
            Self::MnMajor { a, b } => a.tma || b.tma,
            Self::Transposed => false,
        }
    }

    /// The loads of `req`'s operands as `plan` tiles and loads them, read through `reads`' programs. Unscaled rows lie
    /// MN-major on a family whose tensor cores read their type so, each CTA's columns of either an atom a swizzle lays,
    /// where no program reads them; TMA loads those the plan loads.
    pub(crate) fn planned(req: GemmPlanRequest, plan: GemmLaunchPlan, reads: GemmReads) -> Self {
        if matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4) {
            return if plan.uses_tma { Self::KMajor } else { Self::Transposed };
        }
        let cta_group = if plan.uses_cta_group_2 { 2 } else { 1 };
        let gathers = tgmm_gathers(req.gather_mode);
        let reads_ok = super::plan::tgmm_mn_reads_supported(reads);
        match super::plan::tgmm_mn_atom_swizzles(
            plan.family,
            req.dtype,
            plan.tile_m / cta_group,
            plan.tile_n / cta_group,
        ) {
            Some((a, b)) if reads_ok => Self::MnMajor {
                a: MnRows { swizzle: a, tma: plan.uses_tma, gather4: plan.uses_tma && gathers[0] },
                b: MnRows { swizzle: b, tma: plan.b_uses_tma, gather4: plan.b_uses_tma && gathers[1] },
            },
            _ => Self::Transposed,
        }
    }

    /// The kernel name's mark of the loads: `_mn` MN-major, then `a` and `b` for the operands the threads copy.
    fn tag(self) -> String {
        match self {
            Self::MnMajor { a, b } => format!("_mn{}{}", if a.tma { "" } else { "a" }, if b.tma { "" } else { "b" }),
            Self::KMajor | Self::Transposed => String::new(),
        }
    }
}

/// A `tgmm` operand the staging threads copy as it lies into its MN-major atoms (`TgmmLoads::MnMajor`'s that TMA does
/// not load), `emit_tgmm_mn_rows_copy`'s.
#[derive(Clone, Copy)]
pub(crate) struct MnCopy<'a> {
    /// Its rows' first byte (a `u64` register) and its columns a row (`%r_N`, `%r_K`).
    pub(crate) src: &'a str,
    pub(crate) extent: &'a str,
    /// Its table and the rows it names, where a table gathers its rows (`tgmm_gathers`).
    pub(crate) gathered: Option<(&'a str, &'a str)>,
    /// The operand's elementwise prologue program, where read through one (`tgmm_reads`).
    pub(crate) read: Option<StagedRead<'a>>,
    /// The tile's first column of it (a register), the columns its stage holds, and its atoms' swizzle.
    pub(crate) first: &'a str,
    pub(crate) columns: u32,
    pub(crate) swizzle: SwizzleMode,
    /// When `true`, swizzles with `Swizzle::B128_ATOM32B` (PTX ISA §9.7.18.10.1 for MN-major TF32).
    pub(crate) atom32b: bool,
    /// Its first byte in the stage.
    pub(crate) at: u32,
    /// Whether its rows lie whole 16-byte pieces apart (`gemm_row_stride_tma_aligned` of its columns a row).
    pub(crate) aligned: bool,
    /// Guaranteed row-stride byte alignment (`1, 2, 4, 8, 16`) matching `FormalKernelAbi::LogicalMultipleOf`.
    pub(crate) row_align: u32,
}

impl MnCopy<'_> {
    /// Width of `cp.async` copy valid for every row and 16-byte swizzled chunk of this operand:
    /// `Some(16)` (`cp.async.cg`), `Some(8)` or `Some(4)` (`cp.async.ca`), or `None` for 1/2-byte alignment.
    pub(crate) const fn cp_async_bytes(self) -> Option<u32> {
        if self.read.is_some() {
            None
        } else if self.aligned || self.row_align >= 16 {
            Some(16)
        } else if self.row_align >= 8 {
            Some(8)
        } else if self.row_align >= 4 {
            Some(4)
        } else {
            None
        }
    }
}

/// Whether `emit_tgmm_mn_rows_copy` runs its 16B `ld.global.v4.u32` + packed `cvt.rn.*x2` fast path
/// for a hooked `stored` raw operand feeding a `product` MMA tile (BF16/F16, including cross-cast).
pub(crate) const fn tgmm_mn_copy_vectorizes(product: MmaDType, stored: super::plan::RawOperand) -> bool {
    matches!(product, MmaDType::Bf16 | MmaDType::F16)
        && matches!(stored, super::plan::RawOperand::Elements(MmaDType::Bf16 | MmaDType::F16))
}

/// Copies a `tgmm` operand's rows of a step (`op`) into its stage at `stage` (a register) as TMA lays them MN-major: of
/// its `tile_k` rows from `step` (a register) on, each row's `op.columns` columns from `op.first` on, in atoms of rows of
/// the swizzle's bytes (`stage_atom_bytes`), each atom `tile_k` rows, the atoms side by side from `op.at`. A row past
/// the step's part (from `%r_send`), a row its table names no row of the operand for, and a column past `op.extent` are
/// zeros. Each of `threads` threads (`%r_tid` from 0) copies 16 bytes at a time. Where its rows lie whole 16-byte pieces
/// apart: by `cp.async` where `asynchronous`, which fills what lies past the operand with zeros, for its caller to have
/// land on a barrier (`cp.async.mbarrier.arrive`); else a piece whole in the operand by one 16-byte load. Any other
/// piece an element at a time. What it copies but by `cp.async` is in place when it returns.
pub(crate) fn emit_tgmm_mn_rows_copy(
    body: &mut ins::PtxBody,
    dtype: MmaDType,
    op: MnCopy<'_>,
    (tile_k, threads): (u32, u32),
    (stage, step): (&str, &str),
    asynchronous: bool,
    tag: &str,
) {
    let elem_bytes = dtype.checked_tile_bytes(1).unwrap_or(1);
    let stored = op.read.and_then(|read| match read.stored {
        Stored::Elements(dt) => element_type(dt).map(Some),
        Stored::SignedI8 => Some(None),
        Stored::Packed(_) => None,
    });
    let load_bytes = stored.map_or(elem_bytes, |dt| dt.map_or(1, Dtype::bytes));
    let per_piece = 16 / elem_bytes;
    let atom = stage_atom_bytes(dtype, op.swizzle, op.columns);
    let swz_functor = if op.atom32b {
        rime_cute::Swizzle::B128_ATOM32B
    } else {
        op.swizzle.swizzle()
    };
    let cp_bytes = asynchronous.then(|| op.cp_async_bytes()).flatten();
    if let Some(copy_bytes) = cp_bytes {
        let copy_elems = copy_bytes / elem_bytes;
        let row_pieces = op.columns / copy_elems;
        let copy_shift = copy_bytes.trailing_zeros();
        let atom_op = CopyAtom::CpAsync { bytes: copy_bytes as u8, cache_global: copy_bytes == 16 };
        // Contiguous `copy_bytes`-wide lane mapping (`row_pieces` lanes per row): eliminates strided
        // half-width cache-line gaps for 4B/8B-aligned rows (e.g. K=260 BF16 -> 16 contiguous 8B lanes
        // = one 128B cache line per half-warp) and hoists invariant columns, strides, and swizzles.
        // Supports both `threads >= row_pieces` (`col_passes = 1`, multiple rows per iter) and
        // `row_pieces > threads` (`col_passes = row_pieces / threads <= 4`, e.g. 32t copier on
        // `tile_n = 256` 8B-aligned K=260 rows -> 2 hoisted passes × 8 unrolled rows).
        let fast_shape = if op.gathered.is_none()
            && threads.is_multiple_of(row_pieces)
            && tile_k.is_multiple_of(threads / row_pieces)
        {
            Some((1u32, threads / row_pieces))
        } else if op.gathered.is_none()
            && row_pieces > threads
            && row_pieces.is_multiple_of(threads)
            && (row_pieces / threads) <= 4
        {
            Some((row_pieces / threads, 1u32))
        } else {
            None
        };
        if let Some((col_passes, rows_per_iter)) = fast_shape {
            let gcd8 = 1u32 << rows_per_iter.trailing_zeros().min(3);
            let unroll = 8 / gcd8;
            let unroll_swz = unroll <= 8 && tile_k.is_multiple_of(rows_per_iter * unroll);
            for pass in 0..col_passes {
                let ptag = if col_passes == 1 {
                    tag.to_string()
                } else {
                    format!("{tag}_P{pass}")
                };
                if col_passes > 1 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_mc_row", [imm(0)]));
                    if pass == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_mc_ck", [vreg_op("%r_tid")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_mc_ck", [vreg_op("%r_tid"), imm((pass * threads) as u64)]));
                    }
                } else if row_pieces.is_power_of_two() {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_mc_row", [vreg_op("%r_tid"), imm(row_pieces.trailing_zeros() as u64)]));
                    body.emit(Line::scalar(Alu::AndB32, "%r_mc_ck", [vreg_op("%r_tid"), imm((row_pieces - 1) as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::DivU32, "%r_mc_row", [vreg_op("%r_tid"), imm(row_pieces as u64)]));
                    body.emit(Line::scalar(Alu::RemU32, "%r_mc_ck", [vreg_op("%r_tid"), imm(row_pieces as u64)]));
                }
                body.emit(Line::scalar(Alu::MadLoU32, "%r_mc_col", [vreg_op("%r_mc_ck"), imm(copy_elems as u64), vreg_op(op.first)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc_v", [vreg_op("%r_mc_col"), vreg_op(op.extent)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_mc_e", [vreg_op(op.extent), vreg_op("%r_mc_col")]));
                body.emit(Line::scalar(Alu::MinU32, "%r_mc_e", [vreg_op("%r_mc_e"), imm(copy_elems as u64)]));
                if elem_bytes > 1 {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_mc_e", [vreg_op("%r_mc_e"), imm(elem_bytes as u64)]));
                }
                body.emit(Line::scalar(Alu::SelpU32, "%r_mc_e", [vreg_op("%r_mc_e"), imm(0), vreg_op("%p_mc_v")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_mc_tok", [vreg_op(step), vreg_op("%r_mc_row")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_mc_col", [vreg_op("%r_mc_col"), imm(0), vreg_op("%p_mc_v")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_mc_off", [vreg_op("%r_mc_tok"), vreg_op(op.extent)]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_mc_src", [vreg_op("%r_mc_col")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_mc_off", [vreg_op("%rd_mc_off"), vreg_op("%rd_mc_src")]));
                if elem_bytes > 1 {
                    body.emit(Line::scalar(Alu::MulLoU64, "%rd_mc_off", [vreg_op("%rd_mc_off"), imm(elem_bytes as u64)]));
                }
                body.emit(Line::scalar(Alu::AddU64, "%rd_mc_src", [vreg_op(&op.src), vreg_op("%rd_mc_off")]));
                body.emit(Line::scalar(Alu::SelpB64, "%rd_mc_src", [vreg_op("%rd_mc_src"), vreg_op(&op.src), vreg_op("%p_mc_v")]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_mc_ep", [vreg_op(op.extent), imm((rows_per_iter * elem_bytes).into())]));
                body.emit(Line::scalar(Alu::SelpB64, "%rd_mc_ep", [vreg_op("%rd_mc_ep"), imm(0), vreg_op("%p_mc_v")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_mc_n", [vreg_op("%r_mc_ck"), imm(copy_shift as u64)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_mc_at", [vreg_op("%r_mc_n"), imm(atom.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_mc_n", [vreg_op("%r_mc_n"), imm((atom - 1) as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_mc_at", [vreg_op("%r_mc_at"), imm((tile_k * atom) as u64), vreg_op(stage)]));
                if op.at > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_mc_at", [vreg_op("%r_mc_at"), imm((op.at) as u64)]));
                }
                body.emit(Line::scalar(Alu::MovU32, "%r_mc_i", [imm(0)]));
                if unroll_swz {
                    for u in 0..unroll {
                        let dst_reg = format!("%r_mc_w{u}");
                        if u == 0 {
                            body.emit(Line::scalar(Alu::MadLoU32, &dst_reg, [vreg_op("%r_mc_row"), imm(atom as u64), vreg_op("%r_mc_n")]));
                        } else {
                            body.emit(Line::scalar(Alu::AddU32, "%r_mc_dst", [vreg_op("%r_mc_row"), imm((u * rows_per_iter) as u64)]));
                            body.emit(Line::scalar(Alu::MadLoU32, &dst_reg, [vreg_op("%r_mc_dst"), imm(atom as u64), vreg_op("%r_mc_n")]));
                        }
                        emit_swizzle(body, &dst_reg, "%r_mc_dst", swz_functor);
                        body.emit(Line::scalar(Alu::AddU32, &dst_reg, [vreg_op(&dst_reg), vreg_op("%r_mc_at")]));
                    }
                    let step_rows = unroll * rows_per_iter;
                    let step_bytes = step_rows * atom;
                    if tile_k > step_rows {
                        body.emit(Line::Label(format!("L_MC_{ptag}")));
                    }
                    for u in 0..unroll {
                        let dst_reg = format!("%r_mc_w{u}");
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_tok"), vreg_op("%r_send")]));
                        body.emit(Line::scalar(Alu::SelpU32, "%r_mc_n", [vreg_op("%r_mc_e"), imm(0), vreg_op("%p_mc")]));
                        body.emit(Line::scalar(Alu::SelpB64, "%rd_mc_off", [vreg_op("%rd_mc_src"), vreg_op(&op.src), vreg_op("%p_mc")]));
                        cute::emit_cp_async(body, atom_op, dst_reg.as_str(), "%rd_mc_off", Some("%r_mc_n"));
                        if tile_k > step_rows || u + 1 < unroll {
                            body.emit(Line::scalar(Alu::AddU32, "%r_mc_tok", [vreg_op("%r_mc_tok"), imm(rows_per_iter as u64)]));
                            body.emit(Line::scalar(Alu::AddU64, "%rd_mc_src", [vreg_op("%rd_mc_src"), vreg_op("%rd_mc_ep")]));
                        }
                        if tile_k > step_rows {
                            body.emit(Line::scalar(Alu::AddU32, &dst_reg, [vreg_op(&dst_reg), imm(step_bytes as u64)]));
                        }
                    }
                    if tile_k > step_rows {
                        body.emit(Line::scalar(Alu::AddU32, "%r_mc_i", [vreg_op("%r_mc_i"), imm(step_rows as u64)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_i"), imm(tile_k as u64)]));
                        body.emit(Line::guarded("%p_mc", false, Typed::Bra { target: format!("L_MC_{ptag}") }));
                    }
                } else {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_mc_w0", [vreg_op("%r_mc_row"), imm(atom as u64), vreg_op("%r_mc_n")]));
                    if tile_k > rows_per_iter {
                        body.emit(Line::Label(format!("L_MC_{ptag}")));
                    }
                    body.emit(Line::scalar(Alu::MovU32, "%r_mc_dst", [vreg_op("%r_mc_w0")]));
                    emit_swizzle(body, "%r_mc_dst", "%r_mc_col", swz_functor);
                    body.emit(Line::scalar(Alu::AddU32, "%r_mc_dst", [vreg_op("%r_mc_dst"), vreg_op("%r_mc_at")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_tok"), vreg_op("%r_send")]));
                    body.emit(Line::scalar(Alu::SelpU32, "%r_mc_n", [vreg_op("%r_mc_e"), imm(0), vreg_op("%p_mc")]));
                    body.emit(Line::scalar(Alu::SelpB64, "%rd_mc_off", [vreg_op("%rd_mc_src"), vreg_op(&op.src), vreg_op("%p_mc")]));
                    cute::emit_cp_async(body, atom_op, "%r_mc_dst", "%rd_mc_off", Some("%r_mc_n"));
                    if tile_k > rows_per_iter {
                        body.emit(Line::scalar(Alu::AddU32, "%r_mc_w0", [vreg_op("%r_mc_w0"), imm((rows_per_iter * atom) as u64)]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_mc_tok", [vreg_op("%r_mc_tok"), imm(rows_per_iter as u64)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_mc_src", [vreg_op("%rd_mc_src"), vreg_op("%rd_mc_ep")]));
                        body.emit(Line::scalar(Alu::AddU32, "%r_mc_i", [vreg_op("%r_mc_i"), imm(rows_per_iter as u64)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_i"), imm(tile_k as u64)]));
                        body.emit(Line::guarded("%p_mc", false, Typed::Bra { target: format!("L_MC_{ptag}") }));
                    }
                }
            }
            return;
        }
    }
    let chunk_bytes = cp_bytes.unwrap_or(16);
    let chunk_elems = chunk_bytes / elem_bytes;
    let chunk_pieces = op.columns / chunk_elems;
    let chunk_items = tile_k * chunk_pieces;
    body.emit(Line::scalar(Alu::MovU32, "%r_mc_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label(format!("L_MC_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_mc", [vreg_op("%r_mc_i"), imm(chunk_items as u64)]));
    body.emit(Line::guarded("%p_mc", false, Typed::Bra { target: format!("L_MC_{tag}_DONE") }));
    // Neighbouring threads copy neighbouring pieces of a row.
    if chunk_pieces.is_power_of_two() {
        body.emit(Line::scalar(Alu::ShrU32, "%r_mc_row", [vreg_op("%r_mc_i"), imm(chunk_pieces.trailing_zeros() as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_mc_ck", [vreg_op("%r_mc_i"), imm((chunk_pieces - 1) as u64)]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, "%r_mc_row", [vreg_op("%r_mc_i"), imm(chunk_pieces as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_mc_ck", [vreg_op("%r_mc_i"), imm(chunk_pieces as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_mc_tok", [vreg_op(step), vreg_op("%r_mc_row")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc_v", [vreg_op("%r_mc_tok"), vreg_op("%r_send")]));
    if let Some((table, rows)) = op.gathered {
        body.emit(Line::guarded("%p_mc_v", true, Typed::Bra { target: format!("L_MC_{tag}_ROW") }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_mc_off", [vreg_op("%r_mc_tok"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_mc_off", [vreg_op(table), vreg_op("%rd_mc_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_tok".into()], addr: ins::Addr::from("%rd_mc_off") }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_tok"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::scalar(Alu::AndPred, "%p_mc_v", [vreg_op("%p_mc_v"), vreg_op("%p_mc")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_tok"), vreg_op(rows)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_mc_v", [vreg_op("%p_mc_v"), vreg_op("%p_mc")]));
        body.emit(Line::Label(format!("L_MC_{tag}_ROW")));
    }
    body.emit(Line::scalar(Alu::MadLoU32, "%r_mc_col", [vreg_op("%r_mc_ck"), imm(chunk_elems as u64), vreg_op(op.first)]));
    // The piece's place: its atom's, then its row's and its chunk's bytes within the atom, swizzled as TMA swizzles them.
    body.emit(Line::scalar(Alu::ShlB32, "%r_mc_dst", [vreg_op("%r_mc_ck"), imm(chunk_bytes.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_mc_at", [vreg_op("%r_mc_dst"), imm(atom.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_mc_dst", [vreg_op("%r_mc_dst"), imm((atom - 1) as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_mc_dst", [vreg_op("%r_mc_row"), imm(atom as u64), vreg_op("%r_mc_dst")]));
    emit_swizzle(body, "%r_mc_dst", "%r_mc_n", swz_functor);
    body.emit(Line::scalar(Alu::MadLoU32, "%r_mc_dst", [vreg_op("%r_mc_at"), imm((tile_k * atom) as u64), vreg_op("%r_mc_dst")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_mc_dst", [vreg_op("%r_mc_dst"), vreg_op(stage)]));
    if op.at > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_mc_dst", [vreg_op("%r_mc_dst"), imm((op.at) as u64)]));
    }
    // A row off the part reads the operand's first row, and copies nothing of it.
    body.emit(Line::scalar(Alu::SelpU32, "%r_mc_tok", [vreg_op("%r_mc_tok"), imm(0), vreg_op("%p_mc_v")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_mc_off", [vreg_op("%r_mc_tok"), vreg_op(op.extent)]));
    if let Some(copy_bytes) = cp_bytes {
        // Contiguous `copy_bytes`-wide `cp.async` (`4`/`8`/`16` B) for gathered or non-divisible tiles.
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_col"), vreg_op(op.extent)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_mc_v", [vreg_op("%p_mc_v"), vreg_op("%p_mc")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_mc_n", [vreg_op(op.extent), vreg_op("%r_mc_col")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_mc_n", [vreg_op("%r_mc_n"), imm(chunk_elems as u64)]));
        if elem_bytes > 1 {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_mc_n", [vreg_op("%r_mc_n"), imm(elem_bytes as u64)]));
        }
        body.emit(Line::scalar(Alu::SelpU32, "%r_mc_n", [vreg_op("%r_mc_n"), imm(0), vreg_op("%p_mc_v")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_mc_col", [vreg_op("%r_mc_col"), imm(0), vreg_op("%p_mc_v")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_mc_src", [vreg_op("%r_mc_col")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_mc_off", [vreg_op("%rd_mc_off"), vreg_op("%rd_mc_src")]));
        if elem_bytes > 1 {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_mc_off", [vreg_op("%rd_mc_off"), imm(elem_bytes as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_mc_src", [vreg_op(&op.src), vreg_op("%rd_mc_off")]));
        let atom_op = CopyAtom::CpAsync { bytes: copy_bytes as u8, cache_global: copy_bytes == 16 };
        cute::emit_cp_async(body, atom_op, "%r_mc_dst", "%rd_mc_src", Some("%r_mc_n"));
    } else {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_mc_src", [vreg_op("%r_mc_col")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_mc_off", [vreg_op("%rd_mc_off"), vreg_op("%rd_mc_src")]));
        if load_bytes > 1 {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_mc_off", [vreg_op("%rd_mc_off"), imm(load_bytes as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_mc_src", [vreg_op(&op.src), vreg_op("%rd_mc_off")]));
        for word in 0..4 {
            body.emit(Line::scalar(Alu::MovU32, &format!("%r_mc_w{word}"), [imm(0)]));
        }
        let per_word = 4 / elem_bytes;
        if let (Some(read), Some(stored)) = (op.read, stored) {
            let made_as = read.hooked.program.outputs().first().map_or(Dtype::F32, |output| output.dtype);
            // Skip entire piece when out-of-bounds (`%r_mc_w0..3` already zero).
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_col"), vreg_op(op.extent)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_mc", [vreg_op("%p_mc"), vreg_op("%p_mc_v")]));
            body.emit(Line::guarded("%p_mc", true, Typed::Bra { target: format!("L_MC_{tag}_PUT") }));
            let held = read.hooked.held(crate::codegen::hooks::emit::Run {
                along: crate::codegen::hooks::Coordinate::Col,
                length: per_piece as u16,
            });
            let vec_sides = read.hooked.col_vector_sides(per_piece);
            let first_el = Element {
                row: "%r_mc_tok",
                col: "%r_mc_col",
                stored: "%r_mc_tok",
                group: read.group,
                rows: read.rows,
                cols: op.extent,
            };
            read.hooked.hold(body, &["%f_tg_e"], first_el, read.accurate, &held);
            let emit_el = |body: &mut ins::PtxBody| {
                let element = Element {
                    row: "%r_mc_tok",
                    col: "%r_mc_n",
                    stored: "%r_mc_tok",
                    group: read.group,
                    rows: read.rows,
                    cols: op.extent,
                };
                read.hooked.element_held(body, &["%f_tg_e"], element, read.accurate, &held)
            };
            let emit_el_pre = |body: &mut ins::PtxBody, idx: u32| {
                let element = Element {
                    row: "%r_mc_tok",
                    col: "%r_mc_n",
                    stored: "%r_mc_tok",
                    group: read.group,
                    rows: read.rows,
                    cols: op.extent,
                };
                read.hooked.element_held_preloaded(
                    body,
                    &["%f_tg_e"],
                    element,
                    read.accurate,
                    &held,
                    &vec_sides,
                    idx,
                    None,
                )
            };
            // Vectorized 16B packed fast path for BF16/F16 stored -> BF16/F16 product:
            // one `ld.global.v4.u32`, hoisted row sides, vectorized column sides (`%hkv*`/`%hkvp*`),
            // and packed `cvt.rn.{bf16,f16}x2.f32`.
            // Guard both remaining columns and runtime 16B address alignment so unaligned row
            // strides or partial tail pieces fall cleanly to the scalar element loop.
            if tgmm_mn_copy_vectorizes(dtype, read.stored.raw()) {
                emit_aligned_vec_in_bounds(body, "%p_mc", "%r_mc_n", "%r_mc_col", per_piece, op.extent);
                body.emit(Line::guarded("%p_mc", true, Typed::Bra { target: format!("L_MC_{tag}_TAIL") }));
                body.emit(Line::scalar(Alu::AndB64, "%rd_mc_ep", [vreg_op("%rd_mc_src"), imm(15)]));
                body.emit(Line::scalar(Alu::SetpEqU64, "%p_mc", [vreg_op("%rd_mc_ep"), imm(0)]));
                body.emit(Line::guarded("%p_mc", true, Typed::Bra { target: format!("L_MC_{tag}_TAIL") }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_w0".into(), "%r_mc_w1".into(), "%r_mc_w2".into(), "%r_mc_w3".into()], addr: ins::Addr::from("%rd_mc_src") }));
                let pair_out = Alu::pack_16x2(made_as == Dtype::Bf16);
                for w in 0..4u32 {
                    let word = format!("%r_mc_w{w}");
                    if stored == Some(Dtype::Bf16) {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_mc_e", [vreg_op(&word), imm(16)]));
                        body.emit(Line::scalar(Alu::MovB32, "%f_tg_e", [vreg_op("%r_mc_e")]));
                    } else {
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h_mc0".into(), "%h_mc1".into()], src: word.to_string().into() }));
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_tg_e", [vreg_op("%h_mc0")]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_mc_n", [vreg_op("%r_mc_col"), imm((2 * w) as u64)]));
                    let current = Element { col: "%r_mc_n", ..first_el };
                    read.hooked.load_col_vector_sides(body, current, &vec_sides, 2 * w, tag);
                    let made0 = emit_el_pre(body, 2 * w);
                    body.emit(Line::scalar(Alu::MovF32, "%f_mc_lo", [vreg_op(&made0)]));
                    if stored == Some(Dtype::Bf16) {
                        body.emit(Line::scalar(Alu::AndB32, "%r_mc_e", [vreg_op(&word), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
                        body.emit(Line::scalar(Alu::MovB32, "%f_tg_e", [vreg_op("%r_mc_e")]));
                    } else {
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_tg_e", [vreg_op("%h_mc1")]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_mc_n", [vreg_op("%r_mc_col"), imm((2 * w + 1) as u64)]));
                    let made1 = emit_el_pre(body, 2 * w + 1);
                    body.emit(Line::scalar(pair_out, "%b_mc_pk", [vreg_op(&made1), vreg_op("%f_mc_lo")]));
                    body.emit(Line::scalar(Alu::MovB32, &word, [vreg_op("%b_mc_pk")]));
                }
                body.emit(Line::instruction(Typed::Bra { target: format!("L_MC_{tag}_PUT") }));
                body.emit(Line::Label(format!("L_MC_{tag}_TAIL")));
            }
            for e in 0..per_piece {
                body.emit(Line::scalar(Alu::AddU32, "%r_mc_n", [vreg_op("%r_mc_col"), imm(e as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_n"), vreg_op(op.extent)]));
                let at = e * load_bytes;
                let shift = (e % per_word) * elem_bytes * 8;
                body.emit(Line::guarded("%p_mc", true, Typed::Bra { target: format!("L_MC_{tag}_E{e}") }));
                if at > 0 {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_mc_ep", [vreg_op("%rd_mc_src"), imm(at as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::MovU64, "%rd_mc_ep", [vreg_op("%rd_mc_src")]));
                }
                match stored {
                    Some(dt) => emit_load_in(body, ins::Space::Global, dt, "%rd_mc_ep", "%f_tg_e"),
                    None => emit_load_s8_in(body, ins::Space::Global, "%rd_mc_ep", "%f_tg_e"),
                }
                let made = emit_el(body);
                emit_tgmm_made_element(body, made_as, &made);
                match elem_bytes {
                    4 => body.emit(Line::scalar(Alu::MovU32, &format!("%r_mc_w{}", e / per_word), [vreg_op("%r_val")])),
                    2 => {
                        body.emit(Line::scalar(Alu::CvtU32U16, "%r_mc_e", [vreg_op("%uh0")]));
                        if shift > 0 {
                            body.emit(Line::scalar(Alu::ShlB32, "%r_mc_e", [vreg_op("%r_mc_e"), imm(shift as u64)]));
                        }
                        body.emit(Line::scalar(Alu::OrB32, &format!("%r_mc_w{}", e / per_word), [vreg_op(&format!("%r_mc_w{}", e / per_word)), vreg_op("%r_mc_e")]));
                    }
                    _ => {
                        body.emit(Line::scalar(Alu::MovU32, "%r_mc_e", [vreg_op("%r_val")]));
                        if shift > 0 {
                            body.emit(Line::scalar(Alu::ShlB32, "%r_mc_e", [vreg_op("%r_mc_e"), imm(shift as u64)]));
                        }
                        body.emit(Line::scalar(Alu::OrB32, &format!("%r_mc_w{}", e / per_word), [vreg_op(&format!("%r_mc_w{}", e / per_word)), vreg_op("%r_mc_e")]));
                    }
                }
                body.emit(Line::Label(format!("L_MC_{tag}_E{e}")));
            }
        } else {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_col"), vreg_op(op.extent)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_mc", [vreg_op("%p_mc"), vreg_op("%p_mc_v")]));
            body.emit(Line::guarded("%p_mc", true, Typed::Bra { target: format!("L_MC_{tag}_PUT") }));
            if op.row_align >= 16 {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_w0".into(), "%r_mc_w1".into(), "%r_mc_w2".into(), "%r_mc_w3".into()], addr: ins::Addr::from("%rd_mc_src") }));
            } else if op.row_align >= 8 {
                let half_elems = 8 / elem_bytes;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_w0".into(), "%r_mc_w1".into()], addr: ins::Addr::from("%rd_mc_src") }));
                body.emit(Line::scalar(Alu::AddU32, "%r_mc_n", [vreg_op("%r_mc_col"), imm(half_elems as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_n"), vreg_op(op.extent)]));
                body.emit(Line::guarded("%p_mc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_w2".into(), "%r_mc_w3".into()], addr: ins::Addr { base: vreg_op("%rd_mc_src"), offset: 8 } }));
            } else if op.row_align >= 4 {
                let word_elems = 4 / elem_bytes;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_w0".into()], addr: ins::Addr::from("%rd_mc_src") }));
                for w in 1..4u32 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_mc_n", [vreg_op("%r_mc_col"), imm((w * word_elems) as u64)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_n"), vreg_op(op.extent)]));
                    body.emit(Line::guarded("%p_mc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_mc_w{w}").into()], addr: ins::Addr { base: vreg_op("%rd_mc_src"), offset: (w * 4) as i64 } }));
                }
            } else {
                for e in 0..per_piece {
                    body.emit(Line::scalar(Alu::AddU32, "%r_mc_n", [vreg_op("%r_mc_col"), imm(e as u64)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_mc", [vreg_op("%r_mc_n"), vreg_op(op.extent)]));
                    let at = e * load_bytes;
                    let shift = (e % per_word) * elem_bytes * 8;
                    body.emit(Line::scalar(Alu::MovU32, "%r_mc_e", [imm(0)]));
                    if elem_bytes == 4 {
                        body.emit(Line::guarded("%p_mc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_mc_e".into()], addr: ins::Addr { base: vreg_op("%rd_mc_src"), offset: (at) as i64 } }));
                    } else if elem_bytes == 2 {
                        body.emit(Line::scalar(Alu::MovU16, "%uh_mc", [imm(0)]));
                        body.emit(Line::guarded("%p_mc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec!["%uh_mc".into()], addr: ins::Addr { base: vreg_op("%rd_mc_src"), offset: (at) as i64 } }));
                        body.emit(Line::scalar(Alu::CvtU32U16, "%r_mc_e", [vreg_op("%uh_mc")]));
                    } else {
                        body.emit(Line::guarded("%p_mc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_mc_e".into()], addr: ins::Addr { base: vreg_op("%rd_mc_src"), offset: (at) as i64 } }));
                    }
                    if shift > 0 {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_mc_e", [vreg_op("%r_mc_e"), imm(shift as u64)]));
                    }
                    body.emit(Line::scalar(Alu::OrB32, &format!("%r_mc_w{}", e / per_word), [vreg_op(&format!("%r_mc_w{}", e / per_word)), vreg_op("%r_mc_e")]));
                }
            }
        }
        body.emit(Line::Label(format!("L_MC_{tag}_PUT")));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_mc_w0"), vreg_op("%r_mc_w1"), vreg_op("%r_mc_w2"), vreg_op("%r_mc_w3")], addr: ins::Addr::from("%r_mc_dst") }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_mc_i", [vreg_op("%r_mc_i"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_MC_{tag}") }));
    body.emit(Line::Label(format!("L_MC_{tag}_DONE")));
}

/// The registers `emit_tgmm_mn_rows_copy` copies through.
pub(crate) fn tgmm_copy_registers() -> [PtxRegDecl; 7] {
    [
        PtxRegDecl::named(PtxType::Pred, &["%p_mc", "%p_mc_v"]),
        PtxRegDecl::named(PtxType::U16, &["%uh_mc"]),
        PtxRegDecl::named(PtxType::B16, &["%h_mc0", "%h_mc1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_mc_pk"]),
        PtxRegDecl::named(PtxType::F32, &["%f_mc_lo"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_mc_i", "%r_mc_row", "%r_mc_ck", "%r_mc_tok", "%r_mc_col", "%r_mc_dst", "%r_mc_at", "%r_mc_n",
                "%r_mc_e", "%r_mc_w0", "%r_mc_w1", "%r_mc_w2", "%r_mc_w3",
                "%r_mc_w4", "%r_mc_w5", "%r_mc_w6", "%r_mc_w7",
            ],
        ),
        PtxRegDecl::named(PtxType::U64, &["%rd_mc_off", "%rd_mc_src", "%rd_mc_ep"]),
    ]
}

/// Zeroes the rows of a `tgmm` stage at `%r_sbase` that TMA loaded past the step's part of its group: of its
/// `tile_k` rows from `%r_t` on, those from `%r_send` on (the next part's, the next group's, or zeros past the
/// operand). Each operand (`at`, `bytes`, `atom`) lies from byte `at` of the stage in atoms of `tile_k` MN-major rows
/// of `atom` bytes; a swizzle moves a row's pieces within the row, so a row past the part is its `atom` bytes in
/// each of its atoms. `threads` threads (`%r_tid` from 0) zero them 16 bytes at a time.
pub(crate) fn emit_tgmm_rows_past_part(body: &mut ins::PtxBody, tile_k: u32, operands: &[(u32, u32, u32)], threads: u32) {
    body.emit(Line::scalar(Alu::SubU32, "%r_mvalid", [vreg_op("%r_send"), vreg_op("%r_t")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_mz", [vreg_op("%r_mvalid"), imm(tile_k as u64)]));
    body.emit(Line::guarded("%p_mz", true, Typed::Bra { target: "L_AUX_ROWS_ZEROED".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_mzero", [imm(0)]));
    for (i, &(at, bytes, atom)) in operands.iter().enumerate() {
        let atom_rows = tile_k * atom;
        // Each thread's 16 bytes from the first row past the part on, in every atom at once.
        body.emit(Line::scalar(Alu::MulLoU32, "%r_mz", [vreg_op("%r_mvalid"), imm(atom as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_mza", [vreg_op("%r_tid"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_mz", [vreg_op("%r_mz"), vreg_op("%r_mza")]));
        body.emit(Line::Label(format!("L_AUX_ROWS_{i}")));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_mz", [vreg_op("%r_mz"), imm(atom_rows as u64)]));
        body.emit(Line::guarded("%p_mz", true, Typed::Bra { target: format!("L_AUX_ROWS_{i}_DONE") }));
        for first in (at..at + bytes).step_by(atom_rows as usize) {
            body.emit(Line::scalar(Alu::AddU32, "%r_mza", [vreg_op("%r_sbase"), vreg_op("%r_mz")]));
            if first > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_mza", [vreg_op("%r_mza"), imm(first as u64)]));
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_mzero"), vreg_op("%r_mzero"), vreg_op("%r_mzero"), vreg_op("%r_mzero")], addr: ins::Addr::from("%r_mza") }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_mz", [vreg_op("%r_mz"), imm((threads * 16) as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_AUX_ROWS_{i}") }));
        body.emit(Line::Label(format!("L_AUX_ROWS_{i}_DONE")));
    }
    body.emit(Line::Label("L_AUX_ROWS_ZEROED".into()));
}

/// Sets `pred` iff the `vec_cols`-aligned start `col` has all `vec_cols` elements strictly inside
/// `extent` (`col + (vec_cols - 1) < extent`). Because `col` is a multiple of power-of-two
/// `vec_cols`, `col + (vec_cols - 1)` never wraps in `u32` (at most `u32::MAX`).
pub(crate) fn emit_aligned_vec_in_bounds(
    body: &mut ins::PtxBody,
    pred: &str,
    tmp: &str,
    col: &str,
    vec_cols: u32,
    extent: &str,
) {
    debug_assert!(vec_cols.is_power_of_two());
    if vec_cols > 1 {
        body.emit(Line::scalar(Alu::AddU32, tmp, [vreg_op(col), imm((vec_cols - 1) as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, pred, [vreg_op(tmp), vreg_op(extent)]));
    } else {
        body.emit(Line::scalar(Alu::SetpLtU32, pred, [vreg_op(col), vreg_op(extent)]));
    }
}

/// Shared `gmm` tile-count (`%r_tn`, `%r_kt`) and thread/CTA/shared-memory prologue setup.
fn emit_gmm_tile_and_smem_setup(body: &mut ins::PtxBody, tile_n: u32, tile_k: u32) {
    emit_pos_ceil_div_u32(body, "%r_tn", "%r_N", tile_n);
    emit_pos_ceil_div_u32(body, "%r_kt", "%r_K", tile_k);
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
}

/// Ceiling division `(src - 1) / tile + 1` in `u32` for positive extents (`src >= 1`),
/// preventing `src + tile - 1` wrap-around when `src > u32::MAX - tile + 1`.
pub(crate) fn emit_pos_ceil_div_u32(body: &mut ins::PtxBody, dst: &str, src: &str, tile: u32) {
    if tile == 1 {
        if dst != src {
            body.emit(Line::scalar(Alu::MovU32, dst, [vreg_op(src)]));
        }
        return;
    }
    body.emit(Line::scalar(Alu::SubU32, dst, [vreg_op(src), imm(1)]));
    if tile.is_power_of_two() {
        body.emit(Line::scalar(Alu::ShrU32, dst, [vreg_op(dst), imm(tile.trailing_zeros() as u64)]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, dst, [vreg_op(dst), imm(tile as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), imm(1)]));
}

/// Shared `tgmm` output stride and tile-grid setup (`%rd_dw_stride`, `%r_tm`, `%r_tn`,
/// `%r_tiles_per_g`, `%r_tiles_per_sg`, `%r_total_tiles`) for positive `N, K >= 1`.
pub(crate) fn emit_tgmm_grid_setup(
    body: &mut ins::PtxBody,
    out_eb: u32,
    tile_m: u32,
    tile_n: u32,
    splits: u32,
) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_dw_stride", [vreg_op("%r_N"), vreg_op("%r_K")]));
    if out_eb > 1 {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_dw_stride", [vreg_op("%rd_dw_stride"), imm(out_eb as u64)]));
    }
    emit_pos_ceil_div_u32(body, "%r_tm", "%r_N", tile_m);
    emit_pos_ceil_div_u32(body, "%r_tn", "%r_K", tile_n);
    body.emit(Line::scalar(Alu::MulLoU32, "%r_tiles_per_g", [vreg_op("%r_tm"), vreg_op("%r_tn")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_tiles_per_sg", [vreg_op("%r_tiles_per_g"), imm(splits as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_total_tiles", [vreg_op("%r_tiles_per_sg"), vreg_op("%r_G")]));
}

/// Emits shared `tgmm` group/split/tile range setup (`%r_g, %r_sp, %r_nbase, %r_kbase, %r_sstart, %r_send`).
/// When `align_split_to > 1` (power-of-two `tile_k` for block-scaled `tgmm`), walks absolute
/// K tiles `[floor(gstart / tile_k) * tile_k, ceil(gend / tile_k) * tile_k)` (keeping empty
/// groups empty), splits whole tiles across `splits`, and computes scale-block bounds
/// `[%r_kb_lo, %r_kb_hi)` so out-of-group scale blocks substitute the unit byte.
pub(crate) fn emit_tgmm_tile_header(
    body: &mut ins::PtxBody,
    tile_m: u32,
    tile_n: u32,
    splits: u32,
    align_split_to: u32,
    blk_shift: u32,
) {
    body.emit(Line::scalar(Alu::DivU32, "%r_g", [vreg_op("%r_tile_idx"), vreg_op("%r_tiles_per_sg")]));
    body.emit(Line::scalar(Alu::RemU32, "%r_rem0", [vreg_op("%r_tile_idx"), vreg_op("%r_tiles_per_sg")]));
    body.emit(Line::scalar(Alu::DivU32, "%r_sp", [vreg_op("%r_rem0"), vreg_op("%r_tiles_per_g")]));
    body.emit(Line::scalar(Alu::RemU32, "%r_rem1", [vreg_op("%r_rem0"), vreg_op("%r_tiles_per_g")]));
    // Band-1 column-major walk (`nt` outer, `mt` inner).
    body.emit(Line::scalar(Alu::DivU32, "%r_nt", [vreg_op("%r_rem1"), vreg_op("%r_tm")]));
    body.emit(Line::scalar(Alu::RemU32, "%r_mt", [vreg_op("%r_rem1"), vreg_op("%r_tm")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_nbase", [vreg_op("%r_mt"), imm(tile_m as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_kbase", [vreg_op("%r_nt"), imm(tile_n as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_g"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_off"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_gstart".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_gend".into()], addr: ins::Addr { base: vreg_op("%rd_ep_ptr"), offset: 4 } }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_k_in", [vreg_op("%r_gstart"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_gstart", [imm(0), vreg_op("%r_gstart"), vreg_op("%p_k_in")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_k_in", [vreg_op("%r_gend"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_gend", [imm(0), vreg_op("%r_gend"), vreg_op("%p_k_in")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_gstart", [vreg_op("%r_gstart"), vreg_op("%r_M_tok")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_gend", [vreg_op("%r_gend"), vreg_op("%r_M_tok")]));
    body.emit(Line::scalar(Alu::MaxU32, "%r_gend", [vreg_op("%r_gend"), vreg_op("%r_gstart")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sstart", [vreg_op("%r_gstart")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_send", [vreg_op("%r_gend")]));
    if align_split_to > 1 {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_gstart"), vreg_op("%r_gend")]));
        if align_split_to.is_power_of_two() {
            let mask = !(align_split_to - 1);
            body.emit(Line::scalar(Alu::AndB32, "%r_glen", [vreg_op("%r_gstart"), ins::Operand::Imm(ins::Imm::Hex(mask as u64))]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sp_sz", [vreg_op("%r_gend"), imm((align_split_to - 1) as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sp_sz", [vreg_op("%r_sp_sz"), ins::Operand::Imm(ins::Imm::Hex(mask as u64))]));
        } else {
            body.emit(Line::scalar(Alu::DivU32, "%r_glen", [vreg_op("%r_gstart"), imm(align_split_to as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_glen", [vreg_op("%r_glen"), imm(align_split_to as u64)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_sp_sz", [vreg_op("%r_gend"), imm(1)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(align_split_to as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(1)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(align_split_to as u64)]));
        }
        body.emit(Line::scalar(Alu::SelpU32, "%r_sstart", [vreg_op("%r_glen"), vreg_op("%r_gstart"), vreg_op("%p_k_in")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_send", [vreg_op("%r_sp_sz"), vreg_op("%r_gstart"), vreg_op("%p_k_in")]));
        if blk_shift > 0 {
            let blk_size = 1u32 << blk_shift;
            body.emit(Line::scalar(Alu::ShrU32, "%r_kb_lo", [vreg_op("%r_gstart"), imm(blk_shift as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_kb_hi", [vreg_op("%r_gend"), imm((blk_size - 1) as u64)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_kb_hi", [vreg_op("%r_kb_hi"), imm(blk_shift as u64)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_kb_hi", [vreg_op("%r_kb_hi"), vreg_op("%r_kb_lo"), vreg_op("%p_k_in")]));
        }
        if splits > 1 {
            body.emit(Line::scalar(Alu::SubU32, "%r_glen", [vreg_op("%r_send"), vreg_op("%r_sstart")]));
            body.emit(Line::scalar(Alu::DivU32, "%r_glen", [vreg_op("%r_glen"), imm(align_split_to as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sp_sz", [vreg_op("%r_glen"), imm((splits - 1) as u64)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(splits as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(align_split_to as u64)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_glen", [vreg_op("%r_send")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sstart", [vreg_op("%r_sp"), vreg_op("%r_sp_sz"), vreg_op("%r_sstart")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_send", [vreg_op("%r_sstart"), vreg_op("%r_sp_sz")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_sstart", [vreg_op("%r_sstart"), vreg_op("%r_glen")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_send", [vreg_op("%r_send"), vreg_op("%r_glen")]));
        }
    } else if splits > 1 {
        body.emit(Line::scalar(Alu::SubU32, "%r_glen", [vreg_op("%r_gend"), vreg_op("%r_gstart")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sp_sz", [vreg_op("%r_glen"), imm((splits - 1) as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(splits as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sstart", [vreg_op("%r_sp"), vreg_op("%r_sp_sz"), vreg_op("%r_gstart")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_send", [vreg_op("%r_sstart"), vreg_op("%r_sp_sz")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_sstart", [vreg_op("%r_sstart"), vreg_op("%r_gend")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_send", [vreg_op("%r_send"), vreg_op("%r_gend")]));
    }
}

/// The value a `tgmm` stores at its output's element `[%r_g, row, col]` from its sums `reg`: the call's
/// epilogue program's first output where it has one (`hooked`, its group `%r_g`, its sides over `[G, N, K]`,
/// every further output stored at the element), else `reg` itself.
pub(crate) fn tgmm_element(
    body: &mut ins::PtxBody,
    hooked: Option<&Hooked<'_>>,
    reg: &str,
    row: &str,
    col: &str,
    accurate: bool,
) -> String {
    match hooked {
        Some(hooked) => {
            let element = Element { row, col, stored: row, group: Some("%r_g"), rows: "%r_N", cols: "%r_K" };
            hooked.element(body, &[reg], element, accurate)
        }
        None => reg.to_string(),
    }
}

/// Emits shared `tgmm` per-element store into `dW[g, n, k]`:
/// - `splits > 1`: in-kernel `red.global.add.f32` directly into pre-zeroed or in-place-aliased
///   `dW[g, n, k]` (never loads `acc_in`, avoiding double-addition when `accumulate == true`).
/// - `splits == 1`: direct overwrite (`+ acc_in[g, n, k]` when `accumulate == true`).
#[allow(clippy::too_many_arguments)]
fn emit_tgmm_store_elem(
    body: &mut ins::PtxBody,
    reg: &str,
    row_reg: &str,
    col_reg: &str,
    out_dtype: GemmOutputDType,
    accumulate: bool,
    splits: u32,
    _tag: &str,
) {
    if splits > 1 {
        debug_assert!(matches!(out_dtype, GemmOutputDType::F32));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_reg), vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(col_reg)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_red_ptr", [vreg_op("%rd_dw_g"), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::RedGlobal { op: ins::RedOp::AddF32, addr: "%rd_red_ptr".into(), src: vec![vreg_op(&reg)] }));
        return;
    }
    let side_eb = epilogue_side_elem_bytes(out_dtype);
    if accumulate {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_reg), vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(col_reg)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        if side_eb > 1 {
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(side_eb as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_acc_g"), vreg_op("%rd_ep_off")]));
        emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", out_dtype);
        body.emit(Line::scalar(Alu::AddF32, reg, [vreg_op(reg), vreg_op("%f_ep_tmp")]));
    }
    emit_epilogue_store_f32(body, reg, out_dtype, "%rd_dw_g", row_reg, col_reg, "%r_K");
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) `tcgen05.mma.cta_group::{1,2}` + double-buffered
/// TMEM split-K `tgmm` (supports both unscaled `dY[M_tok, N]` / `X[M_src, K]` on-the-fly transpose
/// and block-scaled MXFP8/NVFP4 K-major `lhs[N, M_tok]` / `rhs[K, M_tok]` via direct 2D TMA).
fn build_tgmm_blackwell(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    loads: TgmmLoads,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    build_ws_tcgen05_tgmm_kernel(spec, plan, loads, kernel_name, params, hooks)
}

/// Hopper (`sm_90a`) split-K `tgmm`, warp-specialized over a ring of `plan.stages` stages: a producer warpgroup fills
/// each stage of each tile's steps (lane 0 of its warp 0 has TMA load the operands whose rows TMA loads, `loads`'
/// `TgmmLoads::MnMajor`, and warp 1 zeroes their rows past the step's part; its other warps, or all four where TMA loads
/// neither, copy the others MN-major, or through a cooperative core-matrix transpose, `cp.async`'s arriving as they
/// land), while `plan.warpgroups` consumer warpgroups, 64 of the tile's rows each, multiply it with `wgmma.mma_async`
/// and store the tile. Every side walks the CTA's tiles alike, each tile's steps those of its part.
fn build_tgmm_hopper(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    loads: TgmmLoads,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> Result<PtxKernel, EmitError<GemmPlanError>> {
    let req = spec.req;
    let hooked = hooks.epilogue();
    let gathers = tgmm_gathers(req.gather_mode);
    let splits = plan.splits.max(1);
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let active_ctas = plan.active_ctas;
    let elem_bytes = match req.dtype {
        MmaDType::Tf32 => 4u32,
        MmaDType::Bf16 | MmaDType::F16 => 2u32,
        _ => 1u32,
    };
    let out_eb = req.output_dtype.element_bytes();
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let prod_hooked = hooks.a.is_some() || hooks.b.is_some();
    let (prod_dec_regs, cons_inc_regs) = super::persistent::hopper_gemm_setmaxnreg_budgets(
        consumer_wgs,
        prod_hooked,
        has_step_scales,
        tile_n,
    );
    let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, false);
    let desc_core = encode_smem_matrix_desc(0, lbo, sbo, 0, SwizzleMode::None);
    let n_acc_regs = tile_n / 2;
    let n_groups = tile_n / 8;
    // Rows that lie MN-major: each operand's descriptor of its atoms, and the bytes of a row of an atom.
    let mn_major = match loads {
        TgmmLoads::MnMajor { a, b } => Some((a, b)),
        TgmmLoads::KMajor | TgmmLoads::Transposed => None,
    };
    let mn_desc = |rows: MnRows| {
        let (lbo, sbo) = swizzle_mn_major_lbo_sbo(rows.swizzle, tile_k);
        encode_smem_matrix_desc(0, lbo, sbo, 0, rows.swizzle)
    };
    let (desc_a, desc_b) = mn_major.map_or((desc_core, desc_core), |(a, b)| (mn_desc(a), mn_desc(b)));
    let mn_atoms = mn_major.map(|(a, b)| {
        (stage_atom_bytes(req.dtype, a.swizzle, tile_m), stage_atom_bytes(req.dtype, b.swizzle, tile_n))
    });
    // A consumer warpgroup's 64 rows of A, MN-major atoms or core matrices alike: 64 rows of the step's `tile_k` on.
    let cwg_a_stride_bytes = 64 * row_bytes;
    let (a_tma, b_tma) = mn_major.map_or((false, false), |(a, b)| (a.tma, b.tma));
    let tx_bytes = u32::from(a_tma) * a_bytes + u32::from(b_tma) * b_bytes;
    let tma = tx_bytes > 0;
    // The operands the producer's threads copy: MN-major ones TMA does not load, or both through the transpose.
    let copied: Vec<(MnCopy<'_>, char)> = match mn_major {
        Some((a, b)) => tgmm_mn_copies(
            req,
            (a, b),
            (tile_m, tile_n),
            a_bytes,
            gathers,
            tgmm_reads(hooks, gathers, req.accurate),
            ("%r_nbase", "%r_kbase"),
        )
        .into_iter()
        .filter_map(|(rows, copy, tag)| (!rows.tma).then_some((copy, tag)))
        .collect(),
        None => Vec::new(),
    };
    let copies = !copied.is_empty() || mn_major.is_none();
    // Where TMA loads an operand, lane 0 of warp 0 issues its loads onto a barrier of their own and warp 1 waits for
    // them, zeroes their rows past the step's part and arrives on the stage's full barrier, every lane; the producer's
    // other warps copy, each thread arriving twice (`Arrival::Copies`).
    let copier_threads = if tma { 64 } else { 128 };
    let full_arrivals = 32 * u32::from(tma) + 2 * copier_threads * u32::from(copies);
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let loaded_bars = empty_bars + stages * 8;

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(640));
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_tgmm_operands(&mut body, loads);
    emit_load_global_ptr(&mut body, "%rd_off", "p_offsets");
    emit_group_grad_inputs(&mut body, spec, hooks, gathers);
    if has_step_scales {
        emit_load_global_ptrs(&mut body, &[("%rd_sfa", "p_sfa"), ("%rd_sfb", "p_sfb")]);
    }

    emit_tgmm_grid_setup(&mut body, out_eb, tile_m, tile_n, splits);

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_twg", [vreg_op("%r_tid"), imm(127)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rel", [vreg_op("%r_twg"), imm(1)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(full_bars as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(empty_bars as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tmad_bars", [vreg_op("%r_smem"), imm(loaded_bars as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
    for s in 0..stages {
        let off = s * 8;
        body.emit(Line::instruction(Typed::MbarInit { addr: ("%r_full_bars", off).into(), arrivals: imm(full_arrivals.into()) }));
        body.emit(Line::instruction(Typed::MbarInit { addr: ("%r_empty_bars", off).into(), arrivals: imm(consumer_wgs.into()) }));
        if tma {
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_tmad_bars"), offset: off as i64 }, arrivals: imm(1) }));
        }
    }
    body.emit(Line::Label("L_MBAR_DONE".into()));
    body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Each side's walk of the CTA's tiles: a tile's group, split, rows and columns, and its steps, those of its part
    // (`%r_kt`, none where the part is empty), which `steps` walks and leaves to `L_<p>T_NEXT`; past the last, `done`.
    let walk = |body: &mut ins::PtxBody, p: &str, done: &str, steps: &mut dyn FnMut(&mut ins::PtxBody)| {
        body.emit(Line::scalar(Alu::MovU32, "%r_tile_idx", [vreg_op("%r_cx")]));
        WsRing::start(body);
        body.emit(Line::Label(format!("L_{p}T_LOOP")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_tile_idx"), vreg_op("%r_total_tiles")]));
        body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: done.to_string() }));
        // A step-scaled product's parts of a group's rows are whole steps, so no stage spans two.
        emit_tgmm_tile_header(body, tile_m, tile_n, splits, if has_step_scales { 128 } else { 1 }, 0);
        body.emit(Line::scalar(Alu::SubU32, "%r_kt", [vreg_op("%r_send"), vreg_op("%r_sstart")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kt", [vreg_op("%r_kt"), imm((tile_k - 1) as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_kt", [vreg_op("%r_kt"), imm(tile_k as u64)]));
        steps(body);
        body.emit(Line::Label(format!("L_{p}T_NEXT")));
        body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm(active_ctas as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_{p}T_LOOP") }));
    };
    let ring = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();

    body.emit(Line::scalar(Alu::SetpGeU32, "%p_cons", [vreg_op("%r_tid"), imm(128)]));
    body.emit(Line::guarded("%p_cons", false, Typed::Bra { target: "L_CONSUMER".into() }));
    body.emit(Line::instruction(Typed::SetMaxNReg { raise: false, count: prod_dec_regs }));
    if let (true, Some((a, b)), Some((atom_a, atom_b))) = (tma, mn_major, mn_atoms) {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_tid"), imm(64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: if copies { "L_PROD_COPY" } else { "L_PROD_EXIT" }.into() }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_tid"), imm(32)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_PROD_ZERO".into() }));
        // Lane 0 of warp 0 has TMA load each step's `[tile_k, columns]` rows of the operands it loads, as they lie,
        // onto the stage's barrier of its loads.
        body.emit(Line::instruction(Typed::ElectSync { dst: None, pred: "%p_wrap".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }));
        let loads_ring = WsRing::acquiring(stages, stage_stride, "%r_tmad_bars", "%r_empty_bars");
        walk(&mut body, "P", "L_PROD_EXIT", &mut |body: &mut ins::PtxBody| {
            let load = |body: &mut ins::PtxBody, kidx: &str, sbase: &str, bar: &str| {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tld", [vreg_op(kidx), imm(tile_k as u64), vreg_op("%r_sstart")]));
                if a.tma {
                    emit_tma_kn_b_atoms(
                        body, req.dtype, a.swizzle, tile_k, tile_m, "%rd_tmap_a", sbase, "%r_nbase", "%r_tld", None,
                        ("%rd_tmap_a", "%r_nbase"), bar, false, TmaLoadCluster::Local,
                    );
                }
                if b.tma {
                    body.emit(Line::scalar(Alu::AddU32, "%r_bbase", [vreg_op(sbase), imm(a_bytes as u64)]));
                    emit_tma_kn_b_atoms(
                        body, req.dtype, b.swizzle, tile_k, tile_n, "%rd_tmap_b", "%r_bbase", "%r_kbase", "%r_tld", None,
                        ("%rd_tmap_b", "%r_kbase"), bar, false, TmaLoadCluster::Local,
                    );
                }
            };
            rings.push(loads_ring.produce(body, ("P", "L_PK_LOOP", "L_PT_NEXT"), Arrival::Transactions(tx_bytes), load));
        });
        // Warp 1 waits for each step's loads, zeroes their rows past the step's part (the next part's, the next
        // group's), and arrives on the stage's full barrier.
        body.emit(Line::Label("L_PROD_ZERO".into()));
        body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(32)]));
        let loaded = [(a, (0, a_bytes, atom_a)), (b, (a_bytes, b_bytes, atom_b))]
            .into_iter()
            .filter_map(|(rows, operand)| rows.tma.then_some(operand))
            .collect::<Vec<_>>();
        let raw = RawSlots { rows: "%r_tmad_bars", moved: None };
        walk(&mut body, "Z", "L_PROD_EXIT", &mut |body: &mut ins::PtxBody| {
            let zero = |body: &mut ins::PtxBody, kidx: &str, _sbase: &str| {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_t", [vreg_op(kidx), imm(tile_k as u64), vreg_op("%r_sstart")]));
                emit_tgmm_rows_past_part(body, tile_k, &loaded, 32);
            };
            rings.push(ring.settle_staged(body, ("Z", "L_ZK_LOOP", "L_ZT_NEXT"), raw, zero));
        });
    }
    if copies {
        // The copying threads stage each step's rows of the operands TMA does not load, `cp.async`'s arriving on the
        // stage's full barrier as they land: MN-major as they lie, or both operands through the transpose.
        body.emit(Line::Label("L_PROD_COPY".into()));
        if tma {
            body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(64)]));
        }
        let arrival = Arrival::Copies { proxied: true };
        walk(&mut body, "A", "L_PROD_EXIT", &mut |body: &mut ins::PtxBody| {
            let copy = |body: &mut ins::PtxBody, kidx: &str, sbase: &str, _bar: &str| {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_t", [vreg_op(kidx), imm(tile_k as u64), vreg_op("%r_sstart")]));
                if mn_major.is_some() {
                    for (copy, tag) in &copied {
                        emit_tgmm_mn_rows_copy(
                            body, req.dtype, *copy, (tile_k, copier_threads), (sbase, "%r_t"), true,
                            &format!("H{tag}"),
                        );
                    }
                } else {
                    emit_tgmm_transpose_stage(
                        body,
                        elem_bytes,
                        tile_m,
                        tile_n,
                        tile_k,
                        a_bytes,
                        row_bytes,
                        copier_threads,
                        gathers,
                        tgmm_reads(hooks, gathers, req.accurate),
                        true,
                        "%r_nbase",
                        "%r_kbase",
                        sbase,
                    );
                }
            };
            rings.push(ring.produce(body, ("A", "L_AK_LOOP", "L_AT_NEXT"), arrival, copy));
        });
    }
    body.emit(Line::Label("L_PROD_EXIT".into()));
    body.emit(Line::instruction(Typed::Ret));

    // Consumer warpgroups: each multiplies its 64 rows of every tile's steps, then stores them.
    let tgmm_ep = hopper_smem_epilogue(req, plan, ProductPath::Wgmma);
    body.emit(Line::Label("L_CONSUMER".into()));
    body.emit(Line::instruction(Typed::SetMaxNReg { raise: true, count: cons_inc_regs }));
    body.emit(Line::scalar(Alu::SubU32, "%r_tid", [vreg_op("%r_tid"), imm(128)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_cwg", [vreg_op("%r_tid"), imm(7)]));
    let a_cwg_reg = crate::codegen::ir::emit_hopper_cwg_a_offset(&mut body, consumer_wgs, cwg_a_stride_bytes);
    if let Some(ep) = tgmm_ep {
        body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_twg"), imm(5)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_twg"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_lquad", [vreg_op("%r_ln"), imm(3)]));
        emit_hopper_ep_smem_base(&mut body, req.output_dtype, ep, consumer_wgs);
    }
    let product = WarpgroupStage::plan(
        req.dtype, [tile_m, tile_n, tile_k], plan.threads_per_block,
        mn_atoms.map_or([Packing::Core; 2], |(a, b)| [Packing::ContiguousOuter(a), Packing::ContiguousOuter(b)]),
        (desc_a, desc_b), a_bytes,
    ).map_err(|e| EmitError::Internal(e.to_string()))?;
    walk(&mut body, "C", "L_CONS_DONE", &mut |body: &mut ins::PtxBody| {
        for fi in 0..n_acc_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            if has_step_scales {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        }
        // Each step's products of its stage, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
        let multiply = |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_t", [vreg_op(kidx), imm(tile_k as u64), vreg_op("%r_sstart")]));
            product.emit(body, sbase, a_cwg_reg);
        };
        // Blockwise FP8: the step's products scaled into the sums, which the next step's start again from zero.
        let promote = |body: &mut ins::PtxBody, _kidx: &str| {
            if has_step_scales {
                emit_promote_tgmm_step(body, n_groups);
                for fi in 0..n_acc_regs {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
            }
        };
        // Step scales read each step's products as they land; plain sums leave them in flight.
        rings.push(if has_step_scales {
            ring.consume_wgmma_read(body, copies, multiply, promote)
        } else {
            ring.consume_wgmma(body, copies, None, multiply)
        });

        if has_step_scales {
            for fi in 0..n_acc_regs {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [vreg_op(&format!("%f_s{fi}"))]));
            }
        }
        if splits > 1 {
            // A split of no rows adds nothing.
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_kdone", [vreg_op("%r_kt"), imm(0)]));
            body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_CT_NEXT".into() }));
        }
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_g")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_dw_stride")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dw_g", [vreg_op("%rd_dw"), vreg_op("%rd_ep_off")]));
        if spec.epilogue_scales.has_b_column_scales {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_g"), vreg_op("%r_K")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_b_col_s", [vreg_op("%rd_b_col_all"), vreg_op("%rd_ep_off")]));
        }
        if req.accumulate && splits == 1 {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_g")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_dw_stride")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_acc_g", [vreg_op("%rd_acc_in"), vreg_op("%rd_ep_off")]));
        }
        let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
        // Table 139: warp `w` of the consumers holds rows `16w + g` and `16w + g + 8` from `%r_nbase`.
        body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_lquad", [vreg_op("%r_ln"), imm(3)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_lquad"), imm(1)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_w4"), imm(16), vreg_op("%r_nbase")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_grp")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_N")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_N")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_kbase"), vreg_op("%r_pr")]));
        if let Some(ep) = tgmm_ep {
            let ep_groups = ep.cols / 8;
            let coalesced_acc = req.accumulate
                && splits == 1
                && matches!(req.output_dtype, GemmOutputDType::F32);
            let scalar_acc = req.accumulate && splits == 1 && !coalesced_acc;
            let single = hooked.as_ref().filter(|hook| hook.is_pure_single_output()
                && !spec.epilogue_scales.has_input_scales() && !scalar_acc);
            let needs_elem_ep = hooked.is_some()
                || spec.epilogue_scales.has_input_scales()
                || scalar_acc;
            body.emit(Line::scalar(Alu::MadLoU32, "%r_ep_row", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_nbase")]));
            for s in 0..ep.subtiles {
                let g_start = s * ep_groups;
                if let Some(hook) = single {
                    emit_hopper_pure_single_subtile(
                        body,
                        hook,
                        g_start,
                        ep_groups,
                        None,
                        ("%r_gr0", "%r_gr1"),
                        "%r_cbase",
                        ("%r_N", "%r_K"),
                        req.accurate,
                    );
                } else if needs_elem_ep {
                    for g in g_start..g_start + ep_groups {
                        emit_fragment_elem_quad(
                            body, (req, spec.epilogue_scales, false, hooked.as_ref()),
                            (g * 4, 0, g * 8, false),
                            ("%r_gr0", "%r_gr1", "%r_cbase", "%r_K", "%r_N", "%r_K", Some("%r_g")),
                            (None, None, scalar_acc.then_some("%rd_acc_g"), b_col_ptr), &format!("L_HTE_{g}_"),
                            super::epilogue::keep_fragment_value,
                        );
                    }
                }
                emit_hopper_smem_coalesced_subtile_stores(
                    body,
                    ep,
                    s,
                    consumer_wgs,
                    req.output_dtype,
                    false,
                    if splits > 1 {
                        HopperCoalescedStoreMode::ReduceF32
                    } else {
                        HopperCoalescedStoreMode::Direct
                    },
                    coalesced_acc.then_some("%rd_acc_g"),
                    "%rd_dw_g",
                    "%r_kbase",
                    "%r_N",
                    "%r_K",
                    "T",
                );
            }
        } else {
            for g in 0..n_groups {
                emit_fragment_elem_quad(
                    body, (req, spec.epilogue_scales, false, hooked.as_ref()),
                    (g * 4, 0, g * 8, false),
                    ("%r_gr0", "%r_gr1", "%r_cbase", "%r_K", "%r_N", "%r_K", Some("%r_g")),
                    (None, None, None, b_col_ptr), &format!("L_HTE_{g}_"),
                    |body, out, _, rreg, _, tag| {
                        emit_tgmm_store_elem(
                            body, out, rreg, "%r_gcol", req.output_dtype, req.accumulate, splits, tag,
                        );
                    },
                );
            }
        }
    });
    body.emit(Line::Label("L_CONS_DONE".into()));
    emit_pdl_consumer_exit(&mut body, req.uses_pdl, consumer_threads);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_tdone", "%p_kdone", "%p_v", "%p_r_in", "%p_k_in", "%p_wrap", "%p_r0_ok", "%p_r1_ok", "%p_col_ok",
                "%p_store", "%p_sp0", "%p_t0", "%p_rel", "%p_mz", "%p_cons", "%p_wait", "%p_held",
                "%p_cwg1", "%p_ev_vec", "%p_m_ok",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2", "%b_stm0", "%b_stm1", "%b_stm2", "%b_stm3"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_tok", "%r_M_src", "%r_tm", "%r_tn", "%r_tiles_per_g",
                "%r_tiles_per_sg", "%r_total_tiles", "%r_tid", "%r_cx", "%r_smem", "%r_tile_idx",
                "%r_stage", "%r_par", "%r_epar", "%r_kt", "%r_kidx", "%r_boff", "%r_hoff", "%r_pbar", "%r_fbar",
                "%r_psbase",
                "%r_full_bars", "%r_empty_bars", "%r_tmad_bars", "%r_g", "%r_rem0", "%r_sp", "%r_rem1", "%r_mt", "%r_nt", "%r_nbase",
                "%r_kbase", "%r_gstart", "%r_gend", "%r_glen", "%r_sp_sz", "%r_sstart", "%r_send",
                "%r_t", "%r_sbase", "%r_el", "%r_lr", "%r_lt", "%r_gc", "%r_gt", "%r_val",
                "%r_soff", "%r_dst", "%r_tmp", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_slot", "%r_twg", "%r_w4", "%r_ln",
                "%r_grp", "%r_lquad", "%r_pr", "%r_gr0", "%r_gr1", "%r_cbase", "%r_gcol", "%r_cvt", "%r_cwg", "%r_cwg_a",
                "%r_bbase", "%r_bcol_u", "%r_mvalid", "%r_mz", "%r_mza", "%r_mzero", "%r_tld",
                "%r_ep_wg_base", "%r_stm_row", "%r_stm_base", "%r_stm_a", "%r_st0", "%r_st1", "%r_st2",
                "%r_ep_r0", "%r_ep_r1", "%r_ep_row", "%r_ep_col", "%r_ev_lrow", "%r_ev_row", "%r_red_al",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_dy", "%rd_x", "%rd_tmap_a", "%rd_tmap_b", "%rd_off", "%rd_gath", "%rd_b_col_all", "%rd_b_col_s",
                "%rd_acc_in", "%rd_acc_g", "%rd_acc_ptr", "%rd_dw", "%rd_dw_g", "%rd_dw_stride", "%rd_smem",
                "%rd_da", "%rd_db", "%rd_ep_off", "%rd_ep_ptr", "%rd_red_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep0", "%f_ep1", "%f_ep2", "%f_ep3",
                "%f_acc0", "%f_acc1", "%f_acc2", "%f_acc3",
            ],
        ),
    ];
    let mut reg_decls = reg_decls;
    reg_decls.extend(tgmm_stage_registers());
    reg_decls.extend(tgmm_copy_registers());
    if has_step_scales {
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_s", n_acc_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_rs0", "%f_rs1", "%f_cs"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_sfa", "%rd_sfb", "%rd_sfb_k"]),
            PtxRegDecl::named(PtxType::U32, &["%r_step"]),
        ]);
    }

    Ok(block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(1), None), Some("smem_pool".into()),
        reg_decls, crate::codegen::sync_check::checked(body, &rings),
    ))
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` split-K `tgmm`.
/// A grouped Hopper kernel gradient's 128-row step of blockwise FP8 (`StepScales1x128`) added into its sums: each
/// accumulator (Table 139: output rows `g`, `g + 8` of its warp's 16 from `%r_nbase`, columns `2t`, `2t + 1` of each 8
/// from `%r_kbase`) times its row's scale of the step (`sfa[step][row]`, `[M / 128, N]`) and its column's
/// (`sfb[step][col]`, `[M / 128, K]`), the step the one holding the stage's first row (`%r_t / 128`, each group's rows
/// whole steps); rows past N and columns past K add nothing.
fn emit_promote_tgmm_step(body: &mut ins::PtxBody, n_groups: u32) {
    emit_hopper_step_scale_promote(
        body,
        n_groups,
        StepPromoteMode::Tgmm,
        |body| {
            body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_tid"), imm(5)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_pr", [vreg_op("%r_ln"), imm(3)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_pr"), imm(1)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_w4"), imm(16), vreg_op("%r_nbase")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_grp")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_kbase"), vreg_op("%r_pr")]));
        },
        "%r_cbase",
    );
}

fn emit_tgmm_lane_origin(body: &mut impl ins::EmitPtx, warp_m: u32, warp_n: u32) {
    body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_pr", [vreg_op("%r_ln"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_pr"), imm(1)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_rbase", [vreg_op("%r_wmi"), imm(warp_m.into()), vreg_op("%r_grp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_rbase", [vreg_op("%r_nbase"), vreg_op("%r_rbase")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_cbase", [vreg_op("%r_wni"), imm(warp_n.into()), vreg_op("%r_pr")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_kbase"), vreg_op("%r_cbase")]));
}

/// A grouped `mma.sync` kernel gradient's 128-row step of blockwise FP8 (`StepScales1x128`) added into its sums: each
/// accumulator (an `m16n8` atom's: rows `g`, `g + 8` of its warp's from `%r_nbase`, columns `2t`, `2t + 1` from
/// `%r_kbase`) times its row's scale of the step (`sfa[step][row]`, `[M / 128, N]`) and its column's
/// (`sfb[step][col]`, `[M / 128, K]`), the step the one holding the stage's first row (`%r_t / 128`); rows past N and
/// columns past K add nothing.
fn emit_promote_tgmm_mma_sync_step(body: &mut ins::PtxBody, (m_atoms, n_atoms): (u32, u32), (warp_m, warp_n): (u32, u32)) {
    body.emit(Line::scalar(Alu::ShrU32, "%r_step", [vreg_op("%r_t"), imm(7)]));
    emit_tgmm_lane_origin(body, warp_m, warp_n);
    for (base, extent, at) in [("%rd_sfa", "%r_N", "%rd_sfa_s"), ("%rd_sfb", "%r_K", "%rd_sfb_k")] {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_step"), vreg_op(extent)]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, at, [vreg_op(base), vreg_op("%rd_ep_off")]));
    }
    // The scale at `index` of the step's `[extent]` scales at `at`, zero past the extent.
    let scale = |body: &mut ins::PtxBody, reg: &str, index: &str, extent: &str, at: &str, label: String| {
        body.emit(Line::scalar(Alu::MovF32, reg, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op(index), vreg_op(extent)]));
        body.emit(Line::guarded("%p_m_ok", true, Typed::Bra { target: label.to_string() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(index), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(at), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![reg.into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::Label(label.to_string()));
    };
    for mi in 0..m_atoms {
        body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
        scale(body, "%f_rs0", "%r_gr0", "%r_N", "%rd_sfa_s", format!("L_PMR0_{mi}"));
        scale(body, "%f_rs1", "%r_gr1", "%r_N", "%rd_sfa_s", format!("L_PMR1_{mi}"));
        for ni in 0..n_atoms {
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_cbase"), imm((ni * 8) as u64)]));
            scale(body, "%f_cs0", "%r_gcol", "%r_K", "%rd_sfb_k", format!("L_PMC0_{mi}_{ni}"));
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(1)]));
            scale(body, "%f_cs1", "%r_gcol", "%r_K", "%rd_sfb_k", format!("L_PMC1_{mi}_{ni}"));
            let fb = (mi * n_atoms + ni) * 4;
            for (reg, row, col) in [(fb, "%f_rs0", "%f_cs0"), (fb + 1, "%f_rs0", "%f_cs1"), (fb + 2, "%f_rs1", "%f_cs0"), (fb + 3, "%f_rs1", "%f_cs1")] {
                body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op(&row), vreg_op(&col)]));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_s{reg}"), [vreg_op(&format!("%f{reg}")), vreg_op("%f_sc"), vreg_op(&format!("%f_s{reg}"))]));
            }
        }
    }
}

fn build_tgmm_mma_sync(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
    hooks: Hooks<'_>,
) -> PtxKernel {
    let req = spec.req;
    let hooked = hooks.epilogue();
    let gathers = tgmm_gathers(req.gather_mode);
    let splits = plan.splits.max(1);
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let stage_stride = plan.stage_stride_bytes;
    let threads_per_block = plan.threads_per_block;
    let active_ctas = plan.active_ctas;
    let elem_bytes = match req.dtype {
        MmaDType::Tf32 => 4u32,
        MmaDType::Bf16 | MmaDType::F16 => 2u32,
        _ => 1u32,
    };
    let out_eb = req.output_dtype.element_bytes();
    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let m_atoms = ((tile_m / 2) / 16).max(1);
    let n_atoms = ((tile_n / 2) / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m = (tile_m / 2).max(16);
    let warp_n = (tile_n / 2).max(8);
    let warp_m_bytes = warp_m * row_bytes;
    let warp_n_bytes = warp_n * row_bytes;

    let mut body = ins::PtxBody::from(Vec::<Line>::with_capacity(420));
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(&mut body, &[("%rd_dy", "p_dy"), ("%rd_x", "p_x"), ("%rd_off", "p_offsets")]);
    emit_group_grad_inputs(&mut body, spec, hooks, gathers);

    emit_tgmm_grid_setup(&mut body, out_eb, tile_m, tile_n, splits);

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.emit(Line::scalar(Alu::MovB32, "%r_sfa", [ins::Operand::Imm(ins::Imm::Hex(unit_sf as u64))]));
        body.emit(Line::scalar(Alu::MovB32, "%r_sfb", [ins::Operand::Imm(ins::Imm::Hex(unit_sf as u64))]));
    }

    body.emit(Line::scalar(Alu::ShrU32, "%r_w", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wmi", [vreg_op("%r_w"), imm(1)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_wni", [vreg_op("%r_w"), imm(1)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wm", [vreg_op("%r_wmi"), imm(warp_m_bytes as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_wn", [vreg_op("%r_wni"), imm(warp_n_bytes as u64)]));
    super::epilogue::emit_matrix_byte_offsets(&mut body, [row_bytes; 2]);

    // Blockwise FP8 (`StepScales1x128`): each 128-row step's products summed apart, then added into `%f_s*` times
    // its output rows' and columns' scales (`emit_promote_tgmm_mma_sync_step`).
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    if has_step_scales {
        for name in ["sfa", "sfb"] {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![format!("%rd_{name}").into()], addr: ins::Addr { base: ins::Operand::Symbol(format!("p_{name}")), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, &format!("%rd_{name}"), [vreg_op(&format!("%rd_{name}"))]));
        }
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_tile_idx", [vreg_op("%r_cx")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::Label("L_TILE_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_tile_idx"), vreg_op("%r_total_tiles")]));
    body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: "L_EXIT".into() }));
    // A step-scaled product's parts of a group's rows are whole steps, so no stage spans two.
    emit_tgmm_tile_header(&mut body, tile_m, tile_n, splits, if has_step_scales { 128 } else { 1 }, 0);

    for fi in 0..n_acc_regs {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        if has_step_scales {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_s{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_did_k", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_t", [vreg_op("%r_sstart")]));
    body.emit(Line::Label("L_T_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_t"), vreg_op("%r_send")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_EPILOGUE".into() }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sbase", [vreg_op("%r_stage"), imm(stage_stride as u64), vreg_op("%r_smem")]));

    emit_tgmm_transpose_stage(
        &mut body,
        elem_bytes,
        tile_m,
        tile_n,
        tile_k,
        a_bytes,
        row_bytes,
        threads_per_block,
        gathers,
        tgmm_reads(hooks, gathers, req.accurate),
        false,
        "%r_nbase",
        "%r_kbase",
        "%r_sbase",
    );
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    }

    for ks in 0..k_subtiles {
        let sub_off = ks * k_sub_stride_bytes;
        for mi in 0..m_atoms {
            let a_off = mi * 16 * row_bytes + sub_off;
            body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_wm"), vreg_op("%r_la")]));
            if a_off > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), imm(a_off as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), vreg_op("%r_sbase")]));
            cute::emit_ldmatrix(
                &mut body,
                CopyAtom::LdMatrix { matrices: 4, transpose: false },
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3"],
                "%r_aaddr",
            );
            for ni in 0..n_atoms {
                let b_off = a_bytes + ni * 8 * row_bytes + sub_off;
                body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_wn"), vreg_op("%r_lb")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), imm(b_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_sbase")]));
                cute::emit_ldmatrix(
                    &mut body,
                    CopyAtom::LdMatrix { matrices: 2, transpose: false },
                    &["%r_fb0", "%r_fb1"],
                    "%r_baddr",
                );
                emit_mma_sync_quad(
                    &mut body, req.dtype, "%f", (mi * n_atoms + ni) * 4, 0, ["%r_fb0", "%r_fb1"], false,
                );
            }
        }
    }
    if has_step_scales {
        emit_promote_tgmm_mma_sync_step(&mut body, (m_atoms, n_atoms), (warp_m, warp_n));
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::MovU32, "%r_did_k", [imm(1)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op("%r_stage"), imm(plan.stages as u64)]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_stage".into(), srcs: vec![imm(0)] }));
    body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(tile_k as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_T_LOOP".into() }));

    body.emit(Line::Label("L_EPILOGUE".into()));
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [vreg_op(&format!("%f_s{fi}"))]));
        }
    }
    if splits > 1 {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_kdone", [vreg_op("%r_did_k"), imm(0)]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_SKIP_EPILOGUE".into() }));
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_g")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_dw_stride")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dw_g", [vreg_op("%rd_dw"), vreg_op("%rd_ep_off")]));
    if req.accumulate && splits == 1 {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_g")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_dw_stride")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_acc_g", [vreg_op("%rd_acc_in"), vreg_op("%rd_ep_off")]));
    }
    emit_tgmm_lane_origin(&mut body, warp_m, warp_n);
    if spec.epilogue_scales.has_b_column_scales {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_g"), vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_b_col_s", [vreg_op("%rd_b_col_all"), vreg_op("%rd_ep_off")]));
    }
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    if let Some(ep_chunk_n) = mma_sync_smem_atomic_reduce_chunk(
        req,
        plan,
        hooked.is_some(),
        spec.epilogue_scales.has_input_scales(),
        false,
    ) {
        emit_mma_sync_smem_atomic_reduce_f32(
            &mut body,
            (warp_m, warp_n, m_atoms, n_atoms, ep_chunk_n),
            ("%r_nbase", "%r_kbase", "%r_N", "%r_K"),
            ("%r_ep_base", "%r_ep_swz", "%r_slot"),
            "TSR",
            |body, val, row, col, tag| {
                emit_tgmm_store_elem(body, val, row, col, req.output_dtype, false, splits, tag);
            },
        );
    } else {
        for mi in 0..m_atoms {
            body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_rbase"), imm((mi * 16) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_N")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_N")]));
            for ni in 0..n_atoms {
                emit_fragment_elem_quad(
                    &mut body, (req, spec.epilogue_scales, false, hooked.as_ref()),
                    ((mi * n_atoms + ni) * 4, 0, ni * 8, false),
                    ("%r_gr0", "%r_gr1", "%r_cbase", "%r_K", "%r_N", "%r_K", Some("%r_g")),
                    (None, None, None, b_col_ptr), &format!("L_TE_{mi}_{ni}_"),
                    |body, out, _, rreg, _, tag| {
                        emit_tgmm_store_elem(
                            body, out, rreg, "%r_gcol", req.output_dtype, req.accumulate, splits, tag,
                        );
                    },
                );
            }
        }
    }

    body.emit(Line::Label("L_SKIP_EPILOGUE".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_tile_idx", [vreg_op("%r_tile_idx"), imm(active_ctas as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_TILE_LOOP".into() }));

    body.emit(Line::Label("L_EXIT".into()));
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_tdone", "%p_kdone", "%p_v", "%p_r_in", "%p_k_in", "%p_wrap", "%p_r0_ok",
                "%p_r1_ok", "%p_col_ok", "%p_store", "%p_sp0",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::bank(PtxType::B32, "%r_fa", (m_atoms.min(4) * 4).max(4)),
        PtxRegDecl::bank(PtxType::B32, "%r_sfab", m_atoms.clamp(1, 4)),
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb", "%b_qf16x2"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_tok", "%r_M_src", "%r_tm", "%r_tn", "%r_tiles_per_g",
                "%r_tiles_per_sg", "%r_total_tiles", "%r_tid", "%r_cx", "%r_smem", "%r_w",
                "%r_wmi", "%r_wni", "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb",
                "%r_tile_idx", "%r_stage", "%r_g", "%r_rem0", "%r_sp", "%r_rem1", "%r_mt",
                "%r_nt", "%r_nbase", "%r_kbase", "%r_gstart", "%r_gend", "%r_glen", "%r_sp_sz",
                "%r_sstart", "%r_send", "%r_t", "%r_did_k", "%r_sbase", "%r_el", "%r_lr", "%r_lt", "%r_gc",
                "%r_gt", "%r_val", "%r_soff", "%r_dst", "%r_tmp", "%r_aaddr", "%r_baddr", "%r_slot",
                "%r_ln", "%r_grp", "%r_pr", "%r_rbase", "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol",
                "%r_cvt", "%r_ep_base", "%r_ep_swz",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_dy", "%rd_x", "%rd_off", "%rd_gath", "%rd_b_col_all", "%rd_b_col_s",
                "%rd_acc_in", "%rd_acc_g", "%rd_dw", "%rd_dw_g", "%rd_dw_stride", "%rd_smem",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_red_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(PtxType::F32, &["%f_ab_ts", "%f_ep_tmp"]),
    ];
    let mut reg_decls = reg_decls;
    reg_decls.extend(tgmm_stage_registers());
    let reg_decls = if has_step_scales {
        let mut decls = reg_decls;
        decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_s", n_acc_regs),
            PtxRegDecl::named(PtxType::F32, &["%f_rs0", "%f_rs1", "%f_cs0", "%f_cs1", "%f_sc"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_sfa", "%rd_sfb", "%rd_sfa_s", "%rd_sfb_k"]),
            PtxRegDecl::named(PtxType::U32, &["%r_step"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_m_ok"]),
        ]);
        decls
    } else {
        reg_decls
    };

    block_kernel(
        kernel_name, params, [threads_per_block, 1, 1],
        (Some(1), None), Some("smem_pool".into()),
        reg_decls, body,
    )
}

/// Emits MoE weight-gradient grouped GEMM (`emit_grouped_tgmm_ptx`):
/// `dW[split, g, n, k] = sum_{t in split(group g)} dY[t, n] * X[row_of(t), k]`
/// with native Blackwell `tcgen05` + double-buffered TMEM, Hopper `wgmma`, and Ampere/Ada/SM120
/// `mma.sync`, optional zero-copy `gather_indices` (`GatheredSteps`), hardware-derived split-K
/// (`plan.splits`), and `grid_block_n = 1` column-major band walk across `sm_80`..`sm_120a`.
pub fn emit_grouped_tgmm_ptx(spec: GroupedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_grouped_tgmm_ptx_with_facts(spec, facts)
}

/// Emits a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel forced onto the deterministic
/// single-split overwrite schedule (`splits = 1`, `zeroed_ret_indices = []`, optional alias) so
/// raw FFI / non-pre-zeroing backends never require pre-zeroed reduction outputs.
pub fn emit_grouped_tgmm_ptx_overwrite(
    spec: GroupedGemmSpec,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    let req = GemmPlanRequest { requested_splits: 1, ..spec.req };
    emit_grouped_tgmm_ptx_with_facts(GroupedGemmSpec { req, ..spec }, facts)
}

/// Plans a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel under explicit
/// [`NvidiaTargetFacts`] without emitting PTX or running `audit_protocol`.
pub fn plan_grouped_tgmm_with_facts(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    plan_grouped_tgmm_called(spec, facts, Hooks::default())
}

/// Validates single-launch `tgmm` split policy for `hooks`: rejects explicit `requested_splits > 1`
/// with an epilogue program (callers requesting parallel split-K with a hook use `plan_grouped_tgmm_pair`),
/// while defaulting auto (`requested_splits == 0`) single-launch hooked calls to 1 split.
fn tgmm_single_launch_spec(
    spec: GroupedGemmSpec,
    hooks: Hooks<'_>,
) -> Result<GroupedGemmSpec, GemmPlanError> {
    if hooks.epilogue.is_some() {
        if spec.req.requested_splits > 1 {
            return Err(GemmPlanError::ProgramUnfit);
        }
        Ok(GroupedGemmSpec { req: GemmPlanRequest { requested_splits: 1, ..spec.req }, ..spec })
    } else {
        Ok(spec)
    }
}

fn tgmm_sums_bytes(req: GemmPlanRequest) -> Result<u64, GemmPlanError> {
    u64::from(req.groups)
        .checked_mul(u64::from(req.n))
        .and_then(|v| v.checked_mul(u64::from(req.k)))
        .and_then(|v| v.checked_mul(4))
        .ok_or(GemmPlanError::InvalidDimensions)
}

/// `plan_grouped_tgmm_with_facts` of a call storing its sums through an epilogue program (`hooks.epilogue`,
/// its lane each element's sum, its sides over the output's `[G, N, K]`, its group the element's, its one
/// output the element stored). Rejects explicit `requested_splits > 1` with an epilogue hook in single-launch
/// mode; use [`plan_grouped_tgmm_pair`] for parallel split-K hooked TGMM.
pub fn plan_grouped_tgmm_called(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    let spec = tgmm_single_launch_spec(spec, hooks)?;
    plan_grouped_tgmm_internal(spec, facts, hooks, false)
}

fn tgmm_operand_tma_boxes(
    req: GemmPlanRequest,
    plan: GemmLaunchPlan,
    loads: TgmmLoads,
) -> [Option<(u32, u32, SwizzleMode)>; 2] {
    let (box_a, box_b) = derive_gemm_box_mn(plan, req.epilogue);
    match loads {
        TgmmLoads::KMajor => [Some((box_a, plan.tile_k, plan.swizzle)), Some((box_b, plan.tile_k, plan.swizzle))],
        TgmmLoads::MnMajor { a, b } => [
            a.tma.then_some((if a.gather4 { 1 } else { plan.tile_k }, box_a, a.swizzle)),
            b.tma.then_some((if b.gather4 { 1 } else { plan.tile_k }, box_b, b.swizzle)),
        ],
        TgmmLoads::Transposed => [None, None],
    }
}

fn plan_grouped_tgmm_internal(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    is_sums: bool,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    // An epilogue's further outputs lie `[rows, cols]`, one group's; an operand's program reads its elements
    // (`emit_tgmm_transpose_stage`), whose columns no packing's groups lie along.
    let packed = [hooks.a, hooks.b].into_iter().flatten().any(|read| matches!(read.stored, Stored::Packed(_)));
    if packed || hooks.epilogue.is_some_and(|program| program.outputs().len() > 1 || program.sums_rows()) {
        return Err(GemmPlanError::ProgramUnfit.into());
    }
    hooks.admitted(spec.req, spec.round_pre_act, facts)?;
    let is_block_scaled_in = matches!(
        spec.req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    // A kernel gradient's one cotangent buffer: B in parts is a product's alone.
    if !matches!(spec.req.kind, GemmKernelKind::GroupedTgmm)
        || spec.b_kn
        || spec.b_parts != 1
        || spec.round_pre_act
        || spec.epilogue_scales.has_out_tensor_scale_buf
        || (spec.input_tiled_scales && !is_block_scaled_in)
        || facts.target_sm != spec.target_sm
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let gathers = tgmm_gathers(req.gather_mode);
    let admit_plan = |plan: &GemmLaunchPlan, _swz: Option<SwizzleMode>| -> Result<(), GemmPlanError> {
        let loads = TgmmLoads::planned(req, *plan, hooks.reads());
        // Block-scaled codes lie transposed (`[N, M]`, `[K, M]`), their rows the products' columns: no table gathers them.
        if is_block_scaled_in
            && (!plan.family.uses_tmem()
                || loads != TgmmLoads::KMajor
                || gathers != [false, false])
        {
            return Err(GemmPlanError::TileUnsupportedOnFamily);
        }
        for (arg, box_dims) in tgmm_operand_tma_boxes(req, *plan, loads).into_iter().enumerate() {
            if let Some((outer, inner, swizzle)) = box_dims {
                derive_expected_tma_spec(arg as u8, 2, outer, inner, req.dtype, swizzle)
                    .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
            }
        }
        legalize_gemm_isa_request(spec.target_sm, req, *plan, plan.family, facts)?;
        Ok(())
    };
    let (_, plan, _) = crate::codegen::cost::cheapest_gemm_launch(
        req,
        &facts,
        (false, 1),
        hooks.reads(),
        crate::codegen::cost::OperandReadHooks::from_hooks(hooks),
        crate::codegen::cost::DrainMode::from_epilogue(
            if is_sums { GemmEpilogueScales::default() } else { spec.epilogue_scales },
            if is_sums { Hooks { epilogue: None, ..hooks } } else { hooks },
            crate::codegen::cost::PairMode::Whole,
        )
        .with_tiled_scales(spec.input_tiled_scales, spec.input_tiled_scales),
        None,
        admit_plan,
    )?;
    let splits = plan.splits.max(1);
    let loads = TgmmLoads::planned(req, plan, hooks.reads());
    let isa_plan =
        legalize_gemm_isa_request(spec.target_sm, req, plan, plan.family, facts)?;

    let bs_tag = if is_block_scaled_in || matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
        format!("_{}", req.scale_mode.tag())
    } else {
        String::new()
    };
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let align_tag = match loads {
        TgmmLoads::MnMajor { a, b } => {
            let mut s = String::new();
            if !a.tma {
                let aa = mn_row_byte_align(req.dtype, req.n);
                if aa < 16 {
                    s.push_str(&format!("_ra{aa}"));
                }
            }
            if !b.tma {
                let ba = mn_row_byte_align(req.dtype, req.k);
                if ba < 16 {
                    s.push_str(&format!("_rb{ba}"));
                }
            }
            s
        }
        _ => String::new(),
    };
    let cl_tag = if plan.cluster_ctas > 1 { format!("_cl{}", plan.cluster_ctas) } else { String::new() };
    let narrow_ep = super::ring::blackwell_epilogue_narrow(req, plan);
    let spec_key = format!(
        "rime_tgmm_{}_{}_sp{}_{}{}{}{}{}{}{}{}{}{}{}{}{}_{}x{}x{}s{}_{}",
        req.dtype.ptx_elem(),
        req.output_dtype.tag(),
        splits,
        match gathers {
            [false, false] => "seq",
            [true, false] => "gtok",
            [false, true] => "gath",
            [true, true] => "gboth",
        },
        loads.tag(),
        align_tag,
        bs_tag,
        if spec.input_tiled_scales { "_its" } else { "" },
        if plan.uses_cta_group_2 { "_cg2" } else { "" },
        cl_tag,
        sc_tag,
        if req.accumulate { "_accum" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        if narrow_ep { "_nrw" } else { "" },
        hooks.tag(),
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_tgmm_{}", req.dtype.tag()),
        &spec_key,
    );

    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = grouped_output_mask(req.output_dtype);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let e4m3_u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E4M3Fn);
    let e8m0_u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E8M0Fnu);
    let d_any = DimConstraint::AnyPos;
    // The output's rows are A's columns and its columns B's: dimension 0 of block-scaled codes laid transposed
    // (`[N, M]`, `[K, M]`), else dimension 1.
    let dim = u8::from(!is_block_scaled_in);
    let (rows, cols) = (Extent::of(0, dim), Extent::of(1, dim));
    let (eq_dy_n, eq_x_k) = (rows.whole(), cols.whole());

    let mut ab = GemmAbiBuilder::new(14);
    let operands = tgmm_operand_tma_boxes(req, plan, loads);
    for (arg, (box_dims, (map, pointer))) in operands.into_iter().zip([("tmap_a", "p_dy"), ("tmap_b", "p_x")]).enumerate() {
        let arg = arg as u8;
        if let Some((outer, inner, swizzle)) = box_dims {
            let tma = derive_expected_tma_spec(arg, 2, outer, inner, req.dtype, swizzle)
                .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?;
            ab.push_tma_param(map, FormalParamRole::TmaInput(arg), tma);
        } else {
            ab.push_ptr_param(pointer, FormalParamRole::DeviceArg(arg));
        }
    }
    ab.push_ptr_param("p_offsets", FormalParamRole::DeviceArg(2));

    let offsets_dim = if is_sums { DimConstraint::Fixed(u64::from(req.groups) + 1) } else { DimConstraint::AtLeast(2) };
    ab.arg_specs = if is_block_scaled_in {
        let m_rule = match req.scale_mode {
            GemmScaleMode::BlockScaledMxFp8 => DimConstraint::LogicalMultipleOf(32),
            GemmScaleMode::BlockScaledNvFp4 => DimConstraint::LogicalMultipleOf(64),
            _ => d_any,
        };
        vec![
            gemm_buf_2d(in_mask, d_any, m_rule),
            FormalBufferSpec { same_dtype_as_arg: Some(0), ..gemm_buf_2d(in_mask, d_any, DimConstraint::EqArgDim { arg: 0, dim: 1 }) },
            gemm_buf_1d(s32_mask, offsets_dim),
        ]
    } else {
        let x_rows_dim = if gathers == [false, false] { DimConstraint::EqArgDim { arg: 0, dim: 0 } } else { d_any };
        let columns = |width: u32, read: Option<super::hooked::Read<'_>>| match (loads, req.dtype.checked_tile_bytes(1)) {
            (TgmmLoads::MnMajor { .. }, Some(bytes)) if read.is_none() => {
                let align = mn_row_byte_align(req.dtype, width);
                if align > bytes { DimConstraint::LogicalMultipleOf(align / bytes) } else { d_any }
            }
            _ => d_any,
        };
        let [a_mask, b_mask] = [hooks.a, hooks.b].map(|read| read.map_or(in_mask, |read| read.stored.buffer_mask()));
        let b_same = (hooks.a.is_none() && hooks.b.is_none()).then_some(0);
        vec![
            gemm_buf_2d(a_mask, d_any, columns(req.n, hooks.a)),
            FormalBufferSpec { same_dtype_as_arg: b_same, ..gemm_buf_2d(b_mask, x_rows_dim, columns(req.k, hooks.b)) },
            gemm_buf_1d(s32_mask, offsets_dim),
        ]
    };

    if is_block_scaled_in {
        let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
        let logical_div = if is_nvfp4 { 16u16 } else { 32u16 };
        let sf_mask = if is_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
        if spec.input_tiled_scales {
            let m_scale_tiles = DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
            for (name, arg) in [("p_sfa", 0u8), ("p_sfb", 1u8)] {
                ab.push_device_arg(name, FormalBufferSpec {
                    dtype_mask: sf_mask,
                    rank: Some(4),
                    dims: [DimConstraint::CeilDivArgDim { arg, dim: 0, div: 128 }, m_scale_tiles, DimConstraint::Fixed(32), DimConstraint::Fixed(16), d_any],
                    same_dtype_as_arg: None,
                });
            }
        } else {
            let m_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
            ab.push_device_arg("p_sfa", gemm_buf_2d(sf_mask, eq_dy_n, m_blocks));
            ab.push_device_arg("p_sfb", gemm_buf_2d(sf_mask, eq_x_k, m_blocks));
        }
    } else if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
        let steps = DimConstraint::DivArgDim { arg: 0, dim: 0, div: 128 };
        ab.push_device_arg("p_sfa", gemm_buf_2d(f32_mask, steps, DimConstraint::EqArgDim { arg: 0, dim: 1 }));
        ab.push_device_arg("p_sfb", gemm_buf_2d(f32_mask, steps, DimConstraint::EqArgDim { arg: 1, dim: 1 }));
    }
    let table_a = gathers[0].then(|| {
        ab.push_device_arg("p_gather_a", gemm_buf_1d(s32_mask, if gathers[1] { d_any } else { DimConstraint::EqArgDim { arg: 1, dim: 0 } }))
    });
    if gathers[1] {
        ab.push_device_arg("p_gather", gemm_buf_1d(s32_mask, DimConstraint::EqArgDim { arg: table_a.unwrap_or(0), dim: 0 }));
    }
    let groups_dim = DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 };
    ab.push_epilogue_scales(spec.epilogue_scales, gemm_buf_2d(f32_mask, groups_dim, eq_x_k), false);
    if req.accumulate {
        ab.push_acc_in(gemm_buf_3d(out_mask, groups_dim, eq_dy_n, eq_x_k), splits > 1);
    }

    if is_sums {
        ab.push_scratch("p_dw", FormalScratchSpec {
            min_align: 16,
            size_factors: [
                ScratchFactor::SubArgDim { arg: 2, dim: 0, sub: 1 },
                ScratchFactor::ArgDim { arg: 0, dim },
                ScratchFactor::ArgDim { arg: 1, dim },
                ScratchFactor::Fixed(4),
            ],
            needs_initialized: true,
            writes_output: true,
            unique_writes: false,
        });
    } else {
        ab.push_ret("p_dw", gemm_buf_3d(out_mask, groups_dim, eq_dy_n, eq_x_k));
    }
    let (n_r, k_r, mt_r, ms_r) = if is_block_scaled_in {
        let m_rule = |arg| if req.dtype.is_block_scaled_fp4() {
            ScalarParamRule::EqArgLogicalDiv { arg, dim: 1, div: 1 }
        } else {
            ScalarParamRule::EqArgDim { arg, dim: 1 }
        };
        (ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDim { arg: 1, dim: 0 }, m_rule(0), m_rule(1))
    } else {
        (
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
            ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
            ScalarParamRule::EqArgDim { arg: table_a.unwrap_or(0), dim: 0 },
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        )
    };
    ab.push_scalar_u32s(&[
        ("p_groups", ScalarParamRule::SubArgDim { arg: 2, dim: 0, sub: 1 }),
        ("p_n", n_r), ("p_k", k_r), ("p_m_tok", mt_r), ("p_m_src", ms_r),
    ]);
    if table_a.is_some() {
        ab.push_scalar_u32("p_m_a", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    }

    if let Some(hooked) = hooks.epilogue() {
        let mut allowed_aliases = std::mem::take(&mut ab.allowed_aliases);
        hooked.declare_epilogue(&mut ab.declared(), Extents { rows, cols, groups: groups_dim }, &mut allowed_aliases, false)?;
        ab.allowed_aliases = allowed_aliases;
    }
    for (read, role, arg) in [(hooks.a, Role::A, 0u8), (hooks.b, Role::B, 1u8)] {
        let Some(read) = read else { continue };
        let extents = Extents { rows: Extent::of(arg, 0), cols: Extent::of(arg, 1), groups: groups_dim };
        Hooked::of(read.program, role).declare(&mut ab.declared(), extents)?;
    }
    let zeroed_ret_indices = if !is_sums && splits > 1 && !req.accumulate { vec![0] } else { Vec::new() };
    let grid = [GridDimRule::Fixed(plan.active_ctas), GridDimRule::Fixed(1), GridDimRule::Fixed(1)];
    let (params, formal_abi) = ab.finish(
        (plan.threads_per_block, plan.cluster_ctas, grid, plan.smem_bytes),
        req.dtype.is_block_scaled_fp4(),
        zeroed_ret_indices,
    );

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family: plan.family,
        b_kn_swz: None,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel under explicit
/// [`NvidiaTargetFacts`]. Its parts of the rows, where it has several, are added up by `red.global.add.f32`.
pub fn emit_grouped_tgmm_ptx_with_facts(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    emit_grouped_tgmm_ptx_called(spec, facts, Hooks::default())
}

/// `emit_grouped_tgmm_ptx_with_facts` of a call storing its sums through an epilogue program
/// (`plan_grouped_tgmm_called`).
pub fn emit_grouped_tgmm_ptx_called(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let spec = tgmm_single_launch_spec(spec, hooks)?;
    let planned = plan_grouped_tgmm_internal(spec, facts, hooks, false)?;
    emit_tgmm_from_planned(spec, facts, hooks, planned)
}

fn emit_tgmm_from_planned(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
    planned: PlannedGemmKernel,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let kernel = match plan.family {
        ProductPath::Tcgen05 => build_tgmm_blackwell(
            spec,
            plan,
            TgmmLoads::planned(spec.req, plan, hooks.reads()),
            planned.kernel_name,
            planned.params,
            hooks,
        ),
        ProductPath::Wgmma => build_tgmm_hopper(
            spec,
            plan,
            TgmmLoads::planned(spec.req, plan, hooks.reads()),
            planned.kernel_name,
            planned.params,
            hooks,
        )?,
        ProductPath::MmaSync(_) => {
            build_tgmm_mma_sync(spec, plan, planned.kernel_name, planned.params, hooks)
        }
    };
    certify_kernel(
        Emitter::GroupedTgmm,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

#[allow(clippy::type_complexity)]
fn plan_tgmm_pair<'a>(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'a>,
) -> Result<Option<(SplitPair<PlannedGemmKernel>, GroupedGemmSpec, Hooks<'a>)>, EmitError<GemmPlanError>> {
    check_gemm_grouped_caps(spec.req)?;
    let splits_itself = spec.req.output_dtype == GemmOutputDType::F32
        && !spec.epilogue_scales.any()
        && hooks.epilogue.is_none();
    if splits_itself
        || spec.req.requested_splits == 1
        || spec.req.scale_mode.is_per_step()
    {
        return Ok(None);
    }
    let packed = [hooks.a, hooks.b]
        .into_iter()
        .flatten()
        .any(|read| matches!(read.stored, Stored::Packed(_)));
    let bad_ep = hooks
        .epilogue
        .is_some_and(|p| p.outputs().len() > 1 || p.sums_rows());
    if packed || bad_ep {
        if hooks.epilogue.is_some() {
            return Err(GemmPlanError::ProgramUnfit.into());
        }
        return Ok(None);
    }
    hooks.admitted(spec.req, spec.round_pre_act, facts)?;
    let is_block_scaled_in = matches!(
        spec.req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    if !matches!(spec.req.kind, GemmKernelKind::GroupedTgmm)
        || spec.b_kn
        || spec.b_parts != 1
        || spec.round_pre_act
        || spec.epilogue_scales.has_out_tensor_scale_buf
        || (spec.input_tiled_scales && !is_block_scaled_in)
        || facts.target_sm != spec.target_sm
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let sums_spec = GroupedGemmSpec {
        req: spec.req.fp32_sums(),
        epilogue_scales: GemmEpilogueScales::default(),
        ..spec
    };
    let sums_hooks = Hooks { epilogue: None, ..hooks };
    let sums = match plan_grouped_tgmm_internal(sums_spec, facts, sums_hooks, true) {
        Err(EmitError::Plan(_)) if hooks.epilogue.is_none() && spec.req.requested_splits == 0 => {
            return Ok(None);
        }
        other => other?,
    };
    let Some(sums_plan) = sums.launch_plan.filter(|plan| plan.splits > 1) else {
        if spec.req.requested_splits > 1 {
            return Err(GemmPlanError::TileUnsupportedOnFamily.into());
        }
        return Ok(None);
    };
    if hooks.epilogue.is_none() && spec.req.requested_splits == 0 {
        // For unhooked non-FP32 TGMM, only take the 2-launch split pair when CM02 confirms it beats
        // the single-launch whole kernel (matching `persistent.rs::plan_pair`).
        if let Ok(whole) = plan_grouped_tgmm_internal(spec, facts, hooks, false)
            && let Some(whole_plan) = whole.launch_plan
        {
            let tiled_sf = (spec.input_tiled_scales, spec.input_tiled_scales);
            let single = crate::codegen::cost::gemm_product_seconds_mode_tiled(
                &spec.req,
                &whole_plan,
                &facts,
                false,
                hooks,
                spec.epilogue_scales,
                crate::codegen::cost::PairMode::Whole,
                tiled_sf,
            )?;
            let split = crate::codegen::cost::gemm_product_seconds_mode_tiled(
                &spec.req,
                &sums_plan,
                &facts,
                false,
                hooks,
                spec.epilogue_scales,
                crate::codegen::cost::PairMode::Atomic,
                tiled_sf,
            )?;
            if let (Some(single_s), Some(split_s)) = (single, split)
                && split_s >= single_s
            {
                return Ok(None);
            }
        }
    }
    let req = spec.req;
    let threads = finish_threads(req.k, facts);
    let isa_plan = legalize_gemm_aux_request(
        crate::codegen::gemm::epilogue::gemm_finish_aux_isa_req(spec.target_sm, req.dtype, threads),
        facts,
        req.dtype,
        req.output_dtype,
    )?;

    let dim = u8::from(!is_block_scaled_in);
    let (rows, cols) = (Extent::of(0, dim), Extent::of(1, dim));
    let (eq_dy_n, eq_x_k) = (rows.whole(), cols.whole());
    let out_mask = grouped_output_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let groups_dim = DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 };

    let mut ab = GemmAbiBuilder::new(14);
    ab.arg_specs = vec![
        sums.formal_abi.arg_specs[0],
        sums.formal_abi.arg_specs[1],
        sums.formal_abi.arg_specs[2],
    ];
    ab.arg_specs[0].dims[usize::from(dim)] = DimConstraint::Fixed(req.n.into());
    ab.arg_specs[1].dims[usize::from(dim)] = DimConstraint::Fixed(req.k.into());
    ab.arg_specs[2].dims[0] = DimConstraint::Fixed(u64::from(req.groups) + 1);
    ab.push_scratch("p_sums", FormalScratchSpec {
        min_align: 16,
        size_factors: [
            ScratchFactor::SubArgDim { arg: 2, dim: 0, sub: 1 },
            ScratchFactor::ArgDim { arg: 0, dim },
            ScratchFactor::ArgDim { arg: 1, dim },
            ScratchFactor::Fixed(4),
        ],
        needs_initialized: true,
        writes_output: false,
        unique_writes: false,
    });
    let scales = spec.epilogue_scales;
    ab.push_epilogue_scales(scales, gemm_buf_2d(f32_mask, groups_dim, eq_x_k), false);
    if req.accumulate {
        ab.push_acc_in(gemm_buf_3d(out_mask, groups_dim, eq_dy_n, eq_x_k), false);
    }
    ab.push_ret("p_dw", gemm_buf_3d(out_mask, groups_dim, eq_dy_n, eq_x_k));
    ab.push_scalar_u32s(&[
        ("p_groups", ScalarParamRule::Fixed(req.groups)),
        ("p_n", ScalarParamRule::Fixed(req.n)),
        ("p_k", ScalarParamRule::Fixed(req.k)),
    ]);
    if let Some(hooked) = hooks.epilogue() {
        let mut allowed_aliases = std::mem::take(&mut ab.allowed_aliases);
        hooked.declare_epilogue(&mut ab.declared(), Extents { rows, cols, groups: groups_dim }, &mut allowed_aliases, false)?;
        ab.allowed_aliases = allowed_aliases;
    }
    let grid = [GridDimRule::Fixed(req.n), GridDimRule::Fixed(req.groups), GridDimRule::Fixed(1)];
    let (params, formal_abi) = ab.finish((threads, 1, grid, 0), false, Vec::new());

    // Map caller operands:
    //   [0..lead_sums]: dY, X, offsets, input_scales, gathers
    //   [lead_sums..lead_sums+ep_extra]: epilogue_scales, acc_in, epilogue_sides
    //   [lead_sums+ep_extra..]: read_a_sides, read_b_sides
    let read_sides = hooks.a.map_or(0, |r| r.program.sides().len() as u32)
        + hooks.b.map_or(0, |r| r.program.sides().len() as u32);
    let lead_sums = sums.formal_abi.arg_specs.len() as u32 - read_sides;
    let ep_extra = formal_abi.arg_specs.len() as u32 - 3;
    let sums_operands: Vec<u32> = (0..lead_sums)
        .chain(lead_sums + ep_extra..lead_sums + ep_extra + read_sides)
        .collect();
    let finish_operands: Vec<u32> = (0..3)
        .chain(lead_sums..lead_sums + ep_extra)
        .collect();

    let sc_tag = if scales.any() { format!("_sc{:x}", scales.to_mask()) } else { String::new() };
    let spec_key = format!(
        "rime_tgmm_finish_{}_sp{}_t{}{}{}{}{}_{}",
        req.output_dtype.tag(),
        sums_plan.splits,
        threads,
        sc_tag,
        if req.accumulate { "_accum" } else { "" },
        if req.accurate { "_accurate" } else { "" },
        Hooks { a: None, b: None, ..hooks }.tag(),
        spec.target_sm.ptx_arch_name().unwrap_or("sm_100a"),
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_tgmm_finish_{}", req.output_dtype.tag()),
        &spec_key,
    );
    let finish = PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: None,
        exec_family: facts.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    };
    let pair = SplitPair {
        sums,
        finish,
        sums_operands,
        finish_operands,
        scratch_bytes: tgmm_sums_bytes(req)?,
        zero_scratch: true,
    };
    Ok(Some((pair, sums_spec, sums_hooks)))
}

/// Plans a hooked `tgmm` split-K reduction pair (`sums` + `finish`): returns `Some` when an epilogue hook
/// is present and split-K (`splits > 1`) is chosen or requested, or `None` when a single launch suffices.
pub fn plan_grouped_tgmm_pair(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<Option<SplitPair<PlannedGemmKernel>>, EmitError<GemmPlanError>> {
    Ok(plan_tgmm_pair(spec, facts, hooks)?.map(|(pair, _, _)| pair))
}

/// Emits a hooked `tgmm` split-K reduction pair (`plan_grouped_tgmm_pair`), each launch certified.
pub fn emit_grouped_tgmm_pair(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    hooks: Hooks<'_>,
) -> Result<Option<SplitPair<GeneratedKernel>>, EmitError<GemmPlanError>> {
    let Some((pair, sums_spec, sums_hooks)) = plan_tgmm_pair(spec, facts, hooks)? else {
        return Ok(None);
    };
    let SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch } = pair;
    let sums = emit_tgmm_from_planned(sums_spec, facts, sums_hooks, sums)?;
    let PlannedGemmKernel { isa_plan, formal_abi, kernel_name, params, threads_per_block, .. } = finish;
    let kernel = build_gemm_split_finish_kernel(
        SplitFinishMode::Tgmm { req: spec.req, scales: spec.epilogue_scales },
        hooks,
        threads_per_block,
        kernel_name,
        params,
    );
    let finish = certify_kernel(Emitter::GroupedTgmm, facts, isa_plan, 0, kernel, formal_abi)?;
    Ok(Some(SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch }))
}
