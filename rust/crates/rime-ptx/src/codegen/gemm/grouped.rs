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

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec,
    GridDimRule, ScalarParamRule, ScratchFactor, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::{self, CopyAtom, MmaAtom, TmaCopyMode, WgmmaA};
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    GemmEpilogueScales, HopperCoalescedStoreMode, PlannedGemmKernel, TmaLoadCluster, TileRowSource,
    emit_apply_epilogue_input_scales_f32, emit_apply_gated_input_scales_f32, emit_epilogue_load_f32,
    emit_epilogue_store_f32, emit_gated_pair_f32, emit_gmm_unrouted_tail_fill,
    emit_hopper_smem_coalesced_subtile_stores, emit_load_block_scale_word,
    emit_load_epilogue_scales, emit_pdl_consumer_exit, emit_planar_snake_coords, emit_resolve_tile_row, emit_stage_kn_b_tile_to_smem,
    NMinorB, StageLayout, emit_mma_sync_quad, emit_mma_sync_row_swizzle,
    emit_mma_sync_smem_atomic_reduce_f32, emit_stage_rowmajor_tile_to_smem,
    emit_step_scale_column, emit_step_scale_row, mma_sync_row_swizzle,
    mma_sync_smem_atomic_reduce_chunk, reg_quad,
    emit_tma_kn_b_atoms, epilogue_side_elem_bytes, legalize_gemm_aux_request,
    legalize_gemm_isa_request, smem_offset_expr, step_scale_registers, step_scale_row,
    validate_gemm_round_pre_act,
};
use crate::codegen::gemm::gemv::{emit_e2m1_nib_to_f32, emit_e4m3_byte_to_f32, emit_ue8m0_byte_to_f32};
use crate::codegen::gemm::hooked::{
    Declared, Element, Extents, Hooked, Hooks, Role, Stored, element_type, epilogue_element,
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
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, core_matrix_lbo_sbo, encode_smem_matrix_desc,
    swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::tma::{BufferDType, emit_swizzle, tma_atom_bytes, tma_atom_subtile_offset};

/// Initializes per-warpgroup Hopper epilogue SMEM base and `stmatrix`/row offsets.
fn emit_hopper_ep_smem_base(
    body: &mut Vec<String>,
    output_dtype: GemmOutputDType,
    ep: crate::codegen::gemm::persistent::HopperTmaEpilogue,
    consumer_wgs: u32,
) {
    if consumer_wgs > 1 {
        body.push("setp.eq.u32 %p_cwg1, %r_cwg, 1;".into());
    }
    body.push(format!("add.u32 %r_ep_wg_base, %r_smem, {};", ep.base_offset));
    body.push(format!("mad.lo.u32 %r_ep_wg_base, %r_cwg, {}, %r_ep_wg_base;", ep.bufs * ep.sub_bytes));
    if matches!(output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16) {
        body.push("shl.b32 %r_stm_row, %r_w4, 4;".into());
        body.push("and.b32 %r_st0, %r_ln, 15;".into());
        body.push("add.u32 %r_stm_row, %r_stm_row, %r_st0;".into());
        body.push(format!("mul.lo.u32 %r_stm_base, %r_stm_row, {};", ep.atom_bytes));
        body.push("shr.u32 %r_st0, %r_ln, 4;".into());
        body.push("shl.b32 %r_st0, %r_st0, 4;".into());
        body.push("add.u32 %r_stm_base, %r_stm_base, %r_st0;".into());
    } else {
        body.push("shl.b32 %r_st1, %r_w4, 4;".into());
        body.push("add.u32 %r_st1, %r_st1, %r_grp;".into());
        body.push(format!("mul.lo.u32 %r_ep_r0, %r_st1, {};", ep.atom_bytes));
        body.push(format!("add.u32 %r_ep_r1, %r_ep_r0, {};", 8 * ep.atom_bytes));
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
pub(crate) fn emit_bank_group(body: &mut Vec<String>, bg: BankGroup) {
    if bg == BankGroup::Offset {
        body.push("add.u32 %r_gw, %r_g, %r_first;".into());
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
pub(crate) fn emit_load_first(body: &mut Vec<String>, bg: BankGroup) {
    match bg {
        BankGroup::PerGroup => {}
        BankGroup::Shared => {
            body.push("mov.u32 %r_gw, 0;".into());
        }
        BankGroup::Offset => {
            body.push("ld.param.u64 %rd_first, [p_first];".into());
            body.push("cvta.to.global.u64 %rd_first, %rd_first;".into());
            body.push("ld.global.u32 %r_first, [%rd_first];".into());
            body.push("ld.param.u32 %r_room, [p_bank];".into());
            body.push("ld.param.u32 %r_gw, [p_groups];".into());
            body.push("sub.u32 %r_room, %r_room, %r_gw;".into());
            body.push("setp.ge.u32 %p_first, %r_first, 0x80000000;".into());
            body.push("selp.u32 %r_first, 0, %r_first, %p_first;".into());
            body.push("min.u32 %r_first, %r_first, %r_room;".into());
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
pub(crate) fn emit_load_scatter(body: &mut Vec<String>, scatter: bool) {
    if scatter {
        body.push("ld.param.u64 %rd_sct, [p_scatter];".into());
        body.push("cvta.to.global.u64 %rd_sct, %rd_sct;".into());
    }
}

/// The register holding the output row the product's `row` lies at: `scatter[row]`, loaded into `stored`
/// (where `ok` holds, when given), where the call scatters its rows; else `row` itself. A scattered row the
/// output does not have (a negative or past `%r_M_out`) clears `ok`, so that nothing is stored for it; with no
/// `ok`, `%p_sct` says whether it has it.
pub(crate) fn emit_scattered_row<'r>(
    body: &mut Vec<String>,
    scatter: bool,
    row: &'r str,
    ok: Option<&str>,
    stored: &'r str,
) -> &'r str {
    if !scatter {
        return row;
    }
    let guard = ok.map_or_else(String::new, |ok| format!("@{ok} "));
    body.push(format!("mov.u32 {stored}, {row};"));
    body.push(format!("{guard}mul.wide.u32 %rd_sct_at, {row}, 4;"));
    body.push(format!("{guard}add.u64 %rd_sct_at, %rd_sct, %rd_sct_at;"));
    body.push(format!("{guard}ld.global.u32 {stored}, [%rd_sct_at];"));
    body.push(format!("setp.lt.u32 %p_sct, {stored}, %r_M_out;"));
    if let Some(ok) = ok {
        body.push(format!("and.pred {ok}, {ok}, %p_sct;"));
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
    body: &mut Vec<String>,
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
    body.push(format!("add.u32 {b_base_reg}, {a_base_reg}, {a_bytes};"));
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
        body.push(format!("add.u32 %r_bcol_u, {n_reg}, {up_rows};"));
    } else if swiglu_b_segments == 4 {
        let q = rows_b / 4;
        body.push(format!("add.u32 %r_bcol_u, {n_reg}, {up_rows};"));
        body.push(format!("add.u32 %r_bcol_g1, {n_reg}, {q};"));
        body.push(format!("add.u32 %r_bcol_u1, %r_bcol_g1, {up_rows};"));
    }
    let emit_atom_loads = |body: &mut Vec<String>, a_dst: &str, b_dst: &str| {
        if load_a {
            cute::emit_tma_copy(body, 2, tma_mode, a_dst, a_map, &[k_reg, m_reg]);
        }
        if b_kn_swz.is_some() || !load_b {
            return;
        }
        if swiglu_b_segments == 2 {
            let seg_bytes = (rows_b / 2) * atom_bytes;
            let dst1 = smem_offset_expr(b_dst, seg_bytes);
            cute::emit_tma_copy(body, 3, tma_mode, b_dst, b_map, &[k_reg, n_reg, g_reg]);
            cute::emit_tma_copy(body, 3, tma_mode, &dst1, up_map, &[k_reg, "%r_bcol_u", g_reg]);
        } else if swiglu_b_segments == 4 {
            let q_bytes = (rows_b / 4) * atom_bytes;
            for (sidx, row_r, map) in [
                (0u32, n_reg, b_map),
                (1, "%r_bcol_u", up_map),
                (2, "%r_bcol_g1", b_map),
                (3, "%r_bcol_u1", up_map),
            ] {
                let dst = smem_offset_expr(b_dst, sidx * q_bytes);
                cute::emit_tma_copy(body, 3, tma_mode, &dst, map, &[k_reg, row_r, g_reg]);
            }
        } else {
            cute::emit_tma_copy(body, 3, tma_mode, b_dst, b_map, &[k_reg, n_reg, g_reg]);
        }
    };
    if !load_a && (b_kn_swz.is_some() || !load_b) {
        return;
    }
    if let Some(tag) = loop_tag.filter(|_| num_atoms > 1 && b_kn_swz.is_none() && (load_a || load_b)) {
        body.push("mov.u32 %r_tmp, 0;".into());
        if load_a {
            body.push(format!("mov.u32 %r_dst, {a_base_reg};"));
        }
        body.push(format!("L_GMMA_{tag}:"));
        body.push(".pragma \"nounroll\";".into());
        emit_atom_loads(body, "%r_dst", b_base_reg);
        body.push(format!("add.u32 {k_reg}, {k_reg}, {atom_elems};"));
        if load_a {
            body.push(format!("add.u32 %r_dst, %r_dst, {a_atom_bytes};"));
        }
        if load_b {
            body.push(format!("add.u32 {b_base_reg}, {b_base_reg}, {b_atom_bytes};"));
        }
        body.push("add.u32 %r_tmp, %r_tmp, 1;".into());
        body.push(format!("setp.lt.u32 %p_v, %r_tmp, {num_atoms};"));
        body.push(format!("@%p_v bra L_GMMA_{tag};"));
        return;
    }
    for atom in 0..num_atoms {
        if atom > 0 {
            body.push(format!("add.u32 {k_reg}, {k_reg}, {atom_elems};"));
            if b_kn_swz.is_none() && load_b {
                body.push(format!("add.u32 {b_base_reg}, {b_base_reg}, {b_atom_bytes};"));
            }
        }
        let a_dst = smem_offset_expr(a_base_reg, atom * a_atom_bytes);
        emit_atom_loads(body, &a_dst, b_base_reg);
    }
}

/// Shared local (non-cluster) `emit_gmm_tma_atoms` wrapper for Hopper (`build_gmm_hopper`) and
/// Ampere/SM120 (`build_gmm_mma_sync`).
#[allow(clippy::too_many_arguments)]
fn emit_local_gmm_tma_atoms(
    body: &mut Vec<String>,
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
    ef: NvidiaIsaFamily,
    hooks: Hooks<'_>,
) -> bool {
    let req = spec.req;
    matches!(ef, NvidiaIsaFamily::BlackwellTcgen05Tmem)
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

    let mut params = Vec::with_capacity(14);
    let mut param_roles = Vec::with_capacity(14);
    let mut scalar_rules = Vec::with_capacity(14);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    if a_uses_tma {
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        let a_outer = if a_gather4 { 1 } else { tma_box_m };
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, a_outer, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
    }
    if w_uses_tma {
        params.push(PtxParam { name: "tmap_w".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(1));
        let tma_w_exp = if let Some(b_swz) = b_kn_swz {
            derive_expected_tma_spec(1, 3, plan.tile_k, tma_box_n, req.dtype, b_swz)
        } else {
            derive_expected_tma_spec(1, 3, tma_box_n, plan.tile_k, req.dtype, plan.swizzle)
        };
        tma_expectations.push(tma_w_exp.map_err(EmitError::<GemmPlanError>::Internal)?);
    } else {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(1));
    }
    if parted {
        // Read as the first part (`emit_load_b_part`), its map the first's for the next parameter.
        if w_uses_tma {
            params.push(PtxParam { name: "tmap_w1".into(), kind: PtxParamKind::TensorMap });
            param_roles.push(FormalParamRole::TmaInput(2));
            let mut second = tma_expectations[tma_expectations.len() - 1];
            second.param_index = (params.len() - 1) as u8;
            tma_expectations.push(second);
        } else {
            params.push(PtxParam { name: "p_w1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(2));
        }
    }
    if k_parted {
        params.push(PtxParam { name: "tmap_a1".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(2));
        let mut a1_exp = tma_expectations[0];
        a1_exp.param_index = (params.len() - 1) as u8;
        tma_expectations.push(a1_exp);

        params.push(PtxParam { name: "tmap_w1".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(3));
        let mut w1_exp = tma_expectations[1];
        w1_exp.param_index = (params.len() - 1) as u8;
        tma_expectations.push(w1_exp);
    }
    params.push(PtxParam { name: "p_offsets".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(offsets_arg));
    scalar_rules.extend(std::iter::repeat_n(ScalarParamRule::Any, usize::from(offsets_arg) + 1));

    // A bank's matrices from `first` on hold the call's groups' (`GroupedCall::first`): its offsets are the
    // call's `req.groups + 1`, its matrices at least the groups, so the bank's room past them is never negative.
    let is_tcgen05_wo = super::plan::is_weight_only_tcgen05(req, plan);
    let is_tcgen05_wasa = super::plan::is_block_scaled_tcgen05_was_a(req, plan);
    let fixed_groups =
        is_tcgen05_wo || is_tcgen05_wasa || super::plan::blackwell_gmm_uses_prefix(req, plan);
    let (bank, offsets_len) = if first {
        let offsets_len = req.groups.checked_add(1).ok_or(GemmPlanError::InvalidDimensions)?;
        (DimConstraint::AtLeast(req.groups), DimConstraint::Fixed(offsets_len.into()))
    } else if shared_matrix {
        let offsets_len = if fixed_groups {
            let len = req.groups.checked_add(1).ok_or(GemmPlanError::InvalidDimensions)?;
            DimConstraint::Fixed(len.into())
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
            // Rows an `mma.sync` stage copies 16 bytes at a time (`NMinorB`).
            NMinorB::planned(req, plan, true, hooks.b.is_some()).and_then(NMinorB::n_rule).unwrap_or(d_any)
        };
        [bank, eq_k, n_rule, d_any, d_any]
    } else {
        // W read through a program spans K as it lies (`hooked::Stored::depth_rule`).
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
    // An operand read through a program lies as its own type (`hooked::Read`), each other as the product's.
    let a_mask = hooks.a.map_or(in_mask, |read| read.stored.buffer_mask());
    // A weight-only W's codes: E4M3 bytes (MXFP8's), or two E2M1 codes a byte (NVFP4's).
    let (w_dtype_mask, w_same_as_arg) = match (is_weight_only, hooks.b, hooks.a) {
        (true, _, _) => (if is_weight_only_nvfp4 { dtype_bit(BufferDType::U8) } else { e4m3_u8_mask }, None),
        (false, Some(read), _) => (read.stored.buffer_mask(), None),
        (false, None, Some(_)) => (in_mask, None),
        (false, None, None) => (in_mask, Some(0)),
    };
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: a_mask, rank: Some(2), dims: [d_any, k_rule, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: w_dtype_mask, rank: Some(3), dims: w_dims, same_dtype_as_arg: w_same_as_arg },
    ];
    if parted {
        // Its second part lies as the first, matrix for matrix and row for row.
        let mut dims = w_dims;
        dims[0] = DimConstraint::EqArgDim { arg: 1, dim: 0 };
        dims[usize::from(w_n_dim)] = DimConstraint::EqArgDim { arg: 1, dim: w_n_dim };
        arg_specs.push(FormalBufferSpec { dtype_mask: w_dtype_mask, rank: Some(3), dims, same_dtype_as_arg: Some(1) });
    }
    if k_parted {
        arg_specs.push(FormalBufferSpec {
            dtype_mask: a_mask,
            rank: Some(2),
            dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, eq_k, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        arg_specs.push(FormalBufferSpec {
            dtype_mask: w_dtype_mask,
            rank: Some(3),
            dims: [
                DimConstraint::EqArgDim { arg: 1, dim: 0 },
                DimConstraint::EqArgDim { arg: 1, dim: 1 },
                eq_k,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: Some(1),
        });
    }
    arg_specs.push(FormalBufferSpec {
        dtype_mask: s32_mask,
        rank: Some(1),
        dims: [offsets_len, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    });

    let flat_sfb_spec = |dtype_mask: u16, n_dim: DimConstraint, k_blocks: DimConstraint| FormalBufferSpec {
        dtype_mask,
        rank: Some(3),
        dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, n_dim, k_blocks, d_any, d_any],
        same_dtype_as_arg: None,
    };
    if is_weight_only {
        let k_blocks = DimConstraint::DivArgDim {
            arg: 0,
            dim: 1,
            div: if is_weight_only_nvfp4 { 16 } else { 32 },
        };
        let sfb_n = if parted {
            DimConstraint::EqArgDim { arg: 1, dim: w_n_dim }
        } else {
            eq_n
        };
        let sfb_mask = if is_weight_only_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
        let sfb0_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(sfb0_idx));
        // Its block scales: E8M0 (MXFP8's), or E4M3 (NVFP4's).
        arg_specs.push(flat_sfb_spec(sfb_mask, sfb_n, k_blocks));
        scalar_rules.push(ScalarParamRule::Any);
        if parted {
            params.push(PtxParam { name: "p_sfb1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                same_dtype_as_arg: Some(sfb0_idx),
                ..flat_sfb_spec(sfb_mask, DimConstraint::EqArgDim { arg: 1, dim: w_n_dim }, k_blocks)
            });
            scalar_rules.push(ScalarParamRule::Any);
        }
    } else if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
        // Each 128-deep step's scale of each of A's rows (`[K / 128, M_src]`, a gathered row's its source row's) and
        // of each of each matrix's columns (`[G, K / 128, N]`), as the dense GEMM's (`persistent::StepScales1x128`).
        let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: 128 };
        params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [k_blocks, DimConstraint::EqArgDim { arg: 0, dim: 0 }, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        // A scale each column, or each 128 (`input_tiled_scales`: blockwise FP8's 128×128 weight blocks).
        let columns = if spec.input_tiled_scales {
            DimConstraint::CeilDivArgDim { arg: 1, dim: w_n_dim, div: 128 }
        } else {
            eq_n
        };
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(3),
            dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, k_blocks, columns, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    } else if is_block_scaled_in {
        let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
        let logical_div = if is_nvfp4 { 16u16 } else { 32u16 };
        let sf_mask = if is_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
        let a_tiled = spec.input_tiled_scales;
        let b_tiled = spec.input_tiled_scales || call.b_tiled_scales;
        let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
        let k_scale_tiles =
            DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
        params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        if a_tiled {
            arg_specs.push(FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::CeilDivArgDim { arg: 0, dim: 0, div: 128 },
                    k_scale_tiles,
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                    d_any,
                ],
                same_dtype_as_arg: None,
            });
        } else {
            arg_specs.push(FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(2),
                dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, k_blocks, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        let sfb_spec = if b_tiled {
            FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(5),
                dims: [
                    DimConstraint::EqArgDim { arg: 1, dim: 0 },
                    DimConstraint::CeilDivArgDim { arg: 1, dim: w_n_dim, div: 128 },
                    k_scale_tiles,
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                ],
                same_dtype_as_arg: None,
            }
        } else {
            let sfb_n = if parted {
                DimConstraint::EqArgDim { arg: 1, dim: w_n_dim }
            } else {
                eq_n
            };
            flat_sfb_spec(sf_mask, sfb_n, k_blocks)
        };
        let sfb0_idx = arg_specs.len() as u8;
        param_roles.push(FormalParamRole::DeviceArg(sfb0_idx));
        arg_specs.push(sfb_spec);
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
        if parted {
            params.push(PtxParam { name: "p_sfb1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                same_dtype_as_arg: Some(sfb0_idx),
                ..sfb_spec
            });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }

    let gather_arg_idx = arg_specs.len() as u8;
    if has_gather {
        params.push(PtxParam { name: "p_gather".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(gather_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [d_any, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    let scales = spec.epilogue_scales;
    if scales.has_a_tensor_scale {
        params.push(PtxParam { name: "p_a_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_tensor_scale {
        params.push(PtxParam { name: "p_b_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_column_scales {
        params.push(PtxParam { name: "p_b_col_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.epilogue.has_bias() {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [DimConstraint::EqArgDim { arg: 1, dim: 0 }, eq_n, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    let out_m = if has_gather {
        DimConstraint::EqArgDim { arg: gather_arg_idx, dim: 0 }
    } else {
        DimConstraint::EqArgDim { arg: 0, dim: 0 }
    };
    if req.epilogue.has_residual() {
        params.push(PtxParam { name: "p_residual".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [out_m, out_n, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.accumulate {
        let acc_arg_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [out_m, out_n, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule {
            arg_index: acc_arg_idx,
            ret_index: 0,
            required: false,
        });
    }

    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [out_m, out_n, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_src".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_out".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    let p_k_rule = if k_parted {
        ScalarParamRule::Fixed(req.k)
    } else if req.dtype.is_block_scaled_fp4() {
        ScalarParamRule::EqArgLogicalDiv { arg: 0, dim: 1, div: 1 }
    } else {
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
    };
    scalar_rules.extend([
        ScalarParamRule::Any,
        if fixed_groups {
            ScalarParamRule::Fixed(req.groups)
        } else if first || shared_matrix {
            ScalarParamRule::SubArgDim { arg: offsets_arg, dim: 0, sub: 1 }
        } else {
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 }
        },
        ScalarParamRule::EqArgDim { arg: 1, dim: w_n_dim },
        p_k_rule,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: if has_gather { gather_arg_idx } else { 0 }, dim: 0 },
    ]);
    let mut ret_specs = ret_specs;
    let mut declared = Declared {
        params: &mut params,
        param_roles: &mut param_roles,
        scalar_rules: &mut scalar_rules,
        arg_specs: &mut arg_specs,
        ret_specs: &mut ret_specs,
    };
    let groups = if first || shared_matrix {
        DimConstraint::SubMulArgDim { arg: offsets_arg, dim: 0, sub: 1, mul: 1 }
    } else {
        DimConstraint::EqArgDim { arg: 1, dim: 0 }
    };
    if let Some(hooked) = hooks.epilogue() {
        // The element program's sides and further outputs over the output's `[M_out, N_out]` and the groups.
        let rows = Extent::of(if has_gather { gather_arg_idx } else { 0 }, 0);
        let cols = Extent::scaled(1, w_n_dim, if !is_gated && parted { 2 } else { 1 }, halved);
        hooked.declare_epilogue(
            &mut declared,
            Extents { rows, cols, groups },
            &mut allowed_aliases,
            call.scatter,
        )?;
    }
    // An operand's program's sides over its own `[rows, K]`: A's `[M_src, K]` (or `[M_out, K]`
    // when `routed_prologue_a` indexes routed slots), W's `[N, K]` (`hooked::Read`), K A's,
    // however W lies (packed words, or as [K, N]).
    if let Some(read) = hooks.a {
        let rows = Extent::of(if has_gather && call.routed_prologue_a { gather_arg_idx } else { 0 }, 0);
        let extents = Extents { rows, cols: Extent::of(0, 1), groups };
        Hooked::of(read.program, Role::A).declare(&mut declared, extents)?;
    }
    if let Some(read) = hooks.b {
        // Laid by the bank's matrices, as W is, from the first the call reads (`bank_group`).
        let banked = DimConstraint::EqArgDim { arg: 1, dim: 0 };
        let extents = Extents { rows: Extent::of(1, w_n_dim), cols: Extent::of(0, 1), groups: banked };
        Hooked::of(read.program, Role::B).declare(&mut declared, extents)?;
    }
    if first {
        // The bank's first matrix the call multiplies, after every other operand (`GroupedCall::first`), and how
        // many matrices the bank holds, which it stays within.
        declared.params.push(PtxParam { name: "p_first".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        declared.param_roles.push(FormalParamRole::DeviceArg(declared.arg_specs.len() as u8));
        declared.arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        declared.scalar_rules.push(ScalarParamRule::Any);
        declared.params.push(PtxParam { name: "p_bank".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        declared.param_roles.push(FormalParamRole::ScalarU32);
        declared.scalar_rules.push(ScalarParamRule::EqArgDim { arg: 1, dim: 0 });
    }
    if call.scatter {
        // The output row each of the product's rows lies at, the last operand (`GroupedCall::scatter`).
        declared.params.push(PtxParam { name: "p_scatter".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        declared.param_roles.push(FormalParamRole::DeviceArg(declared.arg_specs.len() as u8));
        declared.arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [out_m, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        declared.scalar_rules.push(ScalarParamRule::Any);
    }


    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [plan.cluster_ctas, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(plan.active_ctas),
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: req.dtype.is_block_scaled_fp4(),
        tma_expectations,
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    // Its tables' counts as the wire carries them, past which no plan stands (a program's many sides).
    abi.validate_wire_counts().map_err(|_| GemmPlanError::InvalidDimensions)?;
    Ok((params, abi))
}


/// Shared branch-free Hopper Phase A hook evaluator for pure single-output epilogues (`sides`
/// empty, single primary output) across `build_gmm_hopper` and `build_tgmm_hopper`.
#[allow(clippy::too_many_arguments)]
fn emit_hopper_pure_single_subtile(
    body: &mut Vec<String>,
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
                body.push(format!("add.u32 %r_gcol, {col_base}, {coff};"));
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
                body.push(format!("mov.f32 {reg}, {out};"));
            }
        }
    }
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
) -> PtxKernel {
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
    let gmm_ep = hopper_smem_epilogue(req, plan, NvidiaIsaFamily::HopperWgmmaTma);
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
    let wk = req.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_gated { tile_n / 2 } else { tile_n };
        stage_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let cwg_a_stride_bytes = if a_copied { 64 * row_bytes } else { 64 * atom_bytes };
    let n_acc_regs = tile_n / 2;
    let n_groups = tile_n / 8;
    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };

    let mut body = Vec::with_capacity(480);
    body.push("// Stage 4 Hopper warp-specialized WGMMA + 3D TMA MoE grouped GEMM (gmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if a_uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    }
    if b_uses_tma {
        body.push("mov.u64 %rd_tmap_w, tmap_w;".into());
        body.push("cvta.param.u64 %rd_tmap_w, %rd_tmap_w;".into());
    } else {
        body.push("ld.param.u64 %rd_w, [p_w];".into());
        body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    emit_load_b_part(&mut body, spec.b_parts, b_uses_tma, "w");
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_first(&mut body, bg);
    emit_load_scatter(&mut body, call.scatter);
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias_all, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias_all, %rd_bias_all;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    hooks.loads(&mut body);
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    if has_step_scales {
        for name in ["sfa", "sfb"] {
            body.push(format!("ld.param.u64 %rd_{name}, [p_{name}];"));
            body.push(format!("cvta.to.global.u64 %rd_{name}, %rd_{name};"));
        }
    }
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    emit_gated_rows(&mut body, is_gated, spec.b_parts);
    emit_step_scale_row(&mut body, spec.input_tiled_scales && spec.req.scale_mode.is_per_step());
    if req.dtype.is_block_scaled_fp4() {
        body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
    } else {
        let k_shift = match req.dtype {
            MmaDType::Tf32 => 2u32,
            MmaDType::Bf16 | MmaDType::F16 => 1u32,
            _ => 0u32,
        };
        if k_shift > 0 {
            body.push(format!("shl.b32 %r_kbytes, %r_K, {k_shift};"));
        } else {
            body.push("mov.u32 %r_kbytes, %r_K;".into());
        }
    }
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
        body.push(format!("mul.wide.u32 %rd_w_stride, {}, {w_row};", b_rows(spec.b_parts)));
    }
    staging.emit_setup(&mut body);
    emit_pos_ceil_div_u32(&mut body, "%r_tn", "%r_N", tile_n);
    emit_pos_ceil_div_u32(&mut body, "%r_kt", "%r_K", tile_k);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("setp.lt.u32 %p_rel, %r_twg, 1;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    staging.emit_bars(&mut body, "%r_smem", raw_bars);

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    let full_arrivals =
        staging.loaded_arrivals(tx_bytes > 0) + if a_copied { 2 * SETTLE_THREADS } else { 0 };
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {full_arrivals};"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"
        ));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());

    // Producer warpgroup: lane 0 of warp 0 issues the TMA loads, all lanes of warp 0 fetch rows TMA
    // cannot load, and warps 1..3 (96 threads) settle fetched rows (or warps 2..3 copy gathered A).
    let staged = !staging.is_empty();
    let has_aux = a_copied || staged;
    let aux_base = if staged { FETCH_LANES } else { 64 };
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"));
    if has_aux {
        body.push(format!("setp.ge.u32 %p_aux, %r_tid, {aux_base};"));
        body.push("@%p_aux bra L_PROD_AUX;".into());
    }
    if !staged {
        body.push("setp.lt.u32 %p_wrap, %r_tid, 32;".into());
        body.push("@!%p_wrap bra L_PROD_EXIT;".into());
        body.push("elect.sync _|%p_wrap, 0xffffffff;".into());
        body.push("@!%p_wrap bra L_PROD_EXIT;".into());
    }
    // The ring the producers fill and the consumers drain, each side's walk the engine's (`WsRing`), a staged
    // operand's through raw slots of its own (`Staging`): every kernel is checked against the engine's templates
    // (`sync_check`), every side's walk claimed.
    let ring = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();
    // Goes through every group and tile of this CTA, `steps` printing each tile's walk of its K steps, which leaves to
    // `L_{p}T_NEXT`, after `start` set the walk's counters. `p` keeps the labels apart.
    let walk = |body: &mut Vec<String>,
                p: &str,
                start: &dyn Fn(&mut Vec<String>),
                steps: &mut dyn FnMut(&mut Vec<String>)| {
        body.push("mov.u32 %r_g, 0;".into());
        body.push("mov.u32 %r_gtile_base, 0;".into());
        body.push("mov.u32 %r_my_tile, %r_cx;".into());
        start(body);

        body.push(format!("L_{p}G_LOOP:"));
        body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
        body.push("@%p_gdone bra L_PROD_EXIT;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
        body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
        body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
        body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
        body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
        body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
        body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
        body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
        body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
        body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
        body.push(format!("@%p_empty bra L_{p}G_NEXT;"));
        body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
        body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
        body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
        body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
        body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
        emit_bank_group(body, bg);
        if !b_uses_tma {
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
            body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
            if spec.b_parts == 2 {
                body.push("add.u64 %rd_wg1, %rd_w1, %rd_ep_off;".into());
            }
        }

        body.push(format!("L_{p}T_LOOP:"));
        body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
        body.push(format!("@%p_tdone bra L_{p}G_ADV;"));
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        emit_planar_snake_coords(
            body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt",
        );
        body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
        steps(body);

        body.push(format!("L_{p}T_NEXT:"));
        body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
        body.push(format!("bra L_{p}T_LOOP;"));
        body.push(format!("L_{p}G_ADV:"));
        body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
        body.push(format!("L_{p}G_NEXT:"));
        body.push("add.u32 %r_g, %r_g, 1;".into());
        body.push(format!("bra L_{p}G_LOOP;"));
    };
    let tma_k_step = if req.dtype.is_block_scaled_fp4() { tile_k / 2 } else { tile_k };
    // A stage's TMA loads of its K step into the slot at `sbase`, completing the transactions on the barrier in `bar`.
    let load_tma = |body: &mut Vec<String>, kidx: &str, sbase: &str, bar: &str| {
        body.push(format!("mul.lo.u32 %r_kcoord, {kidx}, {tma_k_step};"));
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
        walk(&mut body, "P", &WsRing::start, &mut |body: &mut Vec<String>| {
            let fetched = if tx_bytes > 0 { Fetched::BesideTma { bytes: tx_bytes, load: load_tma } } else { Fetched::Alone };
            rings.push(ring.fetch_staged(body, ("P", "L_PK_LOOP", "L_PT_NEXT"), raw, fetched,
                |body: &mut Vec<String>, kidx: &str, sbase: &str| {
                    staging.emit_copies(body, kidx, ("%r_bcol", "%r_ldo"), sbase, "%r_tid");
                }));
        });
    } else {
        // Unstaged, TMA loads B (staging takes it otherwise), so there are transactions to expect.
        walk(&mut body, "P", &WsRing::start, &mut |body: &mut Vec<String>| {
            rings.push(ring.produce(body, ("P", "L_PK_LOOP", "L_PT_NEXT"), Arrival::Transactions(tx_bytes), load_tma));
        });
    }
    if has_aux {
        body.push("L_PROD_AUX:".into());
        body.push(format!("sub.u32 %r_tid, %r_tid, {aux_base};"));
        body.push("shl.b32 %r_t16, %r_tid, 4;".into());
        // Gathered rows copied right to their place in the slot at `sbase`, the K step's columns of each.
        let copy_rows = |body: &mut Vec<String>, kidx: &str, sbase: &str| {
            body.push(format!("mul.lo.u32 %r_koff, {kidx}, {row_bytes};"));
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
            walk(&mut body, "A", &WsRing::start, &mut |body: &mut Vec<String>| {
                rings.push(ring.settle_staged(body, ("A", "L_AK_LOOP", "L_AT_NEXT"), raw,
                    |body: &mut Vec<String>, _kidx: &str, sbase: &str| {
                        staging.emit_moves(body, sbase, "%r_tid", Some(coords));
                    }));
            });
        } else {
            // Unstaged, the aux warps are there for the gathered rows alone.
            let arrival = Arrival::Copies { arrive: "cp.async.mbarrier.arrive.noinc.shared::cta.b64", proxied: true };
            walk(&mut body, "A", &WsRing::start, &mut |body: &mut Vec<String>| {
                let copy = |body: &mut Vec<String>, kidx: &str, psbase: &str, _pbar: &str| copy_rows(body, kidx, psbase);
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

    let wgmma_atom = MmaAtom::wgmma(cute::mma_operand_type(req.dtype), tile_n, wk);

    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    WsRing::start(&mut body);

    body.push("L_CG_LOOP:".into());
    body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
    body.push("@%p_gdone bra L_CONS_DONE;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
    body.push("@%p_empty bra L_CG_NEXT;".into());
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
    emit_bank_group(&mut body, bg);
    if req.epilogue.has_bias() {
        body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }
    if spec.epilogue_scales.has_b_column_scales {
        body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }

    body.push("L_CT_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_CG_ADV;".into());
    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
    emit_planar_snake_coords(&mut body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
        if has_step_scales {
            body.push(format!("mov.f32 %f_s{fi}, 0f00000000;"));
        }
    }

    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut Vec<String>, _kidx: &str, sbase: &str| {
        let offsets: Vec<(u32, u32)> = (0..k_subtiles)
            .map(|ks| {
                let a_off = if a_copied {
                    ks * (k_sub_stride_bytes / 16) * 128
                } else {
                    tma_atom_subtile_offset(tile_m, atom_bytes, k_sub_stride_bytes, ks)
                };
                let b_off = a_bytes
                    + if let Some(b_ab) = b_kn_atom_bytes {
                        ks * wk * b_ab
                    } else {
                        tma_atom_subtile_offset(tile_n, atom_bytes, k_sub_stride_bytes, ks)
                    };
                (a_off, b_off)
            })
            .collect();
        crate::codegen::ir::emit_smem_desc_steps(
            body, sbase, a_cwg_reg, (desc_a, desc_w), &offsets, |body, _, da, db| {
                cute::emit_wgmma_atom(
                    body, wgmma_atom, req.dtype, WgmmaA::SmemDesc(da), db, "%f", 0, true, false, b_kn_swz.is_some(),
                );
            },
        );
    };
    // Blockwise FP8: the step's products scaled into the accumulators, which then start the next step's products at
    // zero (the tile's first step's are zeroed before its walk).
    let promote = |body: &mut Vec<String>, _kidx: &str| {
        if has_step_scales {
            emit_promote_step(body, n_groups, (is_gated, has_gather, bg, spec.input_tiled_scales));
            for fi in 0..n_acc_regs {
                body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
            }
        }
    };
    // Step scales read each step's products as they land; plain sums leave them in flight.
    let steps = hooks.packed_depth(req).map(|_| req.k.div_ceil(tile_k));
    rings.push(if has_step_scales {
        ring.consume_wgmma_read(&mut body, a_copied, multiply, promote)
    } else {
        ring.consume_wgmma(&mut body, a_copied, steps, multiply)
    });

    // Hopper Table 139 epilogue with ragged `row < gend && col < ldo`.
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f{fi}, %f_s{fi};"));
        }
    }
    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_gend;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_gend;".into());
    let s0 = emit_scattered_row(&mut body, call.scatter, "%r_gr0", Some("%p_r0_ok"), "%r_sr0");
    let s1 = emit_scattered_row(&mut body, call.scatter, "%r_gr1", Some("%p_r1_ok"), "%r_sr1");
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_groups = if is_gated { n_groups / 2 } else { n_groups };
    if let Some(ep) = gmm_ep {
        if is_gated {
            for g in 0..eff_groups {
                let gb = g * 4;
                let ub = (g + eff_groups) * 4;
                for sub in 0..4u32 {
                    let gr = format!("%f{}", gb + sub);
                    let ur = format!("%f{}", ub + sub);
                    if spec.epilogue_scales.has_input_scales() {
                        let coff = g * 8 + (sub & 1);
                        body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                        body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                        body.push(format!("@!%p_col_ok bra L_HGSWSC_{g}_{sub};"));
                        emit_apply_gated_input_scales_f32(
                            &mut body, &gr, &ur, "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                        );
                        body.push(format!("L_HGSWSC_{g}_{sub}:"));
                    }
                    if hooked.is_none() {
                        emit_gated_pair_f32(
                            &mut body,
                            req.epilogue,
                            req.output_dtype,
                            &gr,
                            &ur,
                            &gr,
                            spec.round_pre_act,
                            req.accurate,
                        );
                    }
                }
            }
        }
        let gmm_coalesced_acc = !is_gated
            && !call.scatter
            && req.accumulate
            && matches!(req.output_dtype, GemmOutputDType::F32);
        let phase_a_acc = if gmm_coalesced_acc { None } else { acc_in_ptr };
        let pure_single_only = hooked.as_ref().is_some_and(Hooked::is_pure_single_output)
            && !spec.epilogue_scales.has_input_scales()
            && (is_gated || phase_a_acc.is_none());
        let needs_elem_ep = hooked.is_some()
            || phase_a_acc.is_some()
            || (!is_gated
                && (!matches!(req.epilogue, GemmEpilogue::Plain)
                    || spec.epilogue_scales.has_input_scales()));
        let plain_acc_pair = phase_a_acc.is_some()
            && crate::codegen::gemm::epilogue::hopper_plain_acc_pair_eligible(
                req,
                is_gated,
                hooked.is_some(),
                spec.epilogue_scales,
            );
        let ep_groups = ep.cols / 8;
        body.push("mad.lo.u32 %r_ep_row, %r_cwg, 64, %r_arow;".into());
        for s in 0..ep.subtiles {
            let g_start = s * ep_groups;
            if plain_acc_pair {
                crate::codegen::gemm::epilogue::emit_hopper_plain_acc_subtile(
                    &mut body,
                    g_start,
                    ep_groups,
                    req.output_dtype,
                    spec.epilogue_scales.has_tensor_scale(),
                    phase_a_acc.expect("accumulate requires acc_in_ptr"),
                    (s0, s1),
                    "HGPA",
                );
            } else if pure_single_only {
                emit_hopper_pure_single_subtile(
                    &mut body,
                    hooked.as_ref().unwrap(),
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
                    let br = g * 4;
                    for (rreg, sreg, rok, reg_i, coff, tag) in [
                        ("%r_gr0", s0, "%p_r0_ok", br, g * 8, format!("L_HGV0_{g}")),
                        ("%r_gr0", s0, "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HGV1_{g}")),
                        ("%r_gr1", s1, "%p_r1_ok", br + 2, g * 8, format!("L_HGV2_{g}")),
                        ("%r_gr1", s1, "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HGV3_{g}")),
                    ] {
                        let reg = format!("%f{reg_i}");
                        let up = format!("%f{}", reg_i + eff_groups * 4);
                        body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                        body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                        body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                        body.push(format!("@!%p_store bra {tag};"));
                        if !is_gated {
                            emit_apply_epilogue_input_scales_f32(
                                &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                            );
                        }
                        let lanes = if is_gated { vec![reg.as_str(), up.as_str()] } else { vec![reg.as_str()] };
                        let element = Element {
                            row: rreg,
                            col: "%r_gcol",
                            stored: sreg,
                            group: Some("%r_g"),
                            rows: "%r_M_out",
                            cols: "%r_ldo",
                        };
                        let out = epilogue_element(
                            &mut body,
                            req,
                            spec.round_pre_act,
                            hooked.as_ref(),
                            &lanes,
                            element,
                            None,
                            if is_gated { None } else { bias_ptr },
                            if is_gated { None } else { res_ptr },
                            if is_gated { None } else { phase_a_acc },
                        );
                        if out != reg {
                            body.push(format!("mov.f32 {reg}, {out};"));
                        }
                        body.push(format!("{tag}:"));
                    }
                }
            }
            emit_hopper_smem_coalesced_subtile_stores(
                &mut body,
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
        for g in 0..eff_groups {
            let br = g * 4;
            if is_gated {
                let ub = (g + eff_groups) * 4;
                for (rreg, sreg, rok, gi, ui, coff, tag) in [
                    ("%r_gr0", s0, "%p_r0_ok", br, ub, g * 8, format!("L_HSW0_{g}")),
                    ("%r_gr0", s0, "%p_r0_ok", br + 1, ub + 1, g * 8 + 1, format!("L_HSW1_{g}")),
                    ("%r_gr1", s1, "%p_r1_ok", br + 2, ub + 2, g * 8, format!("L_HSW2_{g}")),
                    ("%r_gr1", s1, "%p_r1_ok", br + 3, ub + 3, g * 8 + 1, format!("L_HSW3_{g}")),
                ] {
                    body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body, &format!("%f{gi}"), &format!("%f{ui}"),
                        "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                    );
                    let (gate, up) = (format!("%f{gi}"), format!("%f{ui}"));
                    let element = Element { row: rreg, col: "%r_gcol", stored: sreg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                    let out = epilogue_element(
                        &mut body, req, spec.round_pre_act, hooked.as_ref(), &[gate.as_str(), up.as_str()], element, None, None, None, None,
                    );
                    emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", sreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            } else {
                for (rreg, sreg, rok, ri, coff, tag) in [
                    ("%r_gr0", s0, "%p_r0_ok", br, g * 8, format!("L_HE0_{g}")),
                    ("%r_gr0", s0, "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HE1_{g}")),
                    ("%r_gr1", s1, "%p_r1_ok", br + 2, g * 8, format!("L_HE2_{g}")),
                    ("%r_gr1", s1, "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HE3_{g}")),
                ] {
                    let reg = format!("%f{ri}");
                    body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_apply_epilogue_input_scales_f32(
                        &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                    );
                    let element = Element { row: rreg, col: "%r_gcol", stored: sreg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                    let out = epilogue_element(
                        &mut body, req, spec.round_pre_act, hooked.as_ref(), &[reg.as_str()], element, None, bias_ptr, res_ptr, acc_in_ptr,
                    );
                    emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", sreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            }
        }
    }
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
    body.push("bra L_CT_LOOP;".into());

    body.push("L_CG_ADV:".into());
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push("L_CG_NEXT:".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_CG_LOOP;".into());

    body.push("L_CONS_DONE:".into());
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

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: crate::codegen::sync_check::checked(body, &rings),
    }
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
    body: &mut Vec<String>,
    n_groups: u32,
    (is_gated, has_gather, bg, tiled): (bool, bool, BankGroup, bool),
) {
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    for (row, scale, label) in [("%r_gr0", "%f_rs0", "L_PS_R0"), ("%r_gr1", "%f_rs1", "L_PS_R1")] {
        body.push(format!("mov.f32 {scale}, 0f00000000;"));
        body.push(format!("setp.lt.u32 %p_m_ok, {row}, %r_gend;"));
        body.push(format!("@!%p_m_ok bra {label};"));
        body.push(format!("mov.u32 %r_src_row, {row};"));
        if has_gather {
            body.push(format!("mul.wide.u32 %rd_ep_off, {row}, 4;"));
            body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
            body.push("ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
            body.push("setp.lt.u32 %p_m_ok, %r_src_row, %r_M_src;".into());
            body.push(format!("@!%p_m_ok bra {label};"));
        }
        body.push("mul.wide.u32 %rd_ep_off, %r_kidx, %r_M_src;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_src_row;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
        body.push(format!("ld.global.f32 {scale}, [%rd_ep_ptr];"));
        body.push(format!("{label}:"));
    }
    // The step's row of each matrix's column scales: `sfb[group][k]`, `N` long, a bank's group its matrix's.
    body.push(format!("mad.lo.u32 %r_tmp, {}, %r_kt, %r_kidx;", bank_group(bg)));
    body.push(format!("mul.wide.u32 %rd_ep_off, %r_tmp, {};", step_scale_row(tiled)));
    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
    body.push("add.u64 %rd_sfb_k, %rd_sfb, %rd_ep_off;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    let hoist_tiled_b_scale = tiled && !is_gated && 128u32.is_multiple_of(n_groups * 8);
    if hoist_tiled_b_scale {
        body.push("mov.f32 %f_cs, 0f00000000;".into());
        body.push("setp.lt.u32 %p_col_ok, %r_gc0, %r_N;".into());
        body.push("@!%p_col_ok bra L_PS_HOIST_DONE;".into());
        let col = emit_step_scale_column(body, "%r_gc0", true);
        body.push(format!("mul.wide.u32 %rd_ep_off, {col}, 4;"));
        body.push("add.u64 %rd_ep_ptr, %rd_sfb_k, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
        body.push("L_PS_HOIST_DONE:".into());
        body.push("mul.f32 %f_rs0, %f_rs0, %f_cs;".into());
        body.push("mul.f32 %f_rs1, %f_rs1, %f_cs;".into());
    }
    let half = n_groups / 2;
    for g in 0..n_groups {
        let br = g * 4;
        if hoist_tiled_b_scale {
            body.push(format!("fma.rn.f32 %f_s{br}, %f{br}, %f_rs0, %f_s{br};"));
            body.push(format!("fma.rn.f32 %f_s{}, %f{}, %f_rs0, %f_s{};", br + 1, br + 1, br + 1));
            body.push(format!("fma.rn.f32 %f_s{}, %f{}, %f_rs1, %f_s{};", br + 2, br + 2, br + 2));
            body.push(format!("fma.rn.f32 %f_s{}, %f{}, %f_rs1, %f_s{};", br + 3, br + 3, br + 3));
            continue;
        }
        let (base, up) = if is_gated && g >= half { ((g - half) * 8, true) } else { (g * 8, false) };
        for (offset, even, odd, label) in [(base, br, br + 2, format!("L_PS_C{g}_0")), (base + 1, br + 1, br + 3, format!("L_PS_C{g}_1"))] {
            body.push(format!("add.u32 %r_gcol, %r_gc0, {offset};"));
            if up {
                body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
            }
            body.push("mov.f32 %f_cs, 0f00000000;".into());
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
            body.push(format!("@!%p_col_ok bra {label};"));
            let col = emit_step_scale_column(body, "%r_gcol", tiled);
            body.push(format!("mul.wide.u32 %rd_ep_off, {col}, 4;"));
            body.push("add.u64 %rd_ep_ptr, %rd_sfb_k, %rd_ep_off;".into());
            body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
            body.push(format!("{label}:"));
            body.push(format!("mul.f32 %f_ep_tmp, %f{even}, %f_rs0;"));
            body.push(format!("fma.rn.f32 %f_s{even}, %f_ep_tmp, %f_cs, %f_s{even};"));
            body.push(format!("mul.f32 %f_ep_tmp, %f{odd}, %f_rs1;"));
            body.push(format!("fma.rn.f32 %f_s{odd}, %f_ep_tmp, %f_cs, %f_s{odd};"));
        }
    }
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
    let (wait_parity, arrive, copies_arrive) = if ws_cp {
        ("mbarrier.test_wait.parity.shared.b64", "mbarrier.arrive.shared.b64 _,", "cp.async.mbarrier.arrive.noinc.shared::cta.b64")
    } else {
        (
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64",
            "mbarrier.arrive.release.cta.shared::cta.b64 _,",
            "cp.async.mbarrier.arrive.noinc.shared::cta.b64",
        )
    };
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

    let mut body = Vec::with_capacity(440);
    let mut rings = Vec::new();
    body.push("// Stage 4 Ampere/Ada/SM120 MoE ragged grouped GEMM (gmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if a_uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    }
    if w_uses_tma {
        body.push("mov.u64 %rd_tmap_w, tmap_w;".into());
        body.push("cvta.param.u64 %rd_tmap_w, %rd_tmap_w;".into());
    } else {
        body.push("ld.param.u64 %rd_w, [p_w];".into());
        body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    emit_load_b_part(&mut body, spec.b_parts, w_uses_tma, "w");
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_first(&mut body, bg);
    emit_load_scatter(&mut body, call.scatter);
    if is_block_scaled_in {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
    }
    if has_step_scales {
        for name in ["sfa", "sfb"] {
            body.push(format!("ld.param.u64 %rd_{name}, [p_{name}];"));
            body.push(format!("cvta.to.global.u64 %rd_{name}, %rd_{name};"));
        }
    }
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias_all, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias_all, %rd_bias_all;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    hooks.loads(&mut body);
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    emit_gated_rows(&mut body, is_gated, spec.b_parts);
    emit_step_scale_row(&mut body, spec.input_tiled_scales && spec.req.scale_mode.is_per_step());
    if req.dtype.is_block_scaled_fp4() {
        body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
    } else {
        let k_shift = match req.dtype {
            MmaDType::Tf32 => 2u32,
            MmaDType::Bf16 | MmaDType::F16 => 1u32,
            _ => 0u32,
        };
        if k_shift > 0 {
            body.push(format!("shl.b32 %r_kbytes, %r_K, {k_shift};"));
        } else {
            body.push("mov.u32 %r_kbytes, %r_K;".into());
        }
    }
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
        body.push(format!("mul.wide.u32 %rd_w_stride, {}, {w_row};", b_rows(spec.b_parts)));
    }
    emit_gmm_tile_and_smem_setup(&mut body, tile_n, tile_k);
    body.push(format!("add.u32 %r_bars, %r_smem, {bar_off};"));
    if w_uses_tma || ws_cp {
        let ebar_off = bar_off + stages * 8;
        // TMA's, and two of each thread that copies (gathered rows beside TMA, or every operand's): for its copies,
        // and for what it wrote itself.
        let full_arrivals: u32 = if ws_cp { 2 * copy_threads } else if a_uses_tma { 1 } else { 1 + 2 * 64 };
        body.push(format!("add.u32 %r_ebars, %r_smem, {ebar_off};"));
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            let off = s * 8;
            body.push(format!(
                "mbarrier.init.shared::cta.b64 [%r_bars + {off}], {full_arrivals};"
            ));
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_ebars + {off}], 1;"));
        }
        body.push("L_MBAR_DONE:".into());
        if !ws_cp {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
    }
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.push(format!("mov.b32 %r_sfa, 0x{unit_sf:08X};"));
        body.push(format!("mov.b32 %r_sfb, 0x{unit_sf:08X};"));
    }

    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    if w_uses_tma || ws_cp {
        // Warp-specialized grouped GEMM: warps 0..3 run `ldmatrix` + `mma.sync` + epilogue; on `sm_120a` warp 4 lane 0
        // continuously prefetches TMA stages across group/tile boundaries (with warps 6..7 staging gathered `A` via
        // `cp.async.mbarrier.arrive.noinc` when needed), elsewhere warps 4..7 copy every stage that way.
        body.push("setp.ge.u32 %p_prod, %r_w, 4;".into());
        body.push(format!("@%p_prod bra {};", if ws_cp { "L_CP_PROD" } else { "L_SM120_PROD" }));
    }
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    if let Some(n_minor) = n_minor {
        n_minor.emit_lanes(&mut body, "%r_wni");
    }
    body.push("and.b32 %r_l0, %r_tid, 15;".into());
    body.push("and.b32 %r_l1, %r_tid, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {atom_bytes_a}, %r_l1;"));
    body.push("and.b32 %r_l0, %r_tid, 7;".into());
    body.push("and.b32 %r_l1, %r_tid, 8;".into());
    body.push("shl.b32 %r_l1, %r_l1, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r_l0, {atom_bytes_w}, %r_l1;"));

    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_pstage, 0;".into());

    body.push("L_GRP_LOOP:".into());
    body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
    body.push("@%p_gdone bra L_CONS_DONE;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
    body.push("@%p_empty bra L_GRP_NEXT;".into());
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
    emit_bank_group(&mut body, bg);
    if !w_uses_tma {
        body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
        body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
        if spec.b_parts == 2 {
            body.push("add.u64 %rd_wg1, %rd_w1, %rd_ep_off;".into());
        }
    }
    if req.epilogue.has_bias() {
        body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }
    if spec.epilogue_scales.has_b_column_scales {
        body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }
    if is_block_scaled_in {
        body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
        if spec.input_tiled_scales || call.b_tiled_scales {
            body.push("add.u32 %r_tmp, %r_N, 127;".into());
            body.push("shr.u32 %r_tmp, %r_tmp, 7;".into());
            body.push("add.u32 %r_sb_k, %r_kblks, 3;".into());
            body.push("shr.u32 %r_sb_k, %r_sb_k, 2;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_tmp, %r_sb_k;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 9;".into());
        } else {
            body.push("mul.wide.u32 %rd_ep_off, %r_N, %r_kblks;".into());
        }
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {gw};"));
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
    }

    body.push("L_TILE_IN_GRP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_GRP_ADV;".into());
    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
    emit_planar_snake_coords(&mut body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    // Operands read through programs lie copied as stored, each its stage's region (`staging::ReadTile`), and the
    // products' fragments are made from the copies, element by element, through their programs
    // (`staging::emit_read_fragment`).
    let a_tile = a_read.map(|read| ReadTile::of(read.stored, tile_k, 0));
    let b_tile = b_read.map(|read| ReadTile::of(read.stored, tile_k, a_region));
    let a_row_src = if has_gather {
        TileRowSource::Gathered { base_row: "%r_arow", row_lim: "%r_gend", gather_ptr: "%rd_gath", m_src: "%r_M_src" }
    } else {
        TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_gend" }
    };
    let b_row_src = if is_gated {
        // A gated pair's values, the group's matrix of them, where they lie apart from its gates (`b_parts`).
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
    let emit_compute_stage = |body: &mut Vec<String>, kidx: &str, sbase: &str| {
            if a_read.is_some() || b_read.is_some() {
                body.push(format!("mul.lo.u32 %r_kcoord, {kidx}, {tile_k};"));
            }
            if has_step_scales {
                for fi in 0..n_acc_regs {
                    body.push(format!("mov.f32 %f_p{fi}, 0f00000000;"));
                }
            }
            if is_block_scaled_in {
                body.push("and.b32 %r_ln, %r_tid, 31;".into());
                body.push("shr.u32 %r_grp, %r_ln, 2;".into());
                body.push("and.b32 %r_lquad, %r_ln, 3;".into());
                body.push("shl.b32 %r_a_lane_hi, %r_lquad, 3;".into());
                body.push("and.b32 %r_a_lane_hi, %r_a_lane_hi, 8;".into());
                body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
                body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
                let warp_out_n_s = if is_gated { warp_n / 2 } else { warp_n };
                body.push(format!("mad.lo.u32 %r_cbase_tile, %r_wni, {warp_out_n_s}, %r_bcol;"));
                body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
            }
            if dbl_a {
                let load_a = |body: &mut Vec<String>, ks: u32, mi: u32, slot: u32| {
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
                    let load_b_x4 = |body: &mut Vec<String>, ks: u32, p: u32, fb: [&str; 4]| {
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
                    let load_b = |body: &mut Vec<String>, ks: u32, ni: u32, fb: [&str; 2]| {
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
                            crate::codegen::attention::emit_tf32_nearest(body, &fb);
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
                    body.push(format!("mul.lo.u32 %r_kblk, {kidx}, {};", tile_k / blk_size));
                    let ks_blks = ks * scale_vec;
                    if ks_blks > 0 {
                        body.push(format!("add.u32 %r_kblk, %r_kblk, {ks_blks};"));
                    }
                }
                let a_atom_idx = ks / subtiles_per_atom_a;
                let a_sub = (ks % subtiles_per_atom_a) * k_sub_stride_bytes;
                let a_atom_off = a_atom_idx * a_swz_atom_bytes;
                let b_atom_idx = ks / subtiles_per_atom_w;
                let b_sub = (ks % subtiles_per_atom_w) * k_sub_stride_bytes;
                let b_atom_off = a_region + b_atom_idx * b_swz_atom_bytes;
                // Preload up to 4 A fragments once per `ks`, then reuse each loaded B fragment
                // (and SM120a SFB scale) across all preloaded M-atoms (`m_blk`× fewer B loads).
                let mut mi0 = 0u32;
                while mi0 < m_atoms {
                    let mi1 = (mi0 + m_blk).min(m_atoms);
                    for mi in mi0..mi1 {
                        let slot = mi - mi0;
                        let fa_regs = [
                            format!("%r_fa{}", slot * 4),
                            format!("%r_fa{}", slot * 4 + 1),
                            format!("%r_fa{}", slot * 4 + 2),
                            format!("%r_fa{}", slot * 4 + 3),
                        ];
                        let sfa_reg = format!("%r_sfab{slot}");
                        if is_block_scaled_in {
                            body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
                            body.push("add.u32 %r_gr0, %r_gr0, %r_a_lane_hi;".into());
                            body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_gend;".into());
                            let (sfa_row, sfa_pred) = if has_gather {
                                body.push("mov.u32 %r_src_row, 0;".into());
                                body.push("and.pred %p_sfa_ok, %p_r0_ok, %p_r0_ok;".into());
                                body.push(format!("@!%p_sfa_ok bra L_GSG_{ks}_{mi};"));
                                body.push("mul.wide.u32 %rd_ep_off, %r_gr0, 4;".into());
                                body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
                                body.push("ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
                                body.push("setp.lt.u32 %p_kb_ok, %r_src_row, 0x80000000;".into());
                                body.push("and.pred %p_sfa_ok, %p_sfa_ok, %p_kb_ok;".into());
                                body.push("setp.lt.u32 %p_kb_ok, %r_src_row, %r_M_src;".into());
                                body.push("and.pred %p_sfa_ok, %p_sfa_ok, %p_kb_ok;".into());
                                body.push(format!("L_GSG_{ks}_{mi}:"));
                                ("%r_src_row", "%p_sfa_ok")
                            } else {
                                ("%r_gr0", "%p_r0_ok")
                            };
                            emit_load_block_scale_word(
                                body,
                                "%rd_sfa",
                                sfa_row,
                                sfa_pred,
                                "%r_kblk",
                                "%r_kblks",
                                None,
                                scale_vec,
                                fast_u32_scales,
                                spec.input_tiled_scales,
                                unit_byte,
                                &sfa_reg,
                                &format!("gsa_{ks}_{mi}"),
                            );
                        }
                        if let (Some(read), Some(tile)) = (a_read, a_tile) {
                            body.push(format!("mad.lo.u32 %r_fr_first, %r_wmi, {warp_m}, {};", mi * 16));
                            let refs = [
                                fa_regs[0].as_str(),
                                fa_regs[1].as_str(),
                                fa_regs[2].as_str(),
                                fa_regs[3].as_str(),
                            ];
                            emit_read_fragment(
                                body, read, tile, req.dtype, Fragment::A, (sbase, "%r_fr_first"), ks * mk,
                                ("%r_K", "%r_kcoord"), a_row_src, &refs,
                            );
                        } else {
                            let a_in = mi * 16 * atom_bytes_a + a_sub;
                            body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
                            if a_in > 0 {
                                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in};"));
                            }
                            emit_mma_sync_row_swizzle(body, "%r_aaddr", "%r_swz_r", a_uses_tma, swizzle_a, a_row_swz);
                            if a_atom_off > 0 {
                                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                            }
                            body.push(format!("add.u32 %r_aaddr, %r_aaddr, {sbase};"));
                            cute::emit_ldmatrix(
                                body,
                                CopyAtom::LdMatrix { matrices: 4, transpose: false },
                                &[fa_regs[0].as_str(), fa_regs[1].as_str(), fa_regs[2].as_str(), fa_regs[3].as_str()],
                                "%r_aaddr",
                            );
                        }
                        if req.dtype == MmaDType::Tf32 {
                            let refs = [
                                fa_regs[0].as_str(),
                                fa_regs[1].as_str(),
                                fa_regs[2].as_str(),
                                fa_regs[3].as_str(),
                            ];
                            crate::codegen::attention::emit_tf32_nearest(body, &refs);
                        }
                    }
                    for ni in 0..n_atoms {
                        if is_block_scaled_in {
                            let half_atoms = n_atoms / 2;
                            let (ni_eff, is_up_a) = if is_gated && ni >= half_atoms {
                                (ni - half_atoms, true)
                            } else {
                                (ni, false)
                            };
                            body.push("add.u32 %r_gcol, %r_cbase_tile, %r_grp;".into());
                            if ni_eff > 0 {
                                body.push(format!("add.u32 %r_gcol, %r_gcol, {};", ni_eff * 8));
                            }
                            if is_up_a {
                                body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                            }
                            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                            emit_load_block_scale_word(
                                body,
                                "%rd_sfb",
                                "%r_gcol",
                                "%p_col_ok",
                                "%r_kblk",
                                "%r_kblks",
                                None,
                                scale_vec,
                                fast_u32_scales,
                                spec.input_tiled_scales || call.b_tiled_scales,
                                unit_byte,
                                "%r_sfb",
                                &format!("gsb_{ks}_{mi0}_{ni}"),
                            );
                        }
                        if let Some(n_minor) = n_minor {
                            n_minor.emit_fragment(body, (sbase, a_region), (ks, ni), ["%r_fb0", "%r_fb1"]);
                        } else if let (Some(read), Some(tile)) = (b_read, b_tile) {
                            body.push(format!("mad.lo.u32 %r_fr_first, %r_wni, {warp_n}, {};", ni * 8));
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
                            crate::codegen::attention::emit_tf32_nearest(body, &["%r_fb0", "%r_fb1"]);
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


    // A stage's copies of A's tile and W's, issued by whoever copies (`copy_threads` of them): the block's own ring,
    // or the copying warpgroup beside the multiplying one (`ws_cp`).
    let mut issue_stage = |body: &mut Vec<String>, pk: &str, psbase: &str, _pbar: &str, itag: &str| {
        body.push(format!("mul.lo.u32 %r_koff, {pk}, {row_bytes};"));
        // An operand read through its program is copied as stored (`staging::emit_issue_read_tile`).
        if let (Some(read), Some(tile)) = (a_read, a_tile) {
            body.push(format!("mul.lo.u32 %r_kcoord, {pk}, {tile_k};"));
            emit_issue_read_tile(
                body, read.stored, tile, tile_m, copy_threads, psbase, "%rd_a",
                ("%r_K", "%r_kcoord"), a_row_src, &format!("GA_{itag}"),
            );
        } else {
            emit_stage_rowmajor_tile_to_smem(
                body,
                req.dtype,
                tile_m,
                tile_k,
                copy_threads,
                psbase,
                0,
                "%rd_a",
                "%r_kbytes",
                "%r_koff",
                a_row_src,
                a_row_swz.0,
                &format!("GA_{itag}"),
            );
        }
        if let Some(n_minor) = n_minor {
            body.push(format!("mul.lo.u32 %r_kcoord, {pk}, {tile_k};"));
            n_minor.emit_copy(
                body, req.dtype, tile_k, copy_threads, (psbase, a_region), "%rd_wg", ("%r_N", "%r_bcol"),
                ("%r_K", "%r_kcoord"), &format!("GB_{itag}"),
            );
        } else if spec.b_kn {
            body.push(format!("mul.lo.u32 %r_kcoord, {pk}, {tile_k};"));
            emit_stage_kn_b_tile_to_smem(
                body,
                req.dtype,
                tile_n,
                tile_k,
                copy_threads,
                psbase,
                a_region,
                "%rd_wg",
                b_rows(spec.b_parts),
                "%r_K",
                "%r_kcoord",
                b_row_src,
                false,
                &format!("GB_{itag}"),
            );
        } else if let (Some(read), Some(tile)) = (b_read, b_tile) {
            body.push(format!("mul.lo.u32 %r_kcoord, {pk}, {tile_k};"));
            emit_issue_read_tile(
                body, read.stored, tile, tile_n, copy_threads, psbase, "%rd_wg",
                ("%r_K", "%r_kcoord"), b_row_src, &format!("GB_{itag}"),
            );
        } else {
            emit_stage_rowmajor_tile_to_smem(
                body,
                req.dtype,
                tile_n,
                tile_k,
                copy_threads,
                psbase,
                a_region,
                "%rd_wg",
                "%r_kbytes",
                "%r_koff",
                b_row_src,
                w_row_swz.0,
                &format!("GB_{itag}"),
            );
        }
    };
    // The ring of the warpgroup that copies (`ws_cp`) or the TMA producer's beside the one that multiplies.
    let ws_ring = WsRing {
        stages,
        stride: stage_stride,
        full: "%r_bars",
        empty: "%r_ebars",
        wait: wait_parity,
        arrive,
        cluster_peer: None,
        turns: None,
    };
    if w_uses_tma || ws_cp {
        rings.push(ws_ring.consume(&mut body, !ws_cp, emit_compute_stage));
    } else {
        rings.push(Ring::Pipelined(emit_pipelined_mma_sync_k_loop(
            &mut body,
            stages,
            stage_stride,
            ("%r_kt", hooks.packed_depth(req).map(|_| req.k.div_ceil(tile_k))),
            "GM",
            &mut issue_stage,
            emit_compute_stage,
        )));
    }

    // Ragged-bounded epilogue (`row < gend && col < ldo`).
    body.push("L_EPILOGUE:".into());
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    let warp_out_n = if is_gated { warp_n / 2 } else { warp_n };
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_out_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_bcol, %r_cbase;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_atoms = if is_gated { n_atoms / 2 } else { n_atoms };
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_gend;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_gend;".into());
        let s0 = emit_scattered_row(&mut body, call.scatter, "%r_gr0", Some("%p_r0_ok"), "%r_sr0");
        let s1 = emit_scattered_row(&mut body, call.scatter, "%r_gr1", Some("%p_r1_ok"), "%r_sr1");
        for ni in 0..eff_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            if is_gated {
                let ub = (mi * n_atoms + ni + eff_atoms) * 4;
                for (rreg, sreg, rok, gi, ui, coff, tag) in [
                    ("%r_gr0", s0, "%p_r0_ok", fb, ub, ni * 8, format!("L_GSW0_{mi}_{ni}")),
                    ("%r_gr0", s0, "%p_r0_ok", fb + 1, ub + 1, ni * 8 + 1, format!("L_GSW1_{mi}_{ni}")),
                    ("%r_gr1", s1, "%p_r1_ok", fb + 2, ub + 2, ni * 8, format!("L_GSW2_{mi}_{ni}")),
                    ("%r_gr1", s1, "%p_r1_ok", fb + 3, ub + 3, ni * 8 + 1, format!("L_GSW3_{mi}_{ni}")),
                ] {
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body,
                        &format!("%f{gi}"),
                        &format!("%f{ui}"),
                        "%r_gcol",
                        "%r_ldo",
                        spec.epilogue_scales,
                        b_col_ptr,
                    );
                    let (gate, up) = (format!("%f{gi}"), format!("%f{ui}"));
                    let element =
                        Element { row: rreg, col: "%r_gcol", stored: sreg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                    let out = epilogue_element(
                        &mut body, req, spec.round_pre_act, hooked.as_ref(), &[gate.as_str(), up.as_str()], element, None, None, None, None,
                    );
                    emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", sreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            } else {
                for (rreg, sreg, rok, ri, coff, tag) in [
                    ("%r_gr0", s0, "%p_r0_ok", fb, ni * 8, format!("L_GE0_{mi}_{ni}")),
                    ("%r_gr0", s0, "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_GE1_{mi}_{ni}")),
                    ("%r_gr1", s1, "%p_r1_ok", fb + 2, ni * 8, format!("L_GE2_{mi}_{ni}")),
                    ("%r_gr1", s1, "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_GE3_{mi}_{ni}")),
                ] {
                    let reg = format!("%f{ri}");
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_apply_epilogue_input_scales_f32(
                        &mut body,
                        &reg,
                        "%r_gcol",
                        spec.epilogue_scales,
                        b_col_ptr,
                    );
                    let element =
                        Element { row: rreg, col: "%r_gcol", stored: sreg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                    let out = epilogue_element(
                        &mut body, req, spec.round_pre_act, hooked.as_ref(), &[reg.as_str()], element, None, bias_ptr, res_ptr, acc_in_ptr,
                    );
                    emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", sreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            }
        }
    }
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
    body.push("bra L_TILE_IN_GRP;".into());

    body.push("L_GRP_ADV:".into());
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push("L_GRP_NEXT:".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_GRP_LOOP;".into());

    body.push("L_CONS_DONE:".into());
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
        body.push("bra L_EXIT;".into());
        // The copying warpgroup (`ws_cp`): its own walk of the CTA's groups, tiles and steps, each stage copied once its
        // slot is empty and completed on its full barrier by every copier, for its copies and for what it wrote.
        body.push("L_CP_PROD:".into());
        body.push("sub.u32 %r_tid, %r_tid, 128;".into());
        body.push("shl.b32 %r_t16, %r_tid, 4;".into());
        body.push("mov.u32 %r_g, 0;".into());
        body.push("mov.u32 %r_gtile_base, 0;".into());
        body.push("mov.u32 %r_my_tile, %r_cx;".into());
        WsRing::start(&mut body);
        body.push("L_CPG_LOOP:".into());
        body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
        body.push("@%p_gdone bra L_EXIT;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
        body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
        body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
        body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
        body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
        body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
        body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
        body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
        body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
        body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
        body.push("@%p_empty bra L_CPG_NEXT;".into());
        body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
        body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
        body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
        body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
        body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
        emit_bank_group(&mut body, bg);
        body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
        body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
        if spec.b_parts == 2 {
            body.push("add.u64 %rd_wg1, %rd_w1, %rd_ep_off;".into());
        }
        body.push("L_CPT_LOOP:".into());
        body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
        body.push("@%p_tdone bra L_CPG_ADV;".into());
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        emit_planar_snake_coords(&mut body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
        body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
        let copy = |body: &mut Vec<String>, kidx: &str, psbase: &str, pbar: &str| issue_stage(body, kidx, psbase, pbar, "CP");
        rings.push(ws_ring.produce(&mut body, ("CP", "L_CPK_LOOP", "L_CPT_NEXT"), Arrival::Copies { arrive: copies_arrive, proxied: false }, copy));
        body.push("L_CPT_NEXT:".into());
        body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
        body.push("bra L_CPT_LOOP;".into());
        body.push("L_CPG_ADV:".into());
        body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
        body.push("L_CPG_NEXT:".into());
        body.push("add.u32 %r_g, %r_g, 1;".into());
        body.push("bra L_CPG_LOOP;".into());
    }
    if w_uses_tma {
        body.push("bra L_EXIT;".into());

        // Producer warps (`sm_120a`): warp 4 lane 0 issues 3D TMA `W` (and 2D TMA `A` when
        // ungathered); warps 6..7 stage gathered `A` via `cp.async.mbarrier.arrive.noinc`.
        body.push("L_SM120_PROD:".into());
        if !a_uses_tma {
            body.push("setp.ge.u32 %p_aux, %r_tid, 192;".into());
            body.push("@%p_aux bra L_SM120_AUX;".into());
        }
        body.push("setp.eq.u32 %p_p0, %r_w, 4;".into());
        body.push("@!%p_p0 bra L_EXIT;".into());
        body.push("elect.sync _|%p_p0, 0xffffffff;".into());
        body.push("@!%p_p0 bra L_EXIT;".into());
        body.push("mov.u32 %r_g, 0;".into());
        body.push("mov.u32 %r_gtile_base, 0;".into());
        body.push("mov.u32 %r_my_tile, %r_cx;".into());
        WsRing::start(&mut body);
        body.push("L_PG_LOOP:".into());
        body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
        body.push("@%p_gdone bra L_EXIT;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
        body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
        body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
        body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
        body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
        body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
        body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
        body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
        body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
        body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
        body.push("@%p_empty bra L_PG_NEXT;".into());
        body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
        body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
        body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
        body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
        body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
        emit_bank_group(&mut body, bg);
        body.push("L_PT_LOOP:".into());
        body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
        body.push("@%p_tdone bra L_PG_ADV;".into());
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        emit_planar_snake_coords(&mut body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
        body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            tile_k / 2
        } else {
            tile_k
        };
        let load_tma = |body: &mut Vec<String>, kidx: &str, psbase: &str, pbar: &str| {
            body.push(format!("mul.lo.u32 %r_kcoord, {kidx}, {tma_k_step};"));
            emit_local_gmm_tma_atoms(
                body,
                req.dtype,
                plan.swizzle,
                (tile_m, tile_n, tile_k),
                (a_uses_tma, w_uses_tma),
                psbase,
                gw,
                spec.b_parts,
                pbar,
                a_region,
                if is_gated { 4 } else { 0 },
                None,
            );
        };
        rings.push(ws_ring.produce(&mut body, ("P", "L_PK_LOOP", "L_PT_NEXT"), Arrival::Transactions(tx_bytes), load_tma));
        body.push("L_PT_NEXT:".into());
        body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
        body.push("bra L_PT_LOOP;".into());
        body.push("L_PG_ADV:".into());
        body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
        body.push("L_PG_NEXT:".into());
        body.push("add.u32 %r_g, %r_g, 1;".into());
        body.push("bra L_PG_LOOP;".into());

        if !a_uses_tma {
            body.push("L_SM120_AUX:".into());
            body.push("sub.u32 %r_tid, %r_tid, 192;".into());
            body.push("shl.b32 %r_t16, %r_tid, 4;".into());
            body.push("mov.u32 %r_g, 0;".into());
            body.push("mov.u32 %r_gtile_base, 0;".into());
            body.push("mov.u32 %r_my_tile, %r_cx;".into());
            WsRing::start(&mut body);
            body.push("L_AG_LOOP:".into());
            body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
            body.push("@%p_gdone bra L_EXIT;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
            body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
            body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
            body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
            body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
            body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
            body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
            body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
            body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
            body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
            body.push("@%p_empty bra L_AG_NEXT;".into());
            body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
            body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
            body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
            body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
            body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
            emit_bank_group(&mut body, bg);
            body.push("L_AT_LOOP:".into());
            body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
            body.push("@%p_tdone bra L_AG_ADV;".into());
            body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
            emit_planar_snake_coords(&mut body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
            body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
            let gathered = |body: &mut Vec<String>, kidx: &str, psbase: &str, _pbar: &str| {
                body.push(format!("mul.lo.u32 %r_koff, {kidx}, {row_bytes};"));
                emit_stage_rowmajor_tile_to_smem(
                    body,
                    req.dtype,
                    tile_m,
                    tile_k,
                    64,
                    psbase,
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
                    a_row_swz.0,
                    "GMA",
                );
            };
            rings.push(ws_ring.produce(&mut body, ("A", "L_AK_LOOP", "L_AT_NEXT"), Arrival::Copies { arrive: copies_arrive, proxied: false }, gathered));
            body.push("L_AT_NEXT:".into());
            body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
            body.push("bra L_AT_LOOP;".into());
            body.push("L_AG_ADV:".into());
            body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
            body.push("L_AG_NEXT:".into());
            body.push("add.u32 %r_g, %r_g, 1;".into());
            body.push("bra L_AG_LOOP;".into());
        }
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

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

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: crate::codegen::sync_check::checked(body, &rings),
    }
}

/// A grouped `mma.sync` stage of blockwise FP8 (`StepScales1x128`, one 128-deep step a stage) added into its sums:
/// each partial (`%f_p*`, the m16n8 fragment: rows `g`, `g + 8` of each 16, columns `2t`, `2t + 1` of each 8) times
/// its row's scale of the step (`sfa[k][row]`, a gathered row's its source row's) and its column's
/// (`sfb[group][k][col]`, a bank's group its matrix's, `bank_group`; a gated pair's up half at `ldo` past its
/// gate's), into `%f*`; rows past the group, gathered rows past the source's (a table's -1 or `M_src`, whose A the
/// copies zero) and columns past N add nothing. `tiled`: the column scales one each 128 columns (`step_scale_row`).
fn emit_promote_mma_sync_step(
    body: &mut Vec<String>,
    kidx: &str,
    (m_atoms, n_atoms): (u32, u32),
    (warp_m, warp_out_n): (u32, u32),
    is_gated: bool,
    (has_gather, bg, tiled): (bool, BankGroup, bool),
) {
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_arow, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase_tile, %r_wni, {warp_out_n}, %r_bcol;"));
    body.push("shl.b32 %r_tmp, %r_lquad, 1;".into());
    body.push("add.u32 %r_cbase_tile, %r_cbase_tile, %r_tmp;".into());
    // The step's row of each matrix's column scales: `sfb[group][k]`, `N` long, a bank's group its matrix's.
    body.push(format!("mad.lo.u32 %r_tmp, {}, %r_kt, {kidx};", bank_group(bg)));
    body.push(format!("mul.wide.u32 %rd_ep_off, %r_tmp, {};", step_scale_row(tiled)));
    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
    body.push("add.u64 %rd_sfb_k, %rd_sfb, %rd_ep_off;".into());
    let hoist_tiled_b_scale = tiled && !is_gated && 128u32.is_multiple_of(n_atoms * 8);
    if hoist_tiled_b_scale {
        body.push("mov.f32 %f_cs0, 0f00000000;".into());
        body.push("setp.lt.u32 %p_col_ok, %r_cbase_tile, %r_N;".into());
        body.push("@!%p_col_ok bra L_PM_HOIST_DONE;".into());
        let col = emit_step_scale_column(body, "%r_cbase_tile", true);
        body.push(format!("mul.wide.u32 %rd_ep_off, {col}, 4;"));
        body.push("add.u64 %rd_ep_ptr, %rd_sfb_k, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_cs0, [%rd_ep_ptr];".into());
        body.push("L_PM_HOIST_DONE:".into());
    }
    let half = n_atoms / 2;
    for mi in 0..m_atoms {
        for (half_row, scale) in [(0, "%f_rs0"), (8, "%f_rs1")] {
            let label = format!("L_PM_R{mi}_{half_row}");
            body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16 + half_row));
            body.push(format!("mov.f32 {scale}, 0f00000000;"));
            body.push("setp.lt.u32 %p_m_ok, %r_gr0, %r_gend;".into());
            body.push(format!("@!%p_m_ok bra {label};"));
            body.push("mov.u32 %r_src_row, %r_gr0;".into());
            if has_gather {
                body.push("mul.wide.u32 %rd_ep_off, %r_gr0, 4;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
                body.push("ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
                body.push("setp.lt.u32 %p_m_ok, %r_src_row, %r_M_src;".into());
                body.push(format!("@!%p_m_ok bra {label};"));
            }
            body.push(format!("mul.wide.u32 %rd_ep_off, {kidx}, %r_M_src;"));
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_src_row;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
            body.push(format!("ld.global.f32 {scale}, [%rd_ep_ptr];"));
            body.push(format!("{label}:"));
        }
        if hoist_tiled_b_scale {
            body.push("mul.f32 %f_rs0, %f_rs0, %f_cs0;".into());
            body.push("mul.f32 %f_rs1, %f_rs1, %f_cs0;".into());
        }
        for ni in 0..n_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            if hoist_tiled_b_scale {
                for (offset, row_scale) in [(0, "%f_rs0"), (1, "%f_rs0"), (2, "%f_rs1"), (3, "%f_rs1")] {
                    body.push(format!("fma.rn.f32 %f{}, %f_p{}, {row_scale}, %f{};", fb + offset, fb + offset, fb + offset));
                }
                continue;
            }
            let (column, up) = if is_gated && ni >= half { ((ni - half) * 8, true) } else { (ni * 8, false) };
            for (pair, scale) in [(0, "%f_cs0"), (1, "%f_cs1")] {
                let label = format!("L_PM_C{mi}_{ni}_{pair}");
                body.push(format!("add.u32 %r_gcol, %r_cbase_tile, {};", column + pair));
                if up {
                    body.push("add.u32 %r_gcol, %r_gcol, %r_ldo;".into());
                }
                body.push(format!("mov.f32 {scale}, 0f00000000;"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push(format!("@!%p_col_ok bra {label};"));
                let col = emit_step_scale_column(body, "%r_gcol", tiled);
                body.push(format!("mul.wide.u32 %rd_ep_off, {col}, 4;"));
                body.push("add.u64 %rd_ep_ptr, %rd_sfb_k, %rd_ep_off;".into());
                body.push(format!("ld.global.f32 {scale}, [%rd_ep_ptr];"));
                body.push(format!("{label}:"));
            }
            for (offset, row_scale, col_scale) in [(0, "%f_rs0", "%f_cs0"), (1, "%f_rs0", "%f_cs1"), (2, "%f_rs1", "%f_cs0"), (3, "%f_rs1", "%f_cs1")] {
                body.push(format!("mul.f32 %f_ep_tmp, %f_p{}, {row_scale};", fb + offset));
                body.push(format!("fma.rn.f32 %f{}, %f_ep_tmp, {col_scale}, %f{};", fb + offset, fb + offset));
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
    let nvfp4_scale_lift = if use_hw_e2m1 { "0f77800000" } else { "0f7A800000" };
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
    let pack_op = if matches!(req.dtype, MmaDType::Bf16) {
        "cvt.rn.bf16x2.f32"
    } else {
        "cvt.rn.f16x2.f32"
    };

    let mut body = Vec::with_capacity(512);
    let mut rings = Vec::new();
    body.push(format!(
        "// Stage 4 Skinny BLOCK_M=16 weight-only grouped GEMM ({})",
        req.scale_mode.tag()
    ));
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_a, [p_a];".into());
    body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    body.push("ld.param.u64 %rd_w, [p_w];".into());
    body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_first(&mut body, bg);
    emit_load_scatter(&mut body, call.scatter);
    body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
    body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias_all, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias_all, %rd_bias_all;".into());
    }
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    hooks.loads(&mut body);
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());

    emit_gated_rows(&mut body, is_gated, spec.b_parts);
    emit_step_scale_row(&mut body, spec.input_tiled_scales && spec.req.scale_mode.is_per_step());
    body.push("shl.b32 %r_kbytes, %r_K, 1;".into());
    if is_nvfp4 {
        body.push("shr.u32 %r_wkbytes, %r_K, 1;".into());
        body.push("shr.u32 %r_kblks, %r_K, 4;".into());
    } else {
        body.push("mov.u32 %r_wkbytes, %r_K;".into());
        body.push("shr.u32 %r_kblks, %r_K, 5;".into());
    }
    body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_wkbytes;".into());
    body.push("mul.wide.u32 %rd_sf_stride, %r_N, %r_kblks;".into());
    emit_gmm_tile_and_smem_setup(&mut body, tile_n, tile_k);

    // `warps_m × warps_n` warp grid; precompute `ldmatrix.x4` A-lane address and `m16n8k16` B coords.
    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    if warps_m == 2 {
        body.push("shr.u32 %r_wm, %r_w, 2;".into());
        body.push("and.b32 %r_wn_idx, %r_w, 3;".into());
        body.push(format!("mul.lo.u32 %r_wm_off, %r_wm, {warp_m};"));
    } else {
        body.push("mov.u32 %r_wm, 0;".into());
        body.push("mov.u32 %r_wn_idx, %r_w;".into());
        body.push("mov.u32 %r_wm_off, 0;".into());
    }
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr_half, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr_half, 1;".into());
    body.push(format!("mul.lo.u32 %r_wn, %r_wn_idx, {warp_n};"));
    let a_layout = StageLayout::swizzled(a_row_bytes);
    body.push("and.b32 %r_l0, %r_ln, 15;".into());
    body.push("and.b32 %r_l1, %r_ln, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {a_row_bytes}, %r_l1;"));
    if warps_m == 2 {
        body.push(format!("mad.lo.u32 %r_la, %r_wm_off, {a_row_bytes}, %r_la;"));
    }
    match a_layout {
        StageLayout::Swizzled { row_shl, byte_mask } => {
            body.push(format!("shl.b32 %r_l1, %r_l0, {row_shl};"));
            body.push(format!("and.b32 %r_l1, %r_l1, {byte_mask};"));
        }
        _ => body.push("mov.u32 %r_l1, 0;".into()),
    }
    if async_scales {
        // 8B `cp.async.ca` async scale staging is legal whenever `k_blks` and `sfb_all` are 8-byte
        // aligned (`K % 128 == 0` for NVFP4; `K % 256 == 0` for MXFP8).
        body.push("and.b32 %r_tmp, %r_kblks, 7;".into());
        body.push("setp.eq.u32 %p_sc16, %r_tmp, 0;".into());
        body.push("cvt.u32.u64 %r_tmp, %rd_sfb_all;".into());
        body.push("and.b32 %r_tmp, %r_tmp, 7;".into());
        body.push("setp.eq.u32 %p_v, %r_tmp, 0;".into());
        body.push("and.pred %p_sc16, %p_sc16, %p_v;".into());
    }
    if use_bf16x2_fma {
        // `-0.0` in both BF16 halves preserves signed zero on `fma.rn.bf16x2`.
        body.push("mov.b32 %b_pz, 0x80008000;".into());
    }

    let tile_m_shift = tile_m.trailing_zeros();
    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_pstage, 0;".into());

    body.push("L_GRP_LOOP:".into());
    body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
    body.push("@%p_gdone bra L_EXIT;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
    body.push("@%p_empty bra L_GRP_NEXT;".into());
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("shr.u32 %r_gtm, %r_gtm, {tile_m_shift};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
    // Skip 64-bit group base pointer math whenever this CTA owns no tiles in expert `%r_g`.
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_GRP_ADV;".into());
    emit_bank_group(&mut body, bg);
    body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
    body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
    body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sf_stride;".into());
    body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
    if req.epilogue.has_bias() {
        body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }
    if spec.epilogue_scales.has_b_column_scales {
        body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }

    body.push("L_TILE_IN_GRP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_GRP_ADV;".into());
    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
    body.push("div.u32 %r_mt, %r_ltile, %r_tn;".into());
    body.push("rem.u32 %r_nt, %r_ltile, %r_tn;".into());
    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
    if warps_m == 2 {
        body.push("add.u32 %r_wm_arow, %r_arow, %r_wm_off;".into());
        body.push("setp.lt.u32 %p_m0, %r_wm_arow, %r_gend;".into());
        body.push("sub.u32 %r_tmp, %r_gend, %r_wm_arow;".into());
        body.push("setp.gt.u32 %p_m1, %r_tmp, 16;".into());
        body.push("and.pred %p_m1, %p_m0, %p_m1;".into());
    } else {
        body.push("mov.u32 %r_wm_arow, %r_arow;".into());
        if m_atoms == 2 {
            body.push("sub.u32 %r_tmp, %r_gend, %r_arow;".into());
            body.push("setp.gt.u32 %p_m1, %r_tmp, 16;".into());
        }
    }
    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }

    if has_gather {
        // Cache all `tile_m` resolved gather row indices once per tile in the SMEM trailer
        // (`gather_smem_off`, `<= 256 B <= 1024 B` trailer) so every K-step reads SMEM.
        body.push("bar.sync 0;".into());
        body.push(format!("setp.lt.u32 %p_v, %r_tid, {tile_m};"));
        body.push("@!%p_v bra L_GATH_CACHE_DONE;".into());
        body.push("add.u32 %r_lr, %r_arow, %r_tid;".into());
        body.push("setp.lt.u32 %p_r_in, %r_lr, %r_gend;".into());
        body.push("mov.u32 %r_src_row, 0xFFFFFFFF;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_lr, 4;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
        body.push("@%p_r_in ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
        body.push("setp.lt.u32 %p_k_in, %r_src_row, 0x80000000;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("setp.lt.u32 %p_k_in, %r_src_row, %r_M_src;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("selp.u32 %r_src_row, %r_src_row, 0xFFFFFFFF, %p_r_in;".into());
        body.push("shl.b32 %r_dst, %r_tid, 2;".into());
        body.push("add.u32 %r_dst, %r_dst, %r_smem;".into());
        body.push(format!("st.shared.u32 [%r_dst + {gather_smem_off}], %r_src_row;"));
        body.push("L_GATH_CACHE_DONE:".into());
        body.push("bar.sync 0;".into());
    }

    rings.push(Ring::Pipelined(emit_pipelined_mma_sync_k_loop(
        &mut body,
        stages,
        stage_stride,
        ("%r_kt", None),
        "WM",
        |body, pk, psbase, _pbar, itag| {
            // 1. Stage `A[16, tile_k]` (`Bf16`/`F16`) via 16B `cp.async.cg`.
            body.push(format!("mul.lo.u32 %r_koff, {pk}, {a_row_bytes};"));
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
            body.push(format!("mul.lo.u32 %r_koff, {pk}, {w_row_tile_bytes};"));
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
                    body.push(format!("setp.lt.u32 %p_v, %r_tid, {total_vecs};"));
                    body.push(format!("@!%p_v bra L_WMW_{itag};"));
                }
                body.push("shr.u32 %r_lr, %r_tid, 1;".into());
                body.push("and.b32 %r_lc, %r_tid, 1;".into());
                body.push("shl.b32 %r_lc, %r_lc, 4;".into());
                body.push("add.u32 %r_tmp, %r_koff, %r_lc;".into());
                body.push("setp.lt.u32 %p_k_in, %r_tmp, %r_wkbytes;".into());
                emit_resolve_tile_row(body, b_src, "%r_lr", None);
                body.push("sub.u32 %r_remk, %r_wkbytes, %r_tmp;".into());
                body.push("min.u32 %r_remk, %r_remk, 16;".into());
                body.push("selp.u32 %r_remk, %r_remk, 0, %p_r_in;".into());
                body.push("selp.u32 %r_tmp, %r_tmp, 0, %p_r_in;".into());
                body.push("mul.wide.u32 %rd_ep_off, %r_lr, %r_wkbytes;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_wg, %rd_ep_off;".into());
                body.push("shr.u32 %r_lr, %r_tid, 1;".into());
                body.push(format!("mul.lo.u32 %r_dst, %r_lr, {w_smem_row_bytes};"));
                body.push("add.u32 %r_dst, %r_dst, %r_lc;".into());
                body.push(format!("add.u32 %r_dst, %r_dst, {a_bytes};"));
                body.push(format!("add.u32 %r_dst, %r_dst, {psbase};"));
                cute::emit_cp_async(body, CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_dst", "%rd_ep_ptr", Some("%r_remk"));
                if need_w_guard {
                    body.push(format!("L_WMW_{itag}:"));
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
                body.push(format!("@!%p_sc16 bra L_WMS_SLOW_{itag};"));
                if reuse_scales_4 {
                    let skip_mask = if is_nvfp4 { 1 } else { 3 };
                    body.push(format!("and.b32 %r_tmp, {pk}, {skip_mask};"));
                    body.push("setp.ne.u32 %p_v, %r_tmp, 0;".into());
                    body.push(format!("@%p_v bra L_WMS_DONE_{itag};"));
                }
                let need_s_guard = tile_n < threads_per_block;
                if need_s_guard {
                    body.push(format!("setp.lt.u32 %p_v, %r_tid, {tile_n};"));
                    body.push(format!("@!%p_v bra L_WMS_DONE_{itag};"));
                }
                body.push("mov.u32 %r_lr, %r_tid;".into());
                let align_mask = if is_nvfp4 { "0xfffffffe" } else { "0xfffffffc" };
                body.push(format!("and.b32 %r_kblk, {pk}, {align_mask};"));
                body.push(format!("shl.b32 %r_kblk, %r_kblk, {kg_shift};"));
                body.push("setp.lt.u32 %p_k_in, %r_kblk, %r_kblks;".into());
                emit_resolve_tile_row(body, b_src, "%r_lr", None);
                body.push("selp.u32 %r_remk, 8, 0, %p_r_in;".into());
                body.push("selp.u32 %r_kblk, %r_kblk, 0, %p_r_in;".into());
                body.push("mul.wide.u32 %rd_ep_off, %r_lr, %r_kblks;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_kblk;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                if reuse_scales_4 {
                    body.push(format!("shr.u32 %r_tmp, {pk}, 2;"));
                    body.push("and.b32 %r_tmp, %r_tmp, 1;".into());
                    body.push(format!("mad.lo.u32 %r_dst, %r_tmp, {stage_stride}, %r_smem;"));
                    body.push(format!("shl.b32 %r_tmp, %r_tid, {async_scale_shift};"));
                    body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                    if is_nvfp4 {
                        body.push(format!("and.b32 %r_tmp, {pk}, 2;"));
                        body.push(format!("shl.b32 %r_tmp, %r_tmp, {kg_shift};"));
                        body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                    }
                    body.push(format!("add.u32 %r_dst, %r_dst, {};", a_bytes + w_codes_bytes));
                } else {
                    body.push(format!("shl.b32 %r_dst, %r_tid, {async_scale_shift};"));
                    if is_nvfp4 {
                        body.push(format!("and.b32 %r_tmp, {pk}, 2;"));
                        body.push(format!("shl.b32 %r_tmp, %r_tmp, {kg_shift};"));
                        body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                    }
                    body.push(format!("add.u32 %r_dst, %r_dst, {};", a_bytes + w_codes_bytes));
                    body.push(format!("add.u32 %r_dst, %r_dst, {psbase};"));
                }
                cute::emit_cp_async(body, CopyAtom::CpAsync { bytes: 8, cache_global: false }, "%r_dst", "%rd_ep_ptr", Some("%r_remk"));
                body.push(format!("bra L_WMS_DONE_{itag};"));
                body.push(format!("L_WMS_SLOW_{itag}:"));
            }
            for si in 0..scale_iters {
                let s_off = si * threads_per_block;
                if s_off == 0 {
                    body.push("mov.u32 %r_off, %r_tid;".into());
                } else {
                    body.push(format!("add.u32 %r_off, %r_tid, {s_off};"));
                }
                let need_guard = w_scales_raw_bytes < (si + 1) * threads_per_block;
                if need_guard {
                    body.push(format!("setp.lt.u32 %p_v, %r_off, {w_scales_raw_bytes};"));
                    body.push(format!("@!%p_v bra L_WMS_{itag}_{si};"));
                }
                if k_grps > 1 {
                    body.push(format!("shr.u32 %r_lr, %r_off, {kg_shift};"));
                    body.push(format!("and.b32 %r_lc, %r_off, {kg_mask};"));
                    body.push(format!("shl.b32 %r_kblk, {pk}, {kg_shift};"));
                    body.push("add.u32 %r_kblk, %r_kblk, %r_lc;".into());
                } else {
                    body.push("mov.u32 %r_lr, %r_off;".into());
                    body.push(format!("mov.u32 %r_kblk, {pk};"));
                }
                body.push("setp.lt.u32 %p_k_in, %r_kblk, %r_kblks;".into());
                emit_resolve_tile_row(body, b_src, "%r_lr", None);
                body.push(format!("mov.u32 %r_cvt, {default_scale_byte};"));
                body.push(format!("@!%p_r_in bra L_WMST_{itag}_{si};"));
                body.push("mul.wide.u32 %rd_ep_off, %r_lr, %r_kblks;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_kblk;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
                body.push("ld.global.u8 %r_cvt, [%rd_ep_ptr];".into());
                body.push(format!("L_WMST_{itag}_{si}:"));
                if async_scales {
                    // Place slow-path bytes into the same `[row * async_scale_bytes + (pk & 3) * k_grps + lc]` slot.
                    if reuse_scales_4 {
                        body.push(format!("shr.u32 %r_tmp, {pk}, 2;"));
                        body.push("and.b32 %r_tmp, %r_tmp, 1;".into());
                        body.push(format!("mad.lo.u32 %r_dst, %r_tmp, {stage_stride}, %r_smem;"));
                        body.push(format!("shr.u32 %r_tmp, %r_off, {kg_shift};"));
                        body.push(format!("shl.b32 %r_tmp, %r_tmp, {async_scale_shift};"));
                        body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                        body.push(format!("and.b32 %r_tmp, {pk}, 3;"));
                        body.push(format!("shl.b32 %r_tmp, %r_tmp, {kg_shift};"));
                        body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                        body.push("add.u32 %r_dst, %r_dst, %r_lc;".into());
                        body.push(format!("add.u32 %r_dst, %r_dst, {};", a_bytes + w_codes_bytes));
                    } else {
                        body.push(format!("shr.u32 %r_dst, %r_off, {kg_shift};"));
                        body.push(format!("shl.b32 %r_dst, %r_dst, {async_scale_shift};"));
                        body.push(format!("and.b32 %r_tmp, {pk}, 3;"));
                        body.push(format!("shl.b32 %r_tmp, %r_tmp, {kg_shift};"));
                        body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                        body.push("add.u32 %r_dst, %r_dst, %r_lc;".into());
                        body.push(format!("add.u32 %r_dst, %r_dst, {};", a_bytes + w_codes_bytes));
                        body.push(format!("add.u32 %r_dst, %r_dst, {psbase};"));
                    }
                } else {
                    body.push(format!("add.u32 %r_dst, {psbase}, {};", a_bytes + w_codes_bytes));
                    body.push("add.u32 %r_dst, %r_dst, %r_off;".into());
                }
                body.push("st.shared.u8 [%r_dst], %r_cvt;".into());
                if need_guard {
                    body.push(format!("L_WMS_{itag}_{si}:"));
                }
            }
            if async_scales {
                body.push(format!("L_WMS_DONE_{itag}:"));
            }
        },
        |body, kidx, sbase| {
            if warps_m == 2 {
                body.push("@!%p_m0 bra L_WM_CONSUME_DONE;".into());
            }
            // Hoist packed scale loads (+ decode) outside `ks` for both NVFP4 (`k_grps=4`) and MXFP8 (`k_grps=2`).
            if reuse_scales_4 {
                body.push(format!("shr.u32 %r_tmp, {kidx}, 2;"));
                body.push("and.b32 %r_tmp, %r_tmp, 1;".into());
                body.push(format!("mad.lo.u32 %r_baddr, %r_tmp, {stage_stride}, %r_smem;"));
                body.push(format!("and.b32 %r_tmp, {kidx}, 3;"));
                body.push(format!("shl.b32 %r_tmp, %r_tmp, {kg_shift};"));
                body.push("add.u32 %r_tmp, %r_baddr, %r_tmp;".into());
                body.push(format!("add.u32 %r_tmp, %r_tmp, {};", a_bytes + w_codes_bytes));
            } else if async_scales {
                body.push(format!("and.b32 %r_tmp, {kidx}, 3;"));
                body.push(format!("shl.b32 %r_tmp, %r_tmp, {kg_shift};"));
            }
            if pack_scales_u32 {
                for ni in 0..n_atoms {
                    body.push("add.u32 %r_brow, %r_wn, %r_grp;".into());
                    if ni > 0 {
                        body.push(format!("add.u32 %r_brow, %r_brow, {};", ni * 8));
                    }
                    if reuse_scales_4 {
                        body.push("shl.b32 %r_baddr, %r_brow, 4;".into());
                        body.push("add.u32 %r_baddr, %r_baddr, %r_tmp;".into());
                    } else if async_scales {
                        body.push("shl.b32 %r_baddr, %r_brow, 4;".into());
                        body.push("add.u32 %r_baddr, %r_baddr, %r_tmp;".into());
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {};", a_bytes + w_codes_bytes));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                    } else {
                        body.push("shl.b32 %r_baddr, %r_brow, 2;".into());
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {};", a_bytes + w_codes_bytes));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                    }
                    body.push(format!("ld.shared.u32 %r_ws_pack{ni}, [%r_baddr];"));
                    if hoist_nvfp4_scales {
                        // Decode all 4 E4M3 scales for this `(ni)` row using 2 packed `cvt.rn.f16x2.e4m3x2` ops,
                        // raised by `2^112` (HW `e2m1x2`) or `2^118` (SW bit-shift) for single-FMA decode.
                        let ps_base = ni * 4;
                        body.push(format!("mov.b32 {{%h0, %h1}}, %r_ws_pack{ni};"));
                        body.push("cvt.rn.f16x2.e4m3x2 %b_qf16x2, %h0;".into());
                        body.push("mov.b32 {%h0, %h2}, %b_qf16x2;".into());
                        body.push("cvt.f32.f16 %f_sc, %h0;".into());
                        body.push(format!("mul.f32 %f_sc, %f_sc, {nvfp4_scale_lift};"));
                        body.push(format!("cvt.rn.bf16x2.f32 %b_ps_h{ps_base}, %f_sc, %f_sc;"));
                        body.push("cvt.f32.f16 %f_sc, %h2;".into());
                        body.push(format!("mul.f32 %f_sc, %f_sc, {nvfp4_scale_lift};"));
                        body.push(format!("cvt.rn.bf16x2.f32 %b_ps_h{}, %f_sc, %f_sc;", ps_base + 1));
                        body.push("cvt.rn.f16x2.e4m3x2 %b_qf16x2, %h1;".into());
                        body.push("mov.b32 {%h0, %h2}, %b_qf16x2;".into());
                        body.push("cvt.f32.f16 %f_sc, %h0;".into());
                        body.push(format!("mul.f32 %f_sc, %f_sc, {nvfp4_scale_lift};"));
                        body.push(format!("cvt.rn.bf16x2.f32 %b_ps_h{}, %f_sc, %f_sc;", ps_base + 2));
                        body.push("cvt.f32.f16 %f_sc, %h2;".into());
                        body.push(format!("mul.f32 %f_sc, %f_sc, {nvfp4_scale_lift};"));
                        body.push(format!("cvt.rn.bf16x2.f32 %b_ps_h{}, %f_sc, %f_sc;", ps_base + 3));
                    }
                    body.push(format!("mul.lo.u32 %r_wbaddr{ni}, %r_brow, {w_smem_row_bytes};"));
                    body.push(format!("add.u32 %r_wbaddr{ni}, %r_wbaddr{ni}, %r_pr_half;"));
                    body.push(format!("add.u32 %r_wbaddr{ni}, %r_wbaddr{ni}, {a_bytes};"));
                    body.push(format!("add.u32 %r_wbaddr{ni}, %r_wbaddr{ni}, {sbase};"));
                }
            } else if hoist_mxfp8_scales {
                // Load both UE8M0 scale bytes per row with one `ld.shared.u16` and decode once for both subtiles.
                for ni in 0..n_atoms {
                    body.push("add.u32 %r_brow, %r_wn, %r_grp;".into());
                    if ni > 0 {
                        body.push(format!("add.u32 %r_brow, %r_brow, {};", ni * 8));
                    }
                    if reuse_scales_4 {
                        body.push(format!("shl.b32 %r_baddr, %r_brow, {async_scale_shift};"));
                        body.push("add.u32 %r_baddr, %r_baddr, %r_tmp;".into());
                    } else if async_scales {
                        body.push(format!("shl.b32 %r_baddr, %r_brow, {async_scale_shift};"));
                        body.push("add.u32 %r_baddr, %r_baddr, %r_tmp;".into());
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {};", a_bytes + w_codes_bytes));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                    } else {
                        body.push(format!("shl.b32 %r_baddr, %r_brow, {kg_shift};"));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {};", a_bytes + w_codes_bytes));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                    }
                    body.push("ld.shared.u16 %uh0, [%r_baddr];".into());
                    body.push("cvt.u32.u16 %r_cvt, %uh0;".into());
                    body.push("and.b32 %r_wb, %r_cvt, 255;".into());
                    emit_ue8m0_byte_to_f32(body, "%r_wb", &format!("%f_mx_sc{}", ni * 2));
                    body.push("shr.u32 %r_wb, %r_cvt, 8;".into());
                    emit_ue8m0_byte_to_f32(body, "%r_wb", &format!("%f_mx_sc{}", ni * 2 + 1));
                }
            }
            for ks in 0..k_subtiles {
                let a_sub_off = ks * 32;
                for mi in 0..m_atoms {
                    if m_atoms == 2 && mi == 1 {
                        body.push(format!("@!%p_m1 bra L_WM_LMA1_{ks};"));
                    }
                    let mi_off = mi * 16 * a_row_bytes + a_sub_off;
                    if mi_off > 0 {
                        body.push(format!("add.u32 %r_aaddr, %r_la, {mi_off};"));
                    } else {
                        body.push("mov.u32 %r_aaddr, %r_la;".into());
                    }
                    body.push("xor.b32 %r_aaddr, %r_aaddr, %r_l1;".into());
                    body.push(format!("add.u32 %r_aaddr, {sbase}, %r_aaddr;"));
                    let fa_regs = reg_quad("%r_fa", mi * 4);
                    cute::emit_ldmatrix(
                        body,
                        CopyAtom::LdMatrix { matrices: 4, transpose: false },
                        &[fa_regs[0].as_str(), fa_regs[1].as_str(), fa_regs[2].as_str(), fa_regs[3].as_str()],
                        "%r_aaddr",
                    );
                    if m_atoms == 2 && mi == 1 {
                        body.push(format!("L_WM_LMA1_{ks}:"));
                    }
                }
                let kg = if is_nvfp4 { ks } else { ks / 2 };
                for ni in 0..n_atoms {
                    if !hoist_nvfp4_scales && !hoist_mxfp8_scales {
                        body.push("add.u32 %r_brow, %r_wn, %r_grp;".into());
                        if ni > 0 {
                            body.push(format!("add.u32 %r_brow, %r_brow, {};", ni * 8));
                        }
                        // Load single block scale byte for `(row_in_tile, kg)` -> `%f_sc`.
                        if pack_scales_u32 {
                            if kg == 0 {
                                body.push(format!("and.b32 %r_wb, %r_ws_pack{ni}, 255;"));
                            } else {
                                body.push(format!("shr.u32 %r_wb, %r_ws_pack{ni}, {};", kg * 8));
                                if kg < 3 {
                                    body.push("and.b32 %r_wb, %r_wb, 255;".into());
                                }
                            }
                        } else {
                            if k_grps > 1 {
                                body.push(format!("shl.b32 %r_baddr, %r_brow, {kg_shift};"));
                                if kg > 0 {
                                    body.push(format!("add.u32 %r_baddr, %r_baddr, {kg};"));
                                }
                            } else {
                                body.push("mov.u32 %r_baddr, %r_brow;".into());
                            }
                            body.push(format!("add.u32 %r_baddr, %r_baddr, {};", a_bytes + w_codes_bytes));
                            body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                            body.push("ld.shared.u8 %r_wb, [%r_baddr];".into());
                        }
                    } else if hoist_mxfp8_scales {
                        body.push("add.u32 %r_brow, %r_wn, %r_grp;".into());
                        if ni > 0 {
                            body.push(format!("add.u32 %r_brow, %r_brow, {};", ni * 8));
                        }
                    }
                    if is_nvfp4 {
                        let ps_reg = if hoist_nvfp4_scales {
                            format!("%b_ps_h{}", ni * 4 + ks)
                        } else {
                            if supports_fp8 {
                                body.push("cvt.u16.u32 %uh0, %r_wb;".into());
                                body.push("mov.b16 %h0, %uh0;".into());
                                body.push("cvt.rn.f16x2.e4m3x2 %b_qf16x2, %h0;".into());
                                body.push("mov.b32 {%h0, %h1}, %b_qf16x2;".into());
                                body.push("cvt.f32.f16 %f_sc, %h0;".into());
                            } else {
                                emit_e4m3_byte_to_f32(body, "%r_wb", "%f_sc");
                            }
                            if use_bf16x2_fma {
                                body.push(format!("mul.f32 %f_sc, %f_sc, {nvfp4_scale_lift};"));
                                body.push("cvt.rn.bf16x2.f32 %b_ps, %f_sc, %f_sc;".into());
                            }
                            "%b_ps".to_string()
                        };
                        // Decode 4 E2M1 nibbles (`k = ks*16 + pr..+1` at `+0`, `+8..+9` at `+4`) -> `(%r_fb0, %r_fb1)`.
                        let wb_base = if pack_scales_u32 {
                            format!("%r_wbaddr{ni}")
                        } else {
                            body.push(format!("mul.lo.u32 %r_baddr, %r_brow, {w_smem_row_bytes};"));
                            body.push("add.u32 %r_baddr, %r_baddr, %r_pr_half;".into());
                            body.push(format!("add.u32 %r_baddr, %r_baddr, {a_bytes};"));
                            body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                            "%r_baddr".to_string()
                        };
                        for (byte_off, fb_reg) in [(ks * 8, "%r_fb0"), (ks * 8 + 4, "%r_fb1")] {
                            if byte_off == 0 {
                                body.push(format!("ld.shared.u8 %r_wb, [{wb_base}];"));
                            } else {
                                body.push(format!("ld.shared.u8 %r_wb, [{wb_base} + {byte_off}];"));
                            }
                            if use_hw_e2m1 {
                                body.push("mov.b32 {%b8_0, %b8_1, %b8_2, %b8_3}, %r_wb;".into());
                                super::weight_only::emit_nvfp4_hw_bf16x2_pair(body, "%b8_0", &ps_reg, fb_reg);
                            } else if use_bf16x2_fma {
                                body.push("and.b32 %b_pa, %r_wb, 15;".into());
                                body.push("shl.b32 %b_pb, %r_wb, 12;".into());
                                body.push("and.b32 %b_pb, %b_pb, 0x000F0000;".into());
                                body.push("or.b32 %b_pa, %b_pa, %b_pb;".into());
                                body.push("shl.b32 %b_pb, %b_pa, 12;".into());
                                body.push("and.b32 %b_pb, %b_pb, 0x80008000;".into());
                                body.push("shl.b32 %b_pa, %b_pa, 6;".into());
                                body.push("and.b32 %b_pa, %b_pa, 0x01C001C0;".into());
                                body.push("or.b32 %b_pa, %b_pa, %b_pb;".into());
                                body.push(format!("fma.rn.bf16x2 {fb_reg}, %b_pa, {ps_reg}, %b_pz;"));
                            } else {
                                body.push("and.b32 %r_tmp, %r_wb, 15;".into());
                                emit_e2m1_nib_to_f32(body, "%r_tmp", "%f_w0");
                                body.push("shr.u32 %r_tmp, %r_wb, 4;".into());
                                emit_e2m1_nib_to_f32(body, "%r_tmp", "%f_w1");
                                body.push("mul.f32 %f_w0, %f_w0, %f_sc;".into());
                                body.push("mul.f32 %f_w1, %f_w1, %f_sc;".into());
                                body.push(format!("{pack_op} {fb_reg}, %f_w1, %f_w0;"));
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
                        body.push(format!("mul.lo.u32 %r_baddr, %r_brow, {tile_k};"));
                        body.push("add.u32 %r_baddr, %r_baddr, %r_pr;".into());
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {};", a_bytes + ks * 16));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                        for (byte_off, fb_reg) in [(0u32, "%r_fb0"), (8u32, "%r_fb1")] {
                            if supports_fp8 {
                                if byte_off == 0 {
                                    body.push("ld.shared.b16 %h0, [%r_baddr];".into());
                                } else {
                                    body.push(format!("ld.shared.b16 %h0, [%r_baddr + {byte_off}];"));
                                }
                                body.push("cvt.rn.f16x2.e4m3x2 %b_qf16x2, %h0;".into());
                                body.push("mov.b32 {%h0, %h1}, %b_qf16x2;".into());
                                body.push("cvt.f32.f16 %f_w0, %h0;".into());
                                body.push("cvt.f32.f16 %f_w1, %h1;".into());
                            } else {
                                if byte_off == 0 {
                                    body.push("ld.shared.u8 %r_wb, [%r_baddr];".into());
                                } else {
                                    body.push(format!("ld.shared.u8 %r_wb, [%r_baddr + {byte_off}];"));
                                }
                                emit_e4m3_byte_to_f32(body, "%r_wb", "%f_w0");
                                body.push(format!("ld.shared.u8 %r_wb, [%r_baddr + {}];", byte_off + 1));
                                emit_e4m3_byte_to_f32(body, "%r_wb", "%f_w1");
                            }
                            body.push(format!("mul.f32 %f_w0, %f_w0, {mx_sc};"));
                            body.push(format!("mul.f32 %f_w1, %f_w1, {mx_sc};"));
                            body.push(format!("{pack_op} {fb_reg}, %f_w1, %f_w0;"));
                        }
                    }

                    for mi in 0..m_atoms {
                        if m_atoms == 2 && mi == 1 {
                            body.push(format!("@!%p_m1 bra L_WM_MMA1_{ks}_{ni};"));
                        }
                        emit_mma_sync_quad(
                            body, req.dtype, "%f", (mi * n_atoms + ni) * 4, mi, ["%r_fb0", "%r_fb1"], false,
                        );
                        if m_atoms == 2 && mi == 1 {
                            body.push(format!("L_WM_MMA1_{ks}_{ni}:"));
                        }
                    }
                }
            }
            if warps_m == 2 {
                body.push("L_WM_CONSUME_DONE:".into());
            }
        },
    )));

    // Ragged-bounded epilogue (`row < gend && col < ldo`).
    let warp_out_n = if is_gated { warp_n / 2 } else { warp_n };
    body.push(format!("mad.lo.u32 %r_cbase, %r_wn_idx, {warp_out_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_bcol, %r_cbase;".into());
    if warps_m == 2 {
        body.push("@!%p_m0 bra L_WME_SKIP_WM;".into());
    }
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    for mi in 0..m_atoms {
        if m_atoms == 2 && mi == 1 {
            body.push("@!%p_m1 bra L_WME_SKIP_M1;".into());
        }
        if mi == 0 {
            body.push("add.u32 %r_gr0, %r_wm_arow, %r_grp;".into());
        } else {
            body.push(format!("add.u32 %r_gr0, %r_wm_arow, {};", mi * 16));
            body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
        }
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_gend;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_gend;".into());
        let s0 = emit_scattered_row(&mut body, call.scatter, "%r_gr0", Some("%p_r0_ok"), "%r_sr0");
        let s1 = emit_scattered_row(&mut body, call.scatter, "%r_gr1", Some("%p_r1_ok"), "%r_sr1");
        if is_gated {
            let base = mi * n_atoms * 4;
            for sub in 0..4u32 {
                let gr = format!("%f{}", base + sub);
                let ur = format!("%f{}", base + 4 + sub);
                let (r_reg, s_reg) = if sub < 2 { ("%r_gr0", s0) } else { ("%r_gr1", s1) };
                let r_ok = if sub < 2 { "%p_r0_ok" } else { "%p_r1_ok" };
                let coff = sub & 1;
                body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                body.push(format!("and.pred %p_store, {r_ok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra L_WME_G_{mi}_{sub};"));
                if use_bf16x2_fma && !use_hw_e2m1 {
                    body.push(format!("mul.f32 {gr}, {gr}, 0f43800000;"));
                    body.push(format!("mul.f32 {ur}, {ur}, 0f43800000;"));
                }
                emit_apply_gated_input_scales_f32(
                    &mut body, &gr, &ur, "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                );
                let element = Element { row: r_reg, col: "%r_gcol", stored: s_reg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                let out = epilogue_element(
                    &mut body, req, spec.round_pre_act, hooked.as_ref(), &[gr.as_str(), ur.as_str()], element, None, None, None, None,
                );
                emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", s_reg, "%r_gcol", "%r_ldo");
                body.push(format!("L_WME_G_{mi}_{sub}:"));
            }
        } else {
            for ni in 0..n_atoms {
                let fb = (mi * n_atoms + ni) * 4;
                for sub in 0..4u32 {
                    let reg = format!("%f{}", fb + sub);
                    let (r_reg, s_reg) = if sub < 2 { ("%r_gr0", s0) } else { ("%r_gr1", s1) };
                    let r_ok = if sub < 2 { "%p_r0_ok" } else { "%p_r1_ok" };
                    let coff = ni * 8 + (sub & 1);
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push(format!("and.pred %p_store, {r_ok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra L_WME_{mi}_{ni}_{sub};"));
                    if use_bf16x2_fma && !use_hw_e2m1 {
                        body.push(format!("mul.f32 {reg}, {reg}, 0f43800000;"));
                    }
                    emit_apply_epilogue_input_scales_f32(
                        &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                    );
                    let element =
                        Element { row: r_reg, col: "%r_gcol", stored: s_reg, group: Some("%r_g"), rows: "%r_M_out", cols: "%r_ldo" };
                    let out = epilogue_element(
                        &mut body, req, spec.round_pre_act, hooked.as_ref(), &[reg.as_str()], element, None, bias_ptr, res_ptr,
                        acc_in_ptr,
                    );
                    emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", s_reg, "%r_gcol", "%r_ldo");
                    body.push(format!("L_WME_{mi}_{ni}_{sub}:"));
                }
            }
        }
        if m_atoms == 2 && mi == 1 {
            body.push("L_WME_SKIP_M1:".into());
        }
    }
    if warps_m == 2 {
        body.push("L_WME_SKIP_WM:".into());
    }

    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {};", plan.active_ctas));
    body.push("bra L_TILE_IN_GRP;".into());
    body.push("L_GRP_ADV:".into());
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push("L_GRP_NEXT:".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_GRP_LOOP;".into());

    body.push("L_EXIT:".into());
    emit_gmm_unrouted_tail_fill(
        &mut body, req, plan.active_ctas, 0, threads_per_block, res_ptr, acc_in_ptr, hooked.as_ref(), call.scatter,
    );
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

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

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(ctas_per_sm),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: crate::codegen::sync_check::checked(body, &rings),
    }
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
            NvidiaIsaFamily::AmpereAdaMmaSync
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
        // A block's own `cp.async` ring (no copying warpgroup beside it, `plan::copies_beside`) drains at each of a CTA's
        // tiles before it fills for the next: the protocol audit rejects that bubble wherever its launches hold many deep
        // tiles, which a packed operand's pinned K and blockwise FP8's 128-deep steps give it (row 19773).
        let own_ring = matches!(ef, NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma)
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
        NvidiaIsaFamily::AmpereAdaMmaSync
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
            super::weight_only::build_tcgen05_weight_only(spec, plan, facts, kernel_name, params, call)
        } else {
            build_gmm_weight_only(spec, plan, facts, kernel_name, params, call)
        }
    } else if super::plan::is_block_scaled_tcgen05_was_a(spec.req, plan) {
        super::weight_only::build_tcgen05_block_scaled_was_a(spec, plan, facts, kernel_name, params, call)
    } else {
        match planned.exec_family {
            NvidiaIsaFamily::BlackwellTcgen05Tmem => {
                build_ws_tcgen05_gmm_kernel(spec, plan, b_kn_swz, kernel_name, params, call)
            }
            NvidiaIsaFamily::HopperWgmmaTma => build_gmm_hopper(spec, plan, b_kn_swz, kernel_name, params, call),
            NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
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
    generated.prefers_mma_throughput = matches!(spec.target_sm, TargetSm::Sm100a | TargetSm::Sm103a)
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
pub(crate) fn emit_load_tgmm_operands_kind(body: &mut Vec<String>, loads: TgmmLoads, want_tma: Option<bool>) {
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
            body.push(format!("mov.u64 %rd_tmap_{map}, tmap_{map};"));
            body.push(format!("cvta.param.u64 %rd_tmap_{map}, %rd_tmap_{map};"));
        } else {
            body.push(format!("ld.param.u64 %rd_{pointer}, [p_{pointer}];"));
            body.push(format!("cvta.to.global.u64 %rd_{pointer}, %rd_{pointer};"));
        }
    }
}

pub(crate) fn emit_load_tgmm_operands(body: &mut Vec<String>, loads: TgmmLoads) {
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
pub(crate) fn emit_load_tgmm_gathers(body: &mut Vec<String>, [gather_a, gather_b]: [bool; 2]) {
    if gather_a {
        body.push("ld.param.u64 %rd_gath_a, [p_gather_a];".into());
        body.push("cvta.to.global.u64 %rd_gath_a, %rd_gath_a;".into());
        body.push("ld.param.u32 %r_M_a, [p_m_a];".into());
    }
    if gather_b {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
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
fn emit_tgmm_made_element(body: &mut Vec<String>, made_as: Dtype, made: &str) {
    match made_as {
        Dtype::Bf16 | Dtype::F16 => {
            let to = if made_as == Dtype::Bf16 { "bf16" } else { "f16" };
            body.push(format!("cvt.rn.{to}.f32 %hkh0, {made};"));
            body.push("mov.b16 %uh0, %hkh0;".into());
        }
        // A TF32 product reads the FP32 value's leading bits, as it reads one TMA loads.
        Dtype::F32 => body.push(format!("mov.b32 %r_val, {made};")),
        Dtype::F8E4M3 => {
            body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %hkh0, 0f00000000, {made};"));
            body.push("mov.b16 %uh0, %hkh0;".into());
            body.push("cvt.u32.u16 %r_val, %uh0;".into());
            body.push("and.b32 %r_val, %r_val, 255;".into());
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
    body: &mut Vec<String>,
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
        let emit_smem_dst = |body: &mut Vec<String>| {
            if core_matrix_layout {
                // Core matrix (8 rows × 16B = 128B, LBO = 128, SBO = 8 * row_bytes).
                body.push(format!("mul.lo.u32 %r_soff, %r_lt, {elem_bytes};"));
                body.push("shr.u32 %r_dst, %r_lr, 3;".into());
                body.push(format!("mul.lo.u32 %r_dst, %r_dst, {};", 8 * row_bytes));
                body.push("shr.u32 %r_tmp, %r_soff, 4;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, 7;".into());
                body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                body.push("and.b32 %r_tmp, %r_lr, 7;".into());
                body.push("shl.b32 %r_tmp, %r_tmp, 4;".into());
                body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                body.push("and.b32 %r_tmp, %r_soff, 15;".into());
                body.push("add.u32 %r_dst, %r_dst, %r_tmp;".into());
                body.push(format!("add.u32 %r_dst, {stage}, %r_dst;"));
                if s_off > 0 {
                    body.push(format!("add.u32 %r_dst, %r_dst, {s_off};"));
                }
            } else {
                body.push(format!("mad.lo.u32 %r_soff, %r_lr, {tile_k}, %r_lt;"));
                if elem_bytes > 1 {
                    body.push(format!("mul.lo.u32 %r_soff, %r_soff, {elem_bytes};"));
                }
                body.push(format!("add.u32 %r_dst, {stage}, {s_off};"));
                body.push("add.u32 %r_dst, %r_dst, %r_soff;".into());
            }
        };
        if vec_cols > 1 {
            let total_grps = total_el / vec_cols;
            let cols_grp = tile_cols / vec_cols;
            let vec_shift = vec_cols.trailing_zeros();
            body.push("mov.u32 %r_el, %r_tid;".into());
            body.push(format!("L_LD_{pfx}:"));
            body.push(format!("setp.ge.u32 %p_v, %r_el, {total_grps};"));
            body.push(format!("@%p_v bra L_LDE_{pfx};"));
            if cols_grp.is_power_of_two() {
                body.push(format!("shr.u32 %r_lt, %r_el, {};", cols_grp.trailing_zeros()));
                body.push(format!("and.b32 %r_lr, %r_el, {};", cols_grp - 1));
            } else {
                body.push(format!("div.u32 %r_lt, %r_el, {cols_grp};"));
                body.push(format!("rem.u32 %r_lr, %r_el, {cols_grp};"));
            }
            body.push(format!("shl.b32 %r_lr, %r_lr, {vec_shift};"));
            body.push(format!("add.u32 %r_gc, {base_c_reg}, %r_lr;"));
            body.push("add.u32 %r_gt, %r_t, %r_lt;".into());
            body.push("mov.u32 %r_val, 0;".into());
            body.push("setp.lt.u32 %p_k_in, %r_gt, %r_send;".into());
            body.push(format!("@!%p_k_in bra L_ST_{pfx};"));
            if let Some((table, rows)) = gathered {
                body.push("mul.wide.u32 %rd_ep_off, %r_gt, 4;".into());
                body.push(format!("add.u64 %rd_ep_ptr, {table}, %rd_ep_off;"));
                body.push("ld.global.u32 %r_gt, [%rd_ep_ptr];".into());
                body.push("setp.lt.u32 %p_k_in, %r_gt, 0x80000000;".into());
                body.push(format!("setp.lt.u32 %p_r_in, %r_gt, {rows};"));
                body.push("and.pred %p_k_in, %p_k_in, %p_r_in;".into());
                body.push(format!("@!%p_k_in bra L_ST_{pfx};"));
            }
            body.push(format!("mul.wide.u32 %rd_ep_off, %r_gt, {lim_c_reg};"));
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_gc;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            if elem_bytes > 1 {
                body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {elem_bytes};"));
            }
            body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
            emit_aligned_vec_in_bounds(body, "%p_r_in", "%r_tmp", "%r_gc", vec_cols, lim_c_reg);
            body.push("cvt.u32.u64 %r_tmp, %rd_ep_ptr;".into());
            body.push("and.b32 %r_tmp, %r_tmp, 3;".into());
            body.push("setp.eq.u32 %p_k_in, %r_tmp, 0;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push(format!("@!%p_r_in bra L_LDSC_{pfx};"));
            body.push("ld.global.u32 %r_val, [%rd_ep_ptr];".into());
            body.push(format!("bra L_ST_{pfx};"));
            body.push(format!("L_LDSC_{pfx}:"));
            for j in 0..vec_cols {
                if j == 0 {
                    body.push(format!("setp.lt.u32 %p_r_in, %r_gc, {lim_c_reg};"));
                } else {
                    body.push(format!("add.u32 %r_tmp, %r_gc, {j};"));
                    body.push(format!("setp.lt.u32 %p_r_in, %r_tmp, {lim_c_reg};"));
                }
                body.push(format!("@!%p_r_in bra L_LDS_{pfx}_{j};"));
                let boff = j * elem_bytes;
                let addr = if boff == 0 {
                    "[%rd_ep_ptr]".to_string()
                } else {
                    format!("[%rd_ep_ptr + {boff}]")
                };
                if elem_bytes == 2 {
                    body.push(format!("ld.global.u16 %uh0, {addr};"));
                    body.push("cvt.u32.u16 %r_tmp, %uh0;".into());
                } else {
                    body.push(format!("ld.global.u8 %r_tmp, {addr};"));
                }
                if j > 0 {
                    body.push(format!("shl.b32 %r_tmp, %r_tmp, {};", j * elem_bytes * 8));
                }
                body.push("or.b32 %r_val, %r_val, %r_tmp;".into());
                body.push(format!("L_LDS_{pfx}_{j}:"));
            }
            body.push(format!("L_ST_{pfx}:"));
            emit_smem_dst(body);
            for j in 0..vec_cols {
                let soff = j * smem_col_stride;
                let dst = if soff == 0 {
                    "[%r_dst]".to_string()
                } else {
                    format!("[%r_dst + {soff}]")
                };
                if elem_bytes == 2 {
                    if j == 0 {
                        body.push("cvt.u16.u32 %uh0, %r_val;".into());
                    } else {
                        body.push("shr.u32 %r_tmp, %r_val, 16;".into());
                        body.push("cvt.u16.u32 %uh0, %r_tmp;".into());
                    }
                    body.push(format!("st.shared.u16 {dst}, %uh0;"));
                } else if j == 0 {
                    body.push(format!("st.shared.u8 {dst}, %r_val;"));
                } else {
                    body.push(format!("shr.u32 %r_tmp, %r_val, {};", j * 8));
                    body.push(format!("st.shared.u8 {dst}, %r_tmp;"));
                }
            }
            body.push(format!("add.u32 %r_el, %r_el, {threads_per_block};"));
            body.push(format!("bra L_LD_{pfx};"));
            body.push(format!("L_LDE_{pfx}:"));
            continue;
        }
        body.push("mov.u32 %r_el, %r_tid;".into());
        body.push(format!("L_LD_{pfx}:"));
        body.push(format!("setp.ge.u32 %p_v, %r_el, {total_el};"));
        body.push(format!("@%p_v bra L_LDE_{pfx};"));
        // Coalesced global reads: neighboring lanes walk contiguous columns (`%r_lr`) within the
        // same token row (`%r_lt`), sharing 1 cache line + 1 broadcast `gather[gt]` per warp.
        if tile_cols.is_power_of_two() {
            body.push(format!("shr.u32 %r_lt, %r_el, {};", tile_cols.trailing_zeros()));
            body.push(format!("and.b32 %r_lr, %r_el, {};", tile_cols - 1));
        } else {
            body.push(format!("div.u32 %r_lt, %r_el, {tile_cols};"));
            body.push(format!("rem.u32 %r_lr, %r_el, {tile_cols};"));
        }
        body.push(format!("add.u32 %r_gc, {base_c_reg}, %r_lr;"));
        body.push("add.u32 %r_gt, %r_t, %r_lt;".into());
        body.push(format!("setp.lt.u32 %p_r_in, %r_gc, {lim_c_reg};"));
        body.push("setp.lt.u32 %p_k_in, %r_gt, %r_send;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("mov.u32 %r_val, 0;".into());
        body.push("mov.u16 %uh0, 0;".into());
        body.push(format!("@!%p_r_in bra L_ST_{pfx};"));
        if let Some((table, rows)) = gathered {
            body.push("mul.wide.u32 %rd_ep_off, %r_gt, 4;".into());
            body.push(format!("add.u64 %rd_ep_ptr, {table}, %rd_ep_off;"));
            body.push("ld.global.u32 %r_gt, [%rd_ep_ptr];".into());
            body.push("setp.lt.u32 %p_k_in, %r_gt, 0x80000000;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push(format!("setp.lt.u32 %p_k_in, %r_gt, {rows};"));
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push(format!("@!%p_r_in bra L_ST_{pfx};"));
        }
        body.push(format!("mul.wide.u32 %rd_ep_off, %r_gt, {lim_c_reg};"));
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_gc;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        if load_bytes > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {load_bytes};"));
        }
        body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
        match (read, stored) {
            (Some(read), Some(stored)) => {
                // The element widened, its program at its row (where it lies, a table's entry where gathered)
                // and column, the made element rounded to the product's type.
                match stored {
                    Some(dt) => emit_load_in(body, "global", dt, "%rd_ep_ptr", "%f_tg_e"),
                    None => emit_load_s8_in(body, "global", "%rd_ep_ptr", "%f_tg_e"),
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
                4 => body.push("ld.global.u32 %r_val, [%rd_ep_ptr];".into()),
                2 => body.push("ld.global.u16 %uh0, [%rd_ep_ptr];".into()),
                _ => body.push("ld.global.u8 %r_val, [%rd_ep_ptr];".into()),
            },
        }
        body.push(format!("L_ST_{pfx}:"));
        emit_smem_dst(body);
        match elem_bytes {
            4 => {
                // Round FP32 to nearest TF32 (RNA, matching cuBLAS/TMA) before tensor-core truncation.
                body.push("mov.b32 %f_tg_e, %r_val;".into());
                body.push("setp.nan.f32 %p_tf_nan, %f_tg_e, %f_tg_e;".into());
                body.push("@!%p_tf_nan add.u32 %r_val, %r_val, 4096;".into());
                body.push("@!%p_tf_nan and.b32 %r_val, %r_val, 0xFFFFE000;".into());
                body.push("st.shared.u32 [%r_dst], %r_val;".into());
            }
            2 => {
                body.push("selp.u16 %uh0, %uh0, 0, %p_r_in;".into());
                body.push("st.shared.u16 [%r_dst], %uh0;".into());
            }
            _ => body.push("st.shared.u8 [%r_dst], %r_val;".into()),
        }
        body.push(format!("add.u32 %r_el, %r_el, {threads_per_block};"));
        body.push(format!("bra L_LD_{pfx};"));
        body.push(format!("L_LDE_{pfx}:"));
    }
}

/// How a `tgmm`'s operands reach its stages: loaded by TMA K-major, as block-scaled codes lie transposed (`KMajor`);
/// each a `[tile_k, columns]` box of its rows MN-major (`MnMajor`, `a`'s atoms `dY`'s and `b`'s `X`'s), which both
/// tensor cores' descriptors read untransposed, loaded by TMA where its rows lie (`MnRows::tma`) and else copied as
/// they lie by the staging threads (rows a table gathers, rows not whole 16-byte pieces apart:
/// `emit_tgmm_mn_rows_copy`); or copied through a transpose by the staging threads (`Transposed`): rows a program
/// reads (`tgmm_reads`), or a type no MN-major descriptor of the family reads. Copied through a transpose, a B300's
/// step of 64 rows waited on 64 threads' scalar loads in turn, 0.16% of its tensor cores' rate (row 20063).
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
    body: &mut Vec<String>,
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
                    body.push("mov.u32 %r_mc_row, 0;".into());
                    if pass == 0 {
                        body.push("mov.u32 %r_mc_ck, %r_tid;".into());
                    } else {
                        body.push(format!("add.u32 %r_mc_ck, %r_tid, {};", pass * threads));
                    }
                } else if row_pieces.is_power_of_two() {
                    body.push(format!("shr.u32 %r_mc_row, %r_tid, {};", row_pieces.trailing_zeros()));
                    body.push(format!("and.b32 %r_mc_ck, %r_tid, {};", row_pieces - 1));
                } else {
                    body.push(format!("div.u32 %r_mc_row, %r_tid, {row_pieces};"));
                    body.push(format!("rem.u32 %r_mc_ck, %r_tid, {row_pieces};"));
                }
                body.push(format!("mad.lo.u32 %r_mc_col, %r_mc_ck, {copy_elems}, {};", op.first));
                body.push(format!("setp.lt.u32 %p_mc_v, %r_mc_col, {};", op.extent));
                body.push(format!("sub.u32 %r_mc_e, {}, %r_mc_col;", op.extent));
                body.push(format!("min.u32 %r_mc_e, %r_mc_e, {copy_elems};"));
                if elem_bytes > 1 {
                    body.push(format!("mul.lo.u32 %r_mc_e, %r_mc_e, {elem_bytes};"));
                }
                body.push("selp.u32 %r_mc_e, %r_mc_e, 0, %p_mc_v;".into());
                body.push(format!("add.u32 %r_mc_tok, {step}, %r_mc_row;"));
                body.push("selp.u32 %r_mc_col, %r_mc_col, 0, %p_mc_v;".into());
                body.push(format!("mul.wide.u32 %rd_mc_off, %r_mc_tok, {};", op.extent));
                body.push("cvt.u64.u32 %rd_mc_src, %r_mc_col;".into());
                body.push("add.u64 %rd_mc_off, %rd_mc_off, %rd_mc_src;".into());
                if elem_bytes > 1 {
                    body.push(format!("mul.lo.u64 %rd_mc_off, %rd_mc_off, {elem_bytes};"));
                }
                body.push(format!("add.u64 %rd_mc_src, {}, %rd_mc_off;", op.src));
                body.push(format!("selp.b64 %rd_mc_src, %rd_mc_src, {}, %p_mc_v;", op.src));
                body.push(format!(
                    "mul.wide.u32 %rd_mc_ep, {}, {};",
                    op.extent,
                    rows_per_iter * elem_bytes
                ));
                body.push("selp.b64 %rd_mc_ep, %rd_mc_ep, 0, %p_mc_v;".into());
                body.push(format!("shl.b32 %r_mc_n, %r_mc_ck, {copy_shift};"));
                body.push(format!("shr.u32 %r_mc_at, %r_mc_n, {};", atom.trailing_zeros()));
                body.push(format!("and.b32 %r_mc_n, %r_mc_n, {};", atom - 1));
                body.push(format!("mad.lo.u32 %r_mc_at, %r_mc_at, {}, {stage};", tile_k * atom));
                if op.at > 0 {
                    body.push(format!("add.u32 %r_mc_at, %r_mc_at, {};", op.at));
                }
                body.push("mov.u32 %r_mc_i, 0;".into());
                if unroll_swz {
                    for u in 0..unroll {
                        let dst_reg = format!("%r_mc_w{u}");
                        if u == 0 {
                            body.push(format!("mad.lo.u32 {dst_reg}, %r_mc_row, {atom}, %r_mc_n;"));
                        } else {
                            body.push(format!("add.u32 %r_mc_dst, %r_mc_row, {};", u * rows_per_iter));
                            body.push(format!("mad.lo.u32 {dst_reg}, %r_mc_dst, {atom}, %r_mc_n;"));
                        }
                        emit_swizzle(body, &dst_reg, "%r_mc_dst", swz_functor);
                        body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_mc_at;"));
                    }
                    let step_rows = unroll * rows_per_iter;
                    let step_bytes = step_rows * atom;
                    if tile_k > step_rows {
                        body.push(format!("L_MC_{ptag}:"));
                    }
                    for u in 0..unroll {
                        let dst_reg = format!("%r_mc_w{u}");
                        body.push("setp.lt.u32 %p_mc, %r_mc_tok, %r_send;".into());
                        body.push("selp.u32 %r_mc_n, %r_mc_e, 0, %p_mc;".into());
                        body.push(format!("selp.b64 %rd_mc_off, %rd_mc_src, {}, %p_mc;", op.src));
                        cute::emit_cp_async(body, atom_op, &dst_reg, "%rd_mc_off", Some("%r_mc_n"));
                        if tile_k > step_rows || u + 1 < unroll {
                            body.push(format!("add.u32 %r_mc_tok, %r_mc_tok, {rows_per_iter};"));
                            body.push("add.u64 %rd_mc_src, %rd_mc_src, %rd_mc_ep;".into());
                        }
                        if tile_k > step_rows {
                            body.push(format!("add.u32 {dst_reg}, {dst_reg}, {step_bytes};"));
                        }
                    }
                    if tile_k > step_rows {
                        body.push(format!("add.u32 %r_mc_i, %r_mc_i, {step_rows};"));
                        body.push(format!("setp.lt.u32 %p_mc, %r_mc_i, {tile_k};"));
                        body.push(format!("@%p_mc bra L_MC_{ptag};"));
                    }
                } else {
                    body.push(format!("mad.lo.u32 %r_mc_w0, %r_mc_row, {atom}, %r_mc_n;"));
                    if tile_k > rows_per_iter {
                        body.push(format!("L_MC_{ptag}:"));
                    }
                    body.push("mov.u32 %r_mc_dst, %r_mc_w0;".into());
                    emit_swizzle(body, "%r_mc_dst", "%r_mc_col", swz_functor);
                    body.push("add.u32 %r_mc_dst, %r_mc_dst, %r_mc_at;".into());
                    body.push("setp.lt.u32 %p_mc, %r_mc_tok, %r_send;".into());
                    body.push("selp.u32 %r_mc_n, %r_mc_e, 0, %p_mc;".into());
                    body.push(format!("selp.b64 %rd_mc_off, %rd_mc_src, {}, %p_mc;", op.src));
                    cute::emit_cp_async(body, atom_op, "%r_mc_dst", "%rd_mc_off", Some("%r_mc_n"));
                    if tile_k > rows_per_iter {
                        body.push(format!("add.u32 %r_mc_w0, %r_mc_w0, {};", rows_per_iter * atom));
                        body.push(format!("add.u32 %r_mc_tok, %r_mc_tok, {rows_per_iter};"));
                        body.push("add.u64 %rd_mc_src, %rd_mc_src, %rd_mc_ep;".into());
                        body.push(format!("add.u32 %r_mc_i, %r_mc_i, {rows_per_iter};"));
                        body.push(format!("setp.lt.u32 %p_mc, %r_mc_i, {tile_k};"));
                        body.push(format!("@%p_mc bra L_MC_{ptag};"));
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
    body.push("mov.u32 %r_mc_i, %r_tid;".into());
    body.push(format!("L_MC_{tag}:"));
    body.push(format!("setp.ge.u32 %p_mc, %r_mc_i, {chunk_items};"));
    body.push(format!("@%p_mc bra L_MC_{tag}_DONE;"));
    // Neighbouring threads copy neighbouring pieces of a row.
    if chunk_pieces.is_power_of_two() {
        body.push(format!("shr.u32 %r_mc_row, %r_mc_i, {};", chunk_pieces.trailing_zeros()));
        body.push(format!("and.b32 %r_mc_ck, %r_mc_i, {};", chunk_pieces - 1));
    } else {
        body.push(format!("div.u32 %r_mc_row, %r_mc_i, {chunk_pieces};"));
        body.push(format!("rem.u32 %r_mc_ck, %r_mc_i, {chunk_pieces};"));
    }
    body.push(format!("add.u32 %r_mc_tok, {step}, %r_mc_row;"));
    body.push("setp.lt.u32 %p_mc_v, %r_mc_tok, %r_send;".into());
    if let Some((table, rows)) = op.gathered {
        body.push(format!("@!%p_mc_v bra L_MC_{tag}_ROW;"));
        body.push("mul.wide.u32 %rd_mc_off, %r_mc_tok, 4;".into());
        body.push(format!("add.u64 %rd_mc_off, {table}, %rd_mc_off;"));
        body.push("ld.global.u32 %r_mc_tok, [%rd_mc_off];".into());
        body.push("setp.lt.u32 %p_mc, %r_mc_tok, 0x80000000;".into());
        body.push("and.pred %p_mc_v, %p_mc_v, %p_mc;".into());
        body.push(format!("setp.lt.u32 %p_mc, %r_mc_tok, {rows};"));
        body.push("and.pred %p_mc_v, %p_mc_v, %p_mc;".into());
        body.push(format!("L_MC_{tag}_ROW:"));
    }
    body.push(format!("mad.lo.u32 %r_mc_col, %r_mc_ck, {chunk_elems}, {};", op.first));
    // The piece's place: its atom's, then its row's and its chunk's bytes within the atom, swizzled as TMA swizzles them.
    body.push(format!("shl.b32 %r_mc_dst, %r_mc_ck, {};", chunk_bytes.trailing_zeros()));
    body.push(format!("shr.u32 %r_mc_at, %r_mc_dst, {};", atom.trailing_zeros()));
    body.push(format!("and.b32 %r_mc_dst, %r_mc_dst, {};", atom - 1));
    body.push(format!("mad.lo.u32 %r_mc_dst, %r_mc_row, {atom}, %r_mc_dst;"));
    emit_swizzle(body, "%r_mc_dst", "%r_mc_n", swz_functor);
    body.push(format!("mad.lo.u32 %r_mc_dst, %r_mc_at, {}, %r_mc_dst;", tile_k * atom));
    body.push(format!("add.u32 %r_mc_dst, %r_mc_dst, {stage};"));
    if op.at > 0 {
        body.push(format!("add.u32 %r_mc_dst, %r_mc_dst, {};", op.at));
    }
    // A row off the part reads the operand's first row, and copies nothing of it.
    body.push("selp.u32 %r_mc_tok, %r_mc_tok, 0, %p_mc_v;".into());
    body.push(format!("mul.wide.u32 %rd_mc_off, %r_mc_tok, {};", op.extent));
    if let Some(copy_bytes) = cp_bytes {
        // Contiguous `copy_bytes`-wide `cp.async` (`4`/`8`/`16` B) for gathered or non-divisible tiles.
        body.push(format!("setp.lt.u32 %p_mc, %r_mc_col, {};", op.extent));
        body.push("and.pred %p_mc_v, %p_mc_v, %p_mc;".into());
        body.push(format!("sub.u32 %r_mc_n, {}, %r_mc_col;", op.extent));
        body.push(format!("min.u32 %r_mc_n, %r_mc_n, {chunk_elems};"));
        if elem_bytes > 1 {
            body.push(format!("mul.lo.u32 %r_mc_n, %r_mc_n, {elem_bytes};"));
        }
        body.push("selp.u32 %r_mc_n, %r_mc_n, 0, %p_mc_v;".into());
        body.push("selp.u32 %r_mc_col, %r_mc_col, 0, %p_mc_v;".into());
        body.push("cvt.u64.u32 %rd_mc_src, %r_mc_col;".into());
        body.push("add.u64 %rd_mc_off, %rd_mc_off, %rd_mc_src;".into());
        if elem_bytes > 1 {
            body.push(format!("mul.lo.u64 %rd_mc_off, %rd_mc_off, {elem_bytes};"));
        }
        body.push(format!("add.u64 %rd_mc_src, {}, %rd_mc_off;", op.src));
        let atom_op = CopyAtom::CpAsync { bytes: copy_bytes as u8, cache_global: copy_bytes == 16 };
        cute::emit_cp_async(body, atom_op, "%r_mc_dst", "%rd_mc_src", Some("%r_mc_n"));
    } else {
        body.push("cvt.u64.u32 %rd_mc_src, %r_mc_col;".into());
        body.push("add.u64 %rd_mc_off, %rd_mc_off, %rd_mc_src;".into());
        if load_bytes > 1 {
            body.push(format!("mul.lo.u64 %rd_mc_off, %rd_mc_off, {load_bytes};"));
        }
        body.push(format!("add.u64 %rd_mc_src, {}, %rd_mc_off;", op.src));
        for word in 0..4 {
            body.push(format!("mov.u32 %r_mc_w{word}, 0;"));
        }
        let per_word = 4 / elem_bytes;
        if let (Some(read), Some(stored)) = (op.read, stored) {
            let made_as = read.hooked.program.outputs().first().map_or(Dtype::F32, |output| output.dtype);
            // Skip entire piece when out-of-bounds (`%r_mc_w0..3` already zero).
            body.push(format!("setp.lt.u32 %p_mc, %r_mc_col, {};", op.extent));
            body.push("and.pred %p_mc, %p_mc, %p_mc_v;".into());
            body.push(format!("@!%p_mc bra L_MC_{tag}_PUT;"));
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
            let emit_el = |body: &mut Vec<String>| {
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
            let emit_el_pre = |body: &mut Vec<String>, idx: u32| {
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
                body.push(format!("@!%p_mc bra L_MC_{tag}_TAIL;"));
                body.push("and.b64 %rd_mc_ep, %rd_mc_src, 15;".into());
                body.push("setp.eq.u64 %p_mc, %rd_mc_ep, 0;".into());
                body.push(format!("@!%p_mc bra L_MC_{tag}_TAIL;"));
                body.push("ld.global.v4.u32 {%r_mc_w0, %r_mc_w1, %r_mc_w2, %r_mc_w3}, [%rd_mc_src];".into());
                let pair_out = if made_as == Dtype::Bf16 { "bf16x2" } else { "f16x2" };
                for w in 0..4u32 {
                    let word = format!("%r_mc_w{w}");
                    if stored == Some(Dtype::Bf16) {
                        body.push(format!("shl.b32 %r_mc_e, {word}, 16;"));
                        body.push("mov.b32 %f_tg_e, %r_mc_e;".into());
                    } else {
                        body.push(format!("mov.b32 {{%h_mc0, %h_mc1}}, {word};"));
                        body.push("cvt.f32.f16 %f_tg_e, %h_mc0;".into());
                    }
                    body.push(format!("add.u32 %r_mc_n, %r_mc_col, {};", 2 * w));
                    let current = Element { col: "%r_mc_n", ..first_el };
                    read.hooked.load_col_vector_sides(body, current, &vec_sides, 2 * w, tag);
                    let made0 = emit_el_pre(body, 2 * w);
                    body.push(format!("mov.f32 %f_mc_lo, {made0};"));
                    if stored == Some(Dtype::Bf16) {
                        body.push(format!("and.b32 %r_mc_e, {word}, 0xFFFF0000;"));
                        body.push("mov.b32 %f_tg_e, %r_mc_e;".into());
                    } else {
                        body.push("cvt.f32.f16 %f_tg_e, %h_mc1;".into());
                    }
                    body.push(format!("add.u32 %r_mc_n, %r_mc_col, {};", 2 * w + 1));
                    let made1 = emit_el_pre(body, 2 * w + 1);
                    body.push(format!("cvt.rn.{pair_out}.f32 %b_mc_pk, {made1}, %f_mc_lo;"));
                    body.push(format!("mov.b32 {word}, %b_mc_pk;"));
                }
                body.push(format!("bra L_MC_{tag}_PUT;"));
                body.push(format!("L_MC_{tag}_TAIL:"));
            }
            for e in 0..per_piece {
                body.push(format!("add.u32 %r_mc_n, %r_mc_col, {e};"));
                body.push(format!("setp.lt.u32 %p_mc, %r_mc_n, {};", op.extent));
                let at = e * load_bytes;
                let shift = (e % per_word) * elem_bytes * 8;
                body.push(format!("@!%p_mc bra L_MC_{tag}_E{e};"));
                if at > 0 {
                    body.push(format!("add.u64 %rd_mc_ep, %rd_mc_src, {at};"));
                } else {
                    body.push("mov.u64 %rd_mc_ep, %rd_mc_src;".into());
                }
                match stored {
                    Some(dt) => emit_load_in(body, "global", dt, "%rd_mc_ep", "%f_tg_e"),
                    None => emit_load_s8_in(body, "global", "%rd_mc_ep", "%f_tg_e"),
                }
                let made = emit_el(body);
                emit_tgmm_made_element(body, made_as, &made);
                match elem_bytes {
                    4 => body.push(format!("mov.u32 %r_mc_w{w}, %r_val;", w = e / per_word)),
                    2 => {
                        body.push("cvt.u32.u16 %r_mc_e, %uh0;".into());
                        if shift > 0 {
                            body.push(format!("shl.b32 %r_mc_e, %r_mc_e, {shift};"));
                        }
                        body.push(format!("or.b32 %r_mc_w{w}, %r_mc_w{w}, %r_mc_e;", w = e / per_word));
                    }
                    _ => {
                        body.push("mov.u32 %r_mc_e, %r_val;".into());
                        if shift > 0 {
                            body.push(format!("shl.b32 %r_mc_e, %r_mc_e, {shift};"));
                        }
                        body.push(format!("or.b32 %r_mc_w{w}, %r_mc_w{w}, %r_mc_e;", w = e / per_word));
                    }
                }
                body.push(format!("L_MC_{tag}_E{e}:"));
            }
        } else {
            body.push(format!("setp.lt.u32 %p_mc, %r_mc_col, {};", op.extent));
            body.push("and.pred %p_mc, %p_mc, %p_mc_v;".into());
            body.push(format!("@!%p_mc bra L_MC_{tag}_PUT;"));
            if op.row_align >= 16 {
                body.push("ld.global.v4.u32 {%r_mc_w0, %r_mc_w1, %r_mc_w2, %r_mc_w3}, [%rd_mc_src];".into());
            } else if op.row_align >= 8 {
                let half_elems = 8 / elem_bytes;
                body.push("ld.global.v2.u32 {%r_mc_w0, %r_mc_w1}, [%rd_mc_src];".into());
                body.push(format!("add.u32 %r_mc_n, %r_mc_col, {half_elems};"));
                body.push(format!("setp.lt.u32 %p_mc, %r_mc_n, {};", op.extent));
                body.push("@%p_mc ld.global.v2.u32 {%r_mc_w2, %r_mc_w3}, [%rd_mc_src+8];".into());
            } else if op.row_align >= 4 {
                let word_elems = 4 / elem_bytes;
                body.push("ld.global.u32 %r_mc_w0, [%rd_mc_src];".into());
                for w in 1..4u32 {
                    body.push(format!("add.u32 %r_mc_n, %r_mc_col, {};", w * word_elems));
                    body.push(format!("setp.lt.u32 %p_mc, %r_mc_n, {};", op.extent));
                    body.push(format!("@%p_mc ld.global.u32 %r_mc_w{w}, [%rd_mc_src+{}];", w * 4));
                }
            } else {
                for e in 0..per_piece {
                    body.push(format!("add.u32 %r_mc_n, %r_mc_col, {e};"));
                    body.push(format!("setp.lt.u32 %p_mc, %r_mc_n, {};", op.extent));
                    let at = e * load_bytes;
                    let shift = (e % per_word) * elem_bytes * 8;
                    body.push("mov.u32 %r_mc_e, 0;".into());
                    if elem_bytes == 4 {
                        body.push(format!("@%p_mc ld.global.u32 %r_mc_e, [%rd_mc_src+{at}];"));
                    } else if elem_bytes == 2 {
                        body.push("mov.u16 %uh_mc, 0;".into());
                        body.push(format!("@%p_mc ld.global.u16 %uh_mc, [%rd_mc_src+{at}];"));
                        body.push("cvt.u32.u16 %r_mc_e, %uh_mc;".into());
                    } else {
                        body.push(format!("@%p_mc ld.global.u8 %r_mc_e, [%rd_mc_src+{at}];"));
                    }
                    if shift > 0 {
                        body.push(format!("shl.b32 %r_mc_e, %r_mc_e, {shift};"));
                    }
                    body.push(format!("or.b32 %r_mc_w{w}, %r_mc_w{w}, %r_mc_e;", w = e / per_word));
                }
            }
        }
        body.push(format!("L_MC_{tag}_PUT:"));
        body.push("st.shared.v4.u32 [%r_mc_dst], {%r_mc_w0, %r_mc_w1, %r_mc_w2, %r_mc_w3};".into());
    }
    body.push(format!("add.u32 %r_mc_i, %r_mc_i, {threads};"));
    body.push(format!("bra L_MC_{tag};"));
    body.push(format!("L_MC_{tag}_DONE:"));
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
pub(crate) fn emit_tgmm_rows_past_part(body: &mut Vec<String>, tile_k: u32, operands: &[(u32, u32, u32)], threads: u32) {
    body.push("sub.u32 %r_mvalid, %r_send, %r_t;".into());
    body.push(format!("setp.lt.u32 %p_mz, %r_mvalid, {tile_k};"));
    body.push("@!%p_mz bra L_AUX_ROWS_ZEROED;".into());
    body.push("mov.u32 %r_mzero, 0;".into());
    for (i, &(at, bytes, atom)) in operands.iter().enumerate() {
        let atom_rows = tile_k * atom;
        // Each thread's 16 bytes from the first row past the part on, in every atom at once.
        body.push(format!("mul.lo.u32 %r_mz, %r_mvalid, {atom};"));
        body.push("shl.b32 %r_mza, %r_tid, 4;".into());
        body.push("add.u32 %r_mz, %r_mz, %r_mza;".into());
        body.push(format!("L_AUX_ROWS_{i}:"));
        body.push(format!("setp.lt.u32 %p_mz, %r_mz, {atom_rows};"));
        body.push(format!("@!%p_mz bra L_AUX_ROWS_{i}_DONE;"));
        for first in (at..at + bytes).step_by(atom_rows as usize) {
            body.push("add.u32 %r_mza, %r_sbase, %r_mz;".into());
            if first > 0 {
                body.push(format!("add.u32 %r_mza, %r_mza, {first};"));
            }
            body.push("st.shared.v4.u32 [%r_mza], {%r_mzero, %r_mzero, %r_mzero, %r_mzero};".into());
        }
        body.push(format!("add.u32 %r_mz, %r_mz, {};", threads * 16));
        body.push(format!("bra L_AUX_ROWS_{i};"));
        body.push(format!("L_AUX_ROWS_{i}_DONE:"));
    }
    body.push("L_AUX_ROWS_ZEROED:".into());
}

/// Sets `pred` iff the `vec_cols`-aligned start `col` has all `vec_cols` elements strictly inside
/// `extent` (`col + (vec_cols - 1) < extent`). Because `col` is a multiple of power-of-two
/// `vec_cols`, `col + (vec_cols - 1)` never wraps in `u32` (at most `u32::MAX`).
pub(crate) fn emit_aligned_vec_in_bounds(
    body: &mut Vec<String>,
    pred: &str,
    tmp: &str,
    col: &str,
    vec_cols: u32,
    extent: &str,
) {
    debug_assert!(vec_cols.is_power_of_two());
    if vec_cols > 1 {
        body.push(format!("add.u32 {tmp}, {col}, {};", vec_cols - 1));
        body.push(format!("setp.lt.u32 {pred}, {tmp}, {extent};"));
    } else {
        body.push(format!("setp.lt.u32 {pred}, {col}, {extent};"));
    }
}

/// Shared `gmm` tile-count (`%r_tn`, `%r_kt`) and thread/CTA/shared-memory prologue setup.
fn emit_gmm_tile_and_smem_setup(body: &mut Vec<String>, tile_n: u32, tile_k: u32) {
    emit_pos_ceil_div_u32(body, "%r_tn", "%r_N", tile_n);
    emit_pos_ceil_div_u32(body, "%r_kt", "%r_K", tile_k);
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
}

/// Ceiling division `(src - 1) / tile + 1` in `u32` for positive extents (`src >= 1`),
/// preventing `src + tile - 1` wrap-around when `src > u32::MAX - tile + 1`.
pub(crate) fn emit_pos_ceil_div_u32(body: &mut Vec<String>, dst: &str, src: &str, tile: u32) {
    if tile == 1 {
        if dst != src {
            body.push(format!("mov.u32 {dst}, {src};"));
        }
        return;
    }
    body.push(format!("sub.u32 {dst}, {src}, 1;"));
    if tile.is_power_of_two() {
        body.push(format!("shr.u32 {dst}, {dst}, {};", tile.trailing_zeros()));
    } else {
        body.push(format!("div.u32 {dst}, {dst}, {tile};"));
    }
    body.push(format!("add.u32 {dst}, {dst}, 1;"));
}

/// Shared `tgmm` output stride and tile-grid setup (`%rd_dw_stride`, `%r_tm`, `%r_tn`,
/// `%r_tiles_per_g`, `%r_tiles_per_sg`, `%r_total_tiles`) for positive `N, K >= 1`.
pub(crate) fn emit_tgmm_grid_setup(
    body: &mut Vec<String>,
    out_eb: u32,
    tile_m: u32,
    tile_n: u32,
    splits: u32,
) {
    body.push("mul.wide.u32 %rd_dw_stride, %r_N, %r_K;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_dw_stride, %rd_dw_stride, {out_eb};"));
    }
    emit_pos_ceil_div_u32(body, "%r_tm", "%r_N", tile_m);
    emit_pos_ceil_div_u32(body, "%r_tn", "%r_K", tile_n);
    body.push("mul.lo.u32 %r_tiles_per_g, %r_tm, %r_tn;".into());
    body.push(format!("mul.lo.u32 %r_tiles_per_sg, %r_tiles_per_g, {splits};"));
    body.push("mul.lo.u32 %r_total_tiles, %r_tiles_per_sg, %r_G;".into());
}

/// Emits shared `tgmm` group/split/tile range setup (`%r_g, %r_sp, %r_nbase, %r_kbase, %r_sstart, %r_send`).
/// When `align_split_to > 1` (power-of-two `tile_k` for block-scaled `tgmm`), walks absolute
/// K tiles `[floor(gstart / tile_k) * tile_k, ceil(gend / tile_k) * tile_k)` (keeping empty
/// groups empty), splits whole tiles across `splits`, and computes scale-block bounds
/// `[%r_kb_lo, %r_kb_hi)` so out-of-group scale blocks substitute the unit byte.
pub(crate) fn emit_tgmm_tile_header(
    body: &mut Vec<String>,
    tile_m: u32,
    tile_n: u32,
    splits: u32,
    align_split_to: u32,
    blk_shift: u32,
) {
    body.push("div.u32 %r_g, %r_tile_idx, %r_tiles_per_sg;".into());
    body.push("rem.u32 %r_rem0, %r_tile_idx, %r_tiles_per_sg;".into());
    body.push("div.u32 %r_sp, %r_rem0, %r_tiles_per_g;".into());
    body.push("rem.u32 %r_rem1, %r_rem0, %r_tiles_per_g;".into());
    // Band-1 column-major walk (`nt` outer, `mt` inner).
    body.push("div.u32 %r_nt, %r_rem1, %r_tm;".into());
    body.push("rem.u32 %r_mt, %r_rem1, %r_tm;".into());
    body.push(format!("mul.lo.u32 %r_nbase, %r_mt, {tile_m};"));
    body.push(format!("mul.lo.u32 %r_kbase, %r_nt, {tile_n};"));
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_k_in, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_k_in;".into());
    body.push("setp.ge.u32 %p_k_in, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_k_in;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_tok;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_tok;".into());
    body.push("max.u32 %r_gend, %r_gend, %r_gstart;".into());
    body.push("mov.u32 %r_sstart, %r_gstart;".into());
    body.push("mov.u32 %r_send, %r_gend;".into());
    if align_split_to > 1 {
        body.push("setp.lt.u32 %p_k_in, %r_gstart, %r_gend;".into());
        if align_split_to.is_power_of_two() {
            let mask = !(align_split_to - 1);
            body.push(format!("and.b32 %r_glen, %r_gstart, 0x{mask:08X};"));
            body.push(format!("add.u32 %r_sp_sz, %r_gend, {};", align_split_to - 1));
            body.push(format!("and.b32 %r_sp_sz, %r_sp_sz, 0x{mask:08X};"));
        } else {
            body.push(format!("div.u32 %r_glen, %r_gstart, {align_split_to};"));
            body.push(format!("mul.lo.u32 %r_glen, %r_glen, {align_split_to};"));
            body.push("sub.u32 %r_sp_sz, %r_gend, 1;".into());
            body.push(format!("div.u32 %r_sp_sz, %r_sp_sz, {align_split_to};"));
            body.push("add.u32 %r_sp_sz, %r_sp_sz, 1;".into());
            body.push(format!("mul.lo.u32 %r_sp_sz, %r_sp_sz, {align_split_to};"));
        }
        body.push("selp.u32 %r_sstart, %r_glen, %r_gstart, %p_k_in;".into());
        body.push("selp.u32 %r_send, %r_sp_sz, %r_gstart, %p_k_in;".into());
        if blk_shift > 0 {
            let blk_size = 1u32 << blk_shift;
            body.push(format!("shr.u32 %r_kb_lo, %r_gstart, {blk_shift};"));
            body.push(format!("add.u32 %r_kb_hi, %r_gend, {};", blk_size - 1));
            body.push(format!("shr.u32 %r_kb_hi, %r_kb_hi, {blk_shift};"));
            body.push("selp.u32 %r_kb_hi, %r_kb_hi, %r_kb_lo, %p_k_in;".into());
        }
        if splits > 1 {
            body.push("sub.u32 %r_glen, %r_send, %r_sstart;".into());
            body.push(format!("div.u32 %r_glen, %r_glen, {align_split_to};"));
            body.push(format!("add.u32 %r_sp_sz, %r_glen, {};", splits - 1));
            body.push(format!("div.u32 %r_sp_sz, %r_sp_sz, {splits};"));
            body.push(format!("mul.lo.u32 %r_sp_sz, %r_sp_sz, {align_split_to};"));
            body.push("mov.u32 %r_glen, %r_send;".into());
            body.push("mad.lo.u32 %r_sstart, %r_sp, %r_sp_sz, %r_sstart;".into());
            body.push("add.u32 %r_send, %r_sstart, %r_sp_sz;".into());
            body.push("min.u32 %r_sstart, %r_sstart, %r_glen;".into());
            body.push("min.u32 %r_send, %r_send, %r_glen;".into());
        }
    } else if splits > 1 {
        body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
        body.push(format!("add.u32 %r_sp_sz, %r_glen, {};", splits - 1));
        body.push(format!("div.u32 %r_sp_sz, %r_sp_sz, {splits};"));
        body.push("mad.lo.u32 %r_sstart, %r_sp, %r_sp_sz, %r_gstart;".into());
        body.push("add.u32 %r_send, %r_sstart, %r_sp_sz;".into());
        body.push("min.u32 %r_sstart, %r_sstart, %r_gend;".into());
        body.push("min.u32 %r_send, %r_send, %r_gend;".into());
    }
}

/// The value a `tgmm` stores at its output's element `[%r_g, row, col]` from its sums `reg`: the call's
/// epilogue program's first output where it has one (`hooked`, its group `%r_g`, its sides over `[G, N, K]`,
/// every further output stored at the element), else `reg` itself.
pub(crate) fn tgmm_element(
    body: &mut Vec<String>,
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
    body: &mut Vec<String>,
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
        body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, %r_K;"));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_red_ptr, %rd_dw_g, %rd_ep_off;".into());
        body.push(format!("red.global.add.f32 [%rd_red_ptr], {reg};"));
        return;
    }
    let side_eb = epilogue_side_elem_bytes(out_dtype);
    if accumulate {
        body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, %r_K;"));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        if side_eb > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {side_eb};"));
        }
        body.push("add.u64 %rd_ep_ptr, %rd_acc_g, %rd_ep_off;".into());
        emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", out_dtype);
        body.push(format!("add.f32 {reg}, {reg}, %f_ep_tmp;"));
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
) -> PtxKernel {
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
    let wk = req.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(wk).unwrap_or(16);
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

    let mut body = Vec::with_capacity(640);
    body.push("// Stage 4 Hopper warp-specialized WGMMA split-K grouped weight gradient (tgmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_tgmm_operands(&mut body, loads);
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_tgmm_gathers(&mut body, gathers);
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    hooks.loads(&mut body);
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    // Blockwise FP8 (`StepScales1x128`): each 128-row step's products summed apart, then added into `%f_s*` times
    // its output rows' scales (`sfa[step][row]`) and columns' (`sfb[step][col]`), each group's rows whole steps.
    if has_step_scales {
        for name in ["sfa", "sfb"] {
            body.push(format!("ld.param.u64 %rd_{name}, [p_{name}];"));
            body.push(format!("cvta.to.global.u64 %rd_{name}, %rd_{name};"));
        }
    }

    emit_tgmm_grid_setup(&mut body, out_eb, tile_m, tile_n, splits);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("setp.lt.u32 %p_rel, %r_twg, 1;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    body.push(format!("add.u32 %r_tmad_bars, %r_smem, {loaded_bars};"));
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {full_arrivals};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"));
        if tma {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_tmad_bars + {off}], 1;"));
        }
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    // Each side's walk of the CTA's tiles: a tile's group, split, rows and columns, and its steps, those of its part
    // (`%r_kt`, none where the part is empty), which `steps` walks and leaves to `L_<p>T_NEXT`; past the last, `done`.
    let walk = |body: &mut Vec<String>, p: &str, done: &str, steps: &mut dyn FnMut(&mut Vec<String>)| {
        body.push("mov.u32 %r_tile_idx, %r_cx;".into());
        WsRing::start(body);
        body.push(format!("L_{p}T_LOOP:"));
        body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
        body.push(format!("@%p_tdone bra {done};"));
        // A step-scaled product's parts of a group's rows are whole steps, so no stage spans two.
        emit_tgmm_tile_header(body, tile_m, tile_n, splits, if has_step_scales { 128 } else { 1 }, 0);
        body.push("sub.u32 %r_kt, %r_send, %r_sstart;".into());
        body.push(format!("add.u32 %r_kt, %r_kt, {};", tile_k - 1));
        body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));
        steps(body);
        body.push(format!("L_{p}T_NEXT:"));
        body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {active_ctas};"));
        body.push(format!("bra L_{p}T_LOOP;"));
    };
    let ring = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();

    body.push("setp.ge.u32 %p_cons, %r_tid, 128;".into());
    body.push("@%p_cons bra L_CONSUMER;".into());
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"));
    if let (true, Some((a, b)), Some((atom_a, atom_b))) = (tma, mn_major, mn_atoms) {
        body.push("setp.ge.u32 %p_v, %r_tid, 64;".into());
        body.push(format!("@%p_v bra {};", if copies { "L_PROD_COPY" } else { "L_PROD_EXIT" }));
        body.push("setp.ge.u32 %p_v, %r_tid, 32;".into());
        body.push("@%p_v bra L_PROD_ZERO;".into());
        // Lane 0 of warp 0 has TMA load each step's `[tile_k, columns]` rows of the operands it loads, as they lie,
        // onto the stage's barrier of its loads.
        body.push("elect.sync _|%p_wrap, 0xffffffff;".into());
        body.push("@!%p_wrap bra L_PROD_EXIT;".into());
        let loads_ring = WsRing::acquiring(stages, stage_stride, "%r_tmad_bars", "%r_empty_bars");
        walk(&mut body, "P", "L_PROD_EXIT", &mut |body: &mut Vec<String>| {
            let load = |body: &mut Vec<String>, kidx: &str, sbase: &str, bar: &str| {
                body.push(format!("mad.lo.u32 %r_tld, {kidx}, {tile_k}, %r_sstart;"));
                if a.tma {
                    emit_tma_kn_b_atoms(
                        body, req.dtype, a.swizzle, tile_k, tile_m, "%rd_tmap_a", sbase, "%r_nbase", "%r_tld", None,
                        ("%rd_tmap_a", "%r_nbase"), bar, false, TmaLoadCluster::Local,
                    );
                }
                if b.tma {
                    body.push(format!("add.u32 %r_bbase, {sbase}, {a_bytes};"));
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
        body.push("L_PROD_ZERO:".into());
        body.push("sub.u32 %r_tid, %r_tid, 32;".into());
        let loaded = [(a, (0, a_bytes, atom_a)), (b, (a_bytes, b_bytes, atom_b))]
            .into_iter()
            .filter_map(|(rows, operand)| rows.tma.then_some(operand))
            .collect::<Vec<_>>();
        let raw = RawSlots { rows: "%r_tmad_bars", moved: None };
        walk(&mut body, "Z", "L_PROD_EXIT", &mut |body: &mut Vec<String>| {
            let zero = |body: &mut Vec<String>, kidx: &str, _sbase: &str| {
                body.push(format!("mad.lo.u32 %r_t, {kidx}, {tile_k}, %r_sstart;"));
                emit_tgmm_rows_past_part(body, tile_k, &loaded, 32);
            };
            rings.push(ring.settle_staged(body, ("Z", "L_ZK_LOOP", "L_ZT_NEXT"), raw, zero));
        });
    }
    if copies {
        // The copying threads stage each step's rows of the operands TMA does not load, `cp.async`'s arriving on the
        // stage's full barrier as they land: MN-major as they lie, or both operands through the transpose.
        body.push("L_PROD_COPY:".into());
        if tma {
            body.push("sub.u32 %r_tid, %r_tid, 64;".into());
        }
        let arrival = Arrival::Copies { arrive: "cp.async.mbarrier.arrive.noinc.shared::cta.b64", proxied: true };
        walk(&mut body, "A", "L_PROD_EXIT", &mut |body: &mut Vec<String>| {
            let copy = |body: &mut Vec<String>, kidx: &str, sbase: &str, _bar: &str| {
                body.push(format!("mad.lo.u32 %r_t, {kidx}, {tile_k}, %r_sstart;"));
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
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    // Consumer warpgroups: each multiplies its 64 rows of every tile's steps, then stores them.
    let tgmm_ep = hopper_smem_epilogue(req, plan, NvidiaIsaFamily::HopperWgmmaTma);
    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"));
    body.push("sub.u32 %r_tid, %r_tid, 128;".into());
    body.push("shr.u32 %r_cwg, %r_tid, 7;".into());
    let a_cwg_reg = crate::codegen::ir::emit_hopper_cwg_a_offset(&mut body, consumer_wgs, cwg_a_stride_bytes);
    if let Some(ep) = tgmm_ep {
        body.push("shr.u32 %r_w4, %r_twg, 5;".into());
        body.push("and.b32 %r_ln, %r_twg, 31;".into());
        body.push("shr.u32 %r_grp, %r_ln, 2;".into());
        body.push("and.b32 %r_lquad, %r_ln, 3;".into());
        emit_hopper_ep_smem_base(&mut body, req.output_dtype, ep, consumer_wgs);
    }
    let wgmma_atom = MmaAtom::wgmma(cute::mma_operand_type(req.dtype), tile_n, wk);
    let mn = mn_major.is_some();
    walk(&mut body, "C", "L_CONS_DONE", &mut |body: &mut Vec<String>| {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
            if has_step_scales {
                body.push(format!("mov.f32 %f_s{fi}, 0f00000000;"));
            }
        }
        // Each step's products of its stage, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
        let multiply = |body: &mut Vec<String>, kidx: &str, sbase: &str| {
            body.push(format!("mad.lo.u32 %r_t, {kidx}, {tile_k}, %r_sstart;"));
            let offsets: Vec<(u32, u32)> = (0..k_subtiles)
                .map(|ks| match mn_atoms {
                    Some((atom_a, atom_b)) => (ks * wk * atom_a, a_bytes + ks * wk * atom_b),
                    None => {
                        let sub_off = ks * (k_sub_stride_bytes / 16) * 128;
                        (sub_off, a_bytes + sub_off)
                    }
                })
                .collect();
            crate::codegen::ir::emit_smem_desc_steps(
                body, sbase, a_cwg_reg, (desc_a, desc_b), &offsets, |body, _, da, db| {
                    cute::emit_wgmma_atom(
                        body, wgmma_atom, req.dtype, WgmmaA::SmemDesc(da), db, "%f", 0, true, mn, mn,
                    );
                },
            );
        };
        // Blockwise FP8: the step's products scaled into the sums, which the next step's start again from zero.
        let promote = |body: &mut Vec<String>, _kidx: &str| {
            if has_step_scales {
                emit_promote_tgmm_step(body, n_groups);
                for fi in 0..n_acc_regs {
                    body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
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
                body.push(format!("mov.f32 %f{fi}, %f_s{fi};"));
            }
        }
        if splits > 1 {
            // A split of no rows adds nothing.
            body.push("setp.eq.u32 %p_kdone, %r_kt, 0;".into());
            body.push("@%p_kdone bra L_CT_NEXT;".into());
        }
        body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
        body.push("add.u64 %rd_dw_g, %rd_dw, %rd_ep_off;".into());
        if spec.epilogue_scales.has_b_column_scales {
            body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_K;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
        }
        if req.accumulate && splits == 1 {
            body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
            body.push("add.u64 %rd_acc_g, %rd_acc_in, %rd_ep_off;".into());
        }
        let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
        // Table 139: warp `w` of the consumers holds rows `16w + g` and `16w + g + 8` from `%r_nbase`.
        body.push("shr.u32 %r_w4, %r_tid, 5;".into());
        body.push("and.b32 %r_ln, %r_tid, 31;".into());
        body.push("shr.u32 %r_grp, %r_ln, 2;".into());
        body.push("and.b32 %r_lquad, %r_ln, 3;".into());
        body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
        body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_nbase;".into());
        body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_N;".into());
        body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_N;".into());
        body.push("add.u32 %r_cbase, %r_kbase, %r_pr;".into());
        if let Some(ep) = tgmm_ep {
            let ep_groups = ep.cols / 8;
            let coalesced_acc = req.accumulate
                && splits == 1
                && matches!(req.output_dtype, GemmOutputDType::F32);
            let scalar_acc = req.accumulate && splits == 1 && !coalesced_acc;
            let pure_single_only = hooked.as_ref().is_some_and(Hooked::is_pure_single_output)
                && !spec.epilogue_scales.has_input_scales()
                && !scalar_acc;
            let needs_elem_ep = hooked.is_some()
                || spec.epilogue_scales.has_input_scales()
                || scalar_acc;
            let side_eb = epilogue_side_elem_bytes(req.output_dtype);
            body.push("mad.lo.u32 %r_ep_row, %r_cwg, 64, %r_nbase;".into());
            for s in 0..ep.subtiles {
                let g_start = s * ep_groups;
                if pure_single_only {
                    emit_hopper_pure_single_subtile(
                        body,
                        hooked.as_ref().unwrap(),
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
                        let br = g * 4;
                        for (rreg, rok, ri, coff, tag) in [
                            ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HTE0_{g}")),
                            ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HTE1_{g}")),
                            ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HTE2_{g}")),
                            ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HTE3_{g}")),
                        ] {
                            let reg = format!("%f{ri}");
                            body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
                            body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                            body.push(format!("@!%p_store bra {tag};"));
                            emit_apply_epilogue_input_scales_f32(
                                body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                            );
                            let out = tgmm_element(body, hooked.as_ref(), &reg, rreg, "%r_gcol", req.accurate);
                            if out != reg {
                                body.push(format!("mov.f32 {reg}, {out};"));
                            }
                            if scalar_acc {
                                body.push(format!("mul.wide.u32 %rd_ep_off, {rreg}, %r_K;"));
                                body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                                if side_eb > 1 {
                                    body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {side_eb};"));
                                }
                                body.push("add.u64 %rd_ep_ptr, %rd_acc_g, %rd_ep_off;".into());
                                emit_epilogue_load_f32(body, "%f_ep_tmp", "%rd_ep_ptr", req.output_dtype);
                                body.push(format!("add.f32 {reg}, {reg}, %f_ep_tmp;"));
                            }
                            body.push(format!("{tag}:"));
                        }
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
                let br = g * 4;
                for (rreg, rok, ri, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HTE0_{g}")),
                    ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HTE1_{g}")),
                    ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HTE2_{g}")),
                    ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HTE3_{g}")),
                ] {
                    let reg = format!("%f{ri}");
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_apply_epilogue_input_scales_f32(
                        body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                    );
                    let out = tgmm_element(body, hooked.as_ref(), &reg, rreg, "%r_gcol", req.accurate);
                    emit_tgmm_store_elem(
                        body, &out, rreg, "%r_gcol", req.output_dtype, req.accumulate, splits, &tag,
                    );
                    body.push(format!("{tag}:"));
                }
            }
        }
    });
    body.push("L_CONS_DONE:".into());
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

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: crate::codegen::sync_check::checked(body, &rings),
    }
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` split-K `tgmm`.
/// A grouped Hopper kernel gradient's 128-row step of blockwise FP8 (`StepScales1x128`) added into its sums: each
/// accumulator (Table 139: output rows `g`, `g + 8` of its warp's 16 from `%r_nbase`, columns `2t`, `2t + 1` of each 8
/// from `%r_kbase`) times its row's scale of the step (`sfa[step][row]`, `[M / 128, N]`) and its column's
/// (`sfb[step][col]`, `[M / 128, K]`), the step the one holding the stage's first row (`%r_t / 128`, each group's rows
/// whole steps); rows past N and columns past K add nothing.
fn emit_promote_tgmm_step(body: &mut Vec<String>, n_groups: u32) {
    body.push("shr.u32 %r_step, %r_t, 7;".into());
    body.push("shr.u32 %r_w4, %r_tid, 5;".into());
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_nbase;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    for (row, scale, label) in [("%r_gr0", "%f_rs0", "L_PT_R0"), ("%r_gr1", "%f_rs1", "L_PT_R1")] {
        body.push(format!("mov.f32 {scale}, 0f00000000;"));
        body.push(format!("setp.lt.u32 %p_m_ok, {row}, %r_N;"));
        body.push(format!("@!%p_m_ok bra {label};"));
        body.push("mul.wide.u32 %rd_ep_off, %r_step, %r_N;".into());
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {row};"));
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_sfa, %rd_ep_off;".into());
        body.push(format!("ld.global.f32 {scale}, [%rd_ep_ptr];"));
        body.push(format!("{label}:"));
    }
    body.push("mul.wide.u32 %rd_ep_off, %r_step, %r_K;".into());
    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
    body.push("add.u64 %rd_sfb_k, %rd_sfb, %rd_ep_off;".into());
    body.push("add.u32 %r_cbase, %r_kbase, %r_pr;".into());
    for g in 0..n_groups {
        let br = g * 4;
        for (offset, even, odd, label) in [(g * 8, br, br + 2, format!("L_PT_C{g}_0")), (g * 8 + 1, br + 1, br + 3, format!("L_PT_C{g}_1"))] {
            body.push(format!("add.u32 %r_gcol, %r_cbase, {offset};"));
            body.push("mov.f32 %f_cs, 0f00000000;".into());
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
            body.push(format!("@!%p_col_ok bra {label};"));
            body.push("mul.wide.u32 %rd_ep_off, %r_gcol, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_sfb_k, %rd_ep_off;".into());
            body.push("ld.global.f32 %f_cs, [%rd_ep_ptr];".into());
            body.push(format!("{label}:"));
            body.push(format!("mul.f32 %f_ep_tmp, %f{even}, %f_rs0;"));
            body.push(format!("fma.rn.f32 %f_s{even}, %f_ep_tmp, %f_cs, %f_s{even};"));
            body.push(format!("mul.f32 %f_ep_tmp, %f{odd}, %f_rs1;"));
            body.push(format!("fma.rn.f32 %f_s{odd}, %f_ep_tmp, %f_cs, %f_s{odd};"));
        }
    }
}

/// A grouped `mma.sync` kernel gradient's 128-row step of blockwise FP8 (`StepScales1x128`) added into its sums: each
/// accumulator (an `m16n8` atom's: rows `g`, `g + 8` of its warp's from `%r_nbase`, columns `2t`, `2t + 1` from
/// `%r_kbase`) times its row's scale of the step (`sfa[step][row]`, `[M / 128, N]`) and its column's
/// (`sfb[step][col]`, `[M / 128, K]`), the step the one holding the stage's first row (`%r_t / 128`); rows past N and
/// columns past K add nothing.
fn emit_promote_tgmm_mma_sync_step(body: &mut Vec<String>, (m_atoms, n_atoms): (u32, u32), (warp_m, warp_n): (u32, u32)) {
    body.push("shr.u32 %r_step, %r_t, 7;".into());
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_nbase, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_kbase, %r_cbase;".into());
    for (base, extent, at) in [("%rd_sfa", "%r_N", "%rd_sfa_s"), ("%rd_sfb", "%r_K", "%rd_sfb_k")] {
        body.push(format!("mul.wide.u32 %rd_ep_off, %r_step, {extent};"));
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push(format!("add.u64 {at}, {base}, %rd_ep_off;"));
    }
    // The scale at `index` of the step's `[extent]` scales at `at`, zero past the extent.
    let scale = |body: &mut Vec<String>, reg: &str, index: &str, extent: &str, at: &str, label: String| {
        body.push(format!("mov.f32 {reg}, 0f00000000;"));
        body.push(format!("setp.lt.u32 %p_m_ok, {index}, {extent};"));
        body.push(format!("@!%p_m_ok bra {label};"));
        body.push(format!("mul.wide.u32 %rd_ep_off, {index}, 4;"));
        body.push(format!("add.u64 %rd_ep_ptr, {at}, %rd_ep_off;"));
        body.push(format!("ld.global.f32 {reg}, [%rd_ep_ptr];"));
        body.push(format!("{label}:"));
    };
    for mi in 0..m_atoms {
        body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
        body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
        scale(body, "%f_rs0", "%r_gr0", "%r_N", "%rd_sfa_s", format!("L_PMR0_{mi}"));
        scale(body, "%f_rs1", "%r_gr1", "%r_N", "%rd_sfa_s", format!("L_PMR1_{mi}"));
        for ni in 0..n_atoms {
            body.push(format!("add.u32 %r_gcol, %r_cbase, {};", ni * 8));
            scale(body, "%f_cs0", "%r_gcol", "%r_K", "%rd_sfb_k", format!("L_PMC0_{mi}_{ni}"));
            body.push("add.u32 %r_gcol, %r_gcol, 1;".into());
            scale(body, "%f_cs1", "%r_gcol", "%r_K", "%rd_sfb_k", format!("L_PMC1_{mi}_{ni}"));
            let fb = (mi * n_atoms + ni) * 4;
            for (reg, row, col) in [(fb, "%f_rs0", "%f_cs0"), (fb + 1, "%f_rs0", "%f_cs1"), (fb + 2, "%f_rs1", "%f_cs0"), (fb + 3, "%f_rs1", "%f_cs1")] {
                body.push(format!("mul.f32 %f_sc, {row}, {col};"));
                body.push(format!("fma.rn.f32 %f_s{reg}, %f{reg}, %f_sc, %f_s{reg};"));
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

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 Ampere/Ada/SM120 split-K grouped weight gradient (tgmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_dy, [p_dy];".into());
    body.push("cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    body.push("ld.param.u64 %rd_x, [p_x];".into());
    body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_tgmm_gathers(&mut body, gathers);
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    hooks.loads(&mut body);
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());

    emit_tgmm_grid_setup(&mut body, out_eb, tile_m, tile_n, splits);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    if let Some(unit_sf) = req.dtype.unit_scale_word() {
        body.push(format!("mov.b32 %r_sfa, 0x{unit_sf:08X};"));
        body.push(format!("mov.b32 %r_sfb, 0x{unit_sf:08X};"));
    }

    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    body.push("and.b32 %r_l0, %r_tid, 15;".into());
    body.push("and.b32 %r_l1, %r_tid, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {row_bytes}, %r_l1;"));
    body.push("and.b32 %r_l0, %r_tid, 7;".into());
    body.push("and.b32 %r_l1, %r_tid, 8;".into());
    body.push("shl.b32 %r_l1, %r_l1, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r_l0, {row_bytes}, %r_l1;"));

    // Blockwise FP8 (`StepScales1x128`): each 128-row step's products summed apart, then added into `%f_s*` times
    // its output rows' and columns' scales (`emit_promote_tgmm_mma_sync_step`).
    let has_step_scales = matches!(req.scale_mode, GemmScaleMode::StepScales1x128);
    if has_step_scales {
        for name in ["sfa", "sfb"] {
            body.push(format!("ld.param.u64 %rd_{name}, [p_{name}];"));
            body.push(format!("cvta.to.global.u64 %rd_{name}, %rd_{name};"));
        }
    }
    body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("L_TILE_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_EXIT;".into());
    // A step-scaled product's parts of a group's rows are whole steps, so no stage spans two.
    emit_tgmm_tile_header(&mut body, tile_m, tile_n, splits, if has_step_scales { 128 } else { 1 }, 0);

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
        if has_step_scales {
            body.push(format!("mov.f32 %f_s{fi}, 0f00000000;"));
        }
    }
    body.push("mov.u32 %r_did_k, 0;".into());
    body.push("mov.u32 %r_t, %r_sstart;".into());
    body.push("L_T_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
    body.push("@%p_kdone bra L_EPILOGUE;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));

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
    body.push("bar.sync 0;".into());
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
        }
    }

    for ks in 0..k_subtiles {
        let sub_off = ks * k_sub_stride_bytes;
        for mi in 0..m_atoms {
            let a_off = mi * 16 * row_bytes + sub_off;
            body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_off};"));
            }
            body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
            cute::emit_ldmatrix(
                &mut body,
                CopyAtom::LdMatrix { matrices: 4, transpose: false },
                &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3"],
                "%r_aaddr",
            );
            for ni in 0..n_atoms {
                let b_off = a_bytes + ni * 8 * row_bytes + sub_off;
                body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                body.push(format!("add.u32 %r_baddr, %r_baddr, {b_off};"));
                body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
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
    body.push("bar.sync 0;".into());
    body.push("mov.u32 %r_did_k, 1;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", plan.stages));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
    body.push("bra L_T_LOOP;".into());

    body.push("L_EPILOGUE:".into());
    if has_step_scales {
        for fi in 0..n_acc_regs {
            body.push(format!("mov.f32 %f{fi}, %f_s{fi};"));
        }
    }
    if splits > 1 {
        body.push("setp.eq.u32 %p_kdone, %r_did_k, 0;".into());
        body.push("@%p_kdone bra L_SKIP_EPILOGUE;".into());
    }
    body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
    body.push("add.u64 %rd_dw_g, %rd_dw, %rd_ep_off;".into());
    if req.accumulate && splits == 1 {
        body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_dw_stride;".into());
        body.push("add.u64 %rd_acc_g, %rd_acc_in, %rd_ep_off;".into());
    }
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push(format!("mad.lo.u32 %r_rbase, %r_wmi, {warp_m}, %r_grp;"));
    body.push("add.u32 %r_rbase, %r_nbase, %r_rbase;".into());
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_pr;"));
    body.push("add.u32 %r_cbase, %r_kbase, %r_cbase;".into());
    if spec.epilogue_scales.has_b_column_scales {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_K;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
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
            body.push(format!("add.u32 %r_gr0, %r_rbase, {};", mi * 16));
            body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
            body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_N;".into());
            body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_N;".into());
            for ni in 0..n_atoms {
                let fb = (mi * n_atoms + ni) * 4;
                for (rreg, rok, ri, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_TE0_{mi}_{ni}")),
                    ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_TE1_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_TE2_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_TE3_{mi}_{ni}")),
                ] {
                    let reg = format!("%f{ri}");
                    body.push(format!("add.u32 %r_gcol, %r_cbase, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
                    body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                    body.push(format!("@!%p_store bra {tag};"));
                    emit_apply_epilogue_input_scales_f32(
                        &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                    );
                    let out = tgmm_element(&mut body, hooked.as_ref(), &reg, rreg, "%r_gcol", req.accurate);
                    emit_tgmm_store_elem(
                        &mut body, &out, rreg, "%r_gcol", req.output_dtype, req.accumulate, splits, &tag,
                    );
                    body.push(format!("{tag}:"));
                }
            }
        }
    }

    body.push("L_SKIP_EPILOGUE:".into());
    body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {active_ctas};"));
    body.push("bra L_TILE_LOOP;".into());

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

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

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
    }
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
            && (!matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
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

    let mut params = Vec::with_capacity(14);
    let mut param_roles = Vec::with_capacity(14);
    let mut scalar_rules = Vec::with_capacity(14);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    // Each operand's tensor map where TMA loads it, a box of its rows: `[columns, tile_k]` K-major, or `[tile_k, columns]`
    // MN-major (each CTA's columns of the pair's tile), a box an atom wide where the columns span several; its address
    // where the staging threads copy it.
    let operands = tgmm_operand_tma_boxes(req, plan, loads);
    for (arg, (box_dims, (map, pointer))) in operands.into_iter().zip([("tmap_a", "p_dy"), ("tmap_b", "p_x")]).enumerate() {
        let arg = arg as u8;
        if let Some((outer, inner, swizzle)) = box_dims {
            params.push(PtxParam { name: map.into(), kind: PtxParamKind::TensorMap });
            param_roles.push(FormalParamRole::TmaInput(arg));
            tma_expectations.push(
                derive_expected_tma_spec(arg, 2, outer, inner, req.dtype, swizzle)
                    .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?,
            );
        } else {
            params.push(PtxParam { name: pointer.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg));
        }
    }
    params.push(PtxParam { name: "p_offsets".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(2));
    scalar_rules.extend([ScalarParamRule::Any; 3]);

    let offsets_dim = if is_sums {
        DimConstraint::Fixed(u64::from(req.groups) + 1)
    } else {
        DimConstraint::AtLeast(2)
    };
    let mut arg_specs = if is_block_scaled_in {
        let m_rule = match req.scale_mode {
            GemmScaleMode::BlockScaledMxFp8 => DimConstraint::LogicalMultipleOf(32),
            GemmScaleMode::BlockScaledNvFp4 => DimConstraint::LogicalMultipleOf(64),
            _ => d_any,
        };
        vec![
            FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, m_rule, d_any, d_any, d_any], same_dtype_as_arg: None },
            FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, DimConstraint::EqArgDim { arg: 0, dim: 1 }, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [offsets_dim, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        ]
    } else {
        // X's rows are dY's where neither is gathered; a table's entries are the call's rows otherwise.
        let x_rows_dim = if gathers == [false, false] {
            DimConstraint::EqArgDim { arg: 0, dim: 0 }
        } else {
            d_any
        };
        // Unhooked MN-major rows preserve their static row-stride byte alignment (`16`, `8`, or `4`) so TMA and
        // vectorized MN-major copies (`cp.async.cg`, `cp.async.ca`, `ld.global.v2.u32`, `ld.global.u32`) are valid.
        let columns = |width: u32, read: Option<super::hooked::Read<'_>>| match (loads, req.dtype.checked_tile_bytes(1)) {
            (TgmmLoads::MnMajor { .. }, Some(bytes)) if read.is_none() => {
                let align = mn_row_byte_align(req.dtype, width);
                if align > bytes {
                    DimConstraint::LogicalMultipleOf(align / bytes)
                } else {
                    d_any
                }
            }
            _ => d_any,
        };
        // An operand read through a program lies as its own type (`hooked::Read`), each other as the product's.
        let [a_mask, b_mask] = [hooks.a, hooks.b].map(|read| read.map_or(in_mask, |read| read.stored.buffer_mask()));
        let b_same = (hooks.a.is_none() && hooks.b.is_none()).then_some(0);
        vec![
            FormalBufferSpec { dtype_mask: a_mask, rank: Some(2), dims: [d_any, columns(req.n, hooks.a), d_any, d_any, d_any], same_dtype_as_arg: None },
            FormalBufferSpec { dtype_mask: b_mask, rank: Some(2), dims: [x_rows_dim, columns(req.k, hooks.b), d_any, d_any, d_any], same_dtype_as_arg: b_same },
            FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [offsets_dim, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        ]
    };

    if is_block_scaled_in {
        let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
        let logical_div = if is_nvfp4 { 16u16 } else { 32u16 };
        let sf_mask = if is_nvfp4 { e4m3_u8_mask } else { e8m0_u8_mask };
        params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        if spec.input_tiled_scales {
            let m_scale_tiles =
                DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::CeilDivArgDim { arg: 0, dim: 0, div: 128 },
                    m_scale_tiles,
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                    d_any,
                ],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(4),
                dims: [
                    DimConstraint::CeilDivArgDim { arg: 1, dim: 0, div: 128 },
                    m_scale_tiles,
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                    d_any,
                ],
                same_dtype_as_arg: None,
            });
        } else {
            let m_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(2),
                dims: [eq_dy_n, m_blocks, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: sf_mask,
                rank: Some(2),
                dims: [eq_x_k, m_blocks, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    } else if matches!(req.scale_mode, GemmScaleMode::StepScales1x128) {
        // Each 128-row step's scale of each output row (`[M / 128, N]`, A's columns) and of each output column
        // (`[M / 128, K]`, B's): a blockwise FP8 recipe's kernel gradient, each group's rows whole steps.
        let steps = DimConstraint::DivArgDim { arg: 0, dim: 0, div: 128 };
        params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        for columns in [DimConstraint::EqArgDim { arg: 0, dim: 1 }, DimConstraint::EqArgDim { arg: 1, dim: 1 }] {
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [steps, columns, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    }
    // Each gathered operand's table, an entry for each of the call's rows: dY's (`p_gather_a`), then X's (`p_gather`).
    // The call's rows are X's where only dY's are gathered, dY's where they are not, else its table's.
    let table = |dims: DimConstraint| FormalBufferSpec {
        dtype_mask: s32_mask,
        rank: Some(1),
        dims: [dims, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    };
    let mut table_a = None;
    if gathers[0] {
        table_a = Some(arg_specs.len() as u8);
        params.push(PtxParam { name: "p_gather_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(table(if gathers[1] { d_any } else { DimConstraint::EqArgDim { arg: 1, dim: 0 } }));
        scalar_rules.push(ScalarParamRule::Any);
    }
    if gathers[1] {
        params.push(PtxParam { name: "p_gather".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(table(DimConstraint::EqArgDim { arg: table_a.unwrap_or(0), dim: 0 }));
        scalar_rules.push(ScalarParamRule::Any);
    }
    let scales = spec.epilogue_scales;
    if scales.has_a_tensor_scale {
        params.push(PtxParam { name: "p_a_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_tensor_scale {
        params.push(PtxParam { name: "p_b_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_column_scales {
        params.push(PtxParam { name: "p_b_col_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [
                DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 },
                eq_x_k,
                d_any,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.accumulate {
        let acc_arg_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(3),
            dims: [
                DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 },
                eq_dy_n,
                eq_x_k,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule {
            arg_index: acc_arg_idx,
            ret_index: 0,
            required: splits > 1,
        });
    }

    let mut scratch_specs = Vec::new();
    let mut ret_specs = if is_sums {
        scratch_specs.push(FormalScratchSpec {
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
        Vec::new()
    } else {
        vec![FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(3),
            dims: [
                DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 },
                eq_dy_n,
                eq_x_k,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        }]
    };
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_tok".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_src".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        if is_sums { FormalParamRole::Scratch(0) } else { FormalParamRole::DeviceRet(0) },
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    if is_block_scaled_in {
        let p_m_tok_rule = if req.dtype.is_block_scaled_fp4() {
            ScalarParamRule::EqArgLogicalDiv { arg: 0, dim: 1, div: 1 }
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
        };
        let p_m_src_rule = if req.dtype.is_block_scaled_fp4() {
            ScalarParamRule::EqArgLogicalDiv { arg: 1, dim: 1, div: 1 }
        } else {
            ScalarParamRule::EqArgDim { arg: 1, dim: 1 }
        };
        scalar_rules.extend([
            ScalarParamRule::Any,
            ScalarParamRule::SubArgDim { arg: 2, dim: 0, sub: 1 },
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
            p_m_tok_rule,
            p_m_src_rule,
        ]);
    } else {
        scalar_rules.extend([
            ScalarParamRule::Any,
            ScalarParamRule::SubArgDim { arg: 2, dim: 0, sub: 1 },
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
            ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
            ScalarParamRule::EqArgDim { arg: table_a.unwrap_or(0), dim: 0 },
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ]);
    }
    // dY's own rows, which its table names (`tgmm_gathers`).
    if table_a.is_some() {
        params.push(PtxParam { name: "p_m_a".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    }

    if let Some(hooked) = hooks.epilogue() {
        // The element program's sides and further outputs over the output's `[G, N, K]`: its rows A's columns,
        // its columns B's, its groups the offsets' count less one.
        let mut declared = Declared { params: &mut params, param_roles: &mut param_roles, scalar_rules: &mut scalar_rules, arg_specs: &mut arg_specs, ret_specs: &mut ret_specs };
        let groups = DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 };
        hooked.declare_epilogue(&mut declared, Extents { rows, cols, groups }, &mut allowed_aliases, false)?;
    }
    // An operand's program's sides over its own rows and columns: dY's `[M, N]` (its own rows where a table
    // gathers them), X's `[M_src, K]`, each by its group (`tgmm_reads`).
    for (read, role, arg) in [(hooks.a, Role::A, 0u8), (hooks.b, Role::B, 1u8)] {
        let Some(read) = read else { continue };
        let mut declared = Declared {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        let groups = DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 };
        let extents = Extents { rows: Extent::of(arg, 0), cols: Extent::of(arg, 1), groups };
        Hooked::of(read.program, role).declare(&mut declared, extents)?;
    }
    let zeroed_ret_indices = if !is_sums && splits > 1 && !req.accumulate {
        vec![0]
    } else {
        Vec::new()
    };
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs,
        allowed_aliases,
        zeroed_ret_indices,
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [plan.cluster_ctas, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(plan.active_ctas),
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: req.dtype.is_block_scaled_fp4(),
        tma_expectations,
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };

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
        NvidiaIsaFamily::BlackwellTcgen05Tmem => build_tgmm_blackwell(
            spec,
            plan,
            TgmmLoads::planned(spec.req, plan, hooks.reads()),
            planned.kernel_name,
            planned.params,
            hooks,
        ),
        NvidiaIsaFamily::HopperWgmmaTma => build_tgmm_hopper(
            spec,
            plan,
            TgmmLoads::planned(spec.req, plan, hooks.reads()),
            planned.kernel_name,
            planned.params,
            hooks,
        ),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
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
    let d_any = DimConstraint::AnyPos;
    let out_mask = grouped_output_mask(req.output_dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let groups_dim = DimConstraint::SubMulArgDim { arg: 2, dim: 0, sub: 1, mul: 1 };

    // Finish ABI keeps dY (0), X (1), offsets (2) in arg_specs with fixed planned extents (matching
    // dense split-K finish) so affine scratch coverage verifies `[G, N, K]` reads without passing
    // unused pointer params, then binds epilogue scales, optional acc_in, and epilogue hook sides.
    let mut arg_specs = vec![
        sums.formal_abi.arg_specs[0],
        sums.formal_abi.arg_specs[1],
        sums.formal_abi.arg_specs[2],
    ];
    arg_specs[0].dims[usize::from(dim)] = DimConstraint::Fixed(req.n.into());
    arg_specs[1].dims[usize::from(dim)] = DimConstraint::Fixed(req.k.into());
    arg_specs[2].dims[0] = DimConstraint::Fixed(u64::from(req.groups) + 1);
    let mut params = Vec::with_capacity(14);
    let mut param_roles = Vec::with_capacity(14);
    let mut scalar_rules = Vec::with_capacity(14);
    let mut allowed_aliases = Vec::new();

    params.push(PtxParam { name: "p_sums".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::Scratch(0));
    scalar_rules.push(ScalarParamRule::Any);

    let scales = spec.epilogue_scales;
    if scales.has_a_tensor_scale {
        params.push(PtxParam { name: "p_a_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_tensor_scale {
        params.push(PtxParam { name: "p_b_tscale".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if scales.has_b_column_scales {
        params.push(PtxParam { name: "p_b_col_scales".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [groups_dim, eq_x_k, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.accumulate {
        let acc_arg_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_acc_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(acc_arg_idx));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(3),
            dims: [groups_dim, eq_dy_n, eq_x_k, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
        allowed_aliases.push(AliasRule { arg_index: acc_arg_idx, ret_index: 0, required: false });
    }

    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(3),
        dims: [groups_dim, eq_dy_n, eq_x_k, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::Fixed(req.groups),
        ScalarParamRule::Fixed(req.n),
        ScalarParamRule::Fixed(req.k),
    ]);
    if let Some(hooked) = hooks.epilogue() {
        let mut declared = Declared { params: &mut params, param_roles: &mut param_roles, scalar_rules: &mut scalar_rules, arg_specs: &mut arg_specs, ret_specs: &mut ret_specs };
        hooked.declare_epilogue(&mut declared, Extents { rows, cols, groups: groups_dim }, &mut allowed_aliases, false)?;
    }

    let scratch_specs = vec![FormalScratchSpec {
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
    }];
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs,
        allowed_aliases,
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(req.n),
            GridDimRule::Fixed(req.groups),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };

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
    let kernel = build_tgmm_finish(spec, hooks, threads_per_block, kernel_name, params);
    let finish = certify_kernel(Emitter::GroupedTgmm, facts, isa_plan, 0, kernel, formal_abi)?;
    Ok(Some(SplitPair { sums, finish, sums_operands, finish_operands, scratch_bytes, zero_scratch }))
}

fn build_tgmm_finish(
    spec: GroupedGemmSpec,
    hooks: Hooks<'_>,
    threads: u32,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let scales = spec.epilogue_scales;
    let hooked = hooks.epilogue();
    let out_eb = req.output_dtype.element_bytes();
    let mut body: Vec<String> = Vec::with_capacity(96);
    emit_load_epilogue_scales(&mut body, scales, true);
    body.push("ld.param.u64 %rd_sums, [p_sums];".into());
    body.push("cvta.to.global.u64 %rd_sums, %rd_sums;".into());
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    if let Some(hooked) = &hooked {
        hooked.loads(&mut body);
    }
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("mov.u32 %r_g, %ctaid.y;".into());
    body.push("mul.wide.u32 %rd_sum_g, %r_N, %r_K;".into());
    body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
    body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sum_g;".into());
    body.push("shl.b64 %rd_sum_g, %rd_ep_off, 2;".into());
    body.push("add.u64 %rd_sums_g, %rd_sums, %rd_sum_g;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {out_eb};"));
    }
    body.push("add.u64 %rd_dw_g, %rd_dw, %rd_ep_off;".into());
    if req.accumulate {
        body.push("add.u64 %rd_acc_g, %rd_acc_in, %rd_ep_off;".into());
    }
    if scales.has_b_column_scales {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_K;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }
    let b_col_ptr = scales.has_b_column_scales.then_some("%rd_b_col_s");
    body.push("mov.u32 %r_col, %tid.x;".into());
    body.push("L_TF_COL:".into());
    body.push("setp.ge.u32 %p_oob, %r_col, %r_K;".into());
    body.push("@%p_oob bra L_TF_EXIT;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_row, %r_K;".into());
    body.push("cvt.u64.u32 %rd_ep_ptr, %r_col;".into());
    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
    body.push("add.u64 %rd_sum_ptr, %rd_sums_g, %rd_ep_off;".into());
    body.push("ld.global.f32 %f0, [%rd_sum_ptr];".into());
    emit_apply_epilogue_input_scales_f32(&mut body, "%f0", "%r_col", scales, b_col_ptr);
    let out = tgmm_element(&mut body, hooked.as_ref(), "%f0", "%r_row", "%r_col", req.accurate);
    emit_tgmm_store_elem(&mut body, &out, "%r_row", "%r_col", req.output_dtype, req.accumulate, 1, "L_TF_ST");
    body.push(format!("add.u32 %r_col, %r_col, {threads};"));
    body.push("bra L_TF_COL;".into());
    body.push("L_TF_EXIT:".into());
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_oob"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(PtxType::U32, &["%r_G", "%r_N", "%r_K", "%r_g", "%r_row", "%r_col", "%r_cvt"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_sums", "%rd_sums_g", "%rd_sum_g", "%rd_sum_ptr", "%rd_dw", "%rd_dw_g",
                "%rd_acc_in", "%rd_acc_g", "%rd_b_col_all", "%rd_b_col_s",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &["%f0", "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2"]),
    ];
    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    }
}
