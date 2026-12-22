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
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::gemm::epilogue::{
    GemmEpilogueScales, TileRowSource, derive_gemm_plan_for_layout,
    derive_gemm_plan_for_layout_with_splits, emit_apply_epilogue_input_scales_f32,
    emit_apply_gated_input_scales_f32, emit_epilogue_elem_f32, emit_epilogue_load_f32,
    emit_epilogue_store_f32, emit_gated_pair_f32, emit_gmm_unrouted_tail_fill,
    emit_load_block_scale_word, emit_load_epilogue_scales, emit_planar_snake_coords,
    emit_stage_kn_b_tile_to_smem, emit_stage_rowmajor_tile_to_smem,
    emit_tcgen05_block_scale_panels, emit_tgmm_smem_mask_k_bounds, emit_tma_kn_b_atoms,
    emit_tmem_barrier, epilogue_side_elem_bytes, format_hopper_wgmma_ss_inst,
    format_hopper_wgmma_ss_inst_major, legalize_gemm_isa_request, tcgen05_sfb_panel_chunks,
    validate_gemm_round_pre_act,
};
use crate::codegen::gemm::persistent::emit_tma_2d_atoms_stage4;
use crate::codegen::gemm::plan::{
    GemmGatherMode, GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanError,
    GemmPlanRequest, GemmScaleMode, derive_gemm_tma_box_mn,
};
use crate::codegen::gemm::ring::{
    PipelineMode, build_ws_tcgen05_gmm_kernel, derive_pipeline_mode, emit_pipelined_mma_sync_k_loop,
};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, emit_tcgen05_local_row_map,
    encode_smem_matrix_desc, encode_tcgen05_idesc, encode_tcgen05_idesc_major,
    encode_tcgen05_idesc_scaled, encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets,
    swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::tma::{BufferDType, tma_atom_bytes, tma_atom_subtile_offset};

/// Complete Stage 4 MoE grouped GEMM (`gmm` or `tgmm`) specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedGemmSpec {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    /// When `true` (on `GroupedGmm`), `W` is N-minor `[G, K, N]` instead of K-minor `[G, N, K]`.
    pub b_kn: bool,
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
/// (`swiglu_b_segments ∈ {0, 2, 4}`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gmm_tma_atoms(
    body: &mut Vec<String>,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_k: u32,
    rows_a: u32,
    rows_b: u32,
    load_a_tma: bool,
    a_base_reg: &str,
    b_base_reg: &str,
    k_reg: &str,
    m_reg: &str,
    n_reg: &str,
    g_reg: &str,
    ldo_reg: &str,
    bar_reg: &str,
    a_bytes: u32,
    swiglu_b_segments: u32,
    b_kn_swz: Option<SwizzleMode>,
) {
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
    if let Some(b_swz) = b_kn_swz {
        emit_tma_kn_b_atoms(
            body,
            dtype,
            b_swz,
            tile_k,
            rows_b,
            "%rd_tmap_w",
            b_base_reg,
            n_reg,
            k_reg,
            Some(g_reg),
            ldo_reg,
            bar_reg,
            swiglu_b_segments == 2,
        );
    } else if swiglu_b_segments == 2 {
        body.push(format!("add.u32 %r_bcol_u, {n_reg}, {ldo_reg};"));
    } else if swiglu_b_segments == 4 {
        let q = rows_b / 4;
        body.push(format!("add.u32 %r_bcol_u, {n_reg}, {ldo_reg};"));
        body.push(format!("add.u32 %r_bcol_g1, {n_reg}, {q};"));
        body.push(format!("add.u32 %r_bcol_u1, %r_bcol_g1, {ldo_reg};"));
    }
    for atom in 0..num_atoms {
        if atom > 0 {
            body.push(format!("add.u32 {k_reg}, {k_reg}, {atom_elems};"));
        }
        if load_a_tma {
            let a_off = atom * a_atom_bytes;
            let a_dst = if a_off == 0 {
                format!("[{a_base_reg}]")
            } else {
                format!("[{a_base_reg} + {a_off}]")
            };
            body.push(format!(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {a_dst}, [%rd_tmap_a, {{{k_reg}, {m_reg}}}], [{bar_reg}];"
            ));
        }
        if b_kn_swz.is_some() {
            continue;
        }
        let b_off = atom * b_atom_bytes;
        if swiglu_b_segments == 2 {
            let seg_bytes = (rows_b / 2) * atom_bytes;
            let dst0 = if b_off == 0 {
                format!("[{b_base_reg}]")
            } else {
                format!("[{b_base_reg} + {b_off}]")
            };
            let dst1 = format!("[{b_base_reg} + {}]", b_off + seg_bytes);
            body.push(format!(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst0}, [%rd_tmap_w, {{{k_reg}, {n_reg}, {g_reg}}}], [{bar_reg}];"
            ));
            body.push(format!(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst1}, [%rd_tmap_w, {{{k_reg}, %r_bcol_u, {g_reg}}}], [{bar_reg}];"
            ));
        } else if swiglu_b_segments == 4 {
            let q_bytes = (rows_b / 4) * atom_bytes;
            for (sidx, row_r) in [
                (0u32, n_reg),
                (1, "%r_bcol_u"),
                (2, "%r_bcol_g1"),
                (3, "%r_bcol_u1"),
            ] {
                let off = b_off + sidx * q_bytes;
                let dst = if off == 0 {
                    format!("[{b_base_reg}]")
                } else {
                    format!("[{b_base_reg} + {off}]")
                };
                body.push(format!(
                    "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst}, [%rd_tmap_w, {{{k_reg}, {row_r}, {g_reg}}}], [{bar_reg}];"
                ));
            }
        } else {
            let b_dst = if b_off == 0 {
                format!("[{b_base_reg}]")
            } else {
                format!("[{b_base_reg} + {b_off}]")
            };
            body.push(format!(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes {b_dst}, [%rd_tmap_w, {{{k_reg}, {n_reg}, {g_reg}}}], [{bar_reg}];"
            ));
        }
    }
}

/// Builds common `.param` list and `FormalKernelAbi` for Stage 4 MoE `GroupedGmm`.
fn build_gmm_abi_and_params(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    uses_tma: bool,
    b_kn_swz: Option<SwizzleMode>,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), EmitError<GemmPlanError>> {
    let req = spec.req;
    let w_n_dim: u8 = if spec.b_kn { 2 } else { 1 };
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let a_uses_tma = uses_tma && !has_gather;
    let w_uses_tma = uses_tma;
    let (tma_box_m, tma_box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);

    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = grouped_output_mask(req.output_dtype);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E4M3Fn);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let d_any = DimConstraint::AnyPos;
    let eq_n = DimConstraint::EqArgDim { arg: 1, dim: w_n_dim };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let out_n = if is_gated {
        DimConstraint::DivArgDim { arg: 1, dim: w_n_dim, div: 2 }
    } else {
        eq_n
    };
    let tma_k_align: u32 = match req.dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => 16,
        MmaDType::NvFp4 | MmaDType::MxFp4 => 32,
    };
    let k_rule = match req.scale_mode {
        GemmScaleMode::BlockScaledMxFp8 => DimConstraint::LogicalMultipleOf(32),
        GemmScaleMode::BlockScaledNvFp4 => DimConstraint::LogicalMultipleOf(64),
        _ => {
            if uses_tma {
                DimConstraint::LogicalMultipleOf(tma_k_align)
            } else if req.dtype.is_block_scaled_fp4() {
                DimConstraint::LogicalMultipleOf(2)
            } else {
                d_any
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
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, tma_box_m, plan.tile_k, req.dtype, plan.swizzle)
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
    params.push(PtxParam { name: "p_offsets".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(2));
    scalar_rules.extend([ScalarParamRule::Any; 3]);

    let w_dims = if spec.b_kn {
        let n_rule = if w_uses_tma {
            DimConstraint::LogicalMultipleOf(tma_k_align)
        } else {
            d_any
        };
        [d_any, eq_k, n_rule, d_any, d_any]
    } else {
        [d_any, d_any, eq_k, d_any, d_any]
    };
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, k_rule, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(3), dims: w_dims, same_dtype_as_arg: Some(0) },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [DimConstraint::AddArgDim { arg: 1, dim: 0, add: 1 }, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];

    if is_block_scaled_in {
        let logical_div = if matches!(req.dtype, MmaDType::NvFp4) { 16u16 } else { 32u16 };
        params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        if spec.input_tiled_scales {
            let k_scale_tiles =
                DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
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
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(5),
                dims: [
                    DimConstraint::EqArgDim { arg: 1, dim: 0 },
                    DimConstraint::CeilDivArgDim { arg: 1, dim: w_n_dim, div: 128 },
                    k_scale_tiles,
                    DimConstraint::Fixed(32),
                    DimConstraint::Fixed(16),
                ],
                same_dtype_as_arg: None,
            });
        } else {
            let k_blocks = DimConstraint::LogicalDivArgDim { arg: 0, dim: 1, div: logical_div };
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(2),
                dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, k_blocks, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(3),
                dims: [
                    DimConstraint::EqArgDim { arg: 1, dim: 0 },
                    eq_n,
                    k_blocks,
                    d_any,
                    d_any,
                ],
                same_dtype_as_arg: None,
            });
        }
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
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
    let p_k_rule = if req.dtype.is_block_scaled_fp4() {
        ScalarParamRule::EqArgLogicalDiv { arg: 0, dim: 1, div: 1 }
    } else {
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
    };
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: w_n_dim },
        p_k_rule,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: if has_gather { gather_arg_idx } else { 0 }, dim: 0 },
    ]);

    let abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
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
        ptx_blake3: [0u8; 32],
    };
    Ok((params, abi))
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) `tcgen05.mma.cta_group::{1,2}` + double-buffered
/// TMEM + 3D TMA `W[G, N, K]` + 2D TMA / gathered core-matrix `A` MoE grouped GEMM (`gmm`).
fn build_gmm_blackwell(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    b_kn_swz: Option<SwizzleMode>,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    if matches!(
        derive_pipeline_mode(req, NvidiaIsaFamily::BlackwellTcgen05Tmem, plan.uses_tma),
        PipelineMode::WarpSpecializedTcgen05
    ) {
        return build_ws_tcgen05_gmm_kernel(spec, plan, b_kn_swz, kernel_name, params);
    }
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let a_uses_tma = plan.uses_tma && !has_gather;
    let w_uses_tma = plan.uses_tma;
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_block_scaled_tc = req.dtype.is_block_scaled_fp4() || is_mxfp8;
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let cta_mod = if cta_group == 2 {
        "cta_group::2"
    } else {
        "cta_group::1"
    };
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let local_m = tile_m / cta_group;
    let local_n = tile_n / cta_group;
    let a_bytes = req.dtype.checked_tile_bytes(local_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(local_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = if a_uses_tma { a_bytes + b_bytes } else { b_bytes };
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let tma_bars = stage_stride * stages;
    let mma_bars = tma_bars + stages * 8;
    let tmem_addr_off = mma_bars + stages * 8;
    let sub_bar_off = tmem_addr_off + 8;
    let single_tmem_cols = plan.tmem_columns / plan.tmem_turns.max(1);
    let tile_stride = (plan.active_ctas / cta_group).max(1);

    let idesc = if is_block_scaled_tc {
        encode_tcgen05_idesc_scaled(req.dtype, tile_m, tile_n, false, false)
    } else if b_kn_swz.is_some() {
        encode_tcgen05_idesc_major(req.dtype, tile_m, tile_n, false, true)
    } else {
        encode_tcgen05_idesc(req.dtype, tile_m, tile_n)
    };
    let (lbo_a, sbo_a) = swizzle_lbo_sbo(plan.swizzle);
    let desc_a_tma = encode_tcgen05_smem_desc(0, lbo_a, sbo_a, 0, plan.swizzle);
    let desc_w = if let Some(b_swz) = b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swz, tile_k);
        encode_tcgen05_smem_desc(0, b_lbo, b_sbo, 0, b_swz)
    } else if w_uses_tma {
        desc_a_tma
    } else {
        encode_tcgen05_smem_desc(0, 128, 8 * row_bytes, 0, SwizzleMode::None)
    };
    let desc_a = if a_uses_tma {
        desc_a_tma
    } else {
        encode_tcgen05_smem_desc(0, 128, 8 * row_bytes, 0, SwizzleMode::None)
    };
    let k_unit = req.dtype.tcgen05_k();
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_gated { local_n / 2 } else { local_n };
        tma_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let tc_kind = if is_mxfp8 {
        "kind::mxf8f6f4.block_scale.scale_vec::1X"
    } else {
        req.dtype.tcgen05_kind()
    };
    let sfb_chunks = tcgen05_sfb_panel_chunks(tile_n);
    let sub_sf_cols = 4 + 4 * sfb_chunks;
    let per_subtile_scales =
        is_block_scaled_in && matches!(req.dtype, MmaDType::NvFp4) && k_subtiles > 1;
    let batched_nvfp4_scales = per_subtile_scales
        && k_subtiles * sub_sf_cols <= single_tmem_cols.saturating_sub(tile_n);
    let (blk_shift, blk_size, scale_vec) = if matches!(req.dtype, MmaDType::NvFp4) {
        (4u32, 16u32, 4u32)
    } else if matches!(req.dtype, MmaDType::MxFp4) {
        (5u32, 32u32, 2u32)
    } else {
        (5u32, 32u32, 1u32)
    };
    let fast_u32_scales =
        matches!(req.dtype, MmaDType::NvFp4) || (spec.input_tiled_scales && (tile_k / blk_size) >= 4);
    let subtile_a = |ks: u32| -> u32 {
        if a_uses_tma {
            tma_atom_subtile_offset(local_m, atom_bytes, k_sub_stride_bytes, ks)
        } else {
            ks * (k_sub_stride_bytes / 16) * 128
        }
    };
    let subtile_b = |ks: u32| -> u32 {
        a_bytes
            + if let Some(b_ab) = b_kn_atom_bytes {
                ks * k_unit * b_ab
            } else if w_uses_tma {
                tma_atom_subtile_offset(local_n, atom_bytes, k_sub_stride_bytes, ks)
            } else {
                ks * (k_sub_stride_bytes / 16) * 128
            }
    };

    let mut body = Vec::with_capacity(540);
    body.push("// Stage 4 Blackwell tcgen05 + double-TMEM + 3D TMA MoE grouped GEMM (gmm)".into());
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
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    if is_block_scaled_in {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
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
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    if is_gated {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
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
        body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_kbytes;".into());
    }
    body.push(format!("add.u32 %r_tn, %r_N, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push(format!("add.u32 %r_tma_bars, %r_smem, {tma_bars};"));
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {tmem_addr_off};"));
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push(format!("add.u32 %r_sub_bar, %r_smem, {sub_bar_off};"));
    }
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    if cta_group == 2 {
        body.push("mov.u32 %r_rank, %cluster_ctarank;".into());
        body.push("and.b32 %r_peer, %r_rank, 1;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
    } else {
        body.push("mov.u32 %r_rank, 0;".into());
        body.push("mov.u32 %r_peer, 0;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
    }

    body.push("@!%p_w0 bra L_ALLOC_DONE;".into());
    body.push(format!(
        "tcgen05.alloc.{cta_mod}.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push(format!(
        "tcgen05.relinquish_alloc_permit.{cta_mod}.sync.aligned;"
    ));
    body.push("L_ALLOC_DONE:".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], 1;"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {off}], 1;"));
    }
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push("mbarrier.init.shared::cta.b64 [%r_sub_bar], 1;".into());
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    if cta_group == 2 {
        body.push("fence.mbarrier_init.release.cluster;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());

    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    if cta_group == 2 {
        body.push("shr.u32 %r_my_tile, %r_cx, 1;".into());
    } else {
        body.push("mov.u32 %r_my_tile, %r_cx;".into());
    }
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push("mov.u32 %r_sub_par, 0;".into());
    }

    body.push("L_GRP_LOOP:".into());
    body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
    body.push("@%p_gdone bra L_PERSIST_DONE;".into());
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
    if req.epilogue.has_bias() {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }
    if spec.epilogue_scales.has_b_column_scales {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }
    if !w_uses_tma {
        body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
        body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
    }
    if is_block_scaled_in {
        body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
        if spec.input_tiled_scales {
            body.push("add.u32 %r_tmp, %r_N, 127;".into());
            body.push("shr.u32 %r_tmp, %r_tmp, 7;".into());
            body.push("add.u32 %r_sb_k, %r_kblks, 3;".into());
            body.push("shr.u32 %r_sb_k, %r_sb_k, 2;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_tmp, %r_sb_k;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 9;".into());
        } else {
            body.push("mul.wide.u32 %rd_ep_off, %r_N, %r_kblks;".into());
        }
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
    }

    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };
    let b_peer_stride = if is_gated { local_n / 2 } else { local_n };
    body.push("L_TILE_IN_GRP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_GRP_ADV;".into());
    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
    emit_planar_snake_coords(
        &mut body,
        "%r_ltile",
        "%r_gtm",
        "%r_tn",
        plan.grid_block_n,
        "%r_mt",
        "%r_nt",
    );
    if plan.tmem_turns == 2 {
        body.push(format!(
            "mad.lo.u32 %r_tmem_cur, %r_turn, {single_tmem_cols}, %r_tmem_base;"
        ));
    } else {
        body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
    }
    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
    body.push(format!("mul.lo.u32 %r_dcol, %r_nt, {out_tile_n};"));
    if cta_group == 2 {
        body.push(format!("mad.lo.u32 %r_arow, %r_peer, {local_m}, %r_arow;"));
        body.push(format!(
            "mad.lo.u32 %r_bcol, %r_peer, {b_peer_stride}, %r_dcol;"
        ));
    } else {
        body.push("mov.u32 %r_bcol, %r_dcol;".into());
    }
    emit_tcgen05_local_row_map(&mut body, local_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_gend;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());

    let sfa_off = tile_n;
    let sfb_off = tile_n + 4;
    let gather_a = has_gather.then_some(("%rd_gath", "%r_M_src"));
    let emit_stage_scales = |body: &mut Vec<String>,
                             kblk_off: u32,
                             n_bytes: u32,
                             sfa_col: u32,
                             sfb_col: u32,
                             sync: bool,
                             tag: &str| {
        if is_block_scaled_in {
            body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
            body.push(format!("mul.lo.u32 %r_kblk, %r_kidx, {};", tile_k / blk_size));
            if kblk_off > 0 {
                body.push(format!("add.u32 %r_kblk, %r_kblk, {kblk_off};"));
            }
        }
        emit_tcgen05_block_scale_panels(
            body,
            req.dtype,
            is_block_scaled_in,
            spec.input_tiled_scales,
            tile_n,
            local_n,
            cta_group,
            is_gated,
            "%rd_sfa",
            "%rd_sfb",
            "%r_grow",
            "%p_row_ok",
            gather_a,
            "%r_dcol",
            "%r_N",
            "%r_kblk",
            "%r_kblks",
            None,
            n_bytes,
            fast_u32_scales,
            sfa_col,
            sfb_col,
            sync,
            tag,
        );
    };

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_K_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_EPILOGUE;".into());
    if is_block_scaled_tc && !per_subtile_scales {
        let n_bytes = (tile_k / blk_size).min(4);
        emit_stage_scales(&mut body, 0, n_bytes, sfa_off, sfb_off, true, "kt");
    }
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_tma_bar, %r_tma_bars, %r_boff;".into());
    body.push("add.u32 %r_mma_bar, %r_mma_bars, %r_boff;".into());

    if !a_uses_tma {
        // Stage gathered (or non-TMA) A rows into SMEM core-matrix layout (`SwizzleMode::None`).
        body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));
        let a_src = if has_gather {
            TileRowSource::Gathered {
                base_row: "%r_arow",
                row_lim: "%r_gend",
                gather_ptr: "%rd_gath",
                m_src: "%r_M_src",
            }
        } else {
            TileRowSource::Direct {
                base_row: "%r_arow",
                row_lim: "%r_gend",
            }
        };
        emit_stage_rowmajor_tile_to_smem(
            &mut body,
            req.dtype,
            local_m,
            tile_k,
            plan.threads_per_block,
            "%r_sbase",
            0,
            "%rd_a",
            "%r_kbytes",
            "%r_koff",
            a_src,
            true,
            "BWGA",
        );
    }
    if !w_uses_tma {
        body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));
        let b_src = if is_gated {
            TileRowSource::SwigluHalves {
                base_out_col: "%r_bcol",
                ldo: "%r_ldo",
                warp_n: local_n,
            }
        } else {
            TileRowSource::Direct {
                base_row: "%r_bcol",
                row_lim: "%r_N",
            }
        };
        emit_stage_rowmajor_tile_to_smem(
            &mut body,
            req.dtype,
            local_n,
            tile_k,
            plan.threads_per_block,
            "%r_sbase",
            a_bytes,
            "%rd_wg",
            "%r_kbytes",
            "%r_koff",
            b_src,
            true,
            "BWGW",
        );
    }
    if !a_uses_tma || !w_uses_tma {
        body.push("cp.async.commit_group;".into());
        body.push("cp.async.wait_group 0;".into());
        body.push("fence.proxy.async.shared::cta;".into());
        if !w_uses_tma && cta_group == 2 {
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
        } else {
            body.push("bar.sync 0;".into());
        }
    }

    if w_uses_tma {
        body.push("@!%p_t0 bra L_WAIT_TMA;".into());
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            tile_k / 2
        } else {
            tile_k
        };
        body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {tma_k_step};"));
        emit_gmm_tma_atoms(
            &mut body,
            req.dtype,
            plan.swizzle,
            tile_k,
            local_m,
            local_n,
            a_uses_tma,
            "%r_sbase",
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%r_g",
            "%r_ldo",
            "%r_tma_bar",
            a_bytes,
            if is_gated { 2 } else { 0 },
            b_kn_swz,
        );
        body.push("L_WAIT_TMA:".into());
        if batched_nvfp4_scales {
            for ks in 0..k_subtiles {
                let sfa_ks = tile_n + ks * sub_sf_cols;
                let sfb_ks = sfa_ks + 4;
                emit_stage_scales(
                    &mut body,
                    ks * scale_vec,
                    scale_vec,
                    sfa_ks,
                    sfb_ks,
                    false,
                    &format!("bg_{ks}"),
                );
            }
            body.push("tcgen05.wait::st.sync.aligned;".into());
            body.push("tcgen05.fence::before_thread_sync;".into());
        }
        body.push("L_SPIN_TMA:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_tma_bar], %r_par;".into());
        body.push("@!%p_wait bra L_SPIN_TMA;".into());
        if batched_nvfp4_scales {
            if cta_group == 2 {
                body.push("barrier.cluster.arrive.release.aligned;".into());
                body.push("barrier.cluster.wait.acquire.aligned;".into());
            } else {
                body.push("bar.sync 0;".into());
            }
            body.push("tcgen05.fence::after_thread_sync;".into());
        } else if cta_group == 2 {
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
        }
    } else if batched_nvfp4_scales {
        for ks in 0..k_subtiles {
            let sfa_ks = tile_n + ks * sub_sf_cols;
            let sfb_ks = sfa_ks + 4;
            emit_stage_scales(
                &mut body,
                ks * scale_vec,
                scale_vec,
                sfa_ks,
                sfb_ks,
                false,
                &format!("bgn_{ks}"),
            );
        }
        body.push("tcgen05.wait::st.sync.aligned;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        if cta_group == 2 {
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
        } else {
            body.push("bar.sync 0;".into());
        }
        body.push("tcgen05.fence::after_thread_sync;".into());
    }

    body.push("and.pred %p_issue, %p_t0, %p_leader;".into());
    if per_subtile_scales && !batched_nvfp4_scales {
        for ks in 0..k_subtiles {
            emit_stage_scales(
                &mut body,
                ks * scale_vec,
                scale_vec,
                sfa_off,
                sfb_off,
                true,
                &format!("sg_{ks}"),
            );
            body.push(format!("@!%p_issue bra L_WAIT_SUB_{ks};"));
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let a_off = subtile_a(ks);
            let b_off = subtile_b(ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_w};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            body.push(format!(
                "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
            ));
            if cta_group == 2 {
                body.push("mov.u32 %r_mask, 3;".into());
                body.push("shl.b32 %r_mask, %r_mask, %r_rank;".into());
                body.push("cvt.u16.u32 %rh0, %r_mask;".into());
                body.push(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_sub_bar], %rh0;"
                        .into(),
                );
            } else {
                body.push(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_sub_bar];"
                        .into(),
                );
            }
            body.push(format!("L_WAIT_SUB_{ks}:"));
            body.push(format!("L_SPIN_SUB_{ks}:"));
            body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_sub_bar], %r_sub_par;".into());
            body.push(format!("@!%p_wait bra L_SPIN_SUB_{ks};"));
            body.push("xor.b32 %r_sub_par, %r_sub_par, 1;".into());
        }
    } else {
        body.push("@!%p_issue bra L_WAIT_MMA;".into());
        for ks in 0..k_subtiles {
            let ks_idesc = if is_block_scaled_tc && !batched_nvfp4_scales {
                let sf_id = (ks * scale_vec) & 0x3;
                idesc | (sf_id << 29) | (sf_id << 4)
            } else {
                idesc
            };
            body.push(format!("mov.u32 %r_idesc, {ks_idesc};"));
            let a_off = subtile_a(ks);
            let b_off = subtile_b(ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_w};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            if batched_nvfp4_scales {
                let sfa_ks = tile_n + ks * sub_sf_cols;
                let sfb_ks = sfa_ks + 4;
                body.push(format!("add.u32 %r_tmem_sfa, %r_tmem_cur, {sfa_ks};"));
                body.push(format!("add.u32 %r_tmem_sfb, %r_tmem_cur, {sfb_ks};"));
                body.push(format!(
                    "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
                ));
            } else if is_block_scaled_tc {
                body.push(format!(
                    "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
                ));
            } else {
                body.push(format!(
                    "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, %p_acc;"
                ));
            }
        }
        if cta_group == 2 {
            body.push("mov.u32 %r_mask, 3;".into());
            body.push("shl.b32 %r_mask, %r_mask, %r_rank;".into());
            body.push("cvt.u16.u32 %rh0, %r_mask;".into());
            body.push(
                "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_mma_bar], %rh0;"
                    .into(),
            );
        } else {
            body.push(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_mma_bar];"
                    .into(),
            );
        }
        body.push("L_WAIT_MMA:".into());
        body.push("L_SPIN_MMA:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_mma_bar], %r_par;".into());
        body.push("@!%p_wait bra L_SPIN_MMA;".into());
    }

    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("bra L_K_LOOP;".into());

    // TMEM epilogue with ragged `grow < gend` + `gcol < ldo`.
    body.push("L_EPILOGUE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem_cur, %r_wbase;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");

    if is_gated {
        let seg = local_n / 2;
        let chunks_8 = seg / 8;
        let has_tail_4 = (seg % 8) == 4;
        for p in 0..cta_group {
            let tmem_seg = p * local_n;
            let out_seg = p * seg;
            for ch in 0..chunks_8 {
                let seg_off = ch * 8;
                body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg_off));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];".into());
                body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg + seg_off));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                for c in 0..8u32 {
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off + c));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_GSW_{p}_{ch}_{c};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body, &format!("%f{c}"), &format!("%f{}", 8 + c),
                        "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                    );
                    emit_gated_pair_f32(
                        &mut body,
                        req.epilogue,
                        req.output_dtype,
                        &format!("%f{c}"),
                        &format!("%f{}", 8 + c),
                        "%f_ep_tmp",
                        spec.round_pre_act,
                        req.accurate,
                    );
                    emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", "%r_grow", "%r_gcol", "%r_ldo");
                    body.push(format!("L_GSW_{p}_{ch}_{c}:"));
                }
            }
            if has_tail_4 {
                let seg_off = chunks_8 * 8;
                body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg_off));
                body.push("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%f0,%f1,%f2,%f3}, [%r_tcol];".into());
                body.push(format!("add.u32 %r_tcol, %r_wbase, {};", tmem_seg + seg + seg_off));
                body.push("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%f8,%f9,%f10,%f11}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                for c in 0..4u32 {
                    body.push(format!("add.u32 %r_gcol, %r_dcol, {};", out_seg + seg_off + c));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                    body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_store bra L_GSWT_{p}_{c};"));
                    emit_apply_gated_input_scales_f32(
                        &mut body, &format!("%f{c}"), &format!("%f{}", 8 + c),
                        "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                    );
                    emit_gated_pair_f32(
                        &mut body,
                        req.epilogue,
                        req.output_dtype,
                        &format!("%f{c}"),
                        &format!("%f{}", 8 + c),
                        "%f_ep_tmp",
                        spec.round_pre_act,
                        req.accurate,
                    );
                    emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", "%r_grow", "%r_gcol", "%r_ldo");
                    body.push(format!("L_GSWT_{p}_{c}:"));
                }
            }
        }
    } else {
        let chunks_16 = tile_n / 16;
        let has_tail_8 = (tile_n % 16) == 8;
        for cc in 0..chunks_16 {
            let off = cc * 16;
            body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
            body.push("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            for c in 0..16u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_gcol, %r_dcol, {};", off + c));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_GEP_{cc}_{c};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body, &reg, req.epilogue, req.output_dtype, req.accurate,
                    bias_ptr, res_ptr, acc_in_ptr, "%r_grow", "%r_gcol", "%r_ldo",
                );
                emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", "%r_grow", "%r_gcol", "%r_ldo");
                body.push(format!("L_GEP_{cc}_{c}:"));
            }
        }
        if has_tail_8 {
            let off = chunks_16 * 16;
            body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
            body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            for c in 0..8u32 {
                let reg = format!("%f{c}");
                body.push(format!("add.u32 %r_gcol, %r_dcol, {};", off + c));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
                body.push(format!("@!%p_store bra L_GEPT_{c};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body, &reg, req.epilogue, req.output_dtype, req.accurate,
                    bias_ptr, res_ptr, acc_in_ptr, "%r_grow", "%r_gcol", "%r_ldo",
                );
                emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", "%r_grow", "%r_gcol", "%r_ldo");
                body.push(format!("L_GEPT_{c}:"));
            }
        }
    }

    // A later tile reuses these columns, and one without K steps has no barrier of its own.
    emit_tmem_barrier(&mut body, cta_group);
    if plan.tmem_turns == 2 {
        body.push("xor.b32 %r_turn, %r_turn, 1;".into());
    }
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {tile_stride};"));
    body.push("bra L_TILE_IN_GRP;".into());

    body.push("L_GRP_ADV:".into());
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push("L_GRP_NEXT:".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_GRP_LOOP;".into());

    body.push("L_PERSIST_DONE:".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("@!%p_w0 bra L_EXIT;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!(
        "tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem_base, {};",
        plan.tmem_columns
    ));
    body.push("L_EXIT:".into());
    emit_gmm_unrouted_tail_fill(
        &mut body,
        req,
        plan.active_ctas,
        0,
        plan.threads_per_block,
        res_ptr,
        acc_in_ptr,
    );
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_leader", "%p_issue", "%p_gdone", "%p_empty", "%p_tdone",
                "%p_row_ok", "%p_m_ok", "%p_kdone", "%p_wait", "%p_acc", "%p_wrap", "%p_col_ok",
                "%p_store", "%p_ps0", "%p_sig_zero", "%p_v", "%p_r_in", "%p_k_in", "%p_kb_ok",
                "%p_sfb_ok",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0", "%rh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_idesc", "%r_tmem_cur", "%r_sfa0", "%r_sfb0", "%r_sfb1", "%r_sfb2", "%r_sfb3",
                "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_tn",
                "%r_kt", "%r_tid", "%r_warp", "%r_cx", "%r_rank", "%r_peer", "%r_mask", "%r_smem",
                "%r_t16", "%r_tma_bars", "%r_mma_bars", "%r_taddr", "%r_tmem_base", "%r_tmem_sfa",
                "%r_tmem_sfb", "%r_sf_row", "%r_sf_col", "%r_lane", "%r_kblks", "%r_kblk",
                "%r_sb_acc", "%r_sb_k", "%r_sb_u", "%r_sub_bar", "%r_sub_par", "%r_g",
                "%r_gtile_base", "%r_gtile_end", "%r_my_tile", "%r_stage", "%r_par", "%r_turn",
                "%r_gstart", "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt",
                "%r_nt", "%r_arow", "%r_dcol", "%r_bcol", "%r_bcol_u", "%r_lrow", "%r_grow",
                "%r_tmp", "%r_kidx", "%r_sbase", "%r_bbase", "%r_boff", "%r_tma_bar", "%r_mma_bar",
                "%r_kcoord", "%r_koff", "%r_off", "%r_lr", "%r_lc", "%r_src_row", "%r_dst",
                "%r_remk", "%r_da", "%r_db", "%r_wbase", "%r_tcol", "%r_gcol", "%r_cvt", "%r_ps0",
                "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_w", "%rd_a", "%rd_w", "%rd_wg", "%rd_w_stride", "%rd_off",
                "%rd_sfa", "%rd_sfb_all", "%rd_sfb", "%rd_gath", "%rd_bias_all", "%rd_bias",
                "%rd_b_col_all", "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_smem",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", 16),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2",
                "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (cta_group == 2).then_some([2, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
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
) -> PtxKernel {
    let req = spec.req;
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let a_uses_tma = plan.uses_tma && !has_gather;
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = if a_uses_tma { a_bytes + b_bytes } else { b_bytes };
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let active_ctas = plan.active_ctas;
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);

    let (lbo_a, sbo_a) = swizzle_lbo_sbo(plan.swizzle);
    let desc_a_tma = encode_smem_matrix_desc(0, lbo_a, sbo_a, 0, plan.swizzle);
    let desc_w = if let Some(b_swz) = b_kn_swz {
        let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swz, tile_k);
        encode_smem_matrix_desc(0, b_lbo, b_sbo, 0, b_swz)
    } else {
        desc_a_tma
    };
    let desc_a = if a_uses_tma {
        desc_a_tma
    } else {
        encode_smem_matrix_desc(0, 128, 8 * row_bytes, 0, SwizzleMode::None)
    };
    let wk = req.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, tile_k);
    let b_kn_atom_bytes = b_kn_swz.map(|b_swz| {
        let b_seg_n = if is_gated { tile_n / 2 } else { tile_n };
        tma_atom_bytes(req.dtype, b_swz, b_seg_n)
    });
    let cwg_a_stride_bytes = if a_uses_tma { 64 * atom_bytes } else { 64 * row_bytes };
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
    body.push("mov.u64 %rd_tmap_w, tmap_w;".into());
    body.push("cvta.param.u64 %rd_tmap_w, %rd_tmap_w;".into());
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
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
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    if is_gated {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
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
    body.push(format!("add.u32 %r_tn, %r_N, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], 1;"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_threads};"
        ));
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());

    // Producer warpgroup: when ungathered, retire non-leader lanes immediately; when gathered,
    // all 128 producer lanes cooperatively stage gathered A into core-matrix SMEM under `bar.sync 2, 128`.
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"));
    if a_uses_tma {
        body.push("@!%p_t0 bra L_PROD_EXIT;".into());
    }
    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_epar, 0;".into());
    body.push("mov.u32 %r_total_k, 0;".into());

    body.push("L_PG_LOOP:".into());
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
    body.push("@%p_empty bra L_PG_NEXT;".into());
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());

    body.push("L_PT_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push("@%p_tdone bra L_PG_ADV;".into());
    body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
    emit_planar_snake_coords(&mut body, "%r_ltile", "%r_gtm", "%r_tn", plan.grid_block_n, "%r_mt", "%r_nt");
    body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_PK_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_PT_NEXT;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_fbar, %r_full_bars, %r_boff;".into());
    body.push("add.u32 %r_ebar, %r_empty_bars, %r_boff;".into());
    body.push(format!("setp.lt.u32 %p_pre, %r_total_k, {stages};"));
    if a_uses_tma {
        body.push("@%p_pre bra L_ISSUE_TMA;".into());
        body.push("L_SPIN_EMPTY:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_ebar], %r_epar;".into());
        body.push("@!%p_wait bra L_SPIN_EMPTY;".into());
        body.push("L_ISSUE_TMA:".into());
        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
        ));
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            tile_k / 2
        } else {
            tile_k
        };
        body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {tma_k_step};"));
        emit_gmm_tma_atoms(
            &mut body,
            req.dtype,
            plan.swizzle,
            tile_k,
            tile_m,
            tile_n,
            true,
            "%r_sbase",
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%r_g",
            "%r_ldo",
            "%r_fbar",
            a_bytes,
            if is_gated { 2 } else { 0 },
            b_kn_swz,
        );
    } else {
        // Only thread 0 polls recycled `%r_ebar`, then `bar.sync 2, 128` releases all 128 producer lanes.
        body.push("@%p_pre bra L_GATH_STAGE;".into());
        body.push("@!%p_t0 bra L_WAIT_PBAR;".into());
        body.push("L_SPIN_EMPTY:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_ebar], %r_epar;".into());
        body.push("@!%p_wait bra L_SPIN_EMPTY;".into());
        body.push("L_WAIT_PBAR:".into());
        body.push("bar.sync 2, 128;".into());
        body.push("L_GATH_STAGE:".into());
        body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
        body.push(format!("mul.lo.u32 %r_koff, %r_kidx, {row_bytes};"));
        emit_stage_rowmajor_tile_to_smem(
            &mut body,
            req.dtype,
            tile_m,
            tile_k,
            128,
            "%r_sbase",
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
            true,
            "HGA",
        );
        body.push("cp.async.commit_group;".into());
        body.push("cp.async.wait_group 0;".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 2, 128;".into());
        body.push("@!%p_t0 bra L_PK_ADV;".into());
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
        ));
        let tma_k_step = if req.dtype.is_block_scaled_fp4() {
            tile_k / 2
        } else {
            tile_k
        };
        body.push(format!("mul.lo.u32 %r_kcoord, %r_kidx, {tma_k_step};"));
        emit_gmm_tma_atoms(
            &mut body,
            req.dtype,
            plan.swizzle,
            tile_k,
            tile_m,
            tile_n,
            false,
            "%r_sbase",
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%r_g",
            "%r_ldo",
            "%r_fbar",
            a_bytes,
            if is_gated { 2 } else { 0 },
            b_kn_swz,
        );
        body.push("L_PK_ADV:".into());
    }
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("setp.ge.u32 %p_not_pre, %r_total_k, {stages};"));
    body.push("and.pred %p_flip, %p_wrap, %p_not_pre;".into());
    body.push("@%p_flip xor.b32 %r_epar, %r_epar, 1;".into());
    body.push("add.u32 %r_total_k, %r_total_k, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_PK_LOOP;".into());

    body.push("L_PT_NEXT:".into());
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
    body.push("bra L_PT_LOOP;".into());
    body.push("L_PG_ADV:".into());
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push("L_PG_NEXT:".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_PG_LOOP;".into());
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    // Consumer warpgroup(s): walk identical `(g, tile)` sequence, consume SMEM stages via WGMMA.
    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride_bytes};"));
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());

    let acc_tuple: String = (0..n_acc_regs).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
    let wgmma_inst = format_hopper_wgmma_ss_inst_major(
        req.dtype,
        tile_n,
        wk,
        &acc_tuple,
        "%rd_da",
        "%rd_db",
        b_kn_swz.is_some(),
    );

    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_fpar, 0;".into());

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
    if req.epilogue.has_bias() {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }
    if spec.epilogue_scales.has_b_column_scales {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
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
    }

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_CK_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_CONS_EP;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_fbar, %r_full_bars, %r_boff;".into());
    body.push("add.u32 %r_ebar, %r_empty_bars, %r_boff;".into());
    body.push("L_SPIN_FULL:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_fbar], %r_fpar;".into());
    body.push("@!%p_wait bra L_SPIN_FULL;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push("wgmma.fence.sync.aligned;".into());
    for ks in 0..k_subtiles {
        let a_off = if a_uses_tma {
            tma_atom_subtile_offset(tile_m, atom_bytes, k_sub_stride_bytes, ks)
        } else {
            ks * (k_sub_stride_bytes / 16) * 128
        };
        let b_off = a_bytes
            + if let Some(b_ab) = b_kn_atom_bytes {
                ks * wk * b_ab
            } else {
                tma_atom_subtile_offset(tile_n, atom_bytes, k_sub_stride_bytes, ks)
            };
        body.push("add.u32 %r_da, %r_sbase, %r_cwg_a;".into());
        if a_off > 0 {
            body.push(format!("add.u32 %r_da, %r_da, {a_off};"));
        }
        body.push("shr.u32 %r_da, %r_da, 4;".into());
        body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_da, %r_da;".into());
        body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
        body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
        body.push("shr.u32 %r_db, %r_db, 4;".into());
        body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_db, %r_db;".into());
        body.push(format!("or.b64 %rd_db, %rd_db, {desc_w};"));
        body.push(wgmma_inst.clone());
    }
    body.push("wgmma.commit_group.sync.aligned;".into());
    body.push("wgmma.wait_group.sync.aligned 0;".into());
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_ebar];".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_fpar, %r_fpar, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_CK_LOOP;".into());

    // Hopper Table 139 epilogue with ragged `row < gend && col < ldo`.
    body.push("L_CONS_EP:".into());
    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_gend;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_gend;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");
    let eff_groups = if is_gated { n_groups / 2 } else { n_groups };
    for g in 0..eff_groups {
        let br = g * 4;
        if is_gated {
            let ub = (g + eff_groups) * 4;
            for (rreg, rok, gi, ui, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", br, ub, g * 8, format!("L_HSW0_{g}")),
                ("%r_gr0", "%p_r0_ok", br + 1, ub + 1, g * 8 + 1, format!("L_HSW1_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 2, ub + 2, g * 8, format!("L_HSW2_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 3, ub + 3, g * 8 + 1, format!("L_HSW3_{g}")),
            ] {
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                emit_apply_gated_input_scales_f32(
                    &mut body, &format!("%f{gi}"), &format!("%f{ui}"),
                    "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                );
                emit_gated_pair_f32(
                    &mut body,
                    req.epilogue,
                    req.output_dtype,
                    &format!("%f{gi}"),
                    &format!("%f{ui}"),
                    "%f_ep_tmp",
                    spec.round_pre_act,
                    req.accurate,
                );
                emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
                body.push(format!("{tag}:"));
            }
        } else {
            for (rreg, rok, ri, coff, tag) in [
                ("%r_gr0", "%p_r0_ok", br, g * 8, format!("L_HE0_{g}")),
                ("%r_gr0", "%p_r0_ok", br + 1, g * 8 + 1, format!("L_HE1_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 2, g * 8, format!("L_HE2_{g}")),
                ("%r_gr1", "%p_r1_ok", br + 3, g * 8 + 1, format!("L_HE3_{g}")),
            ] {
                let reg = format!("%f{ri}");
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_N;".into());
                body.push(format!("and.pred %p_store, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_store bra {tag};"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                emit_epilogue_elem_f32(
                    &mut body, &reg, req.epilogue, req.output_dtype, req.accurate,
                    bias_ptr, res_ptr, acc_in_ptr, rreg, "%r_gcol", "%r_ldo",
                );
                emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
                body.push(format!("{tag}:"));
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
    );
    if req.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_prod", "%p_gdone", "%p_empty", "%p_tdone", "%p_kdone", "%p_pre",
                "%p_wait", "%p_wrap", "%p_not_pre", "%p_flip", "%p_r0_ok", "%p_r1_ok", "%p_col_ok",
                "%p_store", "%p_ps0", "%p_sig_zero", "%p_v", "%p_r_in", "%p_k_in",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_tn",
                "%r_kt", "%r_tid", "%r_wg", "%r_cwg", "%r_cwg_a", "%r_cx", "%r_smem", "%r_t16",
                "%r_full_bars", "%r_empty_bars", "%r_g", "%r_gtile_base", "%r_gtile_end",
                "%r_my_tile", "%r_stage", "%r_epar", "%r_fpar", "%r_total_k", "%r_gstart",
                "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt", "%r_nt",
                "%r_arow", "%r_bcol", "%r_bcol_u", "%r_kidx", "%r_boff", "%r_fbar", "%r_ebar",
                "%r_sbase", "%r_bbase", "%r_kcoord", "%r_koff", "%r_off", "%r_lr", "%r_lc",
                "%r_src_row", "%r_dst", "%r_remk", "%r_da", "%r_db", "%r_twg", "%r_w4", "%r_ln",
                "%r_grp", "%r_lquad", "%r_pr", "%r_gr0", "%r_gr1", "%r_gc0", "%r_gcol", "%r_cvt",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_w", "%rd_a", "%rd_off", "%rd_gath", "%rd_bias_all",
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
        body: body.into(),
    }
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` MoE grouped GEMM (`gmm`), supporting 3D TMA
/// `W` (and 2D TMA ungathered `A`) on `sm_120a` and dual-path `cp.async.cg`/scalar everywhere.
fn build_gmm_mma_sync(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    uses_tma: bool,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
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
    let fast_u32_scales = matches!(req.dtype, MmaDType::NvFp4);
    let a_uses_tma = uses_tma && !has_gather;
    let w_uses_tma = uses_tma;
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(tile_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes_w = if w_uses_tma {
        tma_atom_bytes(req.dtype, plan.swizzle, tile_k)
    } else {
        row_bytes
    };
    let atom_bytes_a = if a_uses_tma { atom_bytes_w } else { row_bytes };
    let swiz_mask_w = if w_uses_tma { plan.swizzle.tma_xor_mask() } else { 0 };
    let swiz_mask_a = if a_uses_tma { swiz_mask_w } else { 0 };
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
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    if is_block_scaled_in {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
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
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    if is_gated {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }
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
        body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_kbytes;".into());
    }
    if !w_uses_tma {
        body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_kbytes;".into());
    }
    body.push(format!("add.u32 %r_tn, %r_N, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push(format!("add.u32 %r_bars, %r_smem, {bar_off};"));
    if w_uses_tma {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {}], 1;", s * 8));
        }
        body.push("L_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }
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
    body.push(format!("div.u32 %r_gtm, %r_gtm, {tile_m};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
    if !w_uses_tma {
        body.push("cvt.u64.u32 %rd_ep_off, %r_g;".into());
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
        body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
    }
    if req.epilogue.has_bias() {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
    }
    if spec.epilogue_scales.has_b_column_scales {
        body.push("mul.wide.u32 %rd_ep_off, %r_g, %r_N;".into());
        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
        body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
    }
    if is_block_scaled_in {
        body.push(format!("shr.u32 %r_kblks, %r_K, {blk_shift};"));
        if spec.input_tiled_scales {
            body.push("add.u32 %r_tmp, %r_N, 127;".into());
            body.push("shr.u32 %r_tmp, %r_tmp, 7;".into());
            body.push("add.u32 %r_sb_k, %r_kblks, 3;".into());
            body.push("shr.u32 %r_sb_k, %r_sb_k, 2;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_tmp, %r_sb_k;".into());
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 9;".into());
        } else {
            body.push("mul.wide.u32 %rd_ep_off, %r_N, %r_kblks;".into());
        }
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_g;".into());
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
    emit_pipelined_mma_sync_k_loop(
        &mut body,
        stages,
        !a_uses_tma || !w_uses_tma,
        w_uses_tma,
        "%r_bars",
        stage_stride,
        "%r_kt",
        "GM",
        |body, pk, psbase, pbar, itag| {
            if !a_uses_tma || !w_uses_tma {
                body.push(format!("mul.lo.u32 %r_koff, {pk}, {row_bytes};"));
            }
            if !a_uses_tma {
                let a_row_src = if has_gather {
                    TileRowSource::Gathered {
                        base_row: "%r_arow",
                        row_lim: "%r_gend",
                        gather_ptr: "%rd_gath",
                        m_src: "%r_M_src",
                    }
                } else {
                    TileRowSource::Direct {
                        base_row: "%r_arow",
                        row_lim: "%r_gend",
                    }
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
                    a_row_src,
                    false,
                    &format!("GA_{itag}"),
                );
            }
            if !w_uses_tma {
                let b_row_src = if is_gated {
                    TileRowSource::SwigluHalves {
                        base_out_col: "%r_bcol",
                        ldo: "%r_ldo",
                        warp_n,
                    }
                } else {
                    TileRowSource::Direct {
                        base_row: "%r_bcol",
                        row_lim: "%r_N",
                    }
                };
                if spec.b_kn {
                    body.push(format!("mul.lo.u32 %r_kcoord, {pk}, {tile_k};"));
                    emit_stage_kn_b_tile_to_smem(
                        body,
                        req.dtype,
                        tile_n,
                        tile_k,
                        threads_per_block,
                        psbase,
                        a_bytes,
                        "%rd_wg",
                        "%r_N",
                        "%r_K",
                        "%r_kcoord",
                        b_row_src,
                        false,
                        &format!("GB_{itag}"),
                    );
                } else {
                    emit_stage_rowmajor_tile_to_smem(
                        body,
                        req.dtype,
                        tile_n,
                        tile_k,
                        threads_per_block,
                        psbase,
                        a_bytes,
                        "%rd_wg",
                        "%r_kbytes",
                        "%r_koff",
                        b_row_src,
                        false,
                        &format!("GB_{itag}"),
                    );
                }
            }
            if !a_uses_tma || !w_uses_tma {
                body.push("cp.async.commit_group;".into());
            }
            if w_uses_tma {
                body.push(format!("@!%p_t0 bra L_SKIP_GTMA_{itag};"));
                body.push(format!(
                    "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{pbar}], {tx_bytes};"
                ));
                let tma_k_step = if req.dtype.is_block_scaled_fp4() {
                    tile_k / 2
                } else {
                    tile_k
                };
                body.push(format!("mul.lo.u32 %r_kcoord, {pk}, {tma_k_step};"));
                emit_gmm_tma_atoms(
                    body,
                    req.dtype,
                    plan.swizzle,
                    tile_k,
                    tile_m,
                    tile_n,
                    a_uses_tma,
                    psbase,
                    "%r_bbase",
                    "%r_kcoord",
                    "%r_arow",
                    "%r_bcol",
                    "%r_g",
                    "%r_ldo",
                    pbar,
                    a_bytes,
                    if is_gated { 4 } else { 0 },
                    None,
                );
                body.push(format!("L_SKIP_GTMA_{itag}:"));
            }
        },
        |body, kidx, sbase| {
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
                let b_atom_off = a_bytes + b_atom_idx * b_swz_atom_bytes;
                for mi in 0..m_atoms {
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
                            "%r_sfa",
                            &format!("gsa_{ks}_{mi}"),
                        );
                    }
                    let a_in = mi * 16 * atom_bytes_a + a_sub;
                    body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
                    if a_in > 0 {
                        body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in};"));
                    }
                    if swiz_mask_a > 0 {
                        body.push(format!("div.u32 %r_swz_r, %r_aaddr, {atom_bytes_a};"));
                        body.push(format!("and.b32 %r_swz_r, %r_swz_r, {swiz_mask_a};"));
                        body.push("shl.b32 %r_swz_r, %r_swz_r, 4;".into());
                        body.push("xor.b32 %r_aaddr, %r_aaddr, %r_swz_r;".into());
                    }
                    if a_atom_off > 0 {
                        body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                    }
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {sbase};"));
                    body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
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
                                spec.input_tiled_scales,
                                unit_byte,
                                "%r_sfb",
                                &format!("gsb_{ks}_{mi}_{ni}"),
                            );
                        }
                        let b_in = ni * 8 * atom_bytes_w + b_sub;
                        body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                        if b_in > 0 {
                            body.push(format!("add.u32 %r_baddr, %r_baddr, {b_in};"));
                        }
                        if swiz_mask_w > 0 {
                            body.push(format!("div.u32 %r_swz_r, %r_baddr, {atom_bytes_w};"));
                            body.push(format!("and.b32 %r_swz_r, %r_swz_r, {swiz_mask_w};"));
                            body.push("shl.b32 %r_swz_r, %r_swz_r, 4;".into());
                            body.push("xor.b32 %r_baddr, %r_baddr, %r_swz_r;".into());
                        }
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {b_atom_off};"));
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {sbase};"));
                        body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                        let fb = (mi * n_atoms + ni) * 4;
                        let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                        if is_mxfp8 {
                            let dt = req.dtype.ptx_elem();
                            body.push(format!(
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{dt}.{dt}.f32.ue8m0 {d_reg}, {{%r_fa0,%r_fa1,%r_fa2,%r_fa3}}, {{%r_fb0,%r_fb1}}, {d_reg}, %r_sfa, {{0, 0}}, %r_sfb, {{0, 0}};"
                            ));
                        } else {
                            body.push(req.dtype.mma_sync_instruction(
                                &d_reg,
                                "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                                "{%r_fb0,%r_fb1}",
                                &d_reg,
                                "%r_sfa",
                                "%r_sfb",
                            ));
                        }
                    }
                }
            }
        },
    );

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
        for ni in 0..eff_atoms {
            let fb = (mi * n_atoms + ni) * 4;
            if is_gated {
                let ub = (mi * n_atoms + ni + eff_atoms) * 4;
                for (rreg, rok, gi, ui, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", fb, ub, ni * 8, format!("L_GSW0_{mi}_{ni}")),
                    ("%r_gr0", "%p_r0_ok", fb + 1, ub + 1, ni * 8 + 1, format!("L_GSW1_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 2, ub + 2, ni * 8, format!("L_GSW2_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 3, ub + 3, ni * 8 + 1, format!("L_GSW3_{mi}_{ni}")),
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
                    emit_gated_pair_f32(
                    &mut body,
                    req.epilogue,
                    req.output_dtype,
                    &format!("%f{gi}"),
                    &format!("%f{ui}"),
                    "%f_ep_tmp",
                    spec.round_pre_act,
                    req.accurate,
                );
                    emit_epilogue_store_f32(&mut body, "%f_ep_tmp", req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
                    body.push(format!("{tag}:"));
                }
            } else {
                for (rreg, rok, ri, coff, tag) in [
                    ("%r_gr0", "%p_r0_ok", fb, ni * 8, format!("L_GE0_{mi}_{ni}")),
                    ("%r_gr0", "%p_r0_ok", fb + 1, ni * 8 + 1, format!("L_GE1_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 2, ni * 8, format!("L_GE2_{mi}_{ni}")),
                    ("%r_gr1", "%p_r1_ok", fb + 3, ni * 8 + 1, format!("L_GE3_{mi}_{ni}")),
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
                    emit_epilogue_elem_f32(
                        &mut body, &reg, req.epilogue, req.output_dtype, req.accurate,
                        bias_ptr, res_ptr, acc_in_ptr, rreg, "%r_gcol", "%r_ldo",
                    );
                    emit_epilogue_store_f32(&mut body, &reg, req.output_dtype, "%rd_out", rreg, "%r_gcol", "%r_ldo");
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

    body.push("L_EXIT:".into());
    emit_gmm_unrouted_tail_fill(
        &mut body,
        req,
        active_ctas,
        0,
        threads_per_block,
        res_ptr,
        acc_in_ptr,
    );
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_gdone", "%p_empty", "%p_tdone", "%p_kdone", "%p_wait", "%p_wrap",
                "%p_pref", "%p_v", "%p_r_in", "%p_k_in", "%p_r0_ok", "%p_r1_ok", "%p_col_ok",
                "%p_store", "%p_sig_zero", "%p_ps0", "%p_kb_ok", "%p_sfa_ok",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb",
                "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes", "%r_tn",
                "%r_kt", "%r_tid", "%r_cx", "%r_smem", "%r_t16", "%r_bars", "%r_w", "%r_wmi",
                "%r_wni", "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb", "%r_g",
                "%r_gtile_base", "%r_gtile_end", "%r_my_tile", "%r_stage", "%r_par", "%r_pstage",
                "%r_pk", "%r_plim", "%r_psbase", "%r_pbar", "%r_gstart",
                "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles", "%r_ltile", "%r_mt", "%r_nt",
                "%r_arow", "%r_bcol", "%r_bcol_u", "%r_bcol_g1", "%r_bcol_u1", "%r_kidx",
                "%r_sbase", "%r_bbase", "%r_boff", "%r_fbar", "%r_kcoord", "%r_koff", "%r_off",
                "%r_lr", "%r_lc", "%r_src_row", "%r_dst", "%r_remk", "%r_aaddr", "%r_baddr",
                "%r_swz_r", "%r_ln", "%r_grp", "%r_lquad", "%r_pr", "%r_a_lane_hi", "%r_rbase",
                "%r_cbase_tile", "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol", "%r_cvt", "%r_kblks",
                "%r_kblk", "%r_sb_acc", "%r_sb_k", "%r_sb_u", "%r_tmp", "%r_ps0", "%r_ps1",
                "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_w", "%rd_a", "%rd_w", "%rd_wg", "%rd_off", "%rd_sfa",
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

/// Emits ragged MoE forward / input-gradient grouped GEMM (`emit_grouped_gmm_ptx`):
/// `Y[t, n] = sum_k A[row_of(t), k] * W[g(t), n, k]` across `G` experts given `group_offsets[G+1]`,
/// optional zero-copy `gather_indices[M_total]` (`GatheredRows`), arbitrary ragged token counts,
/// and fused epilogues (`SwiGLU`/`GeGLU`/bias/residual/activations) across `sm_80`..`sm_120a`.
pub fn emit_grouped_gmm_ptx(spec: GroupedGemmSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_grouped_gmm_ptx_with_facts(spec, facts)
}

/// Emits a Stage 4 MoE ragged grouped GEMM (`gmm`) kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_grouped_gmm_ptx_with_facts(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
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
    if (spec.b_kn && is_block_scaled_in)
        || (spec.input_tiled_scales && !is_block_scaled_in)
        || !validate_gemm_round_pre_act(spec.req.epilogue, spec.req.output_dtype, spec.round_pre_act)
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let (plan, b_kn_swz) = derive_gemm_plan_for_layout(spec.req, facts, spec.b_kn)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let uses_tma = if spec.b_kn {
        b_kn_swz.is_some()
    } else {
        plan.uses_tma
    };
    let uses_tcgen05 = matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && (uses_tma || req.dtype.is_block_scaled_fp4());
    let exec_family = if uses_tcgen05 {
        NvidiaIsaFamily::BlackwellTcgen05Tmem
    } else if !uses_tma {
        NvidiaIsaFamily::AmpereAdaMmaSync
    } else {
        plan.family
    };
    let isa_plan = legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, uses_tma)?;

    let bs_tag = if is_block_scaled_in {
        format!("_{}", req.scale_mode.tag())
    } else {
        String::new()
    };
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let kernel_name = format!(
        "rime_gmm_{}_{}_{}_{}{}{}{}{}{}{}{}_{}x{}x{}_{}",
        req.dtype.ptx_elem(),
        req.output_dtype.tag(),
        req.epilogue.tag(),
        if has_gather { "gath" } else { "seq" },
        bs_tag,
        if spec.input_tiled_scales { "_its" } else { "" },
        if plan.uses_cta_group_2 { "_cg2" } else { "" },
        if spec.b_kn { "_kn" } else { "" },
        if spec.round_pre_act { "_rpa" } else { "" },
        sc_tag,
        if req.uses_pdl { "_pdl" } else { "" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        arch,
    );

    let (params, formal_abi) = build_gmm_abi_and_params(spec, plan, uses_tma, b_kn_swz)?;
    let kernel = match exec_family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_gmm_blackwell(spec, plan, b_kn_swz, kernel_name, params)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            build_gmm_hopper(spec, plan, b_kn_swz, kernel_name, params)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            build_gmm_mma_sync(spec, plan, uses_tma, kernel_name, params)
        }
    };
    certify_kernel(spec.target_sm, isa_plan, plan.tmem_columns, kernel, formal_abi)
}

/// Emits cooperative on-the-fly transpose staging of `dY^T[tile_m, tile_k]` and `X^T[tile_n, tile_k]`
/// into either core-matrix SMEM (`core_matrix_layout = true`, for Blackwell `tcgen05` & Hopper
/// `wgmma`) or flat row-major SMEM (`core_matrix_layout = false`, for Ampere/Ada/SM120 `ldmatrix`).
#[allow(clippy::too_many_arguments)]
fn emit_tgmm_transpose_stage(
    body: &mut Vec<String>,
    elem_bytes: u32,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    a_bytes: u32,
    row_bytes: u32,
    threads_per_block: u32,
    has_gather: bool,
    core_matrix_layout: bool,
    dy_base_reg: &str,
    x_base_reg: &str,
) {
    let a_elems = tile_m * tile_k;
    let b_elems = tile_n * tile_k;
    for (total_el, tile_cols, base_c_reg, lim_c_reg, gptr, s_off, use_gath, pfx) in [
        (a_elems, tile_m, dy_base_reg, "%r_N", "%rd_dy", 0u32, false, "DY"),
        (b_elems, tile_n, x_base_reg, "%r_K", "%rd_x", a_bytes, has_gather, "X"),
    ] {
        body.push("mov.u32 %r_el, %r_tid;".into());
        body.push(format!("L_LD_{pfx}:"));
        body.push(format!("setp.ge.u32 %p_v, %r_el, {total_el};"));
        body.push(format!("@%p_v bra L_LDE_{pfx};"));
        // Coalesced global reads: neighboring lanes walk contiguous columns (`%r_lr`) within the
        // same token row (`%r_lt`), sharing 1 cache line + 1 broadcast `gather[gt]` per warp.
        body.push(format!("div.u32 %r_lt, %r_el, {tile_cols};"));
        body.push(format!("rem.u32 %r_lr, %r_el, {tile_cols};"));
        body.push(format!("add.u32 %r_gc, {base_c_reg}, %r_lr;"));
        body.push("add.u32 %r_gt, %r_t, %r_lt;".into());
        body.push(format!("setp.lt.u32 %p_r_in, %r_gc, {lim_c_reg};"));
        body.push("setp.lt.u32 %p_k_in, %r_gt, %r_send;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("mov.u32 %r_val, 0;".into());
        body.push("mov.u16 %uh0, 0;".into());
        body.push(format!("@!%p_r_in bra L_ST_{pfx};"));
        if use_gath {
            body.push("mul.wide.u32 %rd_ep_off, %r_gt, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
            body.push("ld.global.u32 %r_gt, [%rd_ep_ptr];".into());
            body.push("setp.lt.u32 %p_k_in, %r_gt, 0x80000000;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push("setp.lt.u32 %p_k_in, %r_gt, %r_M_src;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push(format!("@!%p_r_in bra L_ST_{pfx};"));
        }
        body.push(format!("mul.wide.u32 %rd_ep_off, %r_gt, {lim_c_reg};"));
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_gc;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        if elem_bytes > 1 {
            body.push(format!("mul.lo.u64 %rd_ep_off, %rd_ep_off, {elem_bytes};"));
        }
        body.push(format!("add.u64 %rd_ep_ptr, {gptr}, %rd_ep_off;"));
        match elem_bytes {
            4 => body.push("ld.global.u32 %r_val, [%rd_ep_ptr];".into()),
            2 => body.push("ld.global.u16 %uh0, [%rd_ep_ptr];".into()),
            _ => body.push("ld.global.u8 %r_val, [%rd_ep_ptr];".into()),
        }
        body.push(format!("L_ST_{pfx}:"));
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
            body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
            if s_off > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {s_off};"));
            }
        } else {
            body.push(format!("mad.lo.u32 %r_soff, %r_lr, {tile_k}, %r_lt;"));
            if elem_bytes > 1 {
                body.push(format!("mul.lo.u32 %r_soff, %r_soff, {elem_bytes};"));
            }
            body.push(format!("add.u32 %r_dst, %r_sbase, {s_off};"));
            body.push("add.u32 %r_dst, %r_dst, %r_soff;".into());
        }
        match elem_bytes {
            4 => body.push("st.shared.u32 [%r_dst], %r_val;".into()),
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

/// Emits shared `tgmm` group/split/tile range setup (`%r_g, %r_sp, %r_nbase, %r_kbase, %r_sstart, %r_send`).
/// When `align_split_to > 1` (power-of-two `tile_k` for block-scaled `tgmm`), walks absolute
/// K tiles `[floor(gstart / tile_k) * tile_k, ceil(gend / tile_k) * tile_k)` (keeping empty
/// groups empty), splits whole tiles across `splits`, and computes scale-block bounds
/// `[%r_kb_lo, %r_kb_hi)` so out-of-group scale blocks substitute the unit byte.
fn emit_tgmm_tile_header(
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
        let mask = !(align_split_to - 1);
        body.push("setp.lt.u32 %p_k_in, %r_gstart, %r_gend;".into());
        body.push(format!("and.b32 %r_glen, %r_gstart, 0x{mask:08X};"));
        body.push(format!("add.u32 %r_sp_sz, %r_gend, {};", align_split_to - 1));
        body.push(format!("and.b32 %r_sp_sz, %r_sp_sz, 0x{mask:08X};"));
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
        body.push("add.u64 %rd_ep_ptr, %rd_dw_g, %rd_ep_off;".into());
        body.push(format!("red.global.add.f32 [%rd_ep_ptr], {reg};"));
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
    uses_tma: bool,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredSteps);
    let is_mxfp8 = matches!(req.scale_mode, GemmScaleMode::BlockScaledMxFp8);
    let is_block_scaled_in = matches!(
        req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let is_block_scaled_tc = req.dtype.is_block_scaled_fp4() || is_mxfp8;
    let splits = plan.splits.max(1);
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let cta_mod = if cta_group == 2 {
        "cta_group::2"
    } else {
        "cta_group::1"
    };
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let local_m = tile_m / cta_group;
    let local_n = tile_n / cta_group;
    let a_bytes = req.dtype.checked_tile_bytes(local_m * tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(local_n * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let tma_bars = stage_stride * stages;
    let mma_bars = if uses_tma { tma_bars + stages * 8 } else { tma_bars };
    let tmem_addr_off = mma_bars + stages * 8;
    let sub_bar_off = tmem_addr_off + 8;
    let single_tmem_cols = plan.tmem_columns / plan.tmem_turns.max(1);
    let tile_stride = (plan.active_ctas / cta_group).max(1);
    let elem_bytes = match req.dtype {
        MmaDType::Tf32 => 4u32,
        MmaDType::Bf16 | MmaDType::F16 => 2u32,
        _ => 1u32,
    };
    let out_eb = req.output_dtype.element_bytes();
    let idesc = if is_block_scaled_tc {
        encode_tcgen05_idesc_scaled(req.dtype, tile_m, tile_n, false, false)
    } else {
        encode_tcgen05_idesc(req.dtype, tile_m, tile_n)
    };
    let (lbo_tma, sbo_tma) = swizzle_lbo_sbo(plan.swizzle);
    let desc_tile = if uses_tma {
        encode_tcgen05_smem_desc(0, lbo_tma, sbo_tma, 0, plan.swizzle)
    } else {
        encode_tcgen05_smem_desc(0, 128, 8 * row_bytes, 0, SwizzleMode::None)
    };
    let k_unit = req.dtype.tcgen05_k();
    let k_subtiles = (tile_k / k_unit).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(k_unit).unwrap_or(16);
    let atom_bytes = tma_atom_bytes(req.dtype, plan.swizzle, tile_k);
    let tc_kind = if is_mxfp8 {
        "kind::mxf8f6f4.block_scale.scale_vec::1X"
    } else {
        req.dtype.tcgen05_kind()
    };
    let sfb_chunks = tcgen05_sfb_panel_chunks(tile_n);
    let sub_sf_cols = 4 + 4 * sfb_chunks;
    let per_subtile_scales =
        is_block_scaled_in && matches!(req.dtype, MmaDType::NvFp4) && k_subtiles > 1;
    let batched_nvfp4_scales = per_subtile_scales
        && k_subtiles * sub_sf_cols <= single_tmem_cols.saturating_sub(tile_n);
    let (blk_shift, blk_size, scale_vec) = if matches!(req.dtype, MmaDType::NvFp4) {
        (4u32, 16u32, 4u32)
    } else if matches!(req.dtype, MmaDType::MxFp4) {
        (5u32, 32u32, 2u32)
    } else {
        (5u32, 32u32, 1u32)
    };
    let subtile_off = |rows: u32, ks: u32| -> u32 {
        if uses_tma {
            tma_atom_subtile_offset(rows, atom_bytes, k_sub_stride_bytes, ks)
        } else {
            ks * (k_sub_stride_bytes / 16) * 128
        }
    };

    let mut body = Vec::with_capacity(520);
    body.push("// Stage 4 Blackwell tcgen05 + double-TMEM split-K grouped weight gradient (tgmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
        body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
        body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    } else {
        body.push("ld.param.u64 %rd_dy, [p_dy];".into());
        body.push("cvta.to.global.u64 %rd_dy, %rd_dy;".into());
        body.push("ld.param.u64 %rd_x, [p_x];".into());
        body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    }
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    if is_block_scaled_in {
        body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
        body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
        body.push("ld.param.u64 %rd_sfb, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb, %rd_sfb;".into());
    }
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    if is_block_scaled_in && !uses_tma {
        if req.dtype.is_block_scaled_fp4() {
            body.push("shr.u32 %r_kbytes, %r_M_tok, 1;".into());
        } else {
            body.push("mov.u32 %r_kbytes, %r_M_tok;".into());
        }
    }

    body.push("mul.wide.u32 %rd_dw_stride, %r_N, %r_K;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_dw_stride, %rd_dw_stride, {out_eb};"));
    }
    body.push(format!("add.u32 %r_tm, %r_N, {};", tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {tile_m};"));
    body.push(format!("add.u32 %r_tn, %r_K, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push("mul.lo.u32 %r_tiles_per_g, %r_tm, %r_tn;".into());
    body.push(format!("mul.lo.u32 %r_tiles_per_sg, %r_tiles_per_g, {splits};"));
    body.push("mul.lo.u32 %r_total_tiles, %r_tiles_per_sg, %r_G;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    if uses_tma {
        body.push(format!("add.u32 %r_tma_bars, %r_smem, {tma_bars};"));
    }
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {tmem_addr_off};"));
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push(format!("add.u32 %r_sub_bar, %r_smem, {sub_bar_off};"));
    }
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    if cta_group == 2 {
        body.push("mov.u32 %r_rank, %cluster_ctarank;".into());
        body.push("and.b32 %r_peer, %r_rank, 1;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
    } else {
        body.push("mov.u32 %r_rank, 0;".into());
        body.push("mov.u32 %r_peer, 0;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
    }

    body.push("@!%p_w0 bra L_ALLOC_DONE;".into());
    body.push(format!(
        "tcgen05.alloc.{cta_mod}.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push(format!(
        "tcgen05.relinquish_alloc_permit.{cta_mod}.sync.aligned;"
    ));
    body.push("L_ALLOC_DONE:".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        if uses_tma {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {}], 1;", s * 8));
        }
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {}], 1;", s * 8));
    }
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push("mbarrier.init.shared::cta.b64 [%r_sub_bar], 1;".into());
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    if cta_group == 2 {
        body.push("fence.mbarrier_init.release.cluster;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());

    if cta_group == 2 {
        body.push("shr.u32 %r_tile_idx, %r_cx, 1;".into());
    } else {
        body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    }
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    if per_subtile_scales && !batched_nvfp4_scales {
        body.push("mov.u32 %r_sub_par, 0;".into());
    }
    body.push("L_TILE_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_PERSIST_DONE;".into());
    emit_tgmm_tile_header(
        &mut body,
        tile_m,
        tile_n,
        splits,
        if is_block_scaled_in { tile_k } else { 1 },
        if is_block_scaled_in { blk_shift } else { 0 },
    );
    if cta_group == 2 {
        body.push(format!("mad.lo.u32 %r_my_nbase, %r_peer, {local_m}, %r_nbase;"));
        body.push(format!("mad.lo.u32 %r_my_kbase, %r_peer, {local_n}, %r_kbase;"));
    } else {
        body.push("mov.u32 %r_my_nbase, %r_nbase;".into());
        body.push("mov.u32 %r_my_kbase, %r_kbase;".into());
    }

    if plan.tmem_turns == 2 {
        body.push(format!(
            "mad.lo.u32 %r_tmem_cur, %r_turn, {single_tmem_cols}, %r_tmem_base;"
        ));
    } else {
        body.push("mov.u32 %r_tmem_cur, %r_tmem_base;".into());
    }
    emit_tcgen05_local_row_map(&mut body, local_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_my_nbase, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_N;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());

    let sfa_off = tile_n;
    let sfb_off = tile_n + 4;
    let emit_stage_scales = |body: &mut Vec<String>,
                             kblk_off: u32,
                             n_bytes: u32,
                             sfa_col: u32,
                             sfb_col: u32,
                             sync: bool,
                             tag: &str| {
        if is_block_scaled_in {
            body.push(format!("shr.u32 %r_kblk, %r_t, {blk_shift};"));
            if kblk_off > 0 {
                body.push(format!("add.u32 %r_kblk, %r_kblk, {kblk_off};"));
            }
            body.push(format!("shr.u32 %r_kblks, %r_M_tok, {blk_shift};"));
        }
        emit_tcgen05_block_scale_panels(
            body,
            req.dtype,
            is_block_scaled_in,
            spec.input_tiled_scales,
            tile_n,
            local_n,
            cta_group,
            false,
            "%rd_sfa",
            "%rd_sfb",
            "%r_grow",
            "%p_row_ok",
            None,
            "%r_kbase",
            "%r_K",
            "%r_kblk",
            "%r_kblks",
            if is_block_scaled_in {
                Some(("%r_kb_lo", "%r_kb_hi"))
            } else {
                None
            },
            n_bytes,
            false,
            sfa_col,
            sfb_col,
            sync,
            tag,
        );
    };

    // Track whether at least one K step executed (`%r_did_k != 0`); empty splits bypass TMEM drain
    // and emit pure zeros (+ optional initial accumulator on `sp == 0`).
    body.push("mov.u32 %r_did_k, 0;".into());
    body.push("mov.u32 %r_t, %r_sstart;".into());
    body.push("L_T_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_t, %r_send;".into());
    body.push("@%p_kdone bra L_EPILOGUE;".into());
    if is_block_scaled_tc && !per_subtile_scales {
        let n_bytes = (tile_k / blk_size).min(4);
        emit_stage_scales(&mut body, 0, n_bytes, sfa_off, sfb_off, true, "tkt");
    }
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    if uses_tma {
        body.push("add.u32 %r_tma_bar, %r_tma_bars, %r_boff;".into());
    }
    body.push("add.u32 %r_mma_bar, %r_mma_bars, %r_boff;".into());

    if is_block_scaled_in {
        if uses_tma {
            body.push("@!%p_t0 bra L_WAIT_TMA;".into());
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
            ));
            if req.dtype.is_block_scaled_fp4() {
                body.push("shr.u32 %r_kcoord, %r_t, 1;".into());
            } else {
                body.push("mov.u32 %r_kcoord, %r_t;".into());
            }
            emit_tma_2d_atoms_stage4(
                &mut body,
                req.dtype,
                plan.swizzle,
                tile_k,
                local_m,
                local_n,
                "%r_sbase",
                "%r_bbase",
                "%r_kcoord",
                "%r_my_nbase",
                "%r_my_kbase",
                "%r_K",
                "%r_tma_bar",
                a_bytes,
                0,
                None,
            );
            body.push("L_WAIT_TMA:".into());
            if batched_nvfp4_scales {
                for ks in 0..k_subtiles {
                    let sfa_ks = tile_n + ks * sub_sf_cols;
                    let sfb_ks = sfa_ks + 4;
                    emit_stage_scales(
                        &mut body,
                        ks * scale_vec,
                        scale_vec,
                        sfa_ks,
                        sfb_ks,
                        false,
                        &format!("btg_{ks}"),
                    );
                }
                body.push("tcgen05.wait::st.sync.aligned;".into());
                body.push("tcgen05.fence::before_thread_sync;".into());
            }
            body.push("L_SPIN_TMA:".into());
            body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_tma_bar], %r_par;".into());
            body.push("@!%p_wait bra L_SPIN_TMA;".into());
            if batched_nvfp4_scales {
                if cta_group == 2 {
                    body.push("barrier.cluster.arrive.release.aligned;".into());
                    body.push("barrier.cluster.wait.acquire.aligned;".into());
                } else {
                    body.push("bar.sync 0;".into());
                }
                body.push("tcgen05.fence::after_thread_sync;".into());
            } else if cta_group == 2 {
                body.push("barrier.cluster.arrive.release.aligned;".into());
                body.push("barrier.cluster.wait.acquire.aligned;".into());
            }
        } else {
            if req.dtype.is_block_scaled_fp4() {
                body.push("shr.u32 %r_koff, %r_t, 1;".into());
            } else {
                body.push("mov.u32 %r_koff, %r_t;".into());
            }
            emit_stage_rowmajor_tile_to_smem(
                &mut body,
                req.dtype,
                local_m,
                tile_k,
                plan.threads_per_block,
                "%r_sbase",
                0,
                "%rd_dy",
                "%r_kbytes",
                "%r_koff",
                TileRowSource::Direct { base_row: "%r_my_nbase", row_lim: "%r_N" },
                true,
                "TGBSA",
            );
            emit_stage_rowmajor_tile_to_smem(
                &mut body,
                req.dtype,
                local_n,
                tile_k,
                plan.threads_per_block,
                "%r_sbase",
                a_bytes,
                "%rd_x",
                "%r_kbytes",
                "%r_koff",
                TileRowSource::Direct { base_row: "%r_my_kbase", row_lim: "%r_K" },
                true,
                "TGBSB",
            );
            body.push("cp.async.commit_group;".into());
            body.push("cp.async.wait_group 0;".into());
            body.push("fence.proxy.async.shared::cta;".into());
            if batched_nvfp4_scales {
                for ks in 0..k_subtiles {
                    let sfa_ks = tile_n + ks * sub_sf_cols;
                    let sfb_ks = sfa_ks + 4;
                    emit_stage_scales(
                        &mut body,
                        ks * scale_vec,
                        scale_vec,
                        sfa_ks,
                        sfb_ks,
                        false,
                        &format!("btgn_{ks}"),
                    );
                }
                body.push("tcgen05.wait::st.sync.aligned;".into());
                body.push("tcgen05.fence::before_thread_sync;".into());
            }
            if cta_group == 2 {
                body.push("barrier.cluster.arrive.release.aligned;".into());
                body.push("barrier.cluster.wait.acquire.aligned;".into());
            } else {
                body.push("bar.sync 0;".into());
            }
            if batched_nvfp4_scales {
                body.push("tcgen05.fence::after_thread_sync;".into());
            }
        }
        emit_tgmm_smem_mask_k_bounds(
            &mut body,
            req.dtype,
            uses_tma,
            plan.swizzle,
            tile_k,
            local_m,
            local_n,
            a_bytes,
            plan.threads_per_block,
            cta_group,
            "%r_sbase",
            "%r_t",
            "%r_gstart",
            "%r_gend",
            "TGBS",
        );
    } else {
        emit_tgmm_transpose_stage(
            &mut body,
            elem_bytes,
            local_m,
            local_n,
            tile_k,
            a_bytes,
            row_bytes,
            plan.threads_per_block,
            has_gather,
            true,
            "%r_my_nbase",
            "%r_my_kbase",
        );
        body.push("fence.proxy.async.shared::cta;".into());
        if cta_group == 2 {
            body.push("barrier.cluster.arrive.release.aligned;".into());
            body.push("barrier.cluster.wait.acquire.aligned;".into());
        } else {
            body.push("bar.sync 0;".into());
        }
    }

    body.push("and.pred %p_issue, %p_t0, %p_leader;".into());
    if per_subtile_scales && !batched_nvfp4_scales {
        for ks in 0..k_subtiles {
            emit_stage_scales(
                &mut body,
                ks * scale_vec,
                scale_vec,
                sfa_off,
                sfb_off,
                true,
                &format!("tsg_{ks}"),
            );
            body.push(format!("@!%p_issue bra L_WAIT_SUB_{ks};"));
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let a_off = subtile_off(local_m, ks);
            let b_off = a_bytes + subtile_off(local_n, ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_tile};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_tile};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_did_k, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            body.push(format!(
                "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
            ));
            if cta_group == 2 {
                body.push("mov.u32 %r_mask, 3;".into());
                body.push("shl.b32 %r_mask, %r_mask, %r_rank;".into());
                body.push("cvt.u16.u32 %rh0, %r_mask;".into());
                body.push(
                    "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_sub_bar], %rh0;"
                        .into(),
                );
            } else {
                body.push(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_sub_bar];"
                        .into(),
                );
            }
            body.push(format!("L_WAIT_SUB_{ks}:"));
            body.push(format!("L_SPIN_SUB_{ks}:"));
            body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_sub_bar], %r_sub_par;".into());
            body.push(format!("@!%p_wait bra L_SPIN_SUB_{ks};"));
            body.push("xor.b32 %r_sub_par, %r_sub_par, 1;".into());
        }
    } else {
        body.push("@!%p_issue bra L_WAIT_MMA;".into());
        for ks in 0..k_subtiles {
            let ks_idesc = if is_block_scaled_tc && !batched_nvfp4_scales {
                let sf_id = (ks * scale_vec) & 0x3;
                idesc | (sf_id << 29) | (sf_id << 4)
            } else {
                idesc
            };
            body.push(format!("mov.u32 %r_idesc, {ks_idesc};"));
            let a_off = subtile_off(local_m, ks);
            let b_off = a_bytes + subtile_off(local_n, ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_tile};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_tile};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_did_k, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            if batched_nvfp4_scales {
                let sfa_ks = tile_n + ks * sub_sf_cols;
                let sfb_ks = sfa_ks + 4;
                body.push(format!("add.u32 %r_tmem_sfa, %r_tmem_cur, {sfa_ks};"));
                body.push(format!("add.u32 %r_tmem_sfb, %r_tmem_cur, {sfb_ks};"));
                body.push(format!(
                    "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
                ));
            } else if is_block_scaled_tc {
                body.push(format!(
                    "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
                ));
            } else {
                body.push(format!(
                    "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, %p_acc;"
                ));
            }
        }
        if cta_group == 2 {
            body.push("mov.u32 %r_mask, 3;".into());
            body.push("shl.b32 %r_mask, %r_mask, %r_rank;".into());
            body.push("cvt.u16.u32 %rh0, %r_mask;".into());
            body.push(
                "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_mma_bar], %rh0;"
                    .into(),
            );
        } else {
            body.push(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_mma_bar];"
                    .into(),
            );
        }
        body.push("L_WAIT_MMA:".into());
        body.push("L_SPIN_MMA:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_mma_bar], %r_par;".into());
        body.push("@!%p_wait bra L_SPIN_MMA;".into());
    }

    body.push("mov.u32 %r_did_k, 1;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("bra L_T_LOOP;".into());

    // Epilogue drain from TMEM -> `dW[g, n, k]` (`red.global.add.f32` when `splits > 1`, direct
    // overwrite when `splits == 1`). Empty splits (`%r_did_k == 0`) skip TMEM drain & stores when
    // `splits > 1`, leaving pre-zeroed or in-place-aliased `dW[g]` untouched.
    body.push("L_EPILOGUE:".into());
    body.push("setp.ne.u32 %p_has_k, %r_did_k, 0;".into());
    if splits > 1 {
        body.push("@!%p_has_k bra L_SKIP_EPILOGUE;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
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
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem_cur, %r_wbase;".into());
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");

    let chunks_16 = tile_n / 16;
    let has_tail_8 = (tile_n % 16) == 8;
    for cc in 0..chunks_16 {
        let off = cc * 16;
        body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
        body.push("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, [%r_tcol];".into());
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        for c in 0..16u32 {
            let reg = format!("%f{c}");
            body.push(format!("selp.f32 {reg}, {reg}, 0f00000000, %p_has_k;"));
            body.push(format!("add.u32 %r_gcol, %r_kbase, {};", off + c));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra L_TE_{cc}_{c};"));
            emit_apply_epilogue_input_scales_f32(
                &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
            );
            emit_tgmm_store_elem(
                &mut body, &reg, "%r_grow", "%r_gcol", req.output_dtype, req.accumulate, splits,
                &format!("L_TE_{cc}_{c}"),
            );
            body.push(format!("L_TE_{cc}_{c}:"));
        }
    }
    if has_tail_8 {
        let off = chunks_16 * 16;
        body.push(format!("add.u32 %r_tcol, %r_wbase, {off};"));
        body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%r_tcol];".into());
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        for c in 0..8u32 {
            let reg = format!("%f{c}");
            body.push(format!("selp.f32 {reg}, {reg}, 0f00000000, %p_has_k;"));
            body.push(format!("add.u32 %r_gcol, %r_kbase, {};", off + c));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_K;".into());
            body.push("and.pred %p_store, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_store bra L_TET_{c};"));
            emit_apply_epilogue_input_scales_f32(
                &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
            );
            emit_tgmm_store_elem(
                &mut body, &reg, "%r_grow", "%r_gcol", req.output_dtype, req.accumulate, splits,
                &format!("L_TET_{c}"),
            );
            body.push(format!("L_TET_{c}:"));
        }
    }

    // A later tile reuses these columns, and one without K steps has no barrier of its own.
    emit_tmem_barrier(&mut body, cta_group);
    if plan.tmem_turns == 2 {
        body.push("xor.b32 %r_turn, %r_turn, 1;".into());
    }
    body.push("L_SKIP_EPILOGUE:".into());
    body.push(format!("add.u32 %r_tile_idx, %r_tile_idx, {tile_stride};"));
    body.push("bra L_TILE_LOOP;".into());

    body.push("L_PERSIST_DONE:".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("@!%p_w0 bra L_EXIT;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!(
        "tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem_base, {};",
        plan.tmem_columns
    ));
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
                "%p_w0", "%p_t0", "%p_leader", "%p_issue", "%p_tdone", "%p_kdone", "%p_v",
                "%p_r_in", "%p_k_in", "%p_wait", "%p_acc", "%p_wrap", "%p_row_ok", "%p_m_ok",
                "%p_col_ok", "%p_store", "%p_sp0", "%p_has_k", "%p_kb_ok", "%p_sfb_ok",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0", "%rh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_idesc", "%r_tmem_cur", "%r_sfa0", "%r_sfb0", "%r_sfb1", "%r_sfb2", "%r_sfb3",
                "%b_qf16x2",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_tok", "%r_M_src", "%r_kbytes", "%r_tm", "%r_tn",
                "%r_tiles_per_g", "%r_tiles_per_sg", "%r_total_tiles", "%r_tid", "%r_warp",
                "%r_cx", "%r_rank", "%r_peer", "%r_mask", "%r_smem", "%r_t16", "%r_tma_bars",
                "%r_mma_bars", "%r_taddr", "%r_tmem_base", "%r_tmem_sfa", "%r_tmem_sfb",
                "%r_sf_row", "%r_sf_col", "%r_lane", "%r_kblks", "%r_kblk", "%r_kb_lo", "%r_kb_hi",
                "%r_sb_acc",
                "%r_sb_k", "%r_sb_u", "%r_sub_bar", "%r_sub_par", "%r_tile_idx", "%r_stage",
                "%r_par", "%r_turn", "%r_g", "%r_rem0", "%r_sp", "%r_rem1", "%r_mt", "%r_nt",
                "%r_nbase", "%r_kbase", "%r_my_nbase", "%r_my_kbase", "%r_gstart", "%r_gend",
                "%r_glen", "%r_sp_sz", "%r_sstart", "%r_send", "%r_did_k", "%r_t", "%r_sbase",
                "%r_bbase", "%r_boff", "%r_tma_bar", "%r_mma_bar", "%r_kcoord", "%r_koff",
                "%r_off", "%r_el", "%r_lr", "%r_lc", "%r_lt", "%r_gc", "%r_gt", "%r_val",
                "%r_soff", "%r_dst", "%r_remk", "%r_tmp", "%r_da", "%r_db", "%r_slot", "%r_lrow",
                "%r_grow", "%r_wbase", "%r_tcol", "%r_gcol", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_dy", "%rd_x", "%rd_off", "%rd_sfa", "%rd_sfb",
                "%rd_gath", "%rd_b_col_all", "%rd_b_col_s", "%rd_acc_in", "%rd_acc_g", "%rd_dw",
                "%rd_dw_g", "%rd_dw_stride", "%rd_smem", "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", 16),
        PtxRegDecl::named(PtxType::F32, &["%f_ab_ts", "%f_ep_tmp"]),
    ];

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: (cta_group == 2).then_some([2, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
    }
}

/// Hopper (`sm_90a`) cooperative core-matrix transpose + `wgmma.mma_async` split-K `tgmm`.
fn build_tgmm_hopper(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredSteps);
    let splits = plan.splits.max(1);
    let tile_m = plan.tile_m;
    let tile_n = plan.tile_n;
    let tile_k = plan.tile_k;
    let a_bytes = req.dtype.checked_tile_bytes(tile_m * tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let stage_stride = plan.stage_stride_bytes;
    let active_ctas = plan.active_ctas;
    let elem_bytes = match req.dtype {
        MmaDType::Tf32 => 4u32,
        MmaDType::Bf16 | MmaDType::F16 => 2u32,
        _ => 1u32,
    };
    let out_eb = req.output_dtype.element_bytes();
    let desc_core = encode_smem_matrix_desc(0, 128, 8 * row_bytes, 0, SwizzleMode::None);
    let wk = req.dtype.wgmma_k();
    let k_subtiles = (tile_k / wk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let n_acc_regs = tile_n / 2;
    let n_groups = tile_n / 8;

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 Hopper WGMMA split-K grouped weight gradient (tgmm)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_dy, [p_dy];".into());
    body.push("cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    body.push("ld.param.u64 %rd_x, [p_x];".into());
    body.push("cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());

    body.push("mul.wide.u32 %rd_dw_stride, %r_N, %r_K;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_dw_stride, %rd_dw_stride, {out_eb};"));
    }
    body.push(format!("add.u32 %r_tm, %r_N, {};", tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {tile_m};"));
    body.push(format!("add.u32 %r_tn, %r_K, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push("mul.lo.u32 %r_tiles_per_g, %r_tm, %r_tn;".into());
    body.push(format!("mul.lo.u32 %r_tiles_per_sg, %r_tiles_per_g, {splits};"));
    body.push("mul.lo.u32 %r_total_tiles, %r_tiles_per_sg, %r_G;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());

    let acc_tuple: String = (0..n_acc_regs).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
    let wgmma_inst = format_hopper_wgmma_ss_inst(req.dtype, tile_n, wk, &acc_tuple, "%rd_da", "%rd_db");

    body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("L_TILE_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_EXIT;".into());
    emit_tgmm_tile_header(&mut body, tile_m, tile_n, splits, 1, 0);

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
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
        plan.threads_per_block,
        has_gather,
        true,
        "%r_nbase",
        "%r_kbase",
    );
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());
    body.push("wgmma.fence.sync.aligned;".into());
    for ks in 0..k_subtiles {
        let sub_off = ks * (k_sub_stride_bytes / 16) * 128;
        let a_off = sub_off;
        let b_off = a_bytes + sub_off;
        if a_off == 0 {
            body.push("shr.u32 %r_da, %r_sbase, 4;".into());
        } else {
            body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
            body.push("shr.u32 %r_da, %r_da, 4;".into());
        }
        body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_da, %r_da;".into());
        body.push(format!("or.b64 %rd_da, %rd_da, {desc_core};"));
        body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
        body.push("shr.u32 %r_db, %r_db, 4;".into());
        body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_db, %r_db;".into());
        body.push(format!("or.b64 %rd_db, %rd_db, {desc_core};"));
        body.push(wgmma_inst.clone());
    }
    body.push("wgmma.commit_group.sync.aligned;".into());
    body.push("wgmma.wait_group.sync.aligned 0;".into());
    body.push("bar.sync 0;".into());
    body.push("mov.u32 %r_did_k, 1;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", plan.stages));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
    body.push("bra L_T_LOOP;".into());

    body.push("L_EPILOGUE:".into());
    if splits > 1 {
        body.push("setp.eq.u32 %p_kdone, %r_did_k, 0;".into());
        body.push("@%p_kdone bra L_SKIP_EPILOGUE;".into());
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
    body.push("shr.u32 %r_w4, %r_tid, 5;".into());
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_pr, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_pr, 1;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_nbase;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_N;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_N;".into());
    body.push("add.u32 %r_cbase, %r_kbase, %r_pr;".into());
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
                &mut body, &reg, "%r_gcol", spec.epilogue_scales, b_col_ptr,
            );
            emit_tgmm_store_elem(
                &mut body, &reg, rreg, "%r_gcol", req.output_dtype, req.accumulate, splits, &tag,
            );
            body.push(format!("{tag}:"));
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
        PtxRegDecl::named(PtxType::B32, &["%b_qf16x2"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_tok", "%r_M_src", "%r_tm", "%r_tn", "%r_tiles_per_g",
                "%r_tiles_per_sg", "%r_total_tiles", "%r_tid", "%r_cx", "%r_smem", "%r_tile_idx",
                "%r_stage", "%r_g", "%r_rem0", "%r_sp", "%r_rem1", "%r_mt", "%r_nt", "%r_nbase",
                "%r_kbase", "%r_gstart", "%r_gend", "%r_glen", "%r_sp_sz", "%r_sstart", "%r_send",
                "%r_t", "%r_did_k", "%r_sbase", "%r_el", "%r_lr", "%r_lt", "%r_gc", "%r_gt", "%r_val",
                "%r_soff", "%r_dst", "%r_tmp", "%r_da", "%r_db", "%r_slot", "%r_w4", "%r_ln",
                "%r_grp", "%r_pr", "%r_gr0", "%r_gr1", "%r_cbase", "%r_gcol", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_dy", "%rd_x", "%rd_off", "%rd_gath", "%rd_b_col_all", "%rd_b_col_s",
                "%rd_acc_in", "%rd_acc_g", "%rd_dw", "%rd_dw_g", "%rd_dw_stride", "%rd_smem",
                "%rd_da", "%rd_db", "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(PtxType::F32, &["%f_ab_ts", "%f_ep_tmp"]),
    ];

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
        body: body.into(),
    }
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` split-K `tgmm`.
fn build_tgmm_mma_sync(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredSteps);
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
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
    }
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_dw, [p_dw];".into());
    body.push("cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_tok, [p_m_tok];".into());
    body.push("ld.param.u32 %r_M_src, [p_m_src];".into());

    body.push("mul.wide.u32 %rd_dw_stride, %r_N, %r_K;".into());
    if out_eb > 1 {
        body.push(format!("mul.lo.u64 %rd_dw_stride, %rd_dw_stride, {out_eb};"));
    }
    body.push(format!("add.u32 %r_tm, %r_N, {};", tile_m - 1));
    body.push(format!("div.u32 %r_tm, %r_tm, {tile_m};"));
    body.push(format!("add.u32 %r_tn, %r_K, {};", tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {tile_n};"));
    body.push("mul.lo.u32 %r_tiles_per_g, %r_tm, %r_tn;".into());
    body.push(format!("mul.lo.u32 %r_tiles_per_sg, %r_tiles_per_g, {splits};"));
    body.push("mul.lo.u32 %r_total_tiles, %r_tiles_per_sg, %r_G;".into());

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

    body.push("mov.u32 %r_tile_idx, %r_cx;".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("L_TILE_LOOP:".into());
    body.push("setp.ge.u32 %p_tdone, %r_tile_idx, %r_total_tiles;".into());
    body.push("@%p_tdone bra L_EXIT;".into());
    emit_tgmm_tile_header(&mut body, tile_m, tile_n, splits, 1, 0);

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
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
        has_gather,
        false,
        "%r_nbase",
        "%r_kbase",
    );
    body.push("bar.sync 0;".into());

    for ks in 0..k_subtiles {
        let sub_off = ks * k_sub_stride_bytes;
        for mi in 0..m_atoms {
            let a_off = mi * 16 * row_bytes + sub_off;
            body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_off};"));
            }
            body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
            body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
            for ni in 0..n_atoms {
                let b_off = a_bytes + ni * 8 * row_bytes + sub_off;
                body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                body.push(format!("add.u32 %r_baddr, %r_baddr, {b_off};"));
                body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                let fb = (mi * n_atoms + ni) * 4;
                let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                body.push(req.dtype.mma_sync_instruction(
                    &d_reg,
                    "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                    "{%r_fb0,%r_fb1}",
                    &d_reg,
                    "%r_sfa",
                    "%r_sfb",
                ));
            }
        }
    }
    body.push("bar.sync 0;".into());
    body.push("mov.u32 %r_did_k, 1;".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", plan.stages));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("add.u32 %r_t, %r_t, {tile_k};"));
    body.push("bra L_T_LOOP;".into());

    body.push("L_EPILOGUE:".into());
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
                emit_tgmm_store_elem(
                    &mut body, &reg, rreg, "%r_gcol", req.output_dtype, req.accumulate, splits, &tag,
                );
                body.push(format!("{tag}:"));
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
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb",
                "%b_qf16x2",
            ],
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
                "%r_gt", "%r_val", "%r_soff", "%r_dst", "%r_aaddr", "%r_baddr", "%r_slot",
                "%r_ln", "%r_grp", "%r_pr", "%r_rbase", "%r_cbase", "%r_gr0", "%r_gr1", "%r_gcol",
                "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_dy", "%rd_x", "%rd_off", "%rd_gath", "%rd_b_col_all", "%rd_b_col_s",
                "%rd_acc_in", "%rd_acc_g", "%rd_dw", "%rd_dw_g", "%rd_dw_stride", "%rd_smem",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(PtxType::F32, &["%f_ab_ts", "%f_ep_tmp"]),
    ];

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
    emit_grouped_tgmm_ptx_with_facts_and_splits(spec, facts, true, 0)
}

/// Emits a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel forced onto the deterministic
/// single-split overwrite schedule (`splits = 1`, `zeroed_ret_indices = []`, optional alias) so
/// raw FFI / non-pre-zeroing backends never require pre-zeroed reduction outputs.
pub fn emit_grouped_tgmm_ptx_overwrite(
    spec: GroupedGemmSpec,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_grouped_tgmm_ptx_with_facts_and_splits(spec, facts, false, 0)
}

/// Emits a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel under explicit
/// [`NvidiaTargetFacts`].
pub fn emit_grouped_tgmm_ptx_with_facts(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    emit_grouped_tgmm_ptx_with_facts_and_splits(spec, facts, true, 0)
}

/// Emits a Stage 4 MoE weight-gradient grouped GEMM (`tgmm`) kernel under explicit
/// [`NvidiaTargetFacts`], split-K capability, and optional `requested_splits` (`0` = derived,
/// `1` = deterministic overwrite, `2..=8` = explicit in-kernel `red.global.add.f32` split-K).
pub fn emit_grouped_tgmm_ptx_with_facts_and_splits(
    spec: GroupedGemmSpec,
    facts: NvidiaTargetFacts,
    allow_split_k: bool,
    requested_splits: u32,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let is_block_scaled_in = matches!(
        spec.req.scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    if !matches!(spec.req.kind, GemmKernelKind::GroupedTgmm)
        || spec.b_kn
        || spec.round_pre_act
        || spec.epilogue_scales.has_out_tensor_scale_buf
        || (spec.input_tiled_scales && !is_block_scaled_in)
        || facts.target_sm != spec.target_sm
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let (plan, _) = derive_gemm_plan_for_layout_with_splits(
        spec.req,
        facts,
        false,
        allow_split_k,
        requested_splits,
    )?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredSteps);
    let splits = plan.splits.max(1);
    let uses_tma = is_block_scaled_in && plan.uses_tma;
    if is_block_scaled_in && !matches!(plan.family, NvidiaIsaFamily::BlackwellTcgen05Tmem) {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }

    let isa_plan =
        legalize_gemm_isa_request(spec.target_sm, req, plan, plan.family, uses_tma)?;

    let bs_tag = if is_block_scaled_in {
        format!("_{}", req.scale_mode.tag())
    } else {
        String::new()
    };
    let sc_tag = if spec.epilogue_scales.any() {
        format!("_sc{:x}", spec.epilogue_scales.to_mask())
    } else {
        String::new()
    };
    let kernel_name = format!(
        "rime_tgmm_{}_{}_sp{}_{}{}{}{}{}{}_{}x{}x{}_{}",
        req.dtype.ptx_elem(),
        req.output_dtype.tag(),
        splits,
        if has_gather { "gath" } else { "seq" },
        bs_tag,
        if spec.input_tiled_scales { "_its" } else { "" },
        if plan.uses_cta_group_2 { "_cg2" } else { "" },
        sc_tag,
        if req.uses_pdl { "_pdl" } else { "" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        arch,
    );

    let in_mask = mma_dtype_mask(req.dtype);
    let out_mask = grouped_output_mask(req.output_dtype);
    let s32_mask = dtype_bit(BufferDType::S32);
    let f32_mask = dtype_bit(BufferDType::F32);
    let u8_mask = dtype_bit(BufferDType::U8) | dtype_bit(BufferDType::F8E4M3Fn);
    let d_any = DimConstraint::AnyPos;
    let (eq_dy_n, eq_x_k) = if is_block_scaled_in {
        (
            DimConstraint::EqArgDim { arg: 0, dim: 0 },
            DimConstraint::EqArgDim { arg: 1, dim: 0 },
        )
    } else {
        (
            DimConstraint::EqArgDim { arg: 0, dim: 1 },
            DimConstraint::EqArgDim { arg: 1, dim: 1 },
        )
    };

    let mut params = Vec::with_capacity(14);
    let mut param_roles = Vec::with_capacity(14);
    let mut scalar_rules = Vec::with_capacity(14);
    let mut tma_expectations = Vec::new();
    let mut allowed_aliases = Vec::new();

    if uses_tma {
        let (tma_box_m, tma_box_n) = derive_gemm_tma_box_mn(plan, req.epilogue);
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        params.push(PtxParam { name: "tmap_b".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        param_roles.push(FormalParamRole::TmaInput(1));
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, tma_box_m, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?,
        );
        tma_expectations.push(
            derive_expected_tma_spec(1, 2, tma_box_n, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(|_| GemmPlanError::TileUnsupportedOnFamily)?,
        );
    } else {
        params.push(PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        param_roles.push(FormalParamRole::DeviceArg(1));
    }
    params.push(PtxParam { name: "p_offsets".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(2));
    scalar_rules.extend([ScalarParamRule::Any; 3]);

    let mut arg_specs = if is_block_scaled_in {
        let m_rule = match req.scale_mode {
            GemmScaleMode::BlockScaledMxFp8 => DimConstraint::LogicalMultipleOf(32),
            GemmScaleMode::BlockScaledNvFp4 => DimConstraint::LogicalMultipleOf(64),
            _ => d_any,
        };
        vec![
            FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, m_rule, d_any, d_any, d_any], same_dtype_as_arg: None },
            FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, DimConstraint::EqArgDim { arg: 0, dim: 1 }, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::AtLeast(2), d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        ]
    } else {
        let x_rows_dim = if has_gather {
            d_any
        } else {
            DimConstraint::EqArgDim { arg: 0, dim: 0 }
        };
        vec![
            FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
            FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [x_rows_dim, d_any, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::AtLeast(2), d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        ]
    };

    if is_block_scaled_in {
        let logical_div = if matches!(req.dtype, MmaDType::NvFp4) { 16u16 } else { 32u16 };
        params.push(PtxParam { name: "p_sfa".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_sfb".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        if spec.input_tiled_scales {
            let m_scale_tiles =
                DimConstraint::LogicalCeilDivArgDim { arg: 0, dim: 1, div: logical_div * 4 };
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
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
                dtype_mask: u8_mask,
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
                dtype_mask: u8_mask,
                rank: Some(2),
                dims: [eq_dy_n, m_blocks, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: u8_mask,
                rank: Some(2),
                dims: [eq_x_k, m_blocks, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    }
    if has_gather {
        params.push(PtxParam { name: "p_gather".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, d_any, d_any, d_any, d_any],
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

    let ret_specs = vec![FormalBufferSpec {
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
    }];
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_groups".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_n".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_tok".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m_src".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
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
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ]);
    }

    let zeroed_ret_indices = if splits > 1 && !req.accumulate {
        vec![0]
    } else {
        Vec::new()
    };
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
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
        ptx_blake3: [0u8; 32],
    };

    let kernel = match plan.family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_tgmm_blackwell(spec, plan, uses_tma, kernel_name, params)
        }
        NvidiaIsaFamily::HopperWgmmaTma => build_tgmm_hopper(spec, plan, kernel_name, params),
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            build_tgmm_mma_sync(spec, plan, kernel_name, params)
        }
    };
    certify_kernel(spec.target_sm, isa_plan, plan.tmem_columns, kernel, formal_abi)
}
